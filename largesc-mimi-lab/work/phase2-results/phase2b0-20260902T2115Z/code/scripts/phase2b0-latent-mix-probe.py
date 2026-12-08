"""Fase 2B-0 · Sonda de viabilidad: decodificación MIMI con K variable en el tiempo mezclando latentes cuantizados.

Puerta 1 (equivalencia con K constante): para K ∈ {1,2,4,8}, ``decode_from_latent(model.decode_latent(codes_K))`` debe
coincidir con ``model.decode(codes_K)`` (misma ruta: remuestreo al frame rate del encoder → transformer del decodificador →
SEANet). Se comprueba también que ``decode_latent`` es local por frame (un recorte temporal de los códigos produce el
recorte correspondiente del latente), que es lo que justifica mezclar columnas de distintos K.

Puerta 2 (K variable): se construyen latentes mixtos seleccionando por frame la columna del latente del K programado
(schedules: mitad K=2 / mitad K=8; bloques alternos; hueco central sin capas; hueco inicial sin capas; constante K=4 como
control exacto) y se decodifican una sola vez. Para los frames sin ninguna capa se comparan tres ocultaciones en el
latente (repetir el último latente, latente cero, latente de silencio codificado) y dos en forma de onda (repetir audio
anterior con crossfade, silenciar). Para las transiciones se compara con la concatenación de segmentos decodificados por
separado con crossfade de 20 ms. Métricas objetivas alrededor de las fronteras (distancia log-espectral y salto de energía
frente al mismo estadístico en las decodificaciones de K constante), propagación del contexto del decodificador tras un
hueco, SI-SDR diagnóstico, y trabajos ASR (1 repetición) para WER e intención en el análisis local.
Solo datos públicos (MInDS-14/FLEURS de la Fase 1). Sin pérdidas de paquetes ni feedback: solo viabilidad de decodificación.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab.phase0 import codes_summary, ensure_stateless, load_mimi, model_facts, normalize_device, si_sdr_db, synchronize, to_numpy_audio, to_waveform  # noqa: E402
from largesc_mimi_lab.preflight import check_mimi_local_weights, model_file_provenance, runtime_versions  # noqa: E402

SR = 24_000
FRAME = 1920
KS = (1, 2, 4, 8)


# --------------------------------------------------------------------------- #
# Ayudas puras (testeables sin torch)
# --------------------------------------------------------------------------- #
def build_schedule(n_frames: int, kind: str, *, hole_frames: int = 5, block_frames: int = 10) -> list[int]:
    """K por frame; 0 = ningún codebook disponible en ese frame."""
    if kind == "const4":
        return [4] * n_frames
    if kind == "half_2_8":
        return [2 if t < n_frames // 2 else 8 for t in range(n_frames)]
    if kind == "alt_8_2":
        return [8 if (t // block_frames) % 2 == 0 else 2 for t in range(n_frames)]
    if kind == "hole_mid":
        start = n_frames // 2
        return [0 if start <= t < start + hole_frames else 8 for t in range(n_frames)]
    if kind == "hole_start":
        return [0 if t < hole_frames else 8 for t in range(n_frames)]
    raise ValueError(kind)


def transitions(schedule: list[int]) -> list[int]:
    """Índices de frame donde cambia K (la frontera está al inicio de ese frame)."""
    return [t for t in range(1, len(schedule)) if schedule[t] != schedule[t - 1]]


def segments(schedule: list[int]) -> list[tuple[int, int, int]]:
    """(inicio, fin, K) de cada tramo con K constante."""
    out = []
    start = 0
    for t in range(1, len(schedule) + 1):
        if t == len(schedule) or schedule[t] != schedule[start]:
            out.append((start, t, schedule[start]))
            start = t
    return out


def crossfade_concat(pieces: list[np.ndarray], overlap: int) -> np.ndarray:
    """Concatena tramos que ya incluyen ``overlap`` muestras extra al final (excepto el último) con fundido lineal."""
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    out = pieces[0].astype(np.float32).copy()
    ramp = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
    for piece in pieces[1:]:
        piece = piece.astype(np.float32)
        head, tail = out[:-overlap], out[-overlap:]
        blended = tail * (1 - ramp) + piece[:overlap] * ramp
        out = np.concatenate([head, blended, piece[overlap:]])
    return out


def log_spectral_distance(a: np.ndarray, b: np.ndarray, n_fft: int = 512, hop: int = 128) -> float:
    """LSD medio (dB) entre dos señales de igual longitud."""
    n = min(len(a), len(b))
    a, b = np.asarray(a[:n], dtype=np.float64), np.asarray(b[:n], dtype=np.float64)
    if n < n_fft:
        return float("nan")
    window = np.hanning(n_fft)
    frames = range(0, n - n_fft + 1, hop)
    values = []
    for start in frames:
        pa = np.abs(np.fft.rfft(a[start : start + n_fft] * window)) ** 2 + 1e-10
        pb = np.abs(np.fft.rfft(b[start : start + n_fft] * window)) ** 2 + 1e-10
        values.append(np.sqrt(np.mean((10 * np.log10(pa) - 10 * np.log10(pb)) ** 2)))
    return float(np.mean(values)) if values else float("nan")


def energy_jump_db(x: np.ndarray, boundary: int, width: int = 480) -> float:
    """|log-energía(20 ms después) − log-energía(20 ms antes)| en dB alrededor de una muestra."""
    before = x[max(0, boundary - width) : boundary]
    after = x[boundary : boundary + width]
    if len(before) < width // 2 or len(after) < width // 2:
        return float("nan")
    e_b = 10 * np.log10(np.mean(np.square(before, dtype=np.float64)) + 1e-10)
    e_a = 10 * np.log10(np.mean(np.square(after, dtype=np.float64)) + 1e-10)
    return float(abs(e_a - e_b))


def spillover_ms(output: np.ndarray, reference: np.ndarray, region_end_sample: int, threshold: float = 1e-3) -> float:
    """Cuántos ms después del final de la región alterada la salida sigue difiriendo de la referencia."""
    n = min(len(output), len(reference))
    diff = np.abs(output[:n] - reference[:n]) > threshold
    tail = np.flatnonzero(diff[region_end_sample:])
    return float(tail[-1] + 1) * 1000 / SR if tail.size else 0.0


def boundary_metrics(output: np.ndarray, refs_by_k: dict[int, np.ndarray], schedule: list[int], *, width: int = 960) -> dict[str, Any]:
    """LSD y salto de energía en ventanas de ±width muestras (40 ms) alrededor de cada frontera frente a la referencia
    del K vigente a cada lado, comparado con el mismo estadístico en el interior de los tramos."""
    boundary_lsd, interior_lsd, jump_out, jump_ref = [], [], [], []
    for start, end, k in segments(schedule):
        if k == 0 or k not in refs_by_k:
            continue
        ref = refs_by_k[k]
        s0, s1 = start * FRAME, end * FRAME
        mid = (s0 + s1) // 2
        if s1 - s0 > 4 * width:
            interior_lsd.append(log_spectral_distance(output[mid - width : mid + width], ref[mid - width : mid + width]))
    for t in transitions(schedule):
        b = t * FRAME
        k_before, k_after = schedule[t - 1], schedule[t]
        if k_before in refs_by_k:
            boundary_lsd.append(log_spectral_distance(output[max(0, b - width) : b], refs_by_k[k_before][max(0, b - width) : b]))
        if k_after in refs_by_k:
            boundary_lsd.append(log_spectral_distance(output[b : b + width], refs_by_k[k_after][b : b + width]))
        jump_out.append(energy_jump_db(output, b))
        ref_k = k_after if k_after in refs_by_k else k_before
        if ref_k in refs_by_k:
            jump_ref.append(energy_jump_db(refs_by_k[ref_k], b))
    return {
        "n_transitions": len(transitions(schedule)),
        "lsd_boundary_mean_db": float(np.nanmean(boundary_lsd)) if boundary_lsd else None,
        "lsd_interior_mean_db": float(np.nanmean(interior_lsd)) if interior_lsd else None,
        "lsd_boundary_excess_db": (float(np.nanmean(boundary_lsd)) - float(np.nanmean(interior_lsd))) if boundary_lsd and interior_lsd else None,
        "energy_jump_output_db_mean": float(np.nanmean(jump_out)) if jump_out else None,
        "energy_jump_reference_db_mean": float(np.nanmean(jump_ref)) if jump_ref else None,
    }


# --------------------------------------------------------------------------- #
# Sonda
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--n-minds", type=int, default=6)
    parser.add_argument("--n-fleurs", type=int, default=4)
    parser.add_argument("--min-duration", type=float, default=8.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hole-frames", type=int, default=5)
    parser.add_argument("--block-frames", type=int, default=10)
    parser.add_argument("--crossfade-ms", type=float, default=20.0)
    parser.add_argument("--checkpoint-path", default=None)
    return parser


def decode_from_latent(model: Any, latent: Any) -> Any:
    """Segunda mitad de ``MimiModel.decode`` en modo no-streaming (moshi 0.2.13)."""
    emb = model._to_encoder_framerate(latent)
    if model.decoder_transformer is not None:
        (emb,) = model.decoder_transformer(emb)
    return model.decoder(emb)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    run = Path(args.run_dir).resolve()
    r1 = Path(args.phase1_run).resolve()
    out = run / "probe"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {"kind": "phase2b0-latent-mix-probe", "started_utc": p1.utc_now_iso(), "config": vars(args), "samples": [], "status": "not_started", "errors": []}
    try:
        import torch
        import soundfile as sf

        preflight = check_mimi_local_weights(args.checkpoint_path)
        if not preflight.ready:
            report["status"] = "blocked_preflight"
            raise SystemExit(3)
        report["model_file"] = model_file_provenance(preflight.weight_path)
        report["runtime"] = runtime_versions()
        report["environment"] = p1.environment_snapshot(("torch", "moshi", "numpy", "soundfile"))
        device = normalize_device(args.device)
        model = load_mimi(preflight.weight_path, device, codebooks=8)
        facts = model_facts(model)
        report["model"] = {**facts, "encoder_frame_rate": float(getattr(model, "encoder_frame_rate", 0)), "resample_method": getattr(model, "resample_method", None), "has_decoder_transformer": model.decoder_transformer is not None}
        manifest = [r for r in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval" and r["duration_seconds"] >= args.min_duration]
        picks = sorted([r for r in manifest if r["dataset"] == "minds14"], key=lambda r: r["sample_id"])[: args.n_minds] + sorted([r for r in manifest if r["dataset"] == "fleurs"], key=lambda r: r["sample_id"])[: args.n_fleurs]
        report["config"]["selected"] = [r["sample_id"] for r in picks]
        overlap = int(SR * args.crossfade_ms / 1000)
        # latente de silencio codificado (1,5 s de ceros)
        with torch.inference_mode():
            ensure_stateless(model)
            model.set_num_codebooks(8)
            silence_codes = model.encode(to_waveform(np.zeros(SR * 3 // 2, dtype=np.float32), device))
            silence_latent = model.decode_latent(silence_codes)
            silence_column = silence_latent[:, :, silence_latent.shape[-1] // 2 : silence_latent.shape[-1] // 2 + 1].clone()
        report["silence_latent"] = {"codes_shape": [int(v) for v in silence_codes.shape], "codes_first_frame": [int(v) for v in silence_codes[0, :, 0].tolist()], "latent_shape": [int(v) for v in silence_latent.shape], "column_std_over_frames": float(silence_latent.std(dim=-1).mean().item())}
        jobs = []
        for row in picks:
            entry: dict[str, Any] = {"sample_id": row["sample_id"], "dataset": row["dataset"], "duration_seconds": row["duration_seconds"], "ok": False}
            sample_dir = out / row["sample_id"]
            sample_dir.mkdir(exist_ok=True)
            try:
                samples, sr = sf.read(str(r1 / row["canonical_file"]), dtype="float32")
                waveform = to_waveform(samples, device)
                with torch.inference_mode():
                    ensure_stateless(model)
                    model.set_num_codebooks(8)
                    codes8 = model.encode(waveform)
                    synchronize(device)
                    codes_np = codes8.squeeze(0).cpu().numpy()
                    phase1_codes = r1 / "variants" / row["sample_id"] / "mimi_codes8.npy"
                    entry["codes8"] = codes_summary(codes8)
                    entry["codes8_identical_to_phase1"] = bool(phase1_codes.is_file() and np.array_equal(np.load(phase1_codes), codes_np))
                    T = int(codes8.shape[-1])
                    refs_t: dict[int, Any] = {}
                    latents: dict[int, Any] = {}
                    gate1 = {}
                    for k in KS:
                        ck = codes8[:, :k]
                        ensure_stateless(model)
                        ref = model.decode(ck)
                        lat = model.decode_latent(ck)
                        ensure_stateless(model)
                        custom = decode_from_latent(model, lat)
                        synchronize(device)
                        diff = (custom - ref).abs().max().item()
                        gate1[f"K{k}"] = {"max_abs_diff": float(diff), "exact": bool(torch.equal(custom, ref)), "latent_shape": [int(v) for v in lat.shape], "audio_samples": int(ref.shape[-1])}
                        refs_t[k] = ref
                        latents[k] = lat
                        sf.write(str(sample_dir / f"k{k}.wav"), to_numpy_audio(ref)[: samples.size], SR, subtype="PCM_16")
                        jobs.append({"job_id": f"{row['sample_id']}__k{k}", "sample_id": row["sample_id"], "condition": f"k{k}", "role": "probe", "dataset": row["dataset"], "wav": (sample_dir / f"k{k}.wav").relative_to(run).as_posix()})
                    # localidad por frame de decode_latent
                    a, b = T // 3, 2 * T // 3
                    sliced = model.decode_latent(codes8[:, :8, a:b])
                    locality_diff = (sliced - latents[8][:, :, a:b]).abs().max().item()
                    entry["gate1_equivalence"] = gate1
                    entry["gate1_passed"] = all(g["max_abs_diff"] <= 1e-6 for g in gate1.values())
                    entry["decode_latent_frame_local"] = {"max_abs_diff": float(locality_diff), "passed": locality_diff <= 1e-6, "slice": [a, b]}
                    refs = {k: to_numpy_audio(v) for k, v in refs_t.items()}
                    entry["schedules"] = {}
                    for kind in ("const4", "half_2_8", "alt_8_2", "hole_mid", "hole_start"):
                        schedule = build_schedule(T, kind, hole_frames=args.hole_frames, block_frames=args.block_frames)
                        methods: dict[str, np.ndarray] = {}
                        # --- mezcla de latentes
                        conceal_variants = ("repeat_latent", "zero_latent", "silence_latent") if 0 in schedule else ("latent_mix",)
                        for variant in conceal_variants:
                            mixed = torch.empty_like(latents[8])
                            last = None
                            for t, k in enumerate(schedule):
                                if k > 0:
                                    mixed[:, :, t] = latents[k][:, :, t]
                                    last = mixed[:, :, t : t + 1].clone()
                                elif variant == "repeat_latent" and last is not None:
                                    mixed[:, :, t] = last[:, :, 0]
                                elif variant == "zero_latent":
                                    mixed[:, :, t] = 0.0
                                else:  # silence_latent, o repeat_latent sin latente previo (hueco inicial)
                                    mixed[:, :, t] = silence_column[:, :, 0]
                            ensure_stateless(model)
                            audio = to_numpy_audio(decode_from_latent(model, mixed))
                            synchronize(device)
                            methods[variant] = audio
                        # --- baselines en forma de onda
                        if 0 not in schedule and kind != "const4":
                            pieces = []
                            segs = segments(schedule)
                            for i, (s0, s1, k) in enumerate(segs):
                                ctx0, ctx1 = max(0, s0 - 1), min(T, s1 + 1)
                                ensure_stateless(model)
                                seg_audio = to_numpy_audio(model.decode(codes8[:, :k, ctx0:ctx1]))
                                lo = (s0 - ctx0) * FRAME
                                hi = lo + (s1 - s0) * FRAME + (overlap if i < len(segs) - 1 else 0)
                                pieces.append(seg_audio[lo:hi])
                            methods["waveform_crossfade"] = crossfade_concat(pieces, overlap)
                        if 0 in schedule:
                            base = refs[8].copy()
                            holes = [(s0, s1) for s0, s1, k in segments(schedule) if k == 0]
                            mute = base.copy()
                            repeat = base.copy()
                            for s0, s1 in holes:
                                a0, a1 = s0 * FRAME, s1 * FRAME
                                mute[a0:a1] = 0.0
                                length = a1 - a0
                                if a0 >= length:
                                    fill = base[a0 - length : a0]
                                else:
                                    fill = base[a1 : a1 + length]
                                fill = fill[:length]
                                if len(fill) == length:
                                    ramp = np.linspace(0, 1, min(overlap, length), dtype=np.float32)
                                    patch = fill.copy()
                                    patch[: len(ramp)] = base[a0 : a0 + len(ramp)] * (1 - ramp) + patch[: len(ramp)] * ramp if a0 > 0 else patch[: len(ramp)]
                                    patch[-len(ramp):] = patch[-len(ramp):] * (1 - ramp) + base[a1 - len(ramp) : a1] * ramp
                                    repeat[a0:a1] = patch
                            methods["wave_mute"] = mute
                            methods["wave_repeat_neighbor"] = repeat
                        results = {}
                        for method, audio in methods.items():
                            n = min(len(audio), len(refs[8]))
                            metrics: dict[str, Any] = {"samples": int(len(audio)), "length_equals_k8": len(audio) == len(refs[8]), "si_sdr_vs_k8_db": si_sdr_db(refs[8][:n], audio[:n]), "si_sdr_vs_original_db": si_sdr_db(samples[: min(n, samples.size)], audio[: min(n, samples.size)]), "max_abs_diff_vs_k8": float(np.max(np.abs(audio[:n] - refs[8][:n])))}
                            if kind == "const4":
                                metrics["exact_equal_k4"] = bool(len(audio) == len(refs[4]) and np.array_equal(audio, refs[4]))
                                metrics["max_abs_diff_vs_k4"] = float(np.max(np.abs(audio[:n] - refs[4][:n])))
                            metrics.update(boundary_metrics(audio, refs, schedule))
                            if 0 in schedule:
                                s0, s1 = [(x, y) for x, y, k in segments(schedule) if k == 0][0]
                                a0, a1 = s0 * FRAME, s1 * FRAME
                                metrics["hole"] = {"frames": [s0, s1], "lsd_in_hole_vs_k8_db": log_spectral_distance(audio[a0:a1], refs[8][a0:a1]), "si_sdr_in_hole_vs_k8_db": si_sdr_db(refs[8][a0:a1], audio[a0:a1]), "spillover_after_hole_ms": spillover_ms(audio, refs[8], a1), "max_abs_diff_before_hole": float(np.max(np.abs(audio[:a0] - refs[8][:a0]))) if a0 > 0 else None}
                            wav_name = f"{kind}__{method}.wav"
                            sf.write(str(sample_dir / wav_name), audio[: samples.size], SR, subtype="PCM_16")
                            jobs.append({"job_id": f"{row['sample_id']}__{kind}__{method}", "sample_id": row["sample_id"], "condition": f"{kind}__{method}", "role": "probe", "dataset": row["dataset"], "wav": (sample_dir / wav_name).relative_to(run).as_posix()})
                            results[method] = metrics
                        entry["schedules"][kind] = {"schedule_summary": {"n_frames": T, "transitions": transitions(schedule), "segments": segments(schedule)}, "methods": results}
                    model.set_num_codebooks(8)
                entry["ok"] = entry["gate1_passed"] and entry["decode_latent_frame_local"]["passed"]
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["traceback"] = traceback.format_exc(limit=5)
            report["samples"].append(entry)
        p1.write_jsonl(out / "asr_jobs.jsonl", jobs)
        report["gate1_all_passed"] = all(s.get("gate1_passed") for s in report["samples"])
        report["frame_locality_all_passed"] = all(s.get("decode_latent_frame_local", {}).get("passed") for s in report["samples"])
        report["const4_exact_all"] = all(s.get("schedules", {}).get("const4", {}).get("methods", {}).get("latent_mix", {}).get("exact_equal_k4") for s in report["samples"])
        report["status"] = "passed" if all(s["ok"] for s in report["samples"]) else "completed_with_failures"
    except SystemExit as exc:
        report["status"] = report.get("status") or "failed"
        report["errors"].append(f"exit {exc.code}")
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc(limit=6)
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(out / "probe_report.json", report)
    print(json.dumps({"status": report["status"], "gate1_all_passed": report.get("gate1_all_passed"), "frame_locality_all_passed": report.get("frame_locality_all_passed"), "const4_exact_all": report.get("const4_exact_all"), "samples": [(s["sample_id"], s["ok"], s.get("error")) for s in report["samples"]], "errors": report["errors"]}, ensure_ascii=False, indent=2, default=str))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
