"""Fase 2B-Lite · Generación de variantes bajo pérdidas (VM, venv MIMI, GPU) a partir de las máscaras planificadas.

Para cada audio de evaluación de la Fase 1 (100: 70 MInDS-14 + 30 FLEURS) y cada realización (condición × semilla):
- MIMI: latentes por K ∈ {2,4,8} con ``decode_latent`` sobre los códigos K=8 de la Fase 1 (``mimi_codes8.npy``);
  K por frame según la regla de prefijo por slot (``phase2b.received_k_per_frame``); latente mixto por frame;
  frames sin capas → repetir el último latente (o latente de silencio al inicio); una única decodificación
  (``_to_encoder_framerate`` → transformer → SEANet, ruta validada bit a bit en 2B-0). Brazos k2, k4, k8 y k8wp
  (huecos parcheados en forma de onda).
- Opus CBR 6/12/24 kbit/s (20 ms, VoIP, complejidad 10, sin FEC): codificación única del canónico; los frames de los
  slots perdidos del stream base se marcan perdidos y el decodificador aplica su PLC nativo.
- Puerta G0: la misma ruta en la condición ``clean`` debe reproducir bit a bit (PCM16) las variantes de la Fase 1.
Escribe ``variants/<sample>/<cond>__s<seed>__<arm>.wav``, ``variants/asr_jobs.jsonl`` y ``generation_report.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402
from largesc_mimi_lab.opus import OpusCodec  # noqa: E402
from largesc_mimi_lab.network import Packet  # noqa: E402
from largesc_mimi_lab.phase0 import ensure_stateless, load_mimi, model_facts, normalize_device, synchronize, to_numpy_audio, to_waveform  # noqa: E402
from largesc_mimi_lab.preflight import check_mimi_local_weights, model_file_provenance, runtime_versions  # noqa: E402

SR = 24_000
FRAME = 1920
KS = (2, 4, 8)
OPUS = {"opus_6k": 6_000, "opus_12k": 12_000, "opus_24k": 24_000}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--masks", required=True, help="plan/masks.jsonl")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--crossfade-ms", type=float, default=20.0)
    parser.add_argument("--limit", type=int, default=None, help="máximo de audios (smoke)")
    return parser


def decode_from_latent(model: Any, latent: Any) -> Any:
    emb = model._to_encoder_framerate(latent)
    if model.decoder_transformer is not None:
        (emb,) = model.decoder_transformer(emb)
    return model.decoder(emb)


def pcm16(audio: np.ndarray) -> np.ndarray:
    return np.clip(np.round(audio.astype(np.float64) * 32767.0), -32768, 32767).astype(np.int16)


def wave_patch_holes(audio: np.ndarray, k_per_frame: list[int], overlap: int) -> np.ndarray:
    """Sustituye cada hueco por el audio inmediatamente anterior (o posterior si no hay) con crossfade lineal."""
    out = audio.copy()
    for a, b in pb.hole_runs(k_per_frame):
        a0, a1 = a * FRAME, min(len(out), b * FRAME)
        length = a1 - a0
        if length <= 0:
            continue
        fill = out[a0 - length : a0] if a0 >= length else out[a1 : a1 + length]
        if len(fill) < length:
            fill = np.pad(fill, (0, length - len(fill)))
        patch = fill.astype(np.float32).copy()
        ramp = np.linspace(0.0, 1.0, min(overlap, length), dtype=np.float32)
        n = len(ramp)
        if a0 > 0 and n:
            patch[:n] = out[a0 : a0 + n] * (1 - ramp) + patch[:n] * ramp
        if a1 < len(out) and n:
            patch[-n:] = patch[-n:] * (1 - ramp) + out[a1 - n : a1] * ramp
        out[a0:a1] = patch
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    run = Path(args.run_dir).resolve()
    r1 = Path(args.phase1_run).resolve()
    out = run / "variants"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {"kind": "phase2b-lite-generation", "started_utc": p1.utc_now_iso(), "config": vars(args), "masks_sha256": p1.sha256_file(Path(args.masks)), "samples": [], "status": "not_started", "errors": []}
    try:
        import soundfile as sf
        import torch

        preflight = check_mimi_local_weights(args.checkpoint_path)
        if not preflight.ready:
            report["status"] = "blocked_preflight"
            raise SystemExit(3)
        report["model_file"] = model_file_provenance(preflight.weight_path)
        report["runtime"] = runtime_versions()
        report["environment"] = p1.environment_snapshot(("torch", "moshi", "numpy", "soundfile"))
        report["torch_backends"] = {"cudnn_deterministic": bool(torch.backends.cudnn.deterministic), "cudnn_benchmark": bool(torch.backends.cudnn.benchmark)}
        device = normalize_device(args.device)
        model = load_mimi(preflight.weight_path, device, codebooks=8)
        report["model"] = model_facts(model)
        plans = defaultdict(list)
        for row in p1.read_jsonl(Path(args.masks)):
            plans[row["sample_id"]].append(row)
        manifest = sorted([r for r in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"], key=lambda r: r["sample_id"])
        if args.limit:
            manifest = manifest[: args.limit]
        overlap = int(SR * args.crossfade_ms / 1000)
        with torch.inference_mode():
            ensure_stateless(model)
            model.set_num_codebooks(8)
            silence_codes = model.encode(to_waveform(np.zeros(SR * 3 // 2, dtype=np.float32), device))
            silence_latent = model.decode_latent(silence_codes)
            silence_column = silence_latent[:, :, silence_latent.shape[-1] // 2].clone()
        codecs = {name: OpusCodec(sample_rate=SR, channels=1, bitrate_bps=bps, frame_duration_ms=20) for name, bps in OPUS.items()}
        jobs: list[dict[str, Any]] = []
        for row in manifest:
            sid = row["sample_id"]
            entry: dict[str, Any] = {"sample_id": sid, "dataset": row["dataset"], "duration_seconds": row["duration_seconds"], "ok": False, "realizations": {}}
            t0 = time.perf_counter()
            sample_dir = out / sid
            sample_dir.mkdir(exist_ok=True)
            try:
                samples, sr = sf.read(str(r1 / row["canonical_file"]), dtype="float32")
                assert sr == SR
                codes_np = np.load(r1 / "variants" / sid / "mimi_codes8.npy")
                entry["codes8_sha256"] = p1.sha256_file(r1 / "variants" / sid / "mimi_codes8.npy")
                codes8 = torch.from_numpy(codes_np.astype(np.int64)).unsqueeze(0).to(device)
                T = int(codes8.shape[-1])
                entry["n_frames"] = T
                with torch.inference_mode():
                    latents = {}
                    for k in KS:
                        ensure_stateless(model)
                        latents[k] = model.decode_latent(codes8[:, :k])
                    synchronize(device)

                    def decode_mixed(k_per_frame: list[int]) -> np.ndarray:
                        mixed = torch.empty_like(latents[8])
                        last = None
                        for t, k in enumerate(k_per_frame):
                            if k > 0:
                                mixed[:, :, t] = latents[k][:, :, t]
                                last = mixed[:, :, t].clone()
                            elif last is not None:
                                mixed[:, :, t] = last
                            else:
                                mixed[:, :, t] = silence_column
                        ensure_stateless(model)
                        audio = to_numpy_audio(decode_from_latent(model, mixed))
                        synchronize(device)
                        return audio[: samples.size]

                    # Opus: codificación única por bitrate
                    opus_packets = {}
                    opus_sizes = {}
                    for name, codec in codecs.items():
                        packets, _ = codec.encode(samples)
                        opus_packets[name] = packets
                        opus_sizes[name] = [len(p.payload) for p in packets]
                    entry["opus_packet_bytes"] = {name: {"n": len(v), "first": v[0], "all_equal": len(set(v)) == 1} for name, v in opus_sizes.items()}
                    # G0: clean path == Fase 1
                    gate: dict[str, Any] = {}

                    def compare_clean(label: str, audio: np.ndarray, ref_path: Path) -> None:
                        # se escribe con el mismo camino (soundfile PCM_16) que la Fase 1 y se compara leyendo int16
                        mine_path = sample_dir / f"clean__s1__{label}.wav"
                        sf.write(str(mine_path), audio.astype(np.float32), SR, subtype="PCM_16")
                        ref, _ = sf.read(str(ref_path), dtype="int16")
                        mine, _ = sf.read(str(mine_path), dtype="int16")
                        n = min(len(ref), len(mine))
                        gate[label] = {"exact_pcm16": bool(len(ref) == len(mine) and np.array_equal(ref, mine)), "max_abs_diff_pcm16": int(np.max(np.abs(ref[:n].astype(np.int32) - mine[:n].astype(np.int32)))) if n else None, "len_ref": int(len(ref)), "len_mine": int(len(mine))}

                    for k in KS:
                        compare_clean(f"k{k}", decode_mixed([k] * T), r1 / "variants" / sid / f"mimi_k{k}.wav")
                    for name, codec in codecs.items():
                        compare_clean(name, codec.decode(opus_packets[name], len(samples)), r1 / "variants" / sid / f"{name}.wav")
                    entry["gate_G0"] = gate
                    entry["gate_G0_passed"] = all(g["exact_pcm16"] for g in gate.values())
                    # realizaciones con pérdidas
                    for plan in sorted(plans[sid], key=lambda p: (p["condition"], p["seed"])):
                        if plan["condition"] == "clean":
                            continue
                        tag = f"{plan['condition']}__s{plan['seed']}"
                        lost = plan["tier_lost_slots"]
                        real: dict[str, Any] = {"k_per_frame": {}, "hole_frames": {}}
                        k8_audio = None
                        k8_kpf = None
                        for k in KS:
                            kpf = pb.received_k_per_frame(lost, k, T)
                            audio = decode_mixed(kpf)
                            name = f"{tag}__k{k}"
                            sf.write(str(sample_dir / f"{name}.wav"), audio, SR, subtype="PCM_16")
                            jobs.append({"job_id": f"{sid}__{name}", "sample_id": sid, "condition": name, "role": "eval", "dataset": row["dataset"], "wav": (sample_dir / f"{name}.wav").relative_to(run).as_posix()})
                            real["k_per_frame"][str(k)] = {str(v): int(sum(1 for x in kpf if x == v)) for v in sorted(set(kpf))}
                            real["hole_frames"][str(k)] = int(sum(1 for x in kpf if x == 0))
                            if k == 8:
                                k8_audio, k8_kpf = audio, kpf
                        patched = wave_patch_holes(k8_audio, k8_kpf, overlap)
                        name = f"{tag}__k8wp"
                        sf.write(str(sample_dir / f"{name}.wav"), patched, SR, subtype="PCM_16")
                        jobs.append({"job_id": f"{sid}__{name}", "sample_id": sid, "condition": name, "role": "eval", "dataset": row["dataset"], "wav": (sample_dir / f"{name}.wav").relative_to(run).as_posix()})
                        base_lost = lost["1"]
                        for oname, codec in codecs.items():
                            lost_frames = pb.opus_lost_frames(base_lost, len(opus_packets[oname]))
                            packets = [Packet(p.index, p.payload, p.start_frame, p.frame_count, bool(lost_frames[i])) for i, p in enumerate(opus_packets[oname])]
                            decoded = codec.decode(packets, len(samples), concealment="native")
                            name = f"{tag}__{oname}"
                            sf.write(str(sample_dir / f"{name}.wav"), decoded, SR, subtype="PCM_16")
                            jobs.append({"job_id": f"{sid}__{name}", "sample_id": sid, "condition": name, "role": "eval", "dataset": row["dataset"], "wav": (sample_dir / f"{name}.wav").relative_to(run).as_posix()})
                        real["opus_frames_lost"] = int(pb.opus_lost_frames(base_lost, len(opus_packets["opus_6k"])).sum())
                        entry["realizations"][tag] = real
                    entry["opus_packet_sizes"] = opus_sizes
                entry["ok"] = entry["gate_G0_passed"]
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["traceback"] = traceback.format_exc(limit=5)
            entry["seconds"] = time.perf_counter() - t0
            report["samples"].append(entry)
            print(json.dumps({"sample": sid, "ok": entry["ok"], "G0": entry.get("gate_G0_passed"), "realizations": len(entry["realizations"]), "s": round(entry["seconds"], 1), "error": entry.get("error")}), flush=True)
        p1.write_jsonl(out / "asr_jobs.jsonl", jobs)
        report["jobs"] = len(jobs)
        report["gate_G0_all_passed"] = all(s.get("gate_G0_passed") for s in report["samples"])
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
    p1.write_json(run / "generation_report.json", report)
    print(json.dumps({"status": report["status"], "gate_G0_all_passed": report.get("gate_G0_all_passed"), "jobs": report.get("jobs"), "elapsed_seconds": round(report["elapsed_seconds"], 1), "errors": report["errors"]}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
