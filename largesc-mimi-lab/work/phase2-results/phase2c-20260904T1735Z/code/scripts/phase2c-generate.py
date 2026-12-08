"""Fase 2C · Generación remota (VM, venv MIMI, GPU) de las variantes con protección del tier 1.

Etapas (``--stage``), según el plan 2C v1.2 §8.2 y ``work/phase2c-prep/protocol.json``:
- ``smoke``: audios de desarrollo ajenos a la matriz (MInDS de validación): todos los brazos en 2 realizaciones,
  comprobación mecánica de la ruta MIMI y smoke Opus-FEC (R4, R5): modo SILK, tamaños con LBRR, ``decode_fec`` frente a
  PLC frente a limpio en una pérdida aislada de 20 ms y en un slot de 160 ms.
- ``diagnostic`` (R2): brazo «tier 1 entregado perfectamente» (tiers 2-3 con sus máscaras, tier 1 sin pérdidas) para los
  100 audios × 12 realizaciones, más las pruebas de identidad: canal limpio con esquemas protegidos == ``mimi_k8`` de
  Fase 1 (hash PCM16) y F8/A0 (esquema ``none`` vía receptor v3) == WAV ``k2/k4/k8`` de 2B-Lite en disco (hash).
- ``main``: R8, U8, X8 (K=8 fijo con repetición / control uniforme / XOR), etapas K=2 y K=4 de AR y AX (la etapa K=8
  se demuestra idéntica a R8/X8 por K-por-frame y hash), y Opus 6k con FEC en banda bajo la misma máscara base.

Decodificación: latentes por K (``decode_latent`` sobre los códigos K=8 de Fase 1), K por frame del receptor v3
(``phase2c.receive``, plazo 320 ms, desbloqueo de tiers), latente mixto con ocultación repetir-último-latente (silencio
al inicio) y una única decodificación (ruta validada bit a bit en 2B-0/2B-Lite). Solo datos públicos.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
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
from largesc_mimi_lab import phase2c as pc  # noqa: E402
from largesc_mimi_lab.opus import OpusCodec  # noqa: E402
from largesc_mimi_lab.phase0 import ensure_stateless, load_mimi, model_facts, normalize_device, synchronize, to_numpy_audio, to_waveform  # noqa: E402
from largesc_mimi_lab.preflight import check_mimi_local_weights, model_file_provenance, runtime_versions  # noqa: E402

SR = 24_000
FRAME = 1920
KS = (2, 4, 8)
OPUS_SET_INBAND_FEC = 4012
OPUS_SET_PACKET_LOSS_PERC = 4014
OPUS_GET_INBAND_FEC = 4013
FEC_LOSS_PERC = {"iid05": 5, "ge05": 5, "iid10": 10, "ge10": 10}
MAIN_ARMS = ("r8", "u8", "x8", "ar_k2", "ar_k4", "ax_k2", "ax_k4", "opus6k_fec")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--phase2b-run", required=True, help="directorio remoto de 2B-Lite con variants/ y plan/masks.jsonl")
    parser.add_argument("--stage", choices=("smoke", "diagnostic", "main"), required=True)
    parser.add_argument("--dev-variants", default=None, help="variants/ de 2A validación (mimi_codes8.npy) para el smoke")
    parser.add_argument("--dev-samples", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-adaptive", action="store_true", help="cierre reducido R3: solo bloque A (sin AR/AX)")
    parser.add_argument("--skip-opus-fec", action="store_true", help="omitir la sensibilidad Opus-FEC (si el smoke R5 no la confirma)")
    return parser


def decode_from_latent(model: Any, latent: Any) -> Any:
    emb = model._to_encoder_framerate(latent)
    if model.decoder_transformer is not None:
        (emb,) = model.decoder_transformer(emb)
    return model.decoder(emb)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Opus con FEC en banda (LBRR)
# --------------------------------------------------------------------------- #
class OpusFec:
    """Codificador Opus CBR 6 kbit/s con FEC en banda y decodificador con ``decode_fec`` para el frame anterior."""

    def __init__(self, bitrate_bps: int, loss_perc: int) -> None:
        self.codec = OpusCodec(sample_rate=SR, channels=1, bitrate_bps=bitrate_bps, frame_duration_ms=20)
        self.loss_perc = loss_perc
        self.frame_size = self.codec.frame_size
        lib = self.codec.lib
        lib.opus_decoder_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.opus_decoder_ctl.restype = ctypes.c_int

    def encode(self, samples: np.ndarray) -> tuple[list[bytes], dict[str, Any]]:
        lib = self.codec.lib
        handle = self.codec._create_encoder()
        info: dict[str, Any] = {"fec_ctl_ok": True}
        try:
            for request, value in ((OPUS_SET_INBAND_FEC, 1), (OPUS_SET_PACKET_LOSS_PERC, self.loss_perc)):
                if lib.opus_encoder_ctl(handle, request, value) < 0:
                    info["fec_ctl_ok"] = False
            got = ctypes.c_int(-1)
            lib.opus_encoder_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.opus_encoder_ctl(handle, OPUS_GET_INBAND_FEC, ctypes.byref(got))
            lib.opus_encoder_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            info["inband_fec_get"] = int(got.value)
            signal = np.asarray(samples, dtype=np.float32)
            padded = np.pad(signal, (0, (-len(signal)) % self.frame_size))
            packets: list[bytes] = []
            for start in range(0, len(padded), self.frame_size):
                frame = np.clip(padded[start : start + self.frame_size] * 32767.0, -32768, 32767).astype(np.int16)
                buffer = (ctypes.c_ubyte * 4000)()
                count = lib.opus_encode(handle, frame.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), self.frame_size, buffer, len(buffer))
                if count < 0:
                    raise RuntimeError(f"opus_encode error {count}")
                packets.append(bytes(buffer[:count]))
        finally:
            lib.opus_encoder_destroy(handle)
        info["n_frames"] = len(packets)
        info["sizes_first"] = [len(p) for p in packets[:8]]
        info["toc_first"] = p1.parse_opus_toc(packets[0][0]) if packets else None
        return packets, info

    def decode(self, packets: list[bytes], lost: np.ndarray, n_samples: int, *, use_fec: bool = True) -> tuple[np.ndarray, dict[str, int]]:
        """Frame perdido: si es el último de su racha y el siguiente llegó, ``decode_fec=1`` con el paquete siguiente;
        en otro caso PLC (``opus_decode(NULL, 0)``). Frames recibidos: decodificación normal."""
        lib = self.codec.lib
        err = ctypes.c_int()
        dec = lib.opus_decoder_create(SR, 1, ctypes.byref(err))
        if not dec or err.value != 0:
            raise RuntimeError("opus_decoder_create")
        out: list[np.ndarray] = []
        counts = {"fec_frames": 0, "plc_frames": 0, "normal_frames": 0}
        try:
            for i, blob in enumerate(packets):
                pcm = (ctypes.c_int16 * self.frame_size)()
                if lost[i]:
                    nxt_ok = use_fec and i + 1 < len(packets) and not lost[i + 1]
                    if nxt_ok:
                        nb = packets[i + 1]
                        buf = (ctypes.c_ubyte * len(nb)).from_buffer_copy(nb)
                        n = lib.opus_decode(dec, ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)), len(nb), pcm, self.frame_size, 1)
                        counts["fec_frames"] += 1
                    else:
                        n = lib.opus_decode(dec, None, 0, pcm, self.frame_size, 0)
                        counts["plc_frames"] += 1
                else:
                    buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
                    n = lib.opus_decode(dec, ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)), len(blob), pcm, self.frame_size, 0)
                    counts["normal_frames"] += 1
                if n < 0:
                    raise RuntimeError(f"opus_decode error {n} at frame {i}")
                decoded = np.ctypeslib.as_array(pcm)[:n].astype(np.float32) / 32768.0
                if len(decoded) < self.frame_size:
                    decoded = np.pad(decoded, (0, self.frame_size - len(decoded)))
                out.append(decoded)
        finally:
            lib.opus_decoder_destroy(dec)
        return np.concatenate(out)[:n_samples], counts


# --------------------------------------------------------------------------- #
# Generación
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    run = Path(args.run_dir).resolve()
    r1 = Path(args.phase1_run).resolve()
    p2b = Path(args.phase2b_run).resolve()
    masks_path = p2b / "plan" / "masks.jsonl"
    stage = args.stage
    out = run / ("smoke" if stage == "smoke" else "variants")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {"kind": f"phase2c-generation-{stage}", "started_utc": p1.utc_now_iso(), "config": vars(args), "masks_sha256": p1.sha256_file(masks_path), "samples": [], "status": "not_started", "errors": []}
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
        report["timing_main"] = {"slot_ms": pc.TIMING_MAIN.slot_ms, "deadline_slots": pc.TIMING_MAIN.deadline_slots}
        plans: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in p1.read_jsonl(masks_path):
            if row["condition"] != "clean":
                plans[row["sample_id"]].append(row)
        manifest_all = {r["sample_id"]: r for r in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl")}
        with torch.inference_mode():
            ensure_stateless(model)
            model.set_num_codebooks(8)
            silence_codes = model.encode(to_waveform(np.zeros(SR * 3 // 2, dtype=np.float32), device))
            silence_column = model.decode_latent(silence_codes)[:, :, silence_codes.shape[-1] // 2].clone()
        fec_codecs = {perc: OpusFec(6_000, perc) for perc in (5, 10)}
        jobs: list[dict[str, Any]] = []

        if stage == "smoke":
            dev_dir = Path(args.dev_variants).resolve()
            dev_ids = sorted(s for s, r in manifest_all.items() if r["role"] == "validation" and r["dataset"] == "minds14" and (dev_dir / s / "mimi_codes8.npy").is_file())[: args.dev_samples]
            report["dev_samples"] = dev_ids
            report["opus_fec_smoke"] = opus_fec_smoke(fec_codecs[10], manifest_all, r1, dev_ids, sf)
            sample_iter = [(s, manifest_all[s], dev_dir / s / "mimi_codes8.npy") for s in dev_ids]
            realizations_for = lambda sid: [{"sample_id": sid, "condition": c, "seed": 1, "tier_lost_slots": None} for c in ("iid10", "ge10")]  # noqa: E731
        else:
            manifest = sorted([r for r in manifest_all.values() if r["role"] == "eval"], key=lambda r: r["sample_id"])
            if args.limit:
                manifest = manifest[: args.limit]
            sample_iter = [(r["sample_id"], r, r1 / "variants" / r["sample_id"] / "mimi_codes8.npy") for r in manifest]
            realizations_for = lambda sid: sorted(plans[sid], key=lambda p: (p["condition"], p["seed"]))  # noqa: E731

        for sid, row, codes_path in sample_iter:
            entry: dict[str, Any] = {"sample_id": sid, "dataset": row["dataset"], "duration_seconds": row["duration_seconds"], "ok": False, "realizations": {}}
            t0 = time.perf_counter()
            sample_dir = out / sid
            sample_dir.mkdir(exist_ok=True)
            try:
                samples, sr = sf.read(str(r1 / row["canonical_file"]), dtype="float32")
                assert sr == SR
                codes_np = np.load(codes_path).astype(np.int64)
                entry["codes8_sha256"] = sha256_file(codes_path)
                codes8 = torch.from_numpy(codes_np).unsqueeze(0).to(device)
                T = int(codes8.shape[-1])
                total_slots = pc.n_slots(T)
                entry["n_frames"], entry["n_slots"] = T, total_slots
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

                    def write(name: str, audio: np.ndarray, arm: str, cond: str, seed: int) -> str:
                        path = sample_dir / f"{name}.wav"
                        sf.write(str(path), audio.astype(np.float32), SR, subtype="PCM_16")
                        jobs.append({"job_id": f"{sid}__{name}", "sample_id": sid, "condition": name, "arm": arm, "loss_condition": cond, "seed": seed, "role": "eval" if stage != "smoke" else "smoke", "dataset": row["dataset"], "wav": path.relative_to(run).as_posix()})
                        return sha256_file(path)

                    def k_from_receiver(scheme: str, final_k: int, tier_lost: dict[str, list[int]], closing_lost: bool) -> tuple[list[int], dict[str, Any]]:
                        stream = pc.build_stream(codes_np, final_k=final_k, scheme=scheme, sample_id=sid)
                        arrived = pc.apply_loss(stream, tier_lost_slots=tier_lost, closing_lost=closing_lost)
                        rec = pc.receive(arrived, session=stream.session, timing=pc.TIMING_MAIN)
                        summ = rec.summary()
                        return list(rec.k_per_frame), summ

                    # ---- identidad y diagnóstico (stage diagnostic) / todo (smoke)
                    if stage in ("diagnostic", "smoke"):
                        ident: dict[str, Any] = {}
                        ref_k8 = r1 / "variants" / sid / "mimi_k8.wav" if stage == "diagnostic" else None
                        for scheme in ("repeat", "uniform", "xor"):
                            kpf, _ = k_from_receiver(scheme, 8, {"1": [], "2": [], "3": []}, False)
                            ident[f"clean_{scheme}_all_k8"] = all(v == 8 for v in kpf)
                            if ref_k8 is not None and scheme == "repeat":
                                audio = decode_mixed(kpf)
                                tmp = sample_dir / "_clean_repeat_k8.wav"
                                sf.write(str(tmp), audio.astype(np.float32), SR, subtype="PCM_16")
                                ident["clean_repeat_wav_equals_phase1_k8"] = sha256_file(tmp) == sha256_file(ref_k8)
                                tmp.unlink()
                        entry["identity_clean"] = ident
                    for plan in realizations_for(sid):
                        cond, seed = plan["condition"], plan["seed"]
                        tag = f"{cond}__s{seed}"
                        base_ext, closing_lost = pc.extend_base_mask_with_closing(sid, cond, seed, total_slots)
                        if plan["tier_lost_slots"] is None:  # smoke: máscaras del mismo generador
                            lost = pb.plan_masks(sid, T, cond, seed)["tier_lost_slots"]
                        else:
                            lost = plan["tier_lost_slots"]
                        if [int(x) for x in lost["1"]] != base_ext:
                            raise RuntimeError(f"continuación del cierre no conserva el prefijo en {sid} {tag}")
                        real: dict[str, Any] = {"closing_lost": closing_lost, "arms": {}}
                        if stage in ("diagnostic", "smoke"):
                            # identidad F8/A0: esquema none vía receptor v3 == 2B-Lite en disco
                            for k in KS:
                                kpf, _ = k_from_receiver("none", k, lost, closing_lost)
                                ref_kpf = pb.received_k_per_frame(lost, k, T)
                                ident_k = {"kpf_equals_2b_rule": kpf == ref_kpf}
                                if stage == "diagnostic":
                                    audio = decode_mixed(kpf)
                                    tmp = sample_dir / f"_ident_{tag}_k{k}.wav"
                                    sf.write(str(tmp), audio.astype(np.float32), SR, subtype="PCM_16")
                                    ref = p2b / "variants" / sid / f"{tag}__k{k}.wav"
                                    ident_k["wav_equals_2b_lite"] = ref.is_file() and sha256_file(tmp) == sha256_file(ref)
                                    tmp.unlink()
                                real["arms"][f"ident_k{k}"] = ident_k
                            # diagnóstico tier 1 perfecto
                            kpf = pb.received_k_per_frame({"1": [], "2": lost["2"], "3": lost["3"]}, 8, T)
                            sha = write(f"{tag}__t1p", decode_mixed(kpf), "t1p", cond, seed)
                            real["arms"]["t1p"] = {"k_hist": {str(v): kpf.count(v) for v in sorted(set(kpf))}, "sha256": sha}
                        if stage in ("main", "smoke"):
                            kpf8: dict[str, list[int]] = {}
                            for arm, scheme in (("r8", "repeat"), ("u8", "uniform"), ("x8", "xor")):
                                kpf, summ = k_from_receiver(scheme, 8, lost, closing_lost)
                                kpf8[scheme] = kpf
                                sha = write(f"{tag}__{arm}", decode_mixed(kpf), arm, cond, seed)
                                real["arms"][arm] = {"k_hist": {str(v): kpf.count(v) for v in sorted(set(kpf))}, "sha256": sha, "reception": summ}
                            for prefix, scheme in (() if args.skip_adaptive else (("ar", "repeat"), ("ax", "xor"))):
                                for k in (2, 4):
                                    kpf, summ = k_from_receiver(scheme, k, lost, closing_lost)
                                    sha = write(f"{tag}__{prefix}_k{k}", decode_mixed(kpf), f"{prefix}_k{k}", cond, seed)
                                    real["arms"][f"{prefix}_k{k}"] = {"k_hist": {str(v): kpf.count(v) for v in sorted(set(kpf))}, "sha256": sha, "reception": summ}
                                kpf, _ = k_from_receiver(scheme, 8, lost, closing_lost)
                                real["arms"][f"{prefix}_k8"] = {"identical_kpf_to_fixed": kpf == kpf8[scheme], "reuses": "r8" if prefix == "ar" else "x8"}
                            # Opus 6k con FEC bajo la máscara base
                            if not args.skip_opus_fec:
                                fec = fec_codecs[FEC_LOSS_PERC[cond]]
                                packets, info = fec.encode(samples)
                                lost_frames = pb.opus_lost_frames(lost["1"], len(packets))
                                audio, counts = fec.decode(packets, lost_frames, len(samples), use_fec=True)
                                sha = write(f"{tag}__opus6k_fec", audio, "opus6k_fec", cond, seed)
                                real["arms"]["opus6k_fec"] = {"sha256": sha, "loss_perc_configured": fec.loss_perc, "packet_bytes_total": sum(len(p) for p in packets), "packet_sizes_unique": sorted(set(len(p) for p in packets)), "toc_first": info["toc_first"], "fec_ctl_ok": info["fec_ctl_ok"], "inband_fec_get": info["inband_fec_get"], **counts}
                        entry["realizations"][tag] = real
                entry["ok"] = True
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["traceback"] = traceback.format_exc(limit=6)
            entry["seconds"] = time.perf_counter() - t0
            report["samples"].append(entry)
            print(json.dumps({"sample": sid, "ok": entry["ok"], "realizations": len(entry["realizations"]), "s": round(entry["seconds"], 1), "error": entry.get("error")}), flush=True)
        p1.write_jsonl(out / f"asr_jobs_{stage}.jsonl", jobs)
        report["jobs"] = len(jobs)
        if stage == "diagnostic":
            report["identity_gates"] = {
                "clean_protected_all_k8": all(all(v for k, v in s.get("identity_clean", {}).items() if k.startswith("clean_") and k.endswith("all_k8")) for s in report["samples"]),
                "clean_repeat_wav_equals_phase1_k8": sum(1 for s in report["samples"] if s.get("identity_clean", {}).get("clean_repeat_wav_equals_phase1_k8")),
                "f8_a0_wav_equals_2b_lite": sum(1 for s in report["samples"] for r in s["realizations"].values() for k in KS if r["arms"].get(f"ident_k{k}", {}).get("wav_equals_2b_lite")),
                "f8_a0_kpf_equals_2b_rule": sum(1 for s in report["samples"] for r in s["realizations"].values() for k in KS if r["arms"].get(f"ident_k{k}", {}).get("kpf_equals_2b_rule")),
                "expected_per_gate": len(report["samples"]) * 12 * 3,
            }
        if stage == "main":
            report["identity_gates"] = {
                "ar_k8_identical_to_r8": sum(1 for s in report["samples"] for r in s["realizations"].values() if r["arms"].get("ar_k8", {}).get("identical_kpf_to_fixed")),
                "ax_k8_identical_to_x8": sum(1 for s in report["samples"] for r in s["realizations"].values() if r["arms"].get("ax_k8", {}).get("identical_kpf_to_fixed")),
                "expected": len(report["samples"]) * 12,
            }
        report["status"] = "passed" if all(s["ok"] for s in report["samples"]) else "completed_with_failures"
    except SystemExit as exc:
        report["status"] = report.get("status") or "failed"
        report["errors"].append(f"exit {exc.code}")
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc(limit=8)
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(run / f"generation_report_{stage}.json", report)
    print(json.dumps({"status": report["status"], "jobs": report.get("jobs"), "identity_gates": report.get("identity_gates"), "opus_fec_smoke": report.get("opus_fec_smoke"), "elapsed_seconds": round(report["elapsed_seconds"], 1), "errors": report["errors"]}, ensure_ascii=False, default=str))
    return 0 if report["status"] == "passed" else 1


def opus_fec_smoke(fec: OpusFec, manifest_all: dict[str, Any], r1: Path, dev_ids: list[str], sf: Any) -> dict[str, Any]:
    """R5: ¿hay LBRR utilizable? Pérdida aislada de un frame de 20 ms y de un slot de 160 ms; compara FEC, PLC y limpio."""
    results = []
    plain = OpusCodec(sample_rate=SR, channels=1, bitrate_bps=6_000, frame_duration_ms=20)
    for sid in dev_ids:
        samples, _ = sf.read(str(r1 / manifest_all[sid]["canonical_file"]), dtype="float32")
        packets, info = fec.encode(samples)
        plain_packets, _ = plain.encode(samples)
        n = len(packets)
        clean, _ = fec.decode(packets, np.zeros(n, dtype=bool), len(samples))
        entry: dict[str, Any] = {"sample_id": sid, "n_frames": n, "toc_first": info["toc_first"], "inband_fec_get": info["inband_fec_get"], "fec_ctl_ok": info["fec_ctl_ok"], "bytes_with_fec": sum(len(p) for p in packets), "bytes_without_fec": sum(len(p.payload) for p in plain_packets), "sizes_unique_with_fec": sorted(set(len(p) for p in packets))}
        for name, lost_idx in (("single_20ms", [n // 2]), ("slot_160ms", list(range(8 * (n // 16), 8 * (n // 16) + 8)))):
            lost = np.zeros(n, dtype=bool)
            lost[lost_idx] = True
            with_fec, c1 = fec.decode(packets, lost, len(samples), use_fec=True)
            plc_only, c2 = fec.decode(packets, lost, len(samples), use_fec=False)
            a, b = lost_idx[0] * fec.frame_size, (lost_idx[-1] + 1) * fec.frame_size
            seg = slice(a, min(b, len(clean)))
            entry[name] = {"fec_frames": c1["fec_frames"], "plc_frames_with_fec": c1["plc_frames"], "plc_frames_without_fec": c2["plc_frames"], "rms_diff_fec_vs_plc_in_gap": float(np.sqrt(np.mean((with_fec[seg] - plc_only[seg]) ** 2))), "rms_err_fec_in_gap": float(np.sqrt(np.mean((with_fec[seg] - clean[seg]) ** 2))), "rms_err_plc_in_gap": float(np.sqrt(np.mean((plc_only[seg] - clean[seg]) ** 2))), "identical_after_gap": bool(np.array_equal(with_fec[seg.stop : seg.stop + 4800], plc_only[seg.stop : seg.stop + 4800]))}
        results.append(entry)
    return {"per_sample": results, "fec_effective_single_20ms": all(r["single_20ms"]["rms_diff_fec_vs_plc_in_gap"] > 0 and r["single_20ms"]["rms_err_fec_in_gap"] < r["single_20ms"]["rms_err_plc_in_gap"] for r in results), "silk_mode_first_packet": all(isinstance(r["toc_first"], dict) and r["toc_first"].get("mode") == "SILK" for r in results)}


if __name__ == "__main__":
    raise SystemExit(main())
