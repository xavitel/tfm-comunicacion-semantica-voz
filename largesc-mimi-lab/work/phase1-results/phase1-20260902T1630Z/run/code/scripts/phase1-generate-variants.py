"""Fase 1 · Generador de variantes (venv MIMI, GPU): original, MIMI K=1,2,4,8 y Opus CBR 6/12/24 kbit/s.

Por cada audio canónico del manifiesto con rol ``eval``:

- ``original.wav``: copia byte a byte del canónico (mismo SHA-256; es la condición de referencia).
- MIMI: **una sola codificación a 8 codebooks** (``set_num_codebooks(8)``, estado no-streaming verificado),
  se guarda ``mimi_codes8.npy`` (int64 ``[8, T]``) con forma/tipo/mín/máx/hash, y cada K se obtiene por
  **truncación física** ``codes[:, :K]`` antes de ``decode`` (método B validado en Fase 0). Nunca se
  rellenan codebooks ausentes. La cola de relleno hasta múltiplo de frame se recorta a la longitud
  del original (documentado en el estado).
- Opus: libopus del sistema vía ``largesc_mimi_lab.opus.OpusCodec`` (CBR, 20 ms, VoIP, complejidad 10,
  sin pérdidas). Se registran bitrate solicitado, bytes por paquete, bitrate de payload medido, TOC
  del primer paquete y versión de libopus.

Reanudable e idempotente: si ``state.json`` está en ``ok`` y los archivos coinciden por hash, se omite.
Un fallo en una muestra no detiene la campaña. Comprobación opcional de la semántica de truncación
(recodificar con K y comparar con el prefijo) en las primeras ``--truncation-check-count`` muestras.
Tasas: ``raw_token_rate_bps`` es la **tasa teórica bruta de tokens MIMI**, no un bitrate de transporte.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab.opus import OpusCodec  # noqa: E402
from largesc_mimi_lab.phase0 import (  # noqa: E402
    codes_summary,
    ensure_stateless,
    load_mimi,
    model_facts,
    normalize_device,
    reconstruction_gates,
    si_sdr_db,
    synchronize,
    to_numpy_audio,
    to_waveform,
    truncate_codebooks,
)
from largesc_mimi_lab.preflight import check_mimi_local_weights, model_file_provenance, runtime_versions, synthetic_clean_audio  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--manifest", default=None, help="Por defecto <run-dir>/corpus/corpus_manifest.jsonl")
    parser.add_argument("--roles", nargs="+", default=["eval"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--truncation-check-count", type=int, default=8)
    parser.add_argument("--no-strict-offline", dest="strict_offline", action="store_false", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _utf8_stdout()
    if args.strict_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    run_dir = Path(args.run_dir).resolve()
    manifest_path = Path(args.manifest) if args.manifest else run_dir / "corpus" / "corpus_manifest.jsonl"
    out_dir = run_dir / "variants"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, Any] = {
        "kind": "phase1-variant-generation",
        "title": p1.PHASE_TITLE,
        "started_utc": p1.utc_now_iso(),
        "config": {**vars(args), "device": normalize_device(args.device), "conditions": list(p1.CONDITIONS), "mimi_reduction_method": "B: un único encode a K_ref=8 + truncación física codes[:, :K]; sin relleno de ceros", "opus": {"mode": "CBR", "frame_ms": 20, "application": "VOIP", "complexity": 10, "losses": "none", "fec": "off (por defecto)", "dtx": "off (por defecto)"}},
        "rate_table": p1.rate_table(),
        "safety": {"download_attempted": False, "private_audio_used": False, "mimi_runner_used": False, "losses": False, "meanvc2": False, "moshi_lora": False, "streaming": False},
        "samples": [],
        "status": "not_started",
        "errors": [],
    }
    exit_code = 0
    try:
        preflight = check_mimi_local_weights(args.checkpoint_path)
        report["preflight"] = {"ready": preflight.ready, "reason": preflight.reason, "source": preflight.source}
        if not preflight.ready:
            report["status"] = "blocked_preflight"
            raise SystemExit(3)
        report["model_file"] = model_file_provenance(preflight.weight_path)
        report["runtime"] = runtime_versions()
        report["environment"] = p1.environment_snapshot(("torch", "moshi", "numpy", "soundfile", "huggingface_hub"))
        rows = [r for r in p1.read_jsonl(manifest_path) if r["role"] in args.roles]
        rows.sort(key=lambda r: r["sample_id"])
        if args.limit:
            rows = rows[: args.limit]
        report["config"]["sample_count"] = len(rows)

        import torch

        device = normalize_device(args.device)
        model = load_mimi(preflight.weight_path, device, codebooks=8)
        facts = model_facts(model)
        report["model"] = facts
        report["libopus_version"] = opus_version()
        # Calentamiento: la primera llamada CUDA incluye inicialización; se registra aparte y no se usa como medida.
        warm = synthetic_clean_audio(1.5, seed=0)
        with torch.inference_mode():
            t0 = time.perf_counter()
            ensure_stateless(model)
            codes = model.encode(to_waveform(warm, device))
            _ = model.decode(codes)
            synchronize(device)
        report["warmup_seconds"] = time.perf_counter() - t0

        checks_done = 0
        for index, row in enumerate(rows):
            sample_dir = out_dir / row["sample_id"]
            state_path = sample_dir / "state.json"
            if _already_ok(state_path, sample_dir):
                previous = json.loads(state_path.read_text(encoding="utf-8"))
                previous["skipped_existing"] = True
                report["samples"].append({"sample_id": row["sample_id"], "status": "ok", "skipped_existing": True})
                continue
            do_check = checks_done < args.truncation_check_count
            state = process_sample(row, run_dir, sample_dir, model, facts, device, torch, truncation_check=do_check)
            if do_check and state.get("truncation_check"):
                checks_done += 1
            p1.write_json(state_path, state)
            report["samples"].append({"sample_id": row["sample_id"], "status": state["status"], "errors": state.get("errors", [])})
            if state["status"] != "ok":
                report["errors"].append({"sample_id": row["sample_id"], "errors": state.get("errors", [])})
        with torch.inference_mode():
            model.set_num_codebooks(8)
        report["final_state"] = {"num_codebooks_active": int(model.num_codebooks), "stateless": ensure_stateless(model)["stateless"]}

        ok_samples = [s["sample_id"] for s in report["samples"] if s["status"] == "ok"]
        jobs = [
            {"job_id": f"{sid}__{condition}", "sample_id": sid, "condition": condition, "role": "eval", "dataset": next(r["dataset"] for r in rows if r["sample_id"] == sid), "wav": (out_dir / sid / f"{condition}.wav").relative_to(run_dir).as_posix()}
            for sid in ok_samples
            for condition in p1.CONDITIONS
        ]
        p1.write_jsonl(out_dir / "asr_jobs_campaign.jsonl", jobs)
        report["counts"] = {"samples": len(rows), "ok": len(ok_samples), "failed": len(rows) - len(ok_samples), "asr_jobs": len(jobs), "truncation_checks": checks_done}
        report["truncation_checks"] = summarize_truncation_checks(out_dir, ok_samples)
        report["status"] = "passed" if len(ok_samples) == len(rows) else "completed_with_failures"
        exit_code = 0 if report["status"] == "passed" else 1
    except SystemExit as exc:
        exit_code = int(exc.code or 1)
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc(limit=6)
        exit_code = 1
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(out_dir / "generation_report.json", report)
    print(json.dumps({"status": report["status"], "counts": report.get("counts"), "truncation_checks": report.get("truncation_checks"), "errors": report["errors"][:5]}, ensure_ascii=False, indent=2, default=str))
    return exit_code


def opus_version() -> str | None:
    try:
        codec = OpusCodec(sample_rate=24_000, channels=1, bitrate_bps=12_000, frame_duration_ms=20)
        codec.lib.opus_get_version_string.restype = ctypes.c_char_p
        return codec.lib.opus_get_version_string().decode()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {type(exc).__name__}: {exc}"[:200]


def _already_ok(state_path: Path, sample_dir: Path) -> bool:
    if not state_path.is_file():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    if state.get("status") != "ok":
        return False
    for condition in p1.CONDITIONS:
        entry = state.get("files", {}).get(condition)
        path = sample_dir / f"{condition}.wav"
        if not entry or not path.is_file() or p1.sha256_file(path) != entry.get("sha256"):
            return False
    codes = sample_dir / "mimi_codes8.npy"
    return codes.is_file() and p1.sha256_file(codes) == state.get("mimi", {}).get("codes8_file_sha256")


def process_sample(row: dict[str, Any], run_dir: Path, sample_dir: Path, model: Any, facts: dict[str, Any], device: str, torch: Any, *, truncation_check: bool) -> dict[str, Any]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"sample_id": row["sample_id"], "dataset": row["dataset"], "status": "failed", "utc": p1.utc_now_iso(), "files": {}, "errors": []}
    try:
        canonical = run_dir / row["canonical_file"]
        if p1.sha256_file(canonical) != row["canonical_sha256"]:
            raise RuntimeError("El SHA-256 del canónico no coincide con el manifiesto")
        samples, sr = sf.read(str(canonical), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1).astype(np.float32)
        if sr != facts["sample_rate"]:
            raise RuntimeError(f"Sample rate canónico {sr} ≠ modelo {facts['sample_rate']}")
        duration = samples.size / sr
        state["duration_seconds"] = duration
        # original: copia byte a byte del canónico
        original_path = sample_dir / "original.wav"
        shutil.copyfile(canonical, original_path)
        state["files"]["original"] = _file_entry(original_path, samples, samples, sr, facts["frame_size"], note="copia byte a byte del canónico")
        state["files"]["original"]["identical_to_canonical"] = state["files"]["original"]["sha256"] == row["canonical_sha256"]

        # MIMI: un único encode a 8
        waveform = to_waveform(samples, device)
        mimi: dict[str, Any] = {}
        with torch.inference_mode():
            model.set_num_codebooks(8)
            mimi["streaming_state_before_encode"] = ensure_stateless(model)
            t0 = time.perf_counter()
            codes8 = model.encode(waveform)
            synchronize(device)
            mimi["encode_seconds"] = time.perf_counter() - t0
            mimi["codes8"] = codes_summary(codes8)
            codes_np = codes8.squeeze(0).detach().cpu().numpy()
            codes_path = sample_dir / "mimi_codes8.npy"
            np.save(codes_path, codes_np)
            mimi["codes8_file"] = codes_path.relative_to(run_dir).as_posix()
            mimi["codes8_file_sha256"] = p1.sha256_file(codes_path)
            mimi["expected_frames"] = int(np.ceil(samples.size / facts["frame_size"]))
            mimi["frames_match_expected"] = int(codes8.shape[-1]) == mimi["expected_frames"]
            mimi["per_k"] = {}
            for condition, k in p1.MIMI_CODEBOOKS.items():
                codes_k = truncate_codebooks(codes8, k)
                ensure_stateless(model)
                t0 = time.perf_counter()
                decoded = to_numpy_audio(model.decode(codes_k))
                synchronize(device)
                decode_seconds = time.perf_counter() - t0
                trimmed = decoded[: samples.size]
                path = sample_dir / f"{condition}.wav"
                sf.write(str(path), trimmed, sr, subtype="PCM_16")
                entry = _file_entry(path, samples, decoded, sr, facts["frame_size"], note="decodificado recortado a la longitud del original (se elimina la cola de relleno a múltiplo de frame)")
                entry["decoded_samples_before_trim"] = int(decoded.size)
                state["files"][condition] = entry
                mimi["per_k"][condition] = {
                    "codebooks": k,
                    "tokens": codes_summary(codes_k),
                    "raw_token_rate_bps": p1.condition_rate_info(condition)["nominal_bps"],
                    "rate_label": p1.MIMI_RATE_LABEL,
                    "decode_seconds": decode_seconds,
                    "rtf_file_level_encode8_plus_decode": (mimi["encode_seconds"] + decode_seconds) / max(duration, 1e-9),
                }
            if truncation_check:
                check: dict[str, Any] = {}
                for k in (1, 2, 4):
                    model.set_num_codebooks(k)
                    ensure_stateless(model)
                    direct = model.encode(waveform)
                    synchronize(device)
                    check[f"K{k}"] = {"direct_encode_equals_prefix_of_encode8": bool(torch.equal(direct, codes8[:, :k])), "direct_shape": [int(v) for v in direct.shape]}
                model.set_num_codebooks(8)
                ensure_stateless(model)
                check["all_equal"] = all(v["direct_encode_equals_prefix_of_encode8"] for v in check.values() if isinstance(v, dict))
                state["truncation_check"] = check
            model.set_num_codebooks(8)
        state["mimi"] = mimi

        # Opus CBR
        opus: dict[str, Any] = {}
        for condition, bitrate in p1.OPUS_BITRATES.items():
            codec = OpusCodec(sample_rate=sr, channels=1, bitrate_bps=bitrate, frame_duration_ms=20)
            t0 = time.perf_counter()
            packets, padded_duration = codec.encode(samples)
            encode_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            decoded = codec.decode(packets, samples.size)
            decode_seconds = time.perf_counter() - t0
            sizes = [len(p.payload) for p in packets]
            total_bytes = int(sum(sizes))
            path = sample_dir / f"{condition}.wav"
            sf.write(str(path), decoded.astype(np.float32), sr, subtype="PCM_16")
            state["files"][condition] = _file_entry(path, samples, decoded, sr, facts["frame_size"], note="salida del decodificador Opus (sin compensar el retardo algorítmico del códec)")
            opus[condition] = {
                "bitrate_requested_bps": bitrate,
                "rate_label_requested": p1.OPUS_REQUESTED_LABEL,
                "frame_ms": 20,
                "packets": len(packets),
                "payload_bytes_total": total_bytes,
                "payload_bytes_per_packet": {"min": int(min(sizes)), "max": int(max(sizes)), "mean": float(np.mean(sizes))} if sizes else None,
                "padded_duration_seconds": padded_duration,
                "payload_bps_measured": total_bytes * 8 / max(padded_duration, 1e-9),
                "rate_label_measured": p1.OPUS_MEASURED_LABEL,
                "toc_first_packet": p1.parse_opus_toc(packets[0].payload[0]) if packets and packets[0].payload else None,
                "encode_seconds": encode_seconds,
                "decode_seconds": decode_seconds,
                "rtf_file_level": (encode_seconds + decode_seconds) / max(duration, 1e-9),
                "settings": {"application": "VOIP (2048)", "vbr": 0, "complexity": 10, "losses": "none"},
            }
        state["opus"] = opus
        gates_ok = all(entry["gates_ok"] for entry in state["files"].values())
        state["gates_ok_all"] = gates_ok
        if not gates_ok:
            state["errors"].append("Alguna reconstrucción no pasa los gates (finite/non_empty/not_silent/duration_coherent)")
        state["status"] = "ok" if gates_ok and not state["errors"] else "failed"
    except Exception as exc:  # noqa: BLE001
        state["errors"].append(f"{type(exc).__name__}: {exc}")
        state["traceback"] = traceback.format_exc(limit=6)
        state["status"] = "failed"
    return state


def _file_entry(path: Path, reference: np.ndarray, output_untrimmed: np.ndarray, sr: int, frame_size: int, *, note: str) -> dict[str, Any]:
    gates = reconstruction_gates(reference, output_untrimmed, sr, frame_size, tone_frequencies=None)
    n = min(reference.size, output_untrimmed.size)
    return {
        "file": path.name,
        "sha256": p1.sha256_file(path),
        "samples": int(output_untrimmed[:n].size) if path.name != "original.wav" else int(reference.size),
        "duration_seconds": (n / sr) if path.name != "original.wav" else reference.size / sr,
        "gates": gates["gates"],
        "gates_ok": gates["ok"],
        "rms_dbfs": gates["diagnostics"]["rms_output_dbfs"],
        "si_sdr_db_diagnostic": si_sdr_db(reference[:n], output_untrimmed[:n]),
        "note": note,
    }


def summarize_truncation_checks(out_dir: Path, sample_ids: list[str]) -> dict[str, Any]:
    checked, all_equal = 0, 0
    failures = []
    for sid in sample_ids:
        state_path = out_dir / sid / "state.json"
        if not state_path.is_file():
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        check = state.get("truncation_check")
        if check:
            checked += 1
            if check.get("all_equal"):
                all_equal += 1
            else:
                failures.append(sid)
    return {"checked": checked, "all_equal": all_equal, "failures": failures, "ok": checked == all_equal}


def _utf8_stdout() -> None:
    """Salida UTF-8 también en consolas cp1252 (Windows); en Linux no cambia nada."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
