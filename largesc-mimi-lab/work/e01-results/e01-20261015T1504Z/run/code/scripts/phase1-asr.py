"""Fase 1 · ASR local con faster-whisper (large-v3-turbo) en un entorno aislado y reproducible.

Configuración fijada: ``language="es"``, ``beam_size=5``, ``temperature=0``,
``condition_on_previous_text=False``, ``vad_filter=False``. Cada trabajo (audio × condición) se
transcribe ``--repetitions`` veces; las repeticiones se ejecutan en **pasadas completas** (todos los
audios en la repetición 1, luego todos en la 2, …) para detectar efectos de orden/estado.

Entrada: uno o varios JSONL de trabajos ``{"job_id", "sample_id", "condition", "role", "wav"}`` (rutas
relativas a ``--run-dir``). Salida: JSONL de resultados (reanudable: se omiten los pares
``(job_id, rep)`` ya presentes) y un informe con intérprete, ``sys.path``, versiones, comprobación de
sombreado, modelo (snapshot y hash) y tiempos. Solo caché local: ``HF_HUB_OFFLINE=1``.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

ASR_CONFIG: dict[str, Any] = {
    "language": "es",
    "beam_size": 5,
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "vad_filter": False,
    "without_timestamps": False,
    "word_timestamps": False,
    "best_of": 5,
    "patience": 1.0,
    "length_penalty": 1.0,
    "note": "temperature=0 desactiva el fallback por temperaturas; best_of solo aplica al muestreo y no interviene",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--jobs", action="append", required=True, help="JSONL de trabajos (repetible)")
    parser.add_argument("--output", required=True, help="JSONL de resultados (relativo a run-dir si no es absoluto)")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--limit", type=int, default=None, help="Máximo de trabajos (smoke)")
    parser.add_argument("--forbidden-path-fragment", action="append", default=["/opt/largesc-web/site-packages"], help="Fragmentos de ruta que NO deben aparecer en módulos cargados (sombreado)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _utf8_stdout()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    run_dir = Path(args.run_dir).resolve()
    output = Path(args.output) if Path(args.output).is_absolute() else run_dir / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path = output.with_suffix(".report.json")
    started = time.perf_counter()
    report: dict[str, Any] = {
        "kind": "phase1-asr",
        "started_utc": p1.utc_now_iso(),
        "config": {**ASR_CONFIG, "model": args.model, "device": args.device, "compute_type": args.compute_type, "repetitions": args.repetitions, "pass_order": "todas las muestras por repetición (pasadas completas)"},
        "jobs_files": args.jobs,
        "output": output.relative_to(run_dir).as_posix() if output.is_relative_to(run_dir) else str(output),
        "status": "not_started",
        "errors": [],
    }
    exit_code = 0
    try:
        jobs: list[dict[str, Any]] = []
        for path in args.jobs:
            jobs += p1.read_jsonl(Path(path) if Path(path).is_absolute() else run_dir / path)
        jobs.sort(key=lambda j: j["job_id"])
        if args.limit:
            jobs = jobs[: args.limit]
        done: set[tuple[str, int]] = set()
        if output.exists():
            for row in p1.read_jsonl(output):
                if row.get("text") is not None:
                    done.add((row["job_id"], int(row["rep"])))
        report["jobs_total"] = len(jobs)
        report["already_done_pairs"] = len(done)

        import faster_whisper
        import ctranslate2
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model

        model_dir = Path(download_model(args.model, local_files_only=True))
        model_bin = model_dir / "model.bin"
        report["model"] = {
            "name": args.model,
            "snapshot_dir": str(model_dir),
            "snapshot_revision": model_dir.name,
            "model_bin_size_bytes": model_bin.stat().st_size if model_bin.exists() else None,
            "model_bin_sha256": p1.sha256_file(model_bin) if model_bin.exists() else None,
            "local_files_only": True,
        }
        report["environment"] = p1.environment_snapshot(("faster_whisper", "ctranslate2", "numpy", "huggingface_hub", "tokenizers", "av", "onnxruntime"), forbidden_path_fragments=tuple(args.forbidden_path_fragment))
        report["environment"]["ctranslate2_cuda_device_count"] = int(ctranslate2.get_cuda_device_count()) if hasattr(ctranslate2, "get_cuda_device_count") else None
        if not report["environment"]["shadowing_check"]["ok"]:
            raise RuntimeError(f"Sombreado detectado: {report['environment']['shadowing_check']['modules_loaded_from_forbidden_paths']}")
        if args.device.startswith("cuda") and not report["environment"]["ctranslate2_cuda_device_count"]:
            raise RuntimeError("ctranslate2 no ve ningún dispositivo CUDA en este entorno")

        t0 = time.perf_counter()
        model = WhisperModel(str(model_dir), device=args.device, compute_type=args.compute_type, local_files_only=True)
        report["model_load_seconds"] = time.perf_counter() - t0
        transcribe_kwargs = {k: ASR_CONFIG[k] for k in ("language", "beam_size", "temperature", "condition_on_previous_text", "vad_filter", "without_timestamps", "word_timestamps", "best_of", "patience", "length_penalty")}

        counts = {"transcribed": 0, "skipped": 0, "errors": 0}
        durations: list[float] = []
        with output.open("a", encoding="utf-8") as sink:
            for rep in range(1, args.repetitions + 1):
                for job in jobs:
                    key = (job["job_id"], rep)
                    if key in done:
                        counts["skipped"] += 1
                        continue
                    wav = Path(job["wav"]) if Path(job["wav"]).is_absolute() else run_dir / job["wav"]
                    row: dict[str, Any] = {**{k: job.get(k) for k in ("job_id", "sample_id", "condition", "role", "dataset")}, "rep": rep, "wav": job["wav"], "model": args.model, "utc": p1.utc_now_iso()}
                    try:
                        t1 = time.perf_counter()
                        segments, info = model.transcribe(str(wav), **transcribe_kwargs)
                        parts = []
                        stats = {"avg_logprob": [], "no_speech_prob": [], "compression_ratio": []}
                        for segment in segments:
                            parts.append(segment.text.strip())
                            for name in stats:
                                value = getattr(segment, name, None)
                                if value is not None:
                                    stats[name].append(float(value))
                        elapsed = time.perf_counter() - t1
                        row.update(
                            {
                                "text": " ".join(p for p in parts if p).strip(),
                                "segments": len(parts),
                                "audio_duration_seconds": float(getattr(info, "duration", 0.0) or 0.0),
                                "language": getattr(info, "language", None),
                                "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
                                "avg_logprob_mean": (sum(stats["avg_logprob"]) / len(stats["avg_logprob"])) if stats["avg_logprob"] else None,
                                "no_speech_prob_mean": (sum(stats["no_speech_prob"]) / len(stats["no_speech_prob"])) if stats["no_speech_prob"] else None,
                                "compression_ratio_mean": (sum(stats["compression_ratio"]) / len(stats["compression_ratio"])) if stats["compression_ratio"] else None,
                                "seconds": elapsed,
                            }
                        )
                        durations.append(elapsed)
                        counts["transcribed"] += 1
                    except Exception as exc:  # noqa: BLE001
                        row.update({"text": None, "error": f"{type(exc).__name__}: {exc}"[:300]})
                        counts["errors"] += 1
                        report["errors"].append({"job_id": job["job_id"], "rep": rep, "error": row["error"]})
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()
                    done.add(key)
        report["counts"] = counts
        report["timing"] = {"transcriptions": len(durations), "seconds_total": sum(durations), "seconds_mean": (sum(durations) / len(durations)) if durations else None}
        report["status"] = "passed" if counts["errors"] == 0 else "completed_with_errors"
        exit_code = 0 if counts["errors"] == 0 else 1
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc(limit=6)
        exit_code = 1
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(report_path, report)
    print(json.dumps({"status": report["status"], "counts": report.get("counts"), "timing": report.get("timing"), "errors": report["errors"][:5]}, ensure_ascii=False, indent=2, default=str))
    return exit_code


def _utf8_stdout() -> None:
    """Salida UTF-8 también en consolas cp1252 (Windows); en Linux no cambia nada."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
