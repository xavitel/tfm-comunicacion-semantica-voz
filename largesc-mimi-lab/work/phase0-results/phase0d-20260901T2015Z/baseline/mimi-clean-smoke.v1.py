"""Fase 0: smoke round-trip limpio de MIMI, reproducible y seguro por defecto.

Garantías de seguridad de este comando:

- Nunca descarga pesos: un preflight explícito comprueba la caché local de
  Hugging Face (``local_files_only=True``) o un checkpoint local explícito
  *antes* de construir ``MimiRunner``; si no hay pesos locales, el comando
  falla sin intentar red.
- Nunca lee audio privado: la señal de entrada es sintética (tono + ruido),
  generada localmente con una semilla fija.
- No habilita ni modifica MeanVC2, Seed-VC, Moshi/LoRA, RE-USE ni ningún
  camino de streaming; solo ejecuta el codec MIMI (encode/decode) ya presente
  en ``MimiRunner.run``.
- Registra un JSON reproducible con huella del código, hash del checkpoint
  usado, parámetros MIMI, versiones de Python/Torch/CUDA, duración, RTF,
  rutas de salida y errores.

Uso local (CPU, caché de Hugging Face ya poblada):

    python scripts/mimi-clean-smoke.py

Uso en AWS con un checkpoint ya presente en la instancia (nunca se descarga):

    python scripts/mimi-clean-smoke.py --device cuda:0 \
        --checkpoint-path /ruta/local/al/checkpoint/mimi.safetensors
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab.preflight import (
    check_mimi_local_weights,
    code_fingerprint,
    model_file_provenance,
    runtime_versions,
    synthetic_clean_audio,
)
from largesc_mimi_lab.runner import MimiRunner, MimiUnavailableError
from largesc_mimi_lab.types import TestConfig

REPORT_SCHEMA_VERSION = 1


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="Dispositivo Torch para MIMI (por defecto cpu; usar cuda:0 en AWS).")
    parser.add_argument("--codebooks", type=int, default=TestConfig().codebooks, help="Número de codebooks MIMI.")
    parser.add_argument("--duration-seconds", type=float, default=1.5, help="Duración del audio sintético (1.0-2.0 s).")
    parser.add_argument("--seed", type=int, default=0, help="Semilla del audio sintético.")
    parser.add_argument("--checkpoint-path", default=None, help="Checkpoint MIMI local explícito (p.ej. ya presente en una instancia AWS). Si se omite, solo se usa la caché local de Hugging Face; nunca se descarga.")
    parser.add_argument("--output-dir", default=str(ROOT / ".runs" / "mimi-clean-smoke"), help="Directorio donde se escriben los artefactos y el reporte JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    output_dir = Path(args.output_dir) / f"run-{int(time.time())}"
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": "mimi-clean-smoke-phase0",
        "code_fingerprint": code_fingerprint(),
        "runtime": runtime_versions(),
        "config": {
            "device": args.device,
            "sample_rate": TestConfig().sample_rate,
            "codebooks": args.codebooks,
            "frame_duration_ms": TestConfig().frame_duration_ms,
            "duration_seconds_requested": args.duration_seconds,
            "seed": args.seed,
        },
        "safety": {
            "download_attempted": False,
            "private_audio_used": False,
            "audio_source": "synthetic-local",
            "meanvc2": False,
            "seedvc": False,
            "moshi_lora": False,
            "reuse": False,
            "streaming": False,
        },
        "status": "not_started",
        "errors": [],
    }

    exit_code = _run(args, report, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report["outputs"] = {**report.get("outputs", {}), "report_path": str(output_dir / "report.json")}
    (output_dir / "report.json").write_text(_dumps(report), encoding="utf-8")
    print(_dumps(report))
    return exit_code


def _run(args: argparse.Namespace, report: dict[str, Any], output_dir: Path) -> int:
    preflight = check_mimi_local_weights(args.checkpoint_path)
    report["preflight"] = {
        "ready": preflight.ready,
        "reason": preflight.reason,
        "source": preflight.source,
        "repo": preflight.repo,
        "filename": preflight.filename,
    }
    if not preflight.ready:
        report["status"] = "blocked_preflight"
        report["errors"].append(preflight.reason)
        return 3

    if preflight.weight_path:
        try:
            report["model_file"] = model_file_provenance(preflight.weight_path)
        except OSError as exc:
            report["status"] = "failed"
            report["errors"].append(f"No se pudo leer el checkpoint resuelto para registrar su procedencia: {exc}")
            return 1

    try:
        signal = synthetic_clean_audio(args.duration_seconds, TestConfig().sample_rate, args.seed)
    except ValueError as exc:
        report["status"] = "failed"
        report["errors"].append(str(exc))
        return 1

    try:
        runner = MimiRunner(device=args.device, config=TestConfig(codebooks=args.codebooks), load_mimi=True, weight_path=preflight.weight_path)
    except MimiUnavailableError as exc:
        report["status"] = "failed"
        report["errors"].append(f"No se pudo cargar MIMI: {exc}")
        return 1

    data = _encode_wav_bytes(signal, TestConfig().sample_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = runner.run(data, "synthetic.wav", output_dir, source="phase0-clean-smoke", include_asr=False)
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append(f"Fallo durante encode/decode MIMI: {exc}")
        return 1

    report["status"] = "passed"
    report["audio"] = {"duration_seconds_actual": result.input_info.duration_seconds, "sample_rate": result.input_info.sample_rate}
    report["metrics"] = {
        "encode_seconds": result.metrics.encode_seconds,
        "decode_seconds": result.metrics.decode_seconds,
        "rtf": result.metrics.rtf,
        "token_count": result.metrics.token_count,
        "bitrate_bps": result.metrics.bitrate_bps,
        "energy_correlation": result.metrics.energy_correlation,
    }
    report["outputs"] = {
        "input_path": result.input_path,
        "reconstruction_path": result.reconstruction_path,
        "codes_path": result.codes_path,
    }
    return 0


def _encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(samples, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _dumps(report: dict[str, Any]) -> str:
    import json

    return json.dumps(report, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
