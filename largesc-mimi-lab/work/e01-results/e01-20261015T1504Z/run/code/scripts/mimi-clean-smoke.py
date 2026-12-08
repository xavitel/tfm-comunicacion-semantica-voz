"""Fase 0: smoke round-trip limpio de MIMI como harness INDEPENDIENTE, reproducible y seguro.

Este comando NO pasa por ``MimiRunner``: carga el códec directamente con
``moshi.models.loaders.get_mimi`` y ejecuta encode/decode. No ejecuta ECAPA,
ASR/Whisper, retratos de identidad, MeanVC2, Seed-VC, Moshi/LoRA, RE-USE ni
streaming.

Garantías de seguridad:

- Nunca descarga pesos: el preflight comprueba la caché local de Hugging Face
  (``local_files_only=True``) o un ``--checkpoint-path`` explícito *antes* de
  cargar nada; si no hay pesos locales termina con exit 3 sin tocar la red.
  Por defecto (``--strict-offline``) fija además ``HF_HUB_OFFLINE=1`` y
  ``TRANSFORMERS_OFFLINE=1`` en el proceso antes de importar ``moshi``.
- Nunca lee audio privado: la entrada es sintética (tonos + ruido débil),
  determinista por semilla, de 1–2 s.
- Registra un ``report.json`` (``schema_version`` 2) con huella del código,
  hash del checkpoint, versiones, dispositivo, hechos del modelo (frame rate,
  cardinalidad, codebooks activos), métricas, gates de validación y SHA-256 de
  todas las salidas, más un ``SHA256SUMS``.

Semántica de ``--codebooks N``: fija los codebooks activos del cuantizador con
``set_num_codebooks(N)`` ANTES de codificar (re-codificación, "método A"). No
trunca tokens ya codificados; para eso está ``scripts/mimi-codebook-probe.py``.

Exit codes: 0 ``passed`` · 1 ``failed`` (carga/encode/decode) · 3
``blocked_preflight`` · 4 ``failed_validation`` (round-trip terminó pero un gate
falló: NaN/Inf, salida vacía o silenciosa, duración incoherente).

Uso:

    python scripts/mimi-clean-smoke.py                          # CPU, caché HF local
    python scripts/mimi-clean-smoke.py --device cuda:0 \\
        --checkpoint-path /ruta/local/mimi.safetensors          # checkpoint explícito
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

from largesc_mimi_lab.audio import energy_correlation, write_wav  # noqa: E402
from largesc_mimi_lab.phase0 import (  # noqa: E402
    PHASE0_NOTES,
    RAW_TOKEN_RATE_LABEL,
    codes_summary,
    ensure_stateless,
    load_mimi,
    model_facts,
    normalize_device,
    raw_token_rate_bps,
    reconstruction_gates,
    sha256_file,
    synchronize,
    to_numpy_audio,
    to_waveform,
    utc_now_iso,
    write_sha256sums,
)
from largesc_mimi_lab.preflight import (  # noqa: E402
    check_mimi_local_weights,
    code_fingerprint,
    model_file_provenance,
    runtime_versions,
    synthetic_clean_audio,
)
from largesc_mimi_lab.types import TestConfig  # noqa: E402

REPORT_SCHEMA_VERSION = 2
EXIT_PASSED, EXIT_FAILED, EXIT_BLOCKED_PREFLIGHT, EXIT_FAILED_VALIDATION = 0, 1, 3, 4
_EXTRA_FINGERPRINT_FILES = (
    ROOT / "scripts" / "mimi-clean-smoke.py",
    ROOT / "src" / "largesc_mimi_lab" / "phase0.py",
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="Dispositivo Torch para MIMI (por defecto cpu; usar cuda:0 en AWS).")
    parser.add_argument(
        "--codebooks",
        type=int,
        default=TestConfig().codebooks,
        help="Codebooks activos fijados con set_num_codebooks ANTES de codificar (re-codificación, método A). No trunca tokens ya codificados.",
    )
    parser.add_argument("--duration-seconds", type=float, default=1.5, help="Duración del audio sintético (1.0-2.0 s).")
    parser.add_argument("--seed", type=int, default=0, help="Semilla del audio sintético.")
    parser.add_argument("--checkpoint-path", default=None, help="Checkpoint MIMI local explícito. Si se omite, solo se usa la caché local de Hugging Face; nunca se descarga.")
    parser.add_argument("--output-dir", default=str(ROOT / ".runs" / "mimi-clean-smoke"), help="Directorio raíz de artefactos; cada ejecución crea run-<run-id>/.")
    parser.add_argument("--run-id", default=None, help="Identificador estable de la ejecución (por defecto phase0-<UTC>-s<seed>).")
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--strict-offline", dest="strict_offline", action="store_true", default=True, help="Fija HF_HUB_OFFLINE=1 y TRANSFORMERS_OFFLINE=1 antes de importar moshi (por defecto).")
    offline.add_argument("--no-strict-offline", dest="strict_offline", action="store_false", help="No fija las variables offline (solo depuración).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.strict_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    run_id = args.run_id or f"phase0-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-s{args.seed}"
    output_dir = Path(args.output_dir) / f"run-{run_id}"
    config = TestConfig()
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": "mimi-clean-smoke-phase0",
        "harness": "standalone-mimi (loaders.get_mimi directo; sin MimiRunner)",
        "run_id": run_id,
        "started_utc": utc_now_iso(),
        "finished_utc": None,
        "code_fingerprint": {**code_fingerprint(), "extra_files_sha256": {str(p.relative_to(ROOT).as_posix()): sha256_file(p) for p in _EXTRA_FINGERPRINT_FILES if p.is_file()}},
        "runtime": _runtime(),
        "config": {
            "device": normalize_device(args.device),
            "sample_rate": config.sample_rate,
            "codebooks": args.codebooks,
            "codebooks_semantics": "set_num_codebooks(N) antes de encode (re-codificación, método A)",
            "frame_duration_ms": config.frame_duration_ms,
            "duration_seconds_requested": args.duration_seconds,
            "seed": args.seed,
            "strict_offline": bool(args.strict_offline),
        },
        "safety": {
            "download_attempted": False,
            "private_audio_used": False,
            "audio_source": "synthetic-local",
            "mimi_runner_used": False,
            "ecapa": False,
            "asr": False,
            "identity": False,
            "meanvc2": False,
            "seedvc": False,
            "moshi_lora": False,
            "reuse": False,
            "streaming": False,
            "hf_hub_offline_env": os.environ.get("HF_HUB_OFFLINE"),
        },
        "notes": list(PHASE0_NOTES),
        "status": "not_started",
        "exit_code": None,
        "errors": [],
    }

    exit_code = _run(args, report, output_dir, config)
    report["exit_code"] = exit_code
    report["finished_utc"] = utc_now_iso()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    report["outputs"] = {**report.get("outputs", {}), "report_path": str(report_path)}
    report_path.write_text(_dumps(report), encoding="utf-8")
    write_sha256sums(output_dir, [p for p in output_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"])
    print(_dumps(report))
    return exit_code


def _run(args: argparse.Namespace, report: dict[str, Any], output_dir: Path, config: TestConfig) -> int:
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
        return EXIT_BLOCKED_PREFLIGHT

    try:
        report["model_file"] = model_file_provenance(preflight.weight_path)
    except OSError as exc:
        report["status"] = "failed"
        report["errors"].append(f"No se pudo leer el checkpoint resuelto para registrar su procedencia: {exc}")
        return EXIT_FAILED

    try:
        signal = synthetic_clean_audio(args.duration_seconds, config.sample_rate, args.seed)
    except ValueError as exc:
        report["status"] = "failed"
        report["errors"].append(str(exc))
        return EXIT_FAILED

    device = normalize_device(args.device)
    try:
        model = _load_mimi(preflight.weight_path, device, args.codebooks)
    except Exception as exc:  # noqa: BLE001 - se registra el error exacto
        report["status"] = "failed"
        report["errors"].append(f"No se pudo cargar MIMI en {device}: {exc}")
        return EXIT_FAILED

    output_dir.mkdir(parents=True, exist_ok=True)
    input_path, output_path, codes_path = output_dir / "input.wav", output_dir / "mimi.wav", output_dir / "tokens.npy"
    try:
        import torch

        facts = model_facts(model)
        report["model"] = facts
        if facts["num_codebooks_active"] != args.codebooks:
            raise RuntimeError(f"El modelo tiene {facts['num_codebooks_active']} codebooks activos, se pidieron {args.codebooks}.")
        write_wav(input_path, signal, config.sample_rate)
        waveform = to_waveform(signal, device)
        report["streaming_state"] = {"before_encode": ensure_stateless(model)}
        with torch.inference_mode():
            start = time.perf_counter()
            codes = model.encode(waveform)
            synchronize(device)
            encode_seconds = time.perf_counter() - start
            report["streaming_state"]["before_decode"] = ensure_stateless(model)
            start = time.perf_counter()
            decoded = model.decode(codes)
            synchronize(device)
            decode_seconds = time.perf_counter() - start
        report["streaming_state"]["after_decode"] = ensure_stateless(model)
        output = to_numpy_audio(decoded)
        write_wav(output_path, output, config.sample_rate)
        np.save(codes_path, codes.squeeze(0).detach().cpu().numpy())
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"Fallo durante encode/decode MIMI: {exc}")
        report["traceback"] = traceback.format_exc(limit=6)
        return EXIT_FAILED

    summary = codes_summary(codes)
    duration = len(signal) / config.sample_rate
    validation = reconstruction_gates(signal, output, config.sample_rate, facts["frame_size"])
    report["validation"] = validation
    report["audio"] = {
        "duration_seconds_actual": duration,
        "sample_rate": config.sample_rate,
        "channels": 1,
        "input_samples": int(len(signal)),
        "output_samples": int(len(output)),
        "peak_abs_input": float(np.max(np.abs(signal))),
        "samples_sha256_float32": __import__("hashlib").sha256(np.ascontiguousarray(signal, dtype=np.float32).tobytes()).hexdigest(),
    }
    report["metrics"] = {
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "rtf": (encode_seconds + decode_seconds) / max(duration, 1e-12),
        "token_count": summary["token_count"],
        "frames": summary["frames"],
        "codes_shape": summary["shape"],
        "codes_dtype": summary["dtype"],
        "codes_min_index": summary["min_index"],
        "codes_max_index": summary["max_index"],
        "bits_per_token": facts["bits_per_token"],
        "raw_token_rate_bps": raw_token_rate_bps(codebooks=facts["num_codebooks_active"], frame_rate=facts["frame_rate"], bits_per_token=facts["bits_per_token"]),
        "raw_token_rate_label": RAW_TOKEN_RATE_LABEL,
        "logical_bits_total": summary["token_count"] * facts["bits_per_token"],
        "energy_correlation": energy_correlation(signal, output, config.sample_rate),
        "si_sdr_db": validation["diagnostics"].get("si_sdr_db"),
        "rms_input_dbfs": validation["diagnostics"].get("rms_input_dbfs"),
        "rms_output_dbfs": validation["diagnostics"].get("rms_output_dbfs"),
    }
    report["outputs"] = {
        "input_path": str(input_path),
        "reconstruction_path": str(output_path),
        "codes_path": str(codes_path),
        "sha256": {p.name: sha256_file(p) for p in (input_path, output_path, codes_path)},
        "tokens_sha256_int64": summary["sha256"],
    }
    if not validation["ok"]:
        failed = [name for name, ok in validation["gates"].items() if not ok]
        report["status"] = "failed_validation"
        report["errors"].append(f"Gates de validación fallidos: {', '.join(failed)}")
        return EXIT_FAILED_VALIDATION
    report["status"] = "passed"
    return EXIT_PASSED


def _load_mimi(weight_path: str, device: str, codebooks: int) -> Any:
    """Indirección para que los tests puedan inyectar un modelo falso sin torch/moshi reales."""
    return load_mimi(weight_path, device, codebooks)


def _runtime() -> dict[str, Any]:
    info = runtime_versions()
    for module_name in ("torchaudio", "numpy", "soundfile", "huggingface_hub"):
        try:
            info[module_name] = __import__(module_name).__version__
        except Exception:  # noqa: BLE001
            info[module_name] = None
    try:
        import torch

        info["cudnn_version"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        info["cudnn_version"] = None
    return info


def _dumps(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    raise SystemExit(main())
