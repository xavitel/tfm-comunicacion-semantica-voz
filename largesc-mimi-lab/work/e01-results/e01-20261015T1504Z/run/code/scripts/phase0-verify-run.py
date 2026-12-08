"""Verificador de artefactos de la Fase 0 (sin torch, sin moshi, sin red).

Comprueba programáticamente una o varias ejecuciones de ``mimi-clean-smoke.py`` y,
opcionalmente, una de ``mimi-codebook-probe.py``:

Gates (fallar ⇒ ``ok=False``, exit 1):
  - ``report.json`` existe, es JSON válido, ``status == "passed"`` y ``exit_code == 0``.
  - ``input.wav`` y ``mimi.wav`` existen; sample rate y canales coherentes con el reporte.
  - Sin NaN/Inf; salida no vacía ni silenciosa; duración coherente (±2 frames).
  - ``tokens.npy`` carga, es entero, forma ``[K, T]``, índices en ``[0, cardinality)``,
    ``token_count == K·T``.
  - Los SHA-256 del reporte coinciden con los archivos.
  - Repetibilidad (≥2 runs con misma semilla): ``input.wav`` y ``tokens.npy`` idénticos.

Diagnósticos (nunca gates): longitud exacta esperada, picos de tonos, SI-SDR, hash
idéntico de ``mimi.wav`` entre runs y |Δ| máximo entre reconstrucciones.

Escribe ``verification.json`` y ``SHA256SUMS`` en ``--out-dir``. Exit 0 si todos los
gates pasan, 1 en caso contrario, 2 si faltan entradas.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab.phase0 import reconstruction_gates, sha256_file, utc_now_iso, write_sha256sums  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", action="append", default=[], help="Directorio run-<id> del smoke (repetible).")
    parser.add_argument("--probe-dir", default=None, help="Directorio run-<id> de la sonda de codebooks (opcional).")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    if not args.run_dir and not args.probe_dir:
        print("Se necesita al menos --run-dir o --probe-dir", file=sys.stderr)
        return 2

    result: dict[str, Any] = {"kind": "phase0-verification", "created_utc": utc_now_iso(), "runs": {}, "repeatability": None, "probe": None, "gates_failed": [], "ok": False}
    for run_dir in args.run_dir:
        result["runs"][Path(run_dir).name] = verify_smoke_run(Path(run_dir))
    if len(args.run_dir) >= 2:
        result["repeatability"] = verify_repeatability([Path(d) for d in args.run_dir])
    if args.probe_dir:
        result["probe"] = verify_probe(Path(args.probe_dir))

    failed: list[str] = []
    for name, run in result["runs"].items():
        failed += [f"{name}:{g}" for g, ok in run["gates"].items() if not ok]
    if result["repeatability"]:
        failed += [f"repeatability:{g}" for g, ok in result["repeatability"]["gates"].items() if not ok]
    if result["probe"]:
        failed += [f"probe:{g}" for g, ok in result["probe"]["gates"].items() if not ok]
    result["gates_failed"] = failed
    result["ok"] = not failed

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    hashed: list[Path] = [out_dir / "verification.json"]
    for d in [Path(p) for p in args.run_dir] + ([Path(args.probe_dir)] if args.probe_dir else []):
        hashed += [p for p in d.iterdir() if p.is_file() and p.name != "SHA256SUMS"]
    write_sha256sums(out_dir, hashed)
    print(json.dumps({"ok": result["ok"], "gates_failed": failed}, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def verify_smoke_run(run_dir: Path) -> dict[str, Any]:
    gates: dict[str, bool] = {}
    diagnostics: dict[str, Any] = {}
    report: dict[str, Any] | None = None
    try:
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        gates["report_json_valid"] = True
    except Exception as exc:  # noqa: BLE001
        gates["report_json_valid"] = False
        diagnostics["report_error"] = repr(exc)
        return {"gates": gates, "diagnostics": diagnostics, "ok": False}
    gates["status_passed"] = report.get("status") == "passed"
    gates["exit_code_zero"] = report.get("exit_code") == 0
    gates["errors_empty"] = report.get("errors") == []
    gates["download_not_attempted"] = report.get("safety", {}).get("download_attempted") is False
    gates["private_audio_not_used"] = report.get("safety", {}).get("private_audio_used") is False
    gates["mimi_runner_not_used"] = report.get("safety", {}).get("mimi_runner_used") is False

    sample_rate = int(report.get("config", {}).get("sample_rate", 24_000))
    frame_size = int(report.get("model", {}).get("frame_size", 1920))
    cardinality = int(report.get("model", {}).get("cardinality", 2048))
    codebooks = int(report.get("config", {}).get("codebooks", 8))
    input_path, output_path, codes_path = run_dir / "input.wav", run_dir / "mimi.wav", run_dir / "tokens.npy"
    gates["input_wav_exists"] = input_path.is_file()
    gates["mimi_wav_exists"] = output_path.is_file()
    gates["tokens_npy_exists"] = codes_path.is_file()
    if not all((gates["input_wav_exists"], gates["mimi_wav_exists"], gates["tokens_npy_exists"])):
        return {"gates": gates, "diagnostics": diagnostics, "ok": False}

    info_in, info_out = sf.info(str(input_path)), sf.info(str(output_path))
    gates["input_sample_rate_ok"] = info_in.samplerate == sample_rate
    gates["output_sample_rate_ok"] = info_out.samplerate == sample_rate
    gates["mono"] = info_in.channels == 1 and info_out.channels == 1
    diagnostics["subtype_in"], diagnostics["subtype_out"] = info_in.subtype, info_out.subtype
    signal, _ = sf.read(str(input_path), dtype="float32")
    output, _ = sf.read(str(output_path), dtype="float32")
    checks = reconstruction_gates(signal, output, sample_rate, frame_size)
    gates.update({f"reconstruction_{k}": v for k, v in checks["gates"].items()})
    diagnostics["reconstruction"] = checks["diagnostics"]
    gates["input_duration_in_bounds"] = 1.0 <= len(signal) / sample_rate <= 2.0

    codes = np.load(codes_path)
    gates["tokens_integer_dtype"] = np.issubdtype(codes.dtype, np.integer)
    gates["tokens_shape_2d"] = codes.ndim == 2
    gates["tokens_codebooks_match_config"] = codes.ndim == 2 and codes.shape[0] == codebooks
    gates["tokens_in_range"] = bool(codes.size and codes.min() >= 0 and codes.max() < cardinality)
    gates["token_count_matches_report"] = int(codes.size) == int(report.get("metrics", {}).get("token_count", -1))
    gates["frames_match_report"] = codes.ndim == 2 and int(codes.shape[1]) == int(report.get("metrics", {}).get("frames", -1))
    diagnostics["tokens"] = {"shape": list(codes.shape), "dtype": str(codes.dtype), "min": int(codes.min()) if codes.size else None, "max": int(codes.max()) if codes.size else None}

    recorded = report.get("outputs", {}).get("sha256", {})
    actual = {p.name: sha256_file(p) for p in (input_path, output_path, codes_path)}
    gates["sha256_match_report"] = all(recorded.get(name) == digest for name, digest in actual.items())
    diagnostics["sha256"] = actual
    return {"gates": gates, "diagnostics": diagnostics, "ok": all(gates.values())}


def verify_repeatability(run_dirs: list[Path]) -> dict[str, Any]:
    digests = {d.name: {name: sha256_file(d / name) for name in ("input.wav", "mimi.wav", "tokens.npy") if (d / name).is_file()} for d in run_dirs}
    names = list(digests)
    first = digests[names[0]]
    gates = {
        "input_wav_identical": all(digests[n].get("input.wav") == first.get("input.wav") for n in names),
        "tokens_npy_identical": all(digests[n].get("tokens.npy") == first.get("tokens.npy") for n in names),
    }
    diagnostics: dict[str, Any] = {"mimi_wav_identical": all(digests[n].get("mimi.wav") == first.get("mimi.wav") for n in names), "sha256": digests}
    try:
        base, _ = sf.read(str(run_dirs[0] / "mimi.wav"), dtype="float32")
        diffs = {}
        for d in run_dirs[1:]:
            other, _ = sf.read(str(d / "mimi.wav"), dtype="float32")
            n = min(len(base), len(other))
            diffs[d.name] = {"max_abs_diff": float(np.max(np.abs(base[:n] - other[:n]))) if n else None, "length_equal": len(base) == len(other)}
        diagnostics["mimi_wav_vs_first"] = diffs
    except Exception as exc:  # noqa: BLE001
        diagnostics["mimi_wav_diff_error"] = repr(exc)
    return {"gates": gates, "diagnostics": diagnostics, "ok": all(gates.values())}


def verify_probe(probe_dir: Path) -> dict[str, Any]:
    gates: dict[str, bool] = {}
    diagnostics: dict[str, Any] = {}
    try:
        probe = json.loads((probe_dir / "probe.json").read_text(encoding="utf-8"))
        gates["probe_json_valid"] = True
    except Exception as exc:  # noqa: BLE001
        return {"gates": {"probe_json_valid": False}, "diagnostics": {"error": repr(exc)}, "ok": False}
    gates["status_passed"] = probe.get("status") == "passed"
    gates["final_state_restored"] = bool(probe.get("final_state", {}).get("restored_to_reference"))
    gates["no_tokens_fabricated_in_methods"] = probe.get("safety", {}).get("tokens_fabricated_in_methods") is False
    arms = probe.get("arms", {})
    gates["all_arms_ok"] = bool(arms) and all(a[m]["ok"] for a in arms.values() for m in ("A", "B", "Bprime"))
    gates["all_arms_gates_ok"] = bool(arms) and all(a[m].get("gates_ok") for a in arms.values() for m in ("A", "B", "Bprime"))
    gates["reference_encode_deterministic"] = bool(probe.get("reference_encode", {}).get("deterministic_repeat"))
    wavs = [p for p in probe_dir.glob("K*-*.wav")]
    gates["wav_files_present"] = len(wavs) >= 3 * len(arms)
    diagnostics["conclusions"] = probe.get("conclusions")
    diagnostics["order_independence"] = probe.get("order_independence")
    for name, arm in arms.items():
        for m in ("A", "B", "Bprime"):
            path = arm[m].get("wav_path")
            if path and Path(path).name and (probe_dir / Path(path).name).is_file():
                if sha256_file(probe_dir / Path(path).name) != arm[m].get("wav_sha256"):
                    gates[f"wav_sha256_match_{name}_{m}"] = False
    return {"gates": gates, "diagnostics": diagnostics, "ok": all(gates.values())}


if __name__ == "__main__":
    raise SystemExit(main())
