"""Validación exploratoria con habla autorizada: matriz de escucha K=1,2,4,8 (Fase 0).

Para cada audio de un manifiesto (uso autorizado, consentimiento registrado) genera
reconstrucciones MIMI con K codebooks usando UN ÚNICO encode a K_total y truncado físico
``codes[:, :K]`` (método B, validado previamente por ``mimi-codebook-probe.py``). Escribe
una matriz de escucha (``listening-matrix.json`` + ``.md``) con duración, tasa teórica
bruta de tokens MIMI, SI-SDR (diagnóstico) y, si hay un ASR completamente local ya
instalado (``faster-whisper`` + modelo en caché, ``local_files_only=True``), WER/CER
exploratorios frente a (a) la transcripción pseudo-referencia del manifiesto y (b) la
transcripción ASR del propio original.

Manifiesto de entrada (JSON): ``{"cases": [{"id": "s01", "path": "...", "sha256": "...",
"transcript": "...", "provenance": {...}}]}``. El archivo se usa solo si su SHA-256
coincide. El manifiesto de SALIDA es sanitizado: id, sha256, procedencia, duración,
sample rate, canales y contenedor; nunca rutas.

Finalidad: preparar y justificar el experimento lingüístico de la Fase 1. NADA de esto
constituye evidencia de comunicación semántica. No descarga modelos (``HF_HUB_OFFLINE=1``),
no pasa por ``MimiRunner``, no usa ECAPA ni identidad, no publica audio.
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

from largesc_mimi_lab.audio import read_audio, write_wav  # noqa: E402
from largesc_mimi_lab.phase0 import (  # noqa: E402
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
    truncate_codebooks,
    utc_now_iso,
    wer_cer,
    write_sha256sums,
)
from largesc_mimi_lab.preflight import check_mimi_local_weights, code_fingerprint, model_file_provenance, runtime_versions  # noqa: E402


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--codebooks", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--reference-codebooks", type=int, default=8, help="K_ref del único encode del que se truncan los K (por defecto 8, punto de operación del proyecto).")
    parser.add_argument("--skip-hierarchy-check", action="store_true", help="No comprobar que el prefijo del encode a total_codebooks del checkpoint coincide con el encode a K_ref.")
    parser.add_argument("--max-cases", type=int, default=5)
    parser.add_argument("--max-duration-seconds", type=float, default=60.0)
    parser.add_argument("--output-dir", default=str(ROOT / ".runs" / "mimi-speech-codebook-matrix"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--asr", default="none", help="none | <nombre de modelo faster-whisper ya en caché local, p.ej. large-v3-turbo>")
    parser.add_argument("--asr-device", default=None, help="Dispositivo para el ASR (por defecto el de MIMI).")
    parser.add_argument("--extra-sys-path", default=None, help="Directorio ANEXADO al final de sys.path solo para localizar el paquete ASR ya instalado (no antepone: no sombrea numpy/huggingface_hub del venv).")
    parser.add_argument("--no-strict-offline", dest="strict_offline", action="store_false", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.strict_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.extra_sys_path:
        sys.path.append(args.extra_sys_path)
    run_id = args.run_id or f"speech-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    output_dir = Path(args.output_dir) / f"run-{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "mimi-speech-codebook-matrix-phase0-exploratory",
        "run_id": run_id,
        "started_utc": utc_now_iso(),
        "code_fingerprint": {**code_fingerprint(), "extra_files_sha256": {"scripts/mimi-speech-codebook-matrix.py": sha256_file(Path(__file__)), "src/largesc_mimi_lab/phase0.py": sha256_file(ROOT / "src" / "largesc_mimi_lab" / "phase0.py")}},
        "runtime": runtime_versions(),
        "config": {"device": normalize_device(args.device), "codebooks": sorted(set(args.codebooks)), "reference_codebooks": args.reference_codebooks, "reduction_method": f"B: un único encode a K_ref={args.reference_codebooks} + truncado físico codes[:, :K]", "hierarchy_check": not args.skip_hierarchy_check, "asr_requested": args.asr, "extra_sys_path_appended": args.extra_sys_path, "strict_offline": bool(args.strict_offline)},
        "safety": {"download_attempted": False, "private_audio_used": True, "audio_use_authorized": True, "audio_published": False, "audio_paths_recorded": False, "mimi_runner_used": False, "ecapa": False, "identity": False, "meanvc2": False, "seedvc": False, "moshi_lora": False, "reuse": False, "streaming": False},
        "raw_token_rate_label": RAW_TOKEN_RATE_LABEL,
        "purpose": "Preparar y justificar el experimento lingüístico de la Fase 1; no es evidencia de comunicación semántica.",
        "asr": {"available": False, "reason": "no solicitado" if args.asr == "none" else None},
        "cases": [],
        "status": "not_started",
        "errors": [],
    }
    exit_code = _run(args, report, output_dir)
    report["exit_code"] = exit_code
    report["finished_utc"] = utc_now_iso()
    (output_dir / "listening-matrix.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / "listening-matrix.md").write_text(_markdown(report), encoding="utf-8")
    write_sha256sums(output_dir, [p for p in output_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"])
    print(json.dumps({"run_id": run_id, "status": report["status"], "exit_code": exit_code, "cases": [{"id": c["id"], "ok": c.get("ok")} for c in report["cases"]], "asr": report["asr"], "errors": report["errors"]}, ensure_ascii=False, indent=2, default=str))
    return exit_code


def _run(args: argparse.Namespace, report: dict[str, Any], output_dir: Path) -> int:
    preflight = check_mimi_local_weights(args.checkpoint_path)
    report["preflight"] = {"ready": preflight.ready, "reason": preflight.reason, "source": preflight.source}
    if not preflight.ready:
        report["status"] = "blocked_preflight"
        report["errors"].append(preflight.reason)
        return 3
    report["model_file"] = model_file_provenance(preflight.weight_path)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])[: args.max_cases]
    device = normalize_device(args.device)

    import torch

    try:
        model = load_mimi(preflight.weight_path, device, codebooks=8)
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"No se pudo cargar MIMI: {exc}")
        return 1
    facts = model_facts(model)
    model_total = facts["total_codebooks"]
    total = args.reference_codebooks  # K_ref del único encode
    report["model"] = facts
    ks = sorted(set(args.codebooks))
    if not 1 <= total <= model_total or any(k < 1 or k > total for k in ks):
        report["status"] = "failed"
        report["errors"].append(f"K_ref={total} debe estar en [1,{model_total}] y todos los K={ks} en [1,K_ref]")
        return 1
    asr = _load_asr(args.asr, args.asr_device or device, report) if args.asr != "none" else None

    for case in cases:
        entry: dict[str, Any] = {"id": case["id"], "ok": False, "provenance": case.get("provenance", {}), "reference_status": case.get("reference_status")}
        case_dir = output_dir / case["id"]
        try:
            path = Path(case["path"])
            digest = sha256_file(path)
            entry["sha256"] = digest
            entry["container"] = path.suffix.lower().lstrip(".")
            if case.get("sha256") and case["sha256"] != digest:
                raise RuntimeError("El SHA-256 del archivo no coincide con el manifiesto; se omite el caso.")
            samples, info = read_audio(path.read_bytes(), path.name, facts["sample_rate"])
            if info.duration_seconds > args.max_duration_seconds:
                raise RuntimeError(f"Duración {info.duration_seconds:.1f}s > tope {args.max_duration_seconds}s")
            entry["duration_seconds"] = info.duration_seconds
            entry["sample_rate"] = facts["sample_rate"]
            entry["channels_original"] = info.channels
            case_dir.mkdir(parents=True, exist_ok=True)
            original_path = case_dir / "original-24k.wav"
            write_wav(original_path, samples, facts["sample_rate"])
            waveform = to_waveform(samples, device)
            with torch.inference_mode():
                model.set_num_codebooks(total)
                entry["streaming_state_before_encode"] = ensure_stateless(model)
                t0 = time.perf_counter()
                codes_total = model.encode(waveform)
                synchronize(device)
                entry["encode_seconds"] = time.perf_counter() - t0
                entry["tokens_reference"] = {**codes_summary(codes_total), "reference_codebooks": total, "model_total_codebooks": model_total}
                np.save(case_dir / "codes_reference.npy", codes_total.squeeze(0).detach().cpu().numpy())
                if not args.skip_hierarchy_check and model_total > total:
                    # Jerarquía residual sobre habla real: el encode a total_codebooks debe tener como prefijo el encode a K_ref.
                    model.set_num_codebooks(model_total)
                    ensure_stateless(model)
                    codes_model_total = model.encode(waveform)
                    synchronize(device)
                    model.set_num_codebooks(total)
                    entry["hierarchy_check"] = {
                        "model_total_codebooks": model_total,
                        "reference_codebooks": total,
                        "reference_tokens_identical_to_prefix_of_total_encode": bool(torch.equal(codes_total, codes_model_total[:, :total])),
                        "total_encode_shape": [int(v) for v in codes_model_total.shape],
                    }
                reference_transcript = case.get("transcript")
                asr_original = _transcribe(asr, original_path) if asr else None
                entry["asr_original"] = asr_original
                entry["reconstructions"] = {}
                for k in ks:
                    rec: dict[str, Any] = {"K": k}
                    codes_k = truncate_codebooks(codes_total, k)
                    ensure_stateless(model)
                    t0 = time.perf_counter()
                    audio_k = to_numpy_audio(model.decode(codes_k))
                    synchronize(device)
                    rec["decode_seconds"] = time.perf_counter() - t0
                    wav_path = case_dir / f"K{k}.wav"
                    write_wav(wav_path, audio_k, facts["sample_rate"])
                    gates = reconstruction_gates(samples, audio_k, facts["sample_rate"], facts["frame_size"], tone_frequencies=None)
                    rec.update({
                        "wav": wav_path.name,
                        "wav_sha256": sha256_file(wav_path),
                        "frames": int(codes_k.shape[-1]),
                        "token_count": int(codes_k.numel()),
                        "raw_token_rate_bps": raw_token_rate_bps(codebooks=k, frame_rate=facts["frame_rate"], bits_per_token=facts["bits_per_token"]),
                        "gates": gates["gates"],
                        "gates_ok": gates["ok"],
                        "si_sdr_db": gates["diagnostics"]["si_sdr_db"],
                        "rms_output_dbfs": gates["diagnostics"]["rms_output_dbfs"],
                        "decoded_duration_seconds": gates["diagnostics"]["output_duration_seconds"],
                    })
                    if asr:
                        hypothesis = _transcribe(asr, wav_path)
                        rec["asr_hypothesis"] = hypothesis
                        if reference_transcript:
                            rec["wer_cer_vs_manifest_pseudoreference"] = wer_cer(reference_transcript, hypothesis or "")
                        if asr_original:
                            rec["wer_cer_vs_asr_of_original"] = wer_cer(asr_original, hypothesis or "")
                    entry["reconstructions"][str(k)] = rec
                model.set_num_codebooks(total)
            if asr and reference_transcript and asr_original:
                entry["wer_cer_original_vs_manifest_pseudoreference"] = wer_cer(reference_transcript, asr_original)
            entry["ok"] = all(r["gates_ok"] for r in entry["reconstructions"].values()) and entry.get("hierarchy_check", {}).get("reference_tokens_identical_to_prefix_of_total_encode", True)
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc(limit=4)
        report["cases"].append(entry)
    report["manifest_sanitized"] = [{k: v for k, v in c.items() if k in ("id", "sha256", "provenance", "reference_status", "duration_seconds", "sample_rate", "channels_original", "container")} for c in report["cases"]]
    report["status"] = "passed" if report["cases"] and all(c["ok"] for c in report["cases"]) else "failed"
    return 0 if report["status"] == "passed" else 1


def _load_asr(model_name: str, device: str, report: dict[str, Any]) -> Any | None:
    """Carga faster-whisper SOLO desde caché local; si falta el paquete o el modelo, lo documenta y sigue sin ASR."""
    try:
        from faster_whisper import WhisperModel
        import faster_whisper

        dev = "cuda" if device.startswith("cuda") else "cpu"
        compute = "float16" if dev == "cuda" else "int8"
        try:
            asr = WhisperModel(model_name, device=dev, compute_type=compute, local_files_only=True)
        except TypeError:
            asr = WhisperModel(model_name, device=dev, compute_type=compute)  # versión sin kwarg; HF_HUB_OFFLINE=1 sigue impidiendo descargas
        import numpy as _np
        import huggingface_hub as _hf

        report["asr"] = {"available": True, "package": "faster-whisper", "version": getattr(faster_whisper, "__version__", "?"), "package_location": os.path.dirname(faster_whisper.__file__), "model": model_name, "device": dev, "compute_type": compute, "local_files_only": True, "numpy_in_process": _np.__version__, "huggingface_hub_in_process": getattr(_hf, "__version__", "?"), "reference_note": "Las transcripciones del manifiesto son pseudo-referencias ASR; WER/CER son exploratorios."}
        return asr
    except Exception as exc:  # noqa: BLE001
        report["asr"] = {"available": False, "reason": f"{type(exc).__name__}: {str(exc)[:300]}", "model": model_name}
        return None


def _transcribe(asr: Any, path: Path) -> str:
    segments, _ = asr.transcribe(str(path), language="es", beam_size=5, vad_filter=False)
    return " ".join(segment.text.strip() for segment in segments).strip()


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Matriz de escucha exploratoria · MIMI K=1,2,4,8 sobre habla autorizada",
        "",
        f"- Ejecución: `{report['run_id']}` · método de reducción: {report['config']['reduction_method']}",
        f"- {report['purpose']}",
        f"- Tasa teórica bruta de tokens MIMI: {report['raw_token_rate_label']}.",
        f"- ASR: {'disponible (' + report['asr'].get('model', '') + ', local)' if report['asr'].get('available') else 'no disponible — ' + str(report['asr'].get('reason'))}",
        f"- Comprobación de jerarquía sobre habla (prefijo del encode a total_codebooks == encode a K_ref): "
        + ", ".join(f"{c['id']}={c.get('hierarchy_check', {}).get('reference_tokens_identical_to_prefix_of_total_encode', 'n/a')}" for c in report["cases"]),
        "",
        "| Caso | Dur. (s) | K | Archivo | Tasa bruta (bit/s) | SI-SDR (dB) | WER vs pseudo-ref | CER vs pseudo-ref | WER vs ASR(orig) | Gates |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case in report["cases"]:
        if case.get("error"):
            lines.append(f"| {case['id']} | — | — | — | — | — | — | — | — | ERROR: {case['error']} |")
            continue
        for k, rec in case["reconstructions"].items():
            w1 = rec.get("wer_cer_vs_manifest_pseudoreference", {})
            w2 = rec.get("wer_cer_vs_asr_of_original", {})
            fmt = lambda d, key: (f"{d[key]:.3f}" if key in d else "—")  # noqa: E731
            si = rec.get("si_sdr_db")
            lines.append(f"| {case['id']} | {case['duration_seconds']:.2f} | {k} | `{case['id']}/{rec['wav']}` | {rec['raw_token_rate_bps']:.1f} | {si:.2f} | {fmt(w1, 'wer')} | {fmt(w1, 'cer')} | {fmt(w2, 'wer')} | {'OK' if rec['gates_ok'] else 'FALLO'} |" if si is not None else f"| {case['id']} | {case['duration_seconds']:.2f} | {k} | `{case['id']}/{rec['wav']}` | {rec['raw_token_rate_bps']:.1f} | — | {fmt(w1, 'wer')} | {fmt(w1, 'cer')} | {fmt(w2, 'wer')} | {'OK' if rec['gates_ok'] else 'FALLO'} |")
        if "wer_cer_original_vs_manifest_pseudoreference" in case:
            o = case["wer_cer_original_vs_manifest_pseudoreference"]
            lines.append(f"| {case['id']} | {case['duration_seconds']:.2f} | orig | `{case['id']}/original-24k.wav` | — | — | {o['wer']:.3f} | {o['cer']:.3f} | 0.000 | — |")
    lines += ["", "SI-SDR y WER/CER son diagnósticos exploratorios (referencia pseudo-ASR, sin verdad terreno humana). No se afirma nada sobre comunicación semántica."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
