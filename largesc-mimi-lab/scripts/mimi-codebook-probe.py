"""Validación empírica de la jerarquía y reducción de codebooks MIMI (Fase 0, sonda aislada).

Pregunta que responde esta sonda, contra la versión de ``moshi`` realmente instalada:
¿cómo se reduce el número de codebooks de MIMI sin fabricar tokens, y son equivalentes
las dos vías posibles?

Para cada K en ``--codebooks`` (por defecto 1 2 4 8) se ejecutan tres métodos sobre la
MISMA señal sintética determinista:

  A   ``set_num_codebooks(K)`` → ``encode`` → ``decode``            (re-codificación)
  B   ``encode`` a K_ref (una sola vez; ``--reference-codebooks``, por defecto 8, el punto de
      operación del proyecto) → ``codes[:, :K]`` → ``decode`` con el modelo todavía
      configurado a K_ref                                            (truncado físico)
  B'  igual que B pero ``set_num_codebooks(K)`` antes de ``decode`` (¿importa n_q al decodificar?)

Comprobaciones registradas por K: forma/dtype/rango de índices, duración codificada y
decodificada, éxito o error exacto, tasa teórica bruta de tokens MIMI, hash de tokens y
de audio, identidad de prefijo ``tokens_A == codes_total[:, :K]`` (prueba directa de que
el cuantizador es residual/jerárquico), diferencias numéricas A↔B y B↔B', SI-SDR y picos
de tonos frente a la entrada (diagnósticos, no gates, no semánticos). Se registra también
``total_codebooks`` del checkpoint (el cuantizador puede tener más codebooks que los 8
activos por defecto); la jerarquía queda verificada hasta K_ref.

Higiene de estado: antes de CADA encode/decode se verifica que MIMI no tiene estado
streaming heredado (``StreamingModule.is_streaming``/``_streaming_state``; si lo hubiera se
llama a ``_stop_streaming()``), se comprueba que el encode a K_total es determinista
(dos encodes idénticos) y que los resultados no dependen del orden de los brazos
(se recorre K en orden ascendente y descendente y se comparan hashes).

Control negativo, OPCIONAL y etiquetado (``--include-zero-fill-control``): poner a 0 las
filas K.. de ``codes_total`` y decodificar. NO es un método de reducción (el índice 0 es un
token válido); se incluye solo para documentar que difiere del truncado físico.

Nunca descarga pesos (preflight con ``local_files_only`` + ``HF_HUB_OFFLINE=1``), nunca usa
audio privado, no pasa por ``MimiRunner``. Exit: 0 todos los brazos OK · 1 algún brazo
falló · 3 preflight bloqueado.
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

from largesc_mimi_lab.audio import write_wav  # noqa: E402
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
    sha256_bytes,
    sha256_file,
    synchronize,
    to_numpy_audio,
    to_waveform,
    truncate_codebooks,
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

AUDIO_EQUIVALENCE_TOLERANCE = 1e-4  # diagnóstico: |Δ| máx. para considerar dos audios numéricamente equivalentes


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-path", default=None, help="Checkpoint local explícito; si se omite, solo caché HF local (nunca descarga).")
    parser.add_argument("--duration-seconds", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--codebooks", type=int, nargs="+", default=[1, 2, 4, 8], help="Valores de K a probar.")
    parser.add_argument("--reference-codebooks", type=int, default=8, help="K_ref del encode de referencia para el truncado (método B). Por defecto 8 = punto de operación del proyecto; puede subirse hasta total_codebooks del checkpoint.")
    parser.add_argument("--output-dir", default=str(ROOT / ".runs" / "mimi-codebook-probe"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--include-zero-fill-control", action="store_true", help="Añade el control negativo de tokens cero (NO es un método).")
    parser.add_argument("--no-strict-offline", dest="strict_offline", action="store_false", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.strict_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    run_id = args.run_id or f"probe-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-s{args.seed}"
    output_dir = Path(args.output_dir) / f"run-{run_id}"
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "mimi-codebook-hierarchy-probe-phase0",
        "title": "Validación empírica de la jerarquía y reducción de codebooks MIMI",
        "run_id": run_id,
        "started_utc": utc_now_iso(),
        "finished_utc": None,
        "code_fingerprint": {**code_fingerprint(), "extra_files_sha256": {"scripts/mimi-codebook-probe.py": sha256_file(Path(__file__)), "src/largesc_mimi_lab/phase0.py": sha256_file(ROOT / "src" / "largesc_mimi_lab" / "phase0.py")}},
        "runtime": runtime_versions(),
        "config": {"device": normalize_device(args.device), "duration_seconds": args.duration_seconds, "seed": args.seed, "codebooks": sorted(set(args.codebooks)), "reference_codebooks": args.reference_codebooks, "include_zero_fill_control": bool(args.include_zero_fill_control), "strict_offline": bool(args.strict_offline)},
        "safety": {"download_attempted": False, "private_audio_used": False, "audio_source": "synthetic-local", "mimi_runner_used": False, "ecapa": False, "asr": False, "meanvc2": False, "seedvc": False, "moshi_lora": False, "reuse": False, "streaming": False, "tokens_fabricated_in_methods": False},
        "streaming_state_policy": ensure_stateless.__doc__.strip(),
        "raw_token_rate_label": RAW_TOKEN_RATE_LABEL,
        "notes": list(PHASE0_NOTES) + ["El primer codebook puede estar entrenado como semántico (n_q_semantic); esta sonda no demuestra comunicación semántica orientada a tarea."],
        "status": "not_started",
        "errors": [],
    }
    exit_code = _run(args, report, output_dir)
    report["exit_code"] = exit_code
    report["finished_utc"] = utc_now_iso()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_sha256sums(output_dir, [p for p in output_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"])
    print(json.dumps({k: report[k] for k in ("run_id", "status", "exit_code", "conclusions", "errors") if k in report}, ensure_ascii=False, indent=2, default=str))
    return exit_code


def _run(args: argparse.Namespace, report: dict[str, Any], output_dir: Path) -> int:
    preflight = check_mimi_local_weights(args.checkpoint_path)
    report["preflight"] = {"ready": preflight.ready, "reason": preflight.reason, "source": preflight.source, "repo": preflight.repo, "filename": preflight.filename}
    if not preflight.ready:
        report["status"] = "blocked_preflight"
        report["errors"].append(preflight.reason)
        return 3
    report["model_file"] = model_file_provenance(preflight.weight_path)
    device = normalize_device(args.device)
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    try:
        model = load_mimi(preflight.weight_path, device, codebooks=8)
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"No se pudo cargar MIMI: {exc}")
        return 1
    facts = model_facts(model)
    model_total = facts["total_codebooks"]
    total = args.reference_codebooks  # K_ref: encode de referencia para el truncado (método B)
    report["model"] = facts
    ks = sorted(set(args.codebooks))
    if not 1 <= total <= model_total:
        report["status"] = "failed"
        report["errors"].append(f"--reference-codebooks fuera de rango [1,{model_total}]: {total}")
        return 1
    if any(k < 1 or k > total for k in ks):
        report["status"] = "failed"
        report["errors"].append(f"K fuera de rango [1,{total}] (K_ref): {ks}")
        return 1

    signal = synthetic_clean_audio(args.duration_seconds, facts["sample_rate"], args.seed)
    write_wav(output_dir / "input.wav", signal, facts["sample_rate"])
    waveform = to_waveform(signal, device)
    frame_size = facts["frame_size"]
    arms: dict[str, Any] = {}
    order_check: dict[str, Any] = {}
    try:
        with torch.inference_mode():
            # --- encode de referencia a K_total, dos veces (determinismo) --------------
            model.set_num_codebooks(total)
            state_full = ensure_stateless(model)
            codes_total = model.encode(waveform)
            synchronize(device)
            ensure_stateless(model)
            codes_total_repeat = model.encode(waveform)
            synchronize(device)
            report["reference_encode"] = {
                **codes_summary(codes_total),
                "reference_codebooks": total,
                "model_total_codebooks": model_total,
                "num_codebooks_active_at_encode": int(model.num_codebooks),
                "streaming_state": state_full,
                "deterministic_repeat": bool(torch.equal(codes_total, codes_total_repeat)),
            }
            np.save(output_dir / "codes_total.npy", codes_total.squeeze(0).detach().cpu().numpy())

            for pass_name, sequence in (("ascending", ks), ("descending", list(reversed(ks)))):
                for k in sequence:
                    arm = _probe_k(model, waveform, codes_total, k, total, device, signal, facts, output_dir, write_files=(pass_name == "ascending"))
                    if pass_name == "ascending":
                        arms[str(k)] = arm
                    else:
                        previous = arms[str(k)]
                        order_check[str(k)] = {
                            "tokens_A_identical_across_orders": previous["A"].get("tokens_sha256") == arm["A"].get("tokens_sha256"),
                            "audio_A_sha256_identical_across_orders": previous["A"].get("audio_sha256_float32") == arm["A"].get("audio_sha256_float32"),
                            "audio_B_sha256_identical_across_orders": previous["B"].get("audio_sha256_float32") == arm["B"].get("audio_sha256_float32"),
                            "audio_A_max_abs_diff_across_orders": _max_abs_diff(previous["A"].get("_audio"), arm["A"].get("_audio")),
                            "audio_B_max_abs_diff_across_orders": _max_abs_diff(previous["B"].get("_audio"), arm["B"].get("_audio")),
                        }
            if args.include_zero_fill_control:
                report["zero_fill_negative_control"] = _zero_fill_control(model, codes_total, ks, total, device, signal, facts, arms, output_dir)
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"Fallo en la sonda: {exc}")
        report["traceback"] = traceback.format_exc(limit=8)
        return 1
    finally:
        try:
            model.set_num_codebooks(total)
            report["final_state"] = {"num_codebooks_active": int(model.num_codebooks), "reference_codebooks": total, "restored_to_reference": int(model.num_codebooks) == total, **ensure_stateless(model)}
        except Exception as exc:  # noqa: BLE001
            report["errors"].append(f"No se pudo restaurar set_num_codebooks({total}): {exc}")

    for arm in arms.values():
        for method in ("A", "B", "Bprime"):
            arm[method].pop("_audio", None)
    report["arms"] = arms
    report["order_independence"] = order_check
    report["conclusions"] = _conclusions(arms, order_check, report, ks, total, model_total)
    all_ok = all(arm[m]["ok"] for arm in arms.values() for m in ("A", "B", "Bprime"))
    report["status"] = "passed" if all_ok and report["final_state"].get("restored_to_reference") else "failed"
    return 0 if report["status"] == "passed" else 1


def _probe_k(model: Any, waveform: Any, codes_total: Any, k: int, total: int, device: str, signal: np.ndarray, facts: dict[str, Any], output_dir: Path, *, write_files: bool) -> dict[str, Any]:
    import torch

    arm: dict[str, Any] = {"K": k}
    # ---- A: set K → encode → decode ------------------------------------------------
    result_a: dict[str, Any] = {"method": "A: set_num_codebooks(K) → encode → decode", "ok": False}
    try:
        model.set_num_codebooks(k)
        result_a["num_codebooks_active_at_encode"] = int(model.num_codebooks)
        result_a["streaming_before_encode"] = ensure_stateless(model)
        t0 = time.perf_counter()
        codes_a = model.encode(waveform)
        synchronize(device)
        result_a["encode_seconds"] = time.perf_counter() - t0
        result_a["streaming_before_decode"] = ensure_stateless(model)
        t0 = time.perf_counter()
        audio_a = to_numpy_audio(model.decode(codes_a))
        synchronize(device)
        result_a["decode_seconds"] = time.perf_counter() - t0
        result_a.update(_describe(codes_a, audio_a, k, signal, facts, frame_size=facts["frame_size"]))
        result_a["tokens_identical_to_prefix_of_total_encode"] = bool(codes_a.shape[1] == k and torch.equal(codes_a, codes_total[:, :k]))
        result_a["_audio"] = audio_a
        if write_files:
            path = output_dir / f"K{k}-A.wav"
            write_wav(path, audio_a, facts["sample_rate"])
            result_a["wav_path"] = str(path)
            result_a["wav_sha256"] = sha256_file(path)
        result_a["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result_a["error"] = f"{type(exc).__name__}: {exc}"
        result_a["traceback"] = traceback.format_exc(limit=4)
    finally:
        model.set_num_codebooks(total)
    arm["A"] = result_a

    # ---- B: truncado físico, modelo a K_total durante decode ------------------------
    result_b: dict[str, Any] = {"method": f"B: encode(K_ref={total}) → codes[:, :K] → decode con n_q=K_ref", "ok": False}
    codes_b = None
    try:
        model.set_num_codebooks(total)
        codes_b = truncate_codebooks(codes_total, k)
        result_b["num_codebooks_active_at_decode"] = int(model.num_codebooks)
        result_b["streaming_before_decode"] = ensure_stateless(model)
        t0 = time.perf_counter()
        audio_b = to_numpy_audio(model.decode(codes_b))
        synchronize(device)
        result_b["decode_seconds"] = time.perf_counter() - t0
        result_b.update(_describe(codes_b, audio_b, k, signal, facts, frame_size=facts["frame_size"]))
        result_b["tokens_identical_to_prefix_of_total_encode"] = True  # por construcción (slicing sin escritura)
        result_b["_audio"] = audio_b
        if write_files:
            path = output_dir / f"K{k}-B.wav"
            write_wav(path, audio_b, facts["sample_rate"])
            result_b["wav_path"] = str(path)
            result_b["wav_sha256"] = sha256_file(path)
        result_b["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result_b["error"] = f"{type(exc).__name__}: {exc}"
        result_b["traceback"] = traceback.format_exc(limit=4)
    arm["B"] = result_b

    # ---- B': truncado físico, set K antes de decode --------------------------------
    result_bp: dict[str, Any] = {"method": f"B': encode(K_ref={total}) → codes[:, :K] → set_num_codebooks(K) → decode", "ok": False}
    try:
        if codes_b is None:
            codes_b = truncate_codebooks(codes_total, k)
        model.set_num_codebooks(k)
        result_bp["num_codebooks_active_at_decode"] = int(model.num_codebooks)
        result_bp["streaming_before_decode"] = ensure_stateless(model)
        t0 = time.perf_counter()
        audio_bp = to_numpy_audio(model.decode(codes_b))
        synchronize(device)
        result_bp["decode_seconds"] = time.perf_counter() - t0
        result_bp.update(_describe(codes_b, audio_bp, k, signal, facts, frame_size=facts["frame_size"]))
        result_bp["_audio"] = audio_bp
        if write_files:
            path = output_dir / f"K{k}-Bprime.wav"
            write_wav(path, audio_bp, facts["sample_rate"])
            result_bp["wav_path"] = str(path)
            result_bp["wav_sha256"] = sha256_file(path)
        result_bp["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result_bp["error"] = f"{type(exc).__name__}: {exc}"
        result_bp["traceback"] = traceback.format_exc(limit=4)
    finally:
        model.set_num_codebooks(total)
    arm["Bprime"] = result_bp

    arm["comparisons"] = {
        "tokens_A_equal_B": bool(result_a.get("tokens_sha256") is not None and result_a.get("tokens_sha256") == result_b.get("tokens_sha256")),
        "audio_A_vs_B_max_abs_diff": _max_abs_diff(result_a.get("_audio"), result_b.get("_audio")),
        "audio_B_vs_Bprime_max_abs_diff": _max_abs_diff(result_b.get("_audio"), result_bp.get("_audio")),
        "audio_A_vs_B_sha256_identical": result_a.get("audio_sha256_float32") == result_b.get("audio_sha256_float32") and result_a.get("audio_sha256_float32") is not None,
        "audio_B_vs_Bprime_sha256_identical": result_b.get("audio_sha256_float32") == result_bp.get("audio_sha256_float32") and result_b.get("audio_sha256_float32") is not None,
        "equivalence_tolerance_max_abs": AUDIO_EQUIVALENCE_TOLERANCE,
    }
    return arm


def _describe(codes: Any, audio: np.ndarray, k: int, signal: np.ndarray, facts: dict[str, Any], *, frame_size: int) -> dict[str, Any]:
    summary = codes_summary(codes)
    gates = reconstruction_gates(signal, audio, facts["sample_rate"], frame_size)
    return {
        "tokens_shape": summary["shape"],
        "tokens_dtype": summary["dtype"],
        "tokens_min_index": summary["min_index"],
        "tokens_max_index": summary["max_index"],
        "frames": summary["frames"],
        "token_count": summary["token_count"],
        "tokens_sha256": summary["sha256"],
        "encoded_duration_seconds": summary["frames"] / facts["frame_rate"],
        "input_duration_seconds": len(signal) / facts["sample_rate"],
        "decoded_duration_seconds": len(audio) / facts["sample_rate"],
        "decoded_samples": int(len(audio)),
        "logical_bits": summary["token_count"] * facts["bits_per_token"],
        "raw_token_rate_bps": raw_token_rate_bps(codebooks=k, frame_rate=facts["frame_rate"], bits_per_token=facts["bits_per_token"]),
        "audio_sha256_float32": sha256_bytes(np.ascontiguousarray(audio, dtype=np.float32).tobytes()),
        "gates": gates["gates"],
        "gates_ok": gates["ok"],
        "diagnostics": gates["diagnostics"],
    }


def _zero_fill_control(model: Any, codes_total: Any, ks: list[int], total: int, device: str, signal: np.ndarray, facts: dict[str, Any], arms: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Control negativo etiquetado: filas K.. a 0 (índice VÁLIDO) frente al truncado físico B."""
    import torch

    control: dict[str, Any] = {"label": "negative_control_not_a_method", "why": "El índice 0 es una entrada válida del codebook; rellenar con ceros suma vectores aprendidos en vez de omitir residuos."}
    model.set_num_codebooks(total)
    for k in ks:
        if k >= total:
            continue
        entry: dict[str, Any] = {}
        try:
            codes_zero = codes_total.clone()
            codes_zero[:, k:] = 0
            ensure_stateless(model)
            audio_zero = to_numpy_audio(model.decode(codes_zero))
            synchronize(device)
            gates = reconstruction_gates(signal, audio_zero, facts["sample_rate"], facts["frame_size"])
            audio_b = arms[str(k)]["B"].get("_audio")
            entry = {
                "tokens_shape": [int(v) for v in codes_zero.shape],
                "fabricated_zero_tokens": int((codes_total[:, k:] != 0).sum().item()),
                "si_sdr_db_vs_input": gates["diagnostics"]["si_sdr_db"],
                "si_sdr_db_vs_input_method_B": arms[str(k)]["B"]["diagnostics"].get("si_sdr_db"),
                "max_abs_diff_vs_method_B": _max_abs_diff(audio_zero, audio_b),
                "differs_from_method_B": (_max_abs_diff(audio_zero, audio_b) or 0.0) > AUDIO_EQUIVALENCE_TOLERANCE,
            }
            path = output_dir / f"K{k}-ZEROFILL-negative-control.wav"
            write_wav(path, audio_zero, facts["sample_rate"])
            entry["wav_path"] = str(path)
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
        control[str(k)] = entry
    return control


def _max_abs_diff(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    if n == 0 or len(a) != len(b):
        return None
    return float(np.max(np.abs(np.asarray(a[:n], dtype=np.float64) - np.asarray(b[:n], dtype=np.float64))))


def _conclusions(arms: dict[str, Any], order_check: dict[str, Any], report: dict[str, Any], ks: list[int], total: int, model_total: int) -> dict[str, Any]:
    def all_arms(pred) -> bool:
        return bool(arms) and all(pred(arm) for arm in arms.values())

    tol = AUDIO_EQUIVALENCE_TOLERANCE
    a_ok = all_arms(lambda a: a["A"]["ok"])
    b_ok = all_arms(lambda a: a["B"]["ok"])
    bp_ok = all_arms(lambda a: a["Bprime"]["ok"])
    prefix = all_arms(lambda a: a["A"].get("tokens_identical_to_prefix_of_total_encode") is True)
    a_eq_b_audio = all_arms(lambda a: (a["comparisons"]["audio_A_vs_B_max_abs_diff"] is not None) and a["comparisons"]["audio_A_vs_B_max_abs_diff"] <= tol)
    b_eq_bp_audio = all_arms(lambda a: (a["comparisons"]["audio_B_vs_Bprime_max_abs_diff"] is not None) and a["comparisons"]["audio_B_vs_Bprime_max_abs_diff"] <= tol)
    same_len = all_arms(lambda a: a["A"].get("decoded_samples") == a["B"].get("decoded_samples") == a["Bprime"].get("decoded_samples"))
    order_ok = bool(order_check) and all(v["tokens_A_identical_across_orders"] and (v["audio_A_max_abs_diff_across_orders"] or 0.0) <= tol and (v["audio_B_max_abs_diff_across_orders"] or 0.0) <= tol for v in order_check.values())
    deterministic = bool(report.get("reference_encode", {}).get("deterministic_repeat"))
    if b_ok and prefix and a_eq_b_audio:
        recommended = "B"
        why = f"Un único encode a K_ref={total} + truncado físico codes[:, :K] reproduce exactamente los tokens del método A y el mismo audio (dentro de tolerancia): permite comparar K={ks} sobre la MISMA cadena de tokens sin re-codificar."
    elif a_ok:
        recommended = "A"
        why = "A y B no resultaron equivalentes en esta versión; usar re-codificación por K (método A) hasta entender la discrepancia."
    else:
        recommended = "ninguno"
        why = "Algún método falló; ver errores por brazo."
    return {
        "set_num_codebooks_affects": "solo encode (rvq_rest.n_q); decode deriva K de codes.shape[1]" if b_eq_bp_audio else "también decode (B ≠ B'): revisar fuente instalada",
        "decode_derives_K_from_tensor_shape": b_ok,
        "n_q_must_change_before_decode": not b_ok,
        "reduction_requires_reencode": not (b_ok and prefix and a_eq_b_audio),
        "codebooks_are_hierarchical_residual": prefix,
        "tokens_A_identical_to_prefix_for_all_K": prefix,
        "audio_A_equivalent_to_B_for_all_K": a_eq_b_audio,
        "audio_B_equivalent_to_Bprime_for_all_K": b_eq_bp_audio,
        "same_decoded_length_across_methods": same_len,
        "order_independent": order_ok,
        "reference_encode_deterministic": deterministic,
        "all_methods_ok": a_ok and b_ok and bp_ok,
        "valid_comparisons_K": ks,
        "reference_codebooks": total,
        "model_total_codebooks": model_total,
        "hierarchy_verified_up_to_codebooks": total if prefix else None,
        "recommended_method_for_phase1": recommended,
        "recommendation_reason": why,
        "not_semantic_evidence": "Esta sonda valida el mecanismo de reducción de codebooks; no demuestra comunicación semántica orientada a tarea.",
    }


if __name__ == "__main__":
    raise SystemExit(main())
