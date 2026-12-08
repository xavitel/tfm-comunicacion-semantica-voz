"""Fase 1 · Evaluación (entorno auxiliar, sin torch): puertas del receptor y campaña completa.

``--mode gates``   : audio original de **validación** → ASR (3 repeticiones) → clasificador. Calcula la
                     puerta 2 (≥ 75 % con voto mayoritario; inestable ⇒ incorrecto) y la combina con la
                     puerta 1 del informe del receptor. Nunca toca las muestras selladas de evaluación.
``--mode campaign``: 100 audios × 8 condiciones × 3 repeticiones ASR. WER/CER (mediana y rango por
                     audio; media, mediana, desviación e IC bootstrap 95 % remuestreando por audio),
                     diferencia emparejada frente a ``original``, accuracy y macro-F1 de intención, por
                     clase, matrices de confusión, predicciones inestables/vacías, tabla larga, resúmenes,
                     figuras tasa–resultado, ejemplos, galería auditiva y SUMMARY.md. La fila
                     «texto de referencia → clasificador» sobre las muestras selladas se calcula aquí, al
                     final, solo como techo diagnóstico.

Terminología: la tasa MIMI es la **tasa teórica bruta de tokens**; la de Opus es el **payload medido**.
No son directamente comparables como bitrate de transporte y las figuras lo etiquetan así.
"""

from __future__ import annotations

import argparse
import json
import shutil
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

# Paleta validada (dataviz): MIMI = azul (slot 1), Opus = naranja (slot 2), referencia = gris de texto secundario.
COLORS = {"mimi": "#2a78d6", "opus": "#eb6834", "reference": "#52514e", "grid": "#e6e5e1", "text": "#0b0b0b", "text2": "#52514e", "surface": "#fcfcfb"}
CHANCE_LEVEL = 1.0 / len(p1.MINDS14_INTENTS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--mode", choices=("gates", "campaign"), required=True)
    parser.add_argument("--asr", action="append", default=None, help="JSONL de resultados ASR (repetible). Por defecto asr/validation_original.jsonl o asr/campaign.jsonl")
    parser.add_argument("--gate2-threshold", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--no-gallery", dest="gallery", action="store_false", default=True)
    parser.add_argument("--no-figures", dest="figures", action="store_false", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _utf8_stdout()
    run_dir = Path(args.run_dir).resolve()
    started = time.perf_counter()
    try:
        context = load_context(run_dir, args)
        if args.mode == "gates":
            code = run_gates(run_dir, args, context)
        else:
            code = run_campaign(run_dir, args, context)
    except Exception as exc:  # noqa: BLE001
        payload = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=8)}
        p1.write_json(run_dir / ("receiver" if args.mode == "gates" else "eval") / f"evaluate_{args.mode}_error.json", payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"mode": args.mode, "exit_code": code, "elapsed_seconds": time.perf_counter() - started}, indent=2))
    return code


# --------------------------------------------------------------------------- #
# Carga
# --------------------------------------------------------------------------- #
def load_context(run_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    import joblib

    manifest = {r["sample_id"]: r for r in p1.read_jsonl(run_dir / "corpus" / "corpus_manifest.jsonl")}
    receiver_report = json.loads((run_dir / "receiver" / "receiver_report.json").read_text(encoding="utf-8"))
    model_path = run_dir / "receiver" / "model.joblib"
    model = joblib.load(model_path)
    model_sha = p1.sha256_file(model_path)
    if model_sha != receiver_report.get("model_sha256"):
        raise RuntimeError("El modelo del receptor no coincide con el hash de su informe")
    asr_files = args.asr or ([("asr/validation_original.jsonl" if args.mode == "gates" else "asr/campaign.jsonl")])
    asr_rows: list[dict[str, Any]] = []
    for path in asr_files:
        full = Path(path) if Path(path).is_absolute() else run_dir / path
        asr_rows += p1.read_jsonl(full)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in asr_rows:
        grouped[(row["sample_id"], row["condition"])].append(row)
    for key in grouped:
        grouped[key].sort(key=lambda r: int(r["rep"]))
    return {"manifest": manifest, "receiver_report": receiver_report, "model": model, "model_sha256": model_sha, "asr": grouped, "asr_files": asr_files, "labels": list(p1.MINDS14_INTENTS)}


def load_variant_state(run_dir: Path, sample_id: str) -> dict[str, Any] | None:
    path = run_dir / "variants" / sample_id / "state.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def signal_metrics(state: dict[str, Any] | None, condition: str) -> dict[str, Any]:
    out: dict[str, Any] = {"si_sdr_db_diagnostic": None, "encode_seconds": None, "decode_seconds": None, "rtf_file_level": None, "payload_bps_measured": None, "payload_bytes_total": None}
    if not state:
        return out
    entry = state.get("files", {}).get(condition, {})
    out["si_sdr_db_diagnostic"] = entry.get("si_sdr_db_diagnostic")
    if condition in p1.MIMI_CODEBOOKS:
        per_k = state.get("mimi", {}).get("per_k", {}).get(condition, {})
        out.update({"encode_seconds": state.get("mimi", {}).get("encode_seconds"), "decode_seconds": per_k.get("decode_seconds"), "rtf_file_level": per_k.get("rtf_file_level_encode8_plus_decode")})
    elif condition in p1.OPUS_BITRATES:
        opus = state.get("opus", {}).get(condition, {})
        out.update({"encode_seconds": opus.get("encode_seconds"), "decode_seconds": opus.get("decode_seconds"), "rtf_file_level": opus.get("rtf_file_level"), "payload_bps_measured": opus.get("payload_bps_measured"), "payload_bytes_total": opus.get("payload_bytes_total")})
    return out


# --------------------------------------------------------------------------- #
# Núcleo: por (audio, condición)
# --------------------------------------------------------------------------- #
def evaluate_pairs(pairs: list[tuple[str, str]], context: dict[str, Any], run_dir: Path, reps_expected: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Devuelve (filas largas por repetición, filas por audio×condición)."""
    manifest, model, grouped = context["manifest"], context["model"], context["asr"]
    long_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    # Predicción por lotes para MInDS-14
    texts_to_predict: list[str] = []
    index: list[tuple[int, int]] = []
    prepared: list[dict[str, Any]] = []
    for pair_index, (sample_id, condition) in enumerate(pairs):
        row = manifest[sample_id]
        reps = grouped.get((sample_id, condition), [])
        texts = [(r.get("text") or "") for r in reps]
        norm = [p1.normalize_text(t) for t in texts]
        prepared.append({"row": row, "condition": condition, "reps": reps, "texts": texts, "norm": norm})
        if row["dataset"] == "minds14":
            for rep_index, text in enumerate(norm):
                texts_to_predict.append(text)
                index.append((pair_index, rep_index))
    predictions: dict[tuple[int, int], str] = {}
    if texts_to_predict:
        preds = list(model.predict(texts_to_predict))
        predictions = {key: str(pred) for key, pred in zip(index, preds)}

    for pair_index, item in enumerate(prepared):
        row, condition, reps, texts, norm = item["row"], item["condition"], item["reps"], item["texts"], item["norm"]
        info = p1.condition_rate_info(condition)
        state = load_variant_state(run_dir, row["sample_id"]) if row["role"] == "eval" else None
        signal = signal_metrics(state, condition)
        reference = row["reference_text_normalized"]
        metrics = [p1.wer_cer(reference, h) for h in norm]
        preds = [predictions.get((pair_index, i)) for i in range(len(norm))] if row["dataset"] == "minds14" else [None] * len(norm)
        for i, (rep, text, hyp, m) in enumerate(zip(reps, texts, norm, metrics)):
            long_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "dataset": row["dataset"],
                    "role": row["role"],
                    "condition": condition,
                    "family": info["family"],
                    "nominal_bps": info["nominal_bps"],
                    "rate_kind": info["rate_kind"],
                    "payload_bps_measured": signal["payload_bps_measured"],
                    "rep": int(rep.get("rep", i + 1)),
                    "text_raw": text,
                    "text_normalized": hyp,
                    "reference_normalized": reference,
                    "reference_kind": row["reference_kind"],
                    **{k: m[k] for k in ("wer", "cer", "word_errors", "char_errors", "reference_words", "hypothesis_words", "hyp_ref_word_ratio", "empty_hypothesis")},
                    "intent_truth": row.get("intent"),
                    "intent_pred_rep": (p1.EMPTY_LABEL if not hyp else preds[i]) if row["dataset"] == "minds14" else None,
                    "asr_seconds": rep.get("seconds"),
                    "avg_logprob_mean": rep.get("avg_logprob_mean"),
                    "no_speech_prob_mean": rep.get("no_speech_prob_mean"),
                    "compression_ratio_mean": rep.get("compression_ratio_mean"),
                    "asr_error": rep.get("error"),
                    "duration_seconds": row["duration_seconds"],
                    "gender": row.get("gender"),
                }
            )
        wers = [m["wer"] for m in metrics]
        cers = [m["cer"] for m in metrics]
        pair: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "dataset": row["dataset"],
            "role": row["role"],
            "condition": condition,
            "family": info["family"],
            "nominal_bps": info["nominal_bps"],
            "rate_kind": info["rate_kind"],
            "n_reps": len(reps),
            "reps_complete": len(reps) == reps_expected and all(r.get("text") is not None for r in reps),
            "wer_median": float(np.median(wers)) if wers else None,
            "wer_min": min(wers) if wers else None,
            "wer_max": max(wers) if wers else None,
            "cer_median": float(np.median(cers)) if cers else None,
            "cer_min": min(cers) if cers else None,
            "cer_max": max(cers) if cers else None,
            "hyp_ref_word_ratio_median": float(np.median([m["hyp_ref_word_ratio"] for m in metrics])) if metrics else None,
            "identical_asr_outputs": len(set(norm)) == 1 if norm else None,
            "n_empty": sum(1 for h in norm if not h),
            "texts_normalized": norm,
            "reference_normalized": reference,
            "duration_seconds": row["duration_seconds"],
            "gender": row.get("gender"),
            **signal,
        }
        if row["dataset"] == "minds14":
            outcome = p1.intent_outcome([p or "" for p in preds], norm, row["intent"])
            pair.update({"intent_truth": outcome["truth"], "intent_pred": outcome["prediction"], "intent_preds": outcome["predictions"], "intent_correct": outcome["correct"], "intent_unstable": outcome["unstable"], "intent_unanimous": outcome["unanimous"]})
        else:
            pair.update({"intent_truth": None, "intent_pred": None, "intent_preds": None, "intent_correct": None, "intent_unstable": None, "intent_unanimous": None})
        pair_rows.append(pair)
    return long_rows, pair_rows


# --------------------------------------------------------------------------- #
# Modo puertas
# --------------------------------------------------------------------------- #
def run_gates(run_dir: Path, args: argparse.Namespace, context: dict[str, Any]) -> int:
    import pandas as pd

    manifest = context["manifest"]
    validation_ids = sorted(sid for sid, r in manifest.items() if r["role"] == "validation" and r["dataset"] == "minds14")
    pairs = [(sid, "original") for sid in validation_ids]
    long_rows, pair_rows = evaluate_pairs(pairs, context, run_dir, args.reps)
    labels = context["labels"]
    y_true = [p["intent_truth"] for p in pair_rows]
    y_pred = [p["intent_pred"] for p in pair_rows]
    correct = [1.0 if p["intent_correct"] else 0.0 for p in pair_rows]
    accuracy = float(np.mean(correct)) if correct else None
    gate2 = p1.gate_result("gate2_validation_original_audio_asr_to_classifier", accuracy, args.gate2_threshold, "Accuracy de intención sobre audio original canónico de validación → ASR (3 rep., voto mayoritario; inestable ⇒ incorrecto) → clasificador")
    gate1 = context["receiver_report"]["gates"]["gate1"]
    matrix, rows, cols = p1.confusion_matrix(y_true, y_pred, labels)
    out_dir = run_dir / "receiver"
    pd.DataFrame(long_rows).to_csv(out_dir / "validation_asr_long.csv", index=False)
    pd.DataFrame([{k: v for k, v in p.items() if k not in ("texts_normalized", "intent_preds")} for p in pair_rows]).to_csv(out_dir / "validation_asr_per_sample.csv", index=False)
    np.savetxt(out_dir / "confusion_validation_asr.csv", matrix, fmt="%d", delimiter=",", header="rows=truth:" + "|".join(rows) + " cols=pred:" + "|".join(cols), comments="# ")
    report = {
        "kind": "phase1-receiver-gates",
        "created_utc": p1.utc_now_iso(),
        "asr_files": context["asr_files"],
        "model_sha256": context["model_sha256"],
        "validation_samples": len(pair_rows),
        "reps_complete_all": all(p["reps_complete"] for p in pair_rows),
        "gate1": gate1,
        "gate2": gate2,
        "both_passed": bool(gate1["passed"] and gate2["passed"]),
        "gate2_details": {
            "accuracy": accuracy,
            "accuracy_bootstrap_ci95": p1.bootstrap_ci(correct, seed=args.seed, n_boot=args.n_boot),
            "macro_f1": p1.macro_f1(y_true, y_pred, labels),
            "per_class": p1.per_class_accuracy(y_true, y_pred, labels),
            "unstable": sum(1 for p in pair_rows if p["intent_unstable"]),
            "empty_any": sum(1 for p in pair_rows if p["n_empty"]),
            "identical_asr_outputs": sum(1 for p in pair_rows if p["identical_asr_outputs"]),
            "wer_vs_dataset_text_median_mean": float(np.mean([p["wer_median"] for p in pair_rows])) if pair_rows else None,
            "wer_note": "WER frente al texto del dataset (Google ASR 1-best según el artículo de MInDS-14): auxiliar, no verdad terreno humana",
            "confusion_rows_truth": rows,
            "confusion_cols_pred": cols,
            "confusion": matrix.tolist(),
        },
        "interpretation": (
            "Ambas puertas superadas: el receptor ASR+clasificador es utilizable para comparar condiciones."
            if gate1["passed"] and gate2["passed"]
            else "La puerta 1 falla: el clasificador no es suficientemente válido; no debe usarse para afirmar conservación semántica."
            if not gate1["passed"]
            else "La puerta 1 pasa pero la 2 falla: limitación del receptor ASR+clasificador; los artefactos descriptivos pueden completarse, pero las diferencias entre códecs no son evidencia semántica sólida."
        ),
        "status": "passed" if gate1["passed"] and gate2["passed"] else "gate_failed",
    }
    p1.write_json(out_dir / "gates_report.json", report)
    print(json.dumps({"gate1": gate1, "gate2": gate2, "both_passed": report["both_passed"], "macro_f1": report["gate2_details"]["macro_f1"], "unstable": report["gate2_details"]["unstable"]}, ensure_ascii=False, indent=2))
    return 0 if report["both_passed"] else 4


# --------------------------------------------------------------------------- #
# Modo campaña
# --------------------------------------------------------------------------- #
def run_campaign(run_dir: Path, args: argparse.Namespace, context: dict[str, Any]) -> int:
    import pandas as pd

    manifest, labels = context["manifest"], context["labels"]
    eval_ids = sorted(sid for sid, r in manifest.items() if r["role"] == "eval")
    pairs = [(sid, cond) for sid in eval_ids for cond in p1.CONDITIONS]
    long_rows, pair_rows = evaluate_pairs(pairs, context, run_dir, args.reps)
    out_dir = run_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_dir / "long_table.csv", index=False)
    try:
        long_df.to_parquet(out_dir / "long_table.parquet", index=False)
    except Exception as exc:  # noqa: BLE001
        (out_dir / "long_table.parquet.error.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
    pair_df = pd.DataFrame([{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in p.items()} for p in pair_rows])
    pair_df.to_csv(out_dir / "per_sample_condition.csv", index=False)

    by_ds_cond: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in pair_rows:
        by_ds_cond[(p["dataset"], p["condition"])].append(p)
    for key in by_ds_cond:
        by_ds_cond[key].sort(key=lambda p: p["sample_id"])

    aggregates: dict[str, Any] = {"fleurs": {}, "minds14": {}}
    # ---- FLEURS: WER/CER
    fleurs_conditions = {}
    if any(k[0] == "fleurs" for k in by_ds_cond):
        original = by_ds_cond[("fleurs", "original")]
        n = len(original)
        idx = p1.bootstrap_indices(n, args.n_boot, args.seed) if n else None
        for condition in p1.CONDITIONS:
            items = by_ds_cond.get(("fleurs", condition), [])
            if len(items) != n:
                continue
            wer = np.array([p["wer_median"] for p in items], dtype=float)
            cer = np.array([p["cer_median"] for p in items], dtype=float)
            wer_o = np.array([p["wer_median"] for p in original], dtype=float)
            cer_o = np.array([p["cer_median"] for p in original], dtype=float)
            entry = {
                **p1.condition_rate_info(condition),
                "n": n,
                "wer": {**p1.summarize_distribution(wer), "mean_ci95": p1.bootstrap_ci(wer, indices=idx), "median_ci95": p1.bootstrap_ci(wer, statistic=np.median, indices=idx)},
                "wer_clipped_at_1": {**p1.summarize_distribution(np.minimum(wer, 1.0)), "mean_ci95": p1.bootstrap_ci(np.minimum(wer, 1.0), indices=idx), "note": "WER acotado a 1 por audio (las alucinaciones del ASR generan inserciones con WER > 1); métrica secundaria"},
                "cer": {**p1.summarize_distribution(cer), "mean_ci95": p1.bootstrap_ci(cer, indices=idx), "median_ci95": p1.bootstrap_ci(cer, statistic=np.median, indices=idx)},
                "wer_paired_delta_vs_original": p1.paired_difference_ci(wer, wer_o, indices=idx),
                "cer_paired_delta_vs_original": p1.paired_difference_ci(cer, cer_o, indices=idx),
                "fraction_wer_ge_1": float(np.mean(wer >= 1.0)),
                "fraction_identical_asr_outputs": float(np.mean([bool(p["identical_asr_outputs"]) for p in items])),
                "wer_rep_range_mean": float(np.mean([p["wer_max"] - p["wer_min"] for p in items])),
                "n_empty_transcripts": int(sum(p["n_empty"] for p in items)),
                "reps_complete_all": all(p["reps_complete"] for p in items),
                "payload_bps_measured_mean": _mean([p["payload_bps_measured"] for p in items]),
                "si_sdr_db_diagnostic_mean": _mean([p["si_sdr_db_diagnostic"] for p in items]),
                "encode_seconds_mean": _mean([p["encode_seconds"] for p in items]),
                "decode_seconds_mean": _mean([p["decode_seconds"] for p in items]),
                "rtf_file_level_mean": _mean([p["rtf_file_level"] for p in items]),
                "by_gender": {g: {"n": int(sum(1 for p in items if p["gender"] == g)), "wer_mean": _mean([p["wer_median"] for p in items if p["gender"] == g])} for g in ("female", "male")},
            }
            fleurs_conditions[condition] = entry
        aggregates["fleurs"] = {"n": n, "conditions": fleurs_conditions, "metric_note": "WER/CER frente a la transcripción humana normalizada de FLEURS; valor por audio = mediana de 3 repeticiones ASR; IC bootstrap remuestreando audios (2000)."}

    # ---- MInDS-14: intención
    minds_conditions = {}
    ceiling = None
    if any(k[0] == "minds14" for k in by_ds_cond):
        original = by_ds_cond[("minds14", "original")]
        n = len(original)
        idx = p1.bootstrap_indices(n, args.n_boot, args.seed) if n else None
        correct_o = [bool(p["intent_correct"]) for p in original]
        for condition in p1.CONDITIONS:
            items = by_ds_cond.get(("minds14", condition), [])
            if len(items) != n:
                continue
            y_true = [p["intent_truth"] for p in items]
            y_pred = [p["intent_pred"] for p in items]
            correct = [1.0 if p["intent_correct"] else 0.0 for p in items]
            matrix, rows, cols = p1.confusion_matrix(y_true, y_pred, labels)
            np.savetxt(out_dir / f"confusion_minds14_{condition}.csv", matrix, fmt="%d", delimiter=",", header="rows=truth:" + "|".join(rows) + " cols=pred:" + "|".join(cols), comments="# ")
            wer = np.array([p["wer_median"] for p in items], dtype=float)
            entry = {
                **p1.condition_rate_info(condition),
                "n": n,
                "intent_accuracy": float(np.mean(correct)),
                "intent_accuracy_ci95": p1.bootstrap_ci(correct, indices=idx),
                "intent_accuracy_paired_delta_vs_original": p1.paired_difference_ci(correct, [1.0 if c else 0.0 for c in correct_o], indices=idx),
                "macro_f1": p1.macro_f1(y_true, y_pred, labels),
                "macro_f1_ci95": p1.bootstrap_macro_f1(y_true, y_pred, labels, n_boot=args.n_boot, seed=args.seed),
                "per_class_accuracy": p1.per_class_accuracy(y_true, y_pred, labels),
                "paired_change_vs_original": p1.paired_change_counts([bool(c) for c in correct], correct_o),
                "unstable": {"count": int(sum(1 for p in items if p["intent_unstable"])), "percent": 100.0 * float(np.mean([bool(p["intent_unstable"]) for p in items]))},
                "unanimous_percent": 100.0 * float(np.mean([bool(p["intent_unanimous"]) for p in items])),
                "empty_transcripts": {"pairs_with_any_empty": int(sum(1 for p in items if p["n_empty"])), "total_empty_reps": int(sum(p["n_empty"] for p in items))},
                "fraction_identical_asr_outputs": float(np.mean([bool(p["identical_asr_outputs"]) for p in items])),
                "wer_vs_dataset_text": {**p1.summarize_distribution(wer), "mean_ci95": p1.bootstrap_ci(wer, indices=idx), "note": "auxiliar: referencia = texto del dataset (Google ASR 1-best), no verdad terreno humana"},
                "reps_complete_all": all(p["reps_complete"] for p in items),
                "payload_bps_measured_mean": _mean([p["payload_bps_measured"] for p in items]),
                "si_sdr_db_diagnostic_mean": _mean([p["si_sdr_db_diagnostic"] for p in items]),
                "encode_seconds_mean": _mean([p["encode_seconds"] for p in items]),
                "decode_seconds_mean": _mean([p["decode_seconds"] for p in items]),
                "rtf_file_level_mean": _mean([p["rtf_file_level"] for p in items]),
                "confusion": {"rows_truth": rows, "cols_pred": cols, "matrix": matrix.tolist()},
            }
            minds_conditions[condition] = entry
        # Techo diagnóstico: texto de referencia del dataset → clasificador, sobre las muestras selladas (solo al final)
        refs = [manifest[p["sample_id"]]["reference_text_normalized"] for p in original]
        truths = [p["intent_truth"] for p in original]
        ref_pred = [str(x) for x in context["model"].predict(refs)] if refs else []
        ceiling = {
            "label": "techo diagnóstico: texto de referencia del dataset → clasificador (muestras selladas, calculado únicamente al final)",
            "n": n,
            "accuracy": float(np.mean([a == b for a, b in zip(ref_pred, truths)])) if refs else None,
            "accuracy_ci95": p1.bootstrap_ci([1.0 if a == b else 0.0 for a, b in zip(ref_pred, truths)], indices=idx) if refs else None,
            "macro_f1": p1.macro_f1(truths, ref_pred, labels) if refs else None,
            "chance_level": CHANCE_LEVEL,
        }
        aggregates["minds14"] = {"n": n, "conditions": minds_conditions, "ceiling_reference_text": ceiling, "chance_level": CHANCE_LEVEL, "metric_note": "Accuracy con voto mayoritario de 3 repeticiones ASR (inestable o vacío ⇒ incorrecto); IC bootstrap remuestreando audios (2000), nunca las repeticiones."}

    # ---- Tablas CSV de agregados
    _write_condition_csv(out_dir / "aggregates_fleurs.csv", fleurs_conditions, kind="fleurs")
    _write_condition_csv(out_dir / "aggregates_minds14.csv", minds_conditions, kind="minds14")
    if minds_conditions:
        pd.DataFrame([{"condition": c, **{label: (v["per_class_accuracy"][label]["accuracy"]) for label in labels}} for c, v in minds_conditions.items()]).to_csv(out_dir / "per_class_accuracy_minds14.csv", index=False)
        pd.DataFrame([{"condition": c, **v["paired_change_vs_original"]} for c, v in minds_conditions.items()]).to_csv(out_dir / "paired_changes_minds14.csv", index=False)

    rate_rows = []
    for condition in p1.CONDITIONS:
        info = p1.condition_rate_info(condition)
        measured = [p["payload_bps_measured"] for p in pair_rows if p["condition"] == condition and p["payload_bps_measured"] is not None]
        rate_rows.append({**{k: v for k, v in info.items() if k != "label"}, "label": info["label"], "payload_bps_measured_mean": _mean(measured), "comparable_as_transport_bitrate": info["family"] == "opus"})
    pd.DataFrame(rate_rows).to_csv(out_dir / "rate_table.csv", index=False)

    examples = build_examples(pair_rows, manifest)
    p1.write_json(out_dir / "examples.json", examples)
    (out_dir / "examples.md").write_text(render_examples_md(examples), encoding="utf-8")

    gates = json.loads((run_dir / "receiver" / "gates_report.json").read_text(encoding="utf-8")) if (run_dir / "receiver" / "gates_report.json").is_file() else None
    summary = {
        "kind": "phase1-campaign-summary",
        "title": p1.PHASE_TITLE,
        "scope_note": p1.PHASE_SCOPE_NOTE,
        "created_utc": p1.utc_now_iso(),
        "asr_files": context["asr_files"],
        "model_sha256": context["model_sha256"],
        "counts": {"eval_samples": len(eval_ids), "fleurs": aggregates["fleurs"].get("n", 0), "minds14": aggregates["minds14"].get("n", 0), "pairs": len(pair_rows), "pairs_reps_complete": sum(1 for p in pair_rows if p["reps_complete"]), "long_rows": len(long_rows)},
        "gates": {"gate1": gates["gate1"], "gate2": gates["gate2"], "both_passed": gates["both_passed"]} if gates else None,
        "aggregates": aggregates,
        "rate_table": rate_rows,
        "bootstrap": {"n_boot": args.n_boot, "seed": args.seed, "unit": "audio original (no las repeticiones ASR)"},
        "text_normalization": p1.TEXT_NORMALIZATION_SPEC,
        "figures": [],
        "status": "complete" if all(p["reps_complete"] for p in pair_rows) else "partial",
    }
    if args.figures:
        try:
            summary["figures"] = make_figures(out_dir, aggregates, pair_rows, labels)
        except Exception as exc:  # noqa: BLE001
            summary["figures_error"] = f"{type(exc).__name__}: {exc}"
    if args.gallery:
        try:
            summary["gallery"] = build_gallery(run_dir, pair_rows, manifest, examples)
        except Exception as exc:  # noqa: BLE001
            summary["gallery_error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
    p1.write_json(out_dir / "summary.json", summary)
    (out_dir / "SUMMARY.md").write_text(render_summary_md(summary), encoding="utf-8")
    print(json.dumps({"status": summary["status"], "counts": summary["counts"], "gates": summary["gates"], "figures": summary["figures"], "gallery_error": summary.get("gallery_error"), "figures_error": summary.get("figures_error")}, ensure_ascii=False, indent=2, default=str))
    return 0 if summary["status"] == "complete" else 1


def _mean(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _write_condition_csv(path: Path, conditions: dict[str, Any], *, kind: str) -> None:
    import pandas as pd

    rows = []
    for condition, e in conditions.items():
        base = {"condition": condition, "family": e["family"], "nominal_bps": e["nominal_bps"], "rate_kind": e["rate_kind"], "payload_bps_measured_mean": e.get("payload_bps_measured_mean"), "n": e["n"], "si_sdr_db_diagnostic_mean": e.get("si_sdr_db_diagnostic_mean"), "rtf_file_level_mean": e.get("rtf_file_level_mean")}
        if kind == "fleurs":
            base.update({"wer_mean": e["wer"]["mean"], "wer_ci_low": e["wer"]["mean_ci95"]["ci_low"], "wer_ci_high": e["wer"]["mean_ci95"]["ci_high"], "wer_median": e["wer"]["median"], "wer_std": e["wer"]["std"], "wer_clipped_mean": e["wer_clipped_at_1"]["mean"], "wer_clipped_ci_low": e["wer_clipped_at_1"]["mean_ci95"]["ci_low"], "wer_clipped_ci_high": e["wer_clipped_at_1"]["mean_ci95"]["ci_high"], "wer_delta_vs_original": e["wer_paired_delta_vs_original"]["estimate"], "wer_delta_ci_low": e["wer_paired_delta_vs_original"]["ci_low"], "wer_delta_ci_high": e["wer_paired_delta_vs_original"]["ci_high"], "cer_mean": e["cer"]["mean"], "cer_ci_low": e["cer"]["mean_ci95"]["ci_low"], "cer_ci_high": e["cer"]["mean_ci95"]["ci_high"], "cer_median": e["cer"]["median"], "cer_std": e["cer"]["std"], "fraction_wer_ge_1": e["fraction_wer_ge_1"], "fraction_identical_asr_outputs": e["fraction_identical_asr_outputs"]})
        else:
            base.update({"intent_accuracy": e["intent_accuracy"], "acc_ci_low": e["intent_accuracy_ci95"]["ci_low"], "acc_ci_high": e["intent_accuracy_ci95"]["ci_high"], "acc_delta_vs_original": e["intent_accuracy_paired_delta_vs_original"]["estimate"], "acc_delta_ci_low": e["intent_accuracy_paired_delta_vs_original"]["ci_low"], "acc_delta_ci_high": e["intent_accuracy_paired_delta_vs_original"]["ci_high"], "macro_f1": e["macro_f1"], "f1_ci_low": e["macro_f1_ci95"]["ci_low"], "f1_ci_high": e["macro_f1_ci95"]["ci_high"], "unstable_count": e["unstable"]["count"], "unstable_percent": e["unstable"]["percent"], "empty_pairs": e["empty_transcripts"]["pairs_with_any_empty"], "fraction_identical_asr_outputs": e["fraction_identical_asr_outputs"], "wer_vs_dataset_text_mean": e["wer_vs_dataset_text"]["mean"]})
        rows.append(base)
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# Ejemplos y galería
# --------------------------------------------------------------------------- #
def build_examples(pair_rows: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    by_sample: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for p in pair_rows:
        by_sample[p["sample_id"]][p["condition"]] = p
    fleurs = [sid for sid in by_sample if manifest[sid]["dataset"] == "fleurs"]
    minds = [sid for sid in by_sample if manifest[sid]["dataset"] == "minds14"]
    examples: dict[str, Any] = {}

    def wer_of(sid: str, cond: str) -> float:
        value = by_sample[sid].get(cond, {}).get("wer_median")
        return float(value) if value is not None else float("nan")

    if fleurs:
        k8 = np.array([wer_of(s, "mimi_k8") for s in fleurs])
        median = float(np.nanmedian(k8))
        representative = fleurs[int(np.nanargmin(np.abs(k8 - median)))]
        degraded = fleurs[int(np.nanargmax([wer_of(s, "mimi_k1") for s in fleurs]))]
        examples["fleurs_representative"] = _example_entry(representative, by_sample, manifest, "Audio FLEURS cuyo WER en MIMI K=8 es el más cercano a la mediana: escuchar cómo cambia la inteligibilidad de K=1 a K=8 y frente a Opus.")
        examples["clearly_degraded"] = _example_entry(degraded, by_sample, manifest, "Audio FLEURS con el WER más alto en MIMI K=1: caso claramente degradado.")
        per_condition_worst = {}
        for cond in p1.CONDITIONS:
            worst = max(fleurs, key=lambda s: wer_of(s, cond))
            per_condition_worst[cond] = {"sample_id": worst, "wer_median": wer_of(worst, cond), "reference": by_sample[worst][cond]["reference_normalized"], "hypothesis_rep1": (by_sample[worst][cond]["texts_normalized"] or [""])[0]}
        examples["fleurs_worst_per_condition"] = per_condition_worst
    if minds:
        def correct(sid: str, cond: str) -> bool:
            return bool(by_sample[sid].get(cond, {}).get("intent_correct"))

        preserved = [s for s in minds if all(correct(s, c) for c in p1.CONDITIONS)]
        if not preserved:
            preserved = sorted(minds, key=lambda s: -sum(correct(s, c) for c in p1.CONDITIONS))[:1]
        flips = [s for s in minds if correct(s, "original") and correct(s, "mimi_k8") and correct(s, "mimi_k4") and not correct(s, "mimi_k2")]
        if not flips:
            flips = [s for s in minds if correct(s, "original") and correct(s, "mimi_k8") and not correct(s, "mimi_k1")]
        if not flips:
            flips = [s for s in minds if correct(s, "original") and any(not correct(s, c) for c in p1.CONDITIONS if c != "original")]
        examples["minds_preserved"] = _example_entry(preserved[0], by_sample, manifest, "Audio MInDS-14 cuya intención se reconoce correctamente en todas las condiciones (o en el mayor número posible).") if preserved else None
        examples["minds_intent_changes"] = _example_entry(flips[0], by_sample, manifest, "Audio MInDS-14 cuya intención se reconoce en original y K=8 pero cambia en códecs más agresivos.") if flips else None
    return examples


def _example_entry(sample_id: str, by_sample: dict[str, dict[str, dict[str, Any]]], manifest: dict[str, Any], what_to_listen: str) -> dict[str, Any]:
    row = manifest[sample_id]
    conditions = {}
    for cond in p1.CONDITIONS:
        p = by_sample[sample_id].get(cond)
        if not p:
            continue
        conditions[cond] = {"wer_median": p["wer_median"], "cer_median": p["cer_median"], "hypothesis_rep1": (p["texts_normalized"] or [""])[0], "intent_pred": p.get("intent_pred"), "intent_correct": p.get("intent_correct"), "intent_unstable": p.get("intent_unstable"), "nominal_bps": p["nominal_bps"], "payload_bps_measured": p.get("payload_bps_measured")}
    return {"sample_id": sample_id, "dataset": row["dataset"], "what_to_listen": what_to_listen, "reference_normalized": row["reference_text_normalized"], "reference_kind": row["reference_kind"], "intent_truth": row.get("intent"), "duration_seconds": row["duration_seconds"], "conditions": conditions}


def render_examples_md(examples: dict[str, Any]) -> str:
    lines = ["# Ejemplos representativos y fallos claros", ""]
    for key, ex in examples.items():
        if key == "fleurs_worst_per_condition":
            lines += ["## Peor WER por condición (FLEURS)", "", "| Condición | Audio | WER (mediana) | Referencia | Hipótesis (rep. 1) |", "|---|---|---|---|---|"]
            for cond, v in ex.items():
                lines.append(f"| {cond} | {v['sample_id']} | {v['wer_median']:.3f} | {v['reference'][:90]} | {v['hypothesis_rep1'][:90]} |")
            lines.append("")
            continue
        if not ex:
            lines += [f"## {key}", "", "Sin ejemplo disponible.", ""]
            continue
        lines += [f"## {key} · `{ex['sample_id']}`", "", ex["what_to_listen"], "", f"- Referencia ({ex['reference_kind']}): {ex['reference_normalized']}"]
        if ex.get("intent_truth"):
            lines.append(f"- Intención de referencia: **{ex['intent_truth']}**")
        lines += ["", "| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |", "|---|---|---|---|---|---|"]
        for cond, v in ex["conditions"].items():
            lines.append(f"| {cond} | {v['nominal_bps'] if v['nominal_bps'] is not None else '—'} | {v['wer_median']:.3f} | {v.get('intent_pred') or '—'} | {v.get('intent_correct') if v.get('intent_correct') is not None else '—'} | {v['hypothesis_rep1'][:100]} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def build_gallery(run_dir: Path, pair_rows: list[dict[str, Any]], manifest: dict[str, Any], examples: dict[str, Any]) -> dict[str, Any]:
    gallery = run_dir / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    slots = {"fleurs_representative": "01_fleurs_representativo", "minds_preserved": "02_minds_intencion_conservada", "minds_intent_changes": "03_minds_intencion_cambia", "clearly_degraded": "04_claramente_degradado"}
    copied: dict[str, Any] = {}
    lines = [
        "# Galería auditiva · Fase 1",
        "",
        p1.PHASE_SCOPE_NOTE,
        "",
        "Cada carpeta contiene el mismo audio en las ocho condiciones (`original` es el canónico a 24 kHz). "
        "Los nombres siguen el patrón `<sample_id>__<condición>.wav`. Las tasas MIMI son tasas teóricas brutas de tokens; "
        "las de Opus, bitrates CBR solicitados (payload).",
        "",
    ]
    for key, folder in slots.items():
        ex = examples.get(key)
        if not ex:
            lines += [f"## {folder}", "", "Sin ejemplo disponible en esta campaña.", ""]
            continue
        target = gallery / folder
        target.mkdir(exist_ok=True)
        files = {}
        for cond in p1.CONDITIONS:
            src = run_dir / "variants" / ex["sample_id"] / f"{cond}.wav"
            if src.is_file():
                dst = target / f"{ex['sample_id']}__{cond}.wav"
                shutil.copyfile(src, dst)
                files[cond] = dst.relative_to(run_dir).as_posix()
        copied[key] = {"sample_id": ex["sample_id"], "folder": folder, "files": files}
        lines += [f"## {folder} · `{ex['sample_id']}` ({ex['dataset']})", "", f"**Qué escuchar:** {ex['what_to_listen']}", "", f"- Referencia ({ex['reference_kind']}): «{ex['reference_normalized']}»"]
        if ex.get("intent_truth"):
            lines.append(f"- Intención de referencia: **{ex['intent_truth']}**")
        lines += ["", "| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |", "|---|---|---|---|---|"]
        for cond, v in ex["conditions"].items():
            lines.append(f"| {cond} | `{files.get(cond, '—')}` | {v['wer_median']:.3f} | {v.get('intent_pred') or '—'} | {v['hypothesis_rep1'][:100]} |")
        lines.append("")
    (gallery / "GALLERY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"dir": "gallery", "index": "gallery/GALLERY.md", "slots": copied}


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def _style(ax: Any, title: str, subtitle: str | None, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(COLORS["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["grid"])
    ax.grid(True, axis="y", color=COLORS["grid"], linewidth=1.0, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=COLORS["text2"], labelsize=9)
    ax.set_xlabel(xlabel, color=COLORS["text2"], fontsize=10)
    ax.set_ylabel(ylabel, color=COLORS["text2"], fontsize=10)
    import textwrap

    wrapped = "\n".join(textwrap.wrap(subtitle, 95)) if subtitle else ""
    ax.set_title(title + ("\n" + wrapped if wrapped else ""), color=COLORS["text"], fontsize=11, loc="left")


def _rate_x(entry: dict[str, Any]) -> float | None:
    if entry["family"] == "mimi":
        return entry["nominal_bps"]
    if entry["family"] == "opus":
        return entry.get("payload_bps_measured_mean") or entry["nominal_bps"]
    return None


def _plot_rate_metric(ax: Any, conditions: dict[str, Any], getter: Any, ylabel: str, title: str, subtitle: str, reference_lines: list[tuple[str, float | None]]) -> None:
    for family, label in (("mimi", "MIMI (tasa teórica bruta de tokens)"), ("opus", "Opus CBR (payload medido)")):
        pts = [(cond, _rate_x(e), getter(e)) for cond, e in conditions.items() if e["family"] == family]
        pts = [(c, x, y) for c, x, y in pts if x is not None and y[0] is not None]
        if not pts:
            continue
        pts.sort(key=lambda t: t[1])
        xs = [x for _, x, _ in pts]
        ys = [y[0] for _, _, y in pts]
        lows = [y[0] - y[1] for _, _, y in pts]
        highs = [y[2] - y[0] for _, _, y in pts]
        ax.errorbar(xs, ys, yerr=[lows, highs], color=COLORS[family], linewidth=2, marker="o", markersize=8, markeredgecolor=COLORS["surface"], markeredgewidth=2, capsize=3, elinewidth=1, label=label, zorder=3)
        for cond, x, y in pts:
            ax.annotate(cond.replace("mimi_k", "K=") if family == "mimi" else cond.replace("opus_", "").replace("k", " kbit/s"), (x, y[0]), textcoords="offset points", xytext=(6, 6), fontsize=8, color=COLORS["text2"])
    for name, value in reference_lines:
        if value is not None:
            ax.axhline(value, color=COLORS["reference"], linewidth=1.2, linestyle="--", zorder=2)
            ax.annotate(name, (ax.get_xlim()[0] if ax.get_xlim()[0] > 0 else 100, value), textcoords="offset points", xytext=(4, 3), fontsize=8, color=COLORS["text2"])
    ax.set_xscale("log")
    _style(ax, title, subtitle, "tasa (bit/s, escala log) · MIMI: tokens teóricos · Opus: payload medido", ylabel)
    ax.legend(frameon=False, fontsize=9, loc="best")


def make_figures(out_dir: Path, aggregates: dict[str, Any], pair_rows: list[dict[str, Any]], labels: list[str]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: list[str] = []
    fleurs = aggregates.get("fleurs", {}).get("conditions", {})
    minds = aggregates.get("minds14", {}).get("conditions", {})
    caveat = "MIMI y Opus no están a igual bitrate de transporte: la tasa MIMI excluye framing, índices, protección y cabeceras."
    if fleurs:
        for metric, ylabel, name in (("wer", "WER medio (IC 95 % bootstrap por audio)", "fig_rate_wer.png"), ("cer", "CER medio (IC 95 % bootstrap por audio)", "fig_rate_cer.png")):
            fig, ax = plt.subplots(figsize=(8, 5), dpi=150, facecolor=COLORS["surface"])
            original = fleurs.get("original", {}).get(metric, {}).get("mean")
            _plot_rate_metric(ax, {c: e for c, e in fleurs.items() if e["family"] != "reference"}, lambda e, m=metric: (e[m]["mean"], e[m]["mean_ci95"]["ci_low"], e[m]["mean_ci95"]["ci_high"]), ylabel, f"FLEURS es_419 · {metric.upper()} frente a la tasa (n={aggregates['fleurs']['n']})", caveat, [("original (sin códec)", original)])
            ax.set_ylim(bottom=0)
            fig.tight_layout()
            fig.savefig(out_dir / name)
            plt.close(fig)
            made.append(f"eval/{name}")
        # Distribución de WER por condición
        fig, ax = plt.subplots(figsize=(9, 5), dpi=150, facecolor=COLORS["surface"])
        data, names, colors = [], [], []
        for cond in p1.CONDITIONS:
            values = [p["wer_median"] for p in pair_rows if p["dataset"] == "fleurs" and p["condition"] == cond and p["wer_median"] is not None]
            if values:
                data.append(values)
                names.append(cond)
                colors.append(COLORS[p1.condition_rate_info(cond)["family"]] if p1.condition_rate_info(cond)["family"] != "reference" else COLORS["reference"])
        box = ax.boxplot(data, tick_labels=names, patch_artist=True, widths=0.55, medianprops={"color": COLORS["text"], "linewidth": 1.5}, whiskerprops={"linewidth": 1}, capprops={"linewidth": 1}, flierprops={"marker": "o", "markersize": 4, "markerfacecolor": COLORS["text2"], "markeredgecolor": "none"})
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.25)
            patch.set_edgecolor(color)
        _style(ax, "FLEURS es_419 · distribución del WER por condición (mediana de 3 repeticiones ASR por audio)", "Azul: MIMI · Naranja: Opus · Gris: original", "condición", "WER por audio")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_wer_distribution.png")
        plt.close(fig)
        made.append("eval/fig_wer_distribution.png")
    if minds:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150, facecolor=COLORS["surface"])
        original = minds.get("original", {}).get("intent_accuracy")
        ceiling = (aggregates["minds14"].get("ceiling_reference_text") or {}).get("accuracy")
        _plot_rate_metric(ax, {c: e for c, e in minds.items() if e["family"] != "reference"}, lambda e: (e["intent_accuracy"], e["intent_accuracy_ci95"]["ci_low"], e["intent_accuracy_ci95"]["ci_high"]), "accuracy de intención (voto mayoritario; IC 95 % por audio)", f"MInDS-14 es-ES · accuracy de intención frente a la tasa (n={aggregates['minds14']['n']})", caveat, [("original (ASR sobre canónico)", original), ("techo: texto de referencia → clasificador", ceiling), ("azar (1/14)", CHANCE_LEVEL)])
        ax.set_ylim(0, 1.02)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_rate_intent.png")
        plt.close(fig)
        made.append("eval/fig_rate_intent.png")
        # Matrices de confusión (una fila por condición)
        conds = [c for c in p1.CONDITIONS if c in minds]
        fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=130, facecolor=COLORS["surface"])
        for ax, cond in zip(axes.flat, conds):
            matrix = np.array(minds[cond]["confusion"]["matrix"])
            cols = minds[cond]["confusion"]["cols_pred"]
            ax.imshow(matrix, cmap="Blues", aspect="auto")
            ax.set_title(f"{cond} · acc {minds[cond]['intent_accuracy']:.2f}", fontsize=9, color=COLORS["text"], loc="left")
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels([c[:6] for c in cols], rotation=90, fontsize=6, color=COLORS["text2"])
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels([l[:10] for l in labels], fontsize=6, color=COLORS["text2"])
            for (i, j), v in np.ndenumerate(matrix):
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=6, color=COLORS["text"] if v < matrix.max() * 0.6 else "white")
        for ax in axes.flat[len(conds):]:
            ax.axis("off")
        fig.suptitle("MInDS-14 · matrices de confusión por condición (filas: intención de referencia; columnas: predicción; <unstable>/<empty> cuentan como error)", fontsize=10, color=COLORS["text"], x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_confusions_minds14.png")
        plt.close(fig)
        made.append("eval/fig_confusions_minds14.png")
    return made


# --------------------------------------------------------------------------- #
# SUMMARY.md
# --------------------------------------------------------------------------- #
def render_summary_md(summary: dict[str, Any]) -> str:
    lines = [f"# {summary['title']} · resumen de la campaña", "", summary["scope_note"], "", f"- Estado: **{summary['status']}** · creado {summary['created_utc']}", f"- Audios evaluados: {summary['counts']['eval_samples']} (FLEURS {summary['counts']['fleurs']}, MInDS-14 {summary['counts']['minds14']}); pares audio×condición: {summary['counts']['pairs']} (completos con 3 repeticiones: {summary['counts']['pairs_reps_complete']})", ""]
    gates = summary.get("gates")
    if gates:
        lines += ["## Puertas del receptor (calculadas sobre validación, no sobre las muestras selladas)", "", f"- Puerta 1 (texto de referencia → clasificador ≥ {gates['gate1']['threshold']:.2f}): **{gates['gate1']['value']:.3f}** → {'superada' if gates['gate1']['passed'] else 'NO superada'}", f"- Puerta 2 (audio original de validación → ASR → clasificador ≥ {gates['gate2']['threshold']:.2f}): **{gates['gate2']['value']:.3f}** → {'superada' if gates['gate2']['passed'] else 'NO superada'}", ""]
    fleurs = summary["aggregates"].get("fleurs", {})
    if fleurs.get("conditions"):
        lines += [f"## FLEURS es_419 · WER/CER (n={fleurs['n']})", "", fleurs["metric_note"], "", "| Condición | Tasa nominal | Payload medido | WER medio [IC 95 %] | WER mediana | WER acotado a 1, medio [IC] | ΔWER vs original [IC] | CER medio [IC 95 %] | % WER ≥ 1 | ASR idéntico ×3 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for cond, e in fleurs["conditions"].items():
            w, c, d, wc = e["wer"], e["cer"], e["wer_paired_delta_vs_original"], e["wer_clipped_at_1"]
            lines.append(f"| {cond} | {_fmt_rate(e)} | {_fmt(e.get('payload_bps_measured_mean'), 0)} | {w['mean']:.3f} [{w['mean_ci95']['ci_low']:.3f}, {w['mean_ci95']['ci_high']:.3f}] | {w['median']:.3f} | {wc['mean']:.3f} [{wc['mean_ci95']['ci_low']:.3f}, {wc['mean_ci95']['ci_high']:.3f}] | {d['estimate']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {c['mean']:.3f} [{c['mean_ci95']['ci_low']:.3f}, {c['mean_ci95']['ci_high']:.3f}] | {100 * e['fraction_wer_ge_1']:.0f} % | {100 * e['fraction_identical_asr_outputs']:.0f} % |")
        lines.append("")
    minds = summary["aggregates"].get("minds14", {})
    if minds.get("conditions"):
        ceiling = minds.get("ceiling_reference_text") or {}
        lines += [f"## MInDS-14 es-ES · intención (n={minds['n']})", "", minds["metric_note"], "", f"- Techo diagnóstico (texto de referencia del dataset → clasificador, muestras selladas): accuracy {_fmt(ceiling.get('accuracy'), 3)}, macro-F1 {_fmt(ceiling.get('macro_f1'), 3)} · azar {minds['chance_level']:.3f}", "", "| Condición | Tasa nominal | Accuracy [IC 95 %] | Δacc vs original [IC] | Macro-F1 [IC] | Inestables | Vacías | ASR idéntico ×3 | WER aux. vs texto dataset |", "|---|---|---|---|---|---|---|---|---|"]
        for cond, e in minds["conditions"].items():
            a, d, f = e["intent_accuracy_ci95"], e["intent_accuracy_paired_delta_vs_original"], e["macro_f1_ci95"]
            lines.append(f"| {cond} | {_fmt_rate(e)} | {e['intent_accuracy']:.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}] | {d['estimate']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {e['macro_f1']:.3f} [{f['ci_low']:.3f}, {f['ci_high']:.3f}] | {e['unstable']['count']} ({e['unstable']['percent']:.0f} %) | {e['empty_transcripts']['pairs_with_any_empty']} | {100 * e['fraction_identical_asr_outputs']:.0f} % | {e['wer_vs_dataset_text']['mean']:.3f} |")
        lines.append("")
    lines += ["## Tasas: tokens teóricos frente a payload medido", "", "| Condición | Familia | Tasa nominal (bit/s) | Tipo de tasa | Payload medido (bit/s) | Comparable como bitrate de transporte |", "|---|---|---|---|---|---|"]
    for r in summary["rate_table"]:
        lines.append(f"| {r['condition']} | {r['family']} | {_fmt(r['nominal_bps'], 1)} | {r['rate_kind'] or '—'} | {_fmt(r.get('payload_bps_measured_mean'), 0)} | {'sí' if r['comparable_as_transport_bitrate'] else 'no'} |")
    lines += ["", "## Figuras", ""] + [f"- `{f}`" for f in summary.get("figures", [])]
    if summary.get("gallery"):
        lines += ["", f"## Galería auditiva", "", f"Índice: `{summary['gallery']['index']}`", ""]
    lines += ["", "Bootstrap: " + json.dumps(summary["bootstrap"], ensure_ascii=False), ""]
    return "\n".join(lines) + "\n"


def _fmt(value: Any, digits: int) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_rate(entry: dict[str, Any]) -> str:
    if entry["family"] == "mimi":
        return f"{entry['nominal_bps']:.1f} bit/s (tokens teóricos)"
    if entry["family"] == "opus":
        return f"{entry['nominal_bps']:.0f} bit/s (CBR solicitado)"
    return "—"


def _utf8_stdout() -> None:
    """Salida UTF-8 también en consolas cp1252 (Windows); en Linux no cambia nada."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
