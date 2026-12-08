"""Fase 2A · Evaluación sellada de la política adaptativa sobre las 70 muestras MInDS-14 de Fase 1.

Requisitos: ``policy.json`` congelado y su ``policy_manifest.json`` (el hash se verifica; la política no se
modifica). Reutiliza los tokens ``mimi_codes8.npy``, las transcripciones ASR y el clasificador de Fase 1 (las señales
del receptor vienen de ``phase2-extract-features.py --split eval``).

Compara: política adaptativa K=2→4→8, MIMI fijo K=2/4/8, oracle diagnóstico (menor K correcto; no implementable),
baseline no semántico ajustado a presupuesto (permutaciones deterministas del multiconjunto de K finales) y Opus
6 kbit/s como referencia convencional (Fase 1; no es igualdad de bitrate). Métricas con Wilson/Clopper-Pearson,
bootstrap estratificado por intención, McNemar exacto, sensibilidad a umbrales vecinos (sin retune) y galería pública.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2 as p2  # noqa: E402

COLORS = {"mimi": "#2a78d6", "opus": "#eb6834", "reference": "#52514e", "grid": "#e6e5e1", "text": "#0b0b0b", "text2": "#52514e", "surface": "#fcfcfb", "accent": "#1baf7a", "warn": "#eda100"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--features", required=True, help="features JSONL del split eval")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--no-gallery", dest="gallery", action="store_false", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run = Path(args.phase1_run).resolve()
    policy_path, manifest_path = Path(args.policy), Path(args.policy_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    policy_sha = p1.sha256_file(policy_path)
    if policy_sha != manifest["policy_sha256"]:
        raise SystemExit("El hash de policy.json no coincide con policy_manifest.json: evaluación abortada")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    rule = p2.PolicyRule.from_dict(policy["rule"])
    targets = policy["a_priori_success_targets"]
    labels = list(p1.MINDS14_INTENTS)

    features_path = Path(args.features)
    by_sample: dict[str, dict[int, dict[str, Any]]] = {}
    other_conditions: dict[str, dict[str, dict[str, Any]]] = {}
    for row in p1.read_jsonl(features_path):
        if row["split"] != "eval":
            raise SystemExit("Las señales deben ser del split eval")
        if row["k"] is not None:
            by_sample.setdefault(row["sample_id"], {})[int(row["k"])] = row
        else:
            other_conditions.setdefault(row["sample_id"], {})[row["condition"]] = row
    samples = sorted(by_sample)
    n = len(samples)
    if n != 70:
        raise SystemExit(f"Se esperaban 70 muestras selladas; hay {n}")
    truths = {s: by_sample[s][8]["intent_truth"] for s in samples}
    strata = [truths[s] for s in samples]

    # ---- Phase 1 reference rows (Opus 6k) and codes
    phase1_rows: dict[tuple[str, str], dict[str, str]] = {}
    with (run / "eval" / "per_sample_condition.csv").open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            phase1_rows[(r["sample_id"], r["condition"])] = r
    inputs = {"policy_sha256": policy_sha, "features_sha256": p1.sha256_file(features_path), "phase1_per_sample_condition_sha256": p1.sha256_file(run / "eval" / "per_sample_condition.csv"), "phase1_model_sha256": p1.sha256_file(run / "receiver" / "model.joblib"), "codes8_sha256": {}}
    incremental: dict[str, dict[int, dict[str, Any]]] = {}
    fixed: dict[str, dict[int, dict[str, Any]]] = {}
    for index, s in enumerate(samples):
        codes_path = run / "variants" / s / "mimi_codes8.npy"
        inputs["codes8_sha256"][s] = p1.sha256_file(codes_path)
        codes = np.load(codes_path)
        duration = float(by_sample[s][8]["duration_seconds"])
        incremental[s] = {k: p2.transmit_incremental(codes, k, segment_id=index, duration_seconds=duration)[2].to_dict() for k in p2.STAGE_ORDER}
        fixed[s] = {k: p2.transmit_fixed(codes, k, segment_id=index, duration_seconds=duration).to_dict() for k in p2.STAGE_ORDER}

    # ---- Política adaptativa
    decisions = []
    for s in samples:
        stages = by_sample[s]
        sim = p2.simulate_policy(rule, {k: stages[k]["features"] for k in p2.STAGE_ORDER}, {k: stages[k]["vote_prediction"] for k in p2.STAGE_ORDER})
        acc = incremental[s][sim["final_k"]]
        stop_conf = sim["path"][-1]["confidence"]
        decisions.append({"sample_id": s, "intent_truth": truths[s], "final_k": sim["final_k"], "prediction": sim["prediction"], "correct": sim["prediction"] == truths[s], "stop_reason": sim["stop_reason"], "stop_confidence": stop_conf, "path": sim["path"], "correct_by_k": {k: bool(stages[k]["vote_correct"]) for k in p2.STAGE_ORDER}, "p_max_by_k": {k: stages[k]["features"]["p_max"] for k in p2.STAGE_ORDER}, "oracle_k": p2.oracle_min_k({k: bool(stages[k]["vote_correct"]) for k in p2.STAGE_ORDER}), **{f"bits_{key}": acc[key] for key in ("raw_token_bits", "payload_bytes", "header_bytes", "feedback_bytes", "total_bytes", "effective_bps", "messages", "feedback_messages")}, "duration_seconds": stages[8]["duration_seconds"]})
    p1.write_jsonl(out_dir / "decisions.jsonl", decisions)
    _write_csv(out_dir / "decisions.csv", [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in d.items()} for d in decisions])

    def summarize_policy(name: str, preds: list[str], ks: list[int], bytes_total: list[int], bps: list[float], raw_bits: list[int], overhead_bytes: list[int]) -> dict[str, Any]:
        correct = [p == truths[s] for p, s in zip(preds, samples)]
        k_counter = Counter(ks)
        return {
            "name": name,
            "n": n,
            "accuracy": float(np.mean(correct)),
            "accuracy_wilson": p2.wilson_interval(sum(correct), n),
            "accuracy_clopper_pearson": p2.clopper_pearson(sum(correct), n),
            "macro_f1": p1.macro_f1(strata, preds, labels),
            "macro_f1_stratified_bootstrap": p2.stratified_bootstrap_macro_f1(strata, preds, labels, n_boot=args.n_boot, seed=args.seed),
            "per_class_accuracy": p1.per_class_accuracy(strata, preds, labels),
            "confusion": dict(zip(("matrix", "rows_truth", "cols_pred"), [m.tolist() if hasattr(m, "tolist") else m for m in p1.confusion_matrix(strata, preds, labels)])),
            "mean_k": float(np.mean(ks)),
            "median_k": float(np.median(ks)),
            "k_distribution": {str(k): k_counter.get(k, 0) for k in p2.STAGE_ORDER},
            "k_fraction": {str(k): k_counter.get(k, 0) / n for k in p2.STAGE_ORDER},
            "mean_total_bytes": float(np.mean(bytes_total)),
            "total_bytes_sum": int(np.sum(bytes_total)),
            "mean_effective_bps": float(np.mean(bps)),
            "mean_raw_token_bits": float(np.mean(raw_bits)),
            "mean_overhead_bytes": float(np.mean(overhead_bytes)),
            "overhead_fraction": float(np.sum(overhead_bytes) / max(np.sum(bytes_total), 1)),
            "correct_flags": correct,
        }

    adaptive = summarize_policy(f"adaptativa ({rule.name})", [d["prediction"] for d in decisions], [d["final_k"] for d in decisions], [d["bits_total_bytes"] for d in decisions], [d["bits_effective_bps"] for d in decisions], [d["bits_raw_token_bits"] for d in decisions], [d["bits_header_bytes"] + d["bits_feedback_bytes"] for d in decisions])
    fixed_summ = {}
    for k in p2.STAGE_ORDER:
        fixed_summ[str(k)] = summarize_policy(f"MIMI K={k} fijo", [by_sample[s][k]["vote_prediction"] for s in samples], [k] * n, [fixed[s][k]["total_bytes"] for s in samples], [fixed[s][k]["effective_bps"] for s in samples], [fixed[s][k]["raw_token_bits"] for s in samples], [fixed[s][k]["header_bytes"] for s in samples])
    k1 = {"accuracy": float(np.mean([by_sample[s][1]["vote_correct"] for s in samples])) if all(1 in by_sample[s] for s in samples) else None, "note": "diagnóstico, no es etapa de la política"}
    oracle_ks = [d["oracle_k"] for d in decisions]
    oracle = summarize_policy("oracle (menor K correcto; diagnóstico, no implementable)", [by_sample[s][k]["vote_prediction"] for s, k in zip(samples, oracle_ks)], oracle_ks, [incremental[s][k]["total_bytes"] for s, k in zip(samples, oracle_ks)], [incremental[s][k]["effective_bps"] for s, k in zip(samples, oracle_ks)], [incremental[s][k]["raw_token_bits"] for s, k in zip(samples, oracle_ks)], [incremental[s][k]["header_bytes"] + incremental[s][k]["feedback_bytes"] for s, k in zip(samples, oracle_ks)])
    correct_by_k = [d["correct_by_k"] for d in decisions]
    bits_by_k = [{k: incremental[s][k]["total_bytes"] * 8 for k in p2.STAGE_ORDER} for s in samples]
    permutations = p2.budget_matched_permutations([d["final_k"] for d in decisions], correct_by_k, bits_by_k, n_perm=args.n_perm, seed=args.seed, semantic_accuracy=adaptive["accuracy"], semantic_bits=adaptive["mean_total_bytes"] * 8)
    opus_rows = [phase1_rows[(s, "opus_6k")] for s in samples]
    opus_correct = [str(r["intent_correct"]).lower() == "true" for r in opus_rows]
    opus = {"name": "Opus CBR 6 kbit/s (Fase 1; referencia convencional, no igualdad de bitrate)", "accuracy": float(np.mean(opus_correct)), "accuracy_wilson": p2.wilson_interval(sum(opus_correct), n), "payload_bps_measured_mean": float(np.mean([float(r["payload_bps_measured"]) for r in opus_rows])), "note": "payload Opus sin cabeceras; el contenedor MIMI sí incluye cabeceras y feedback"}

    # ---- Comparaciones emparejadas
    adaptive_correct = np.asarray(adaptive["correct_flags"], dtype=float)
    k8_correct = np.asarray(fixed_summ["8"]["correct_flags"], dtype=float)
    b = int(np.sum((adaptive_correct == 1) & (k8_correct == 0)))
    c = int(np.sum((adaptive_correct == 0) & (k8_correct == 1)))
    paired_vs_k8 = {
        "accuracy_difference_adaptive_minus_k8": p2.stratified_bootstrap_ci(adaptive_correct - k8_correct, strata, n_boot=args.n_boot, seed=args.seed),
        "mcnemar_exact": p2.mcnemar_exact(b, c),
        "adaptive_only_correct": b,
        "k8_only_correct": c,
        "both_correct": int(np.sum((adaptive_correct == 1) & (k8_correct == 1))),
        "neither": int(np.sum((adaptive_correct == 0) & (k8_correct == 0))),
        "mean_bytes_difference_adaptive_minus_k8": float(np.mean([d["bits_total_bytes"] - fixed[s][8]["total_bytes"] for d, s in zip(decisions, samples)])),
        "bytes_reduction_fraction_vs_k8": 1.0 - adaptive["total_bytes_sum"] / fixed_summ["8"]["total_bytes_sum"],
        "mean_k_reduction_fraction_vs_k8": 1.0 - adaptive["mean_k"] / 8.0,
        "raw_token_bits_reduction_vs_k8": 1.0 - adaptive["mean_raw_token_bits"] / fixed_summ["8"]["mean_raw_token_bits"],
    }
    oracle_gap = {"mean_k_adaptive_minus_oracle": adaptive["mean_k"] - oracle["mean_k"], "mean_bytes_adaptive_minus_oracle": adaptive["mean_total_bytes"] - oracle["mean_total_bytes"], "accuracy_adaptive_minus_oracle": adaptive["accuracy"] - oracle["accuracy"], "samples_where_policy_used_more_k_than_oracle": int(sum(1 for d in decisions if d["final_k"] > d["oracle_k"])), "samples_where_policy_stopped_below_oracle": int(sum(1 for d in decisions if d["final_k"] < d["oracle_k"]))}

    # ---- Análisis de confianza
    confidence: dict[str, Any] = {}
    class_index = {c: i for i, c in enumerate(by_sample[samples[0]][8]["classes"])}
    for k in (1, 2, 4, 8):
        rows_k = [by_sample[s][k] for s in samples if k in by_sample[s]]
        if not rows_k:
            continue
        conf = [r["features"]["p_max"] for r in rows_k]
        ok = [bool(r["vote_correct"]) for r in rows_k]
        confidence[str(k)] = {"n": len(rows_k), "accuracy": float(np.mean(ok)), "reliability_p_max": p2.reliability_table(conf, ok), "ece_p_max": p2.expected_calibration_error(conf, ok), "brier": p2.brier_score(np.asarray([r["mean_probs"] for r in rows_k]), [class_index[r["intent_truth"]] for r in rows_k]), "accuracy_coverage_p_max": p2.accuracy_coverage_curve(conf, ok), "mean_p_max_correct": _mean([c for c, o in zip(conf, ok) if o]), "mean_p_max_incorrect": _mean([c for c, o in zip(conf, ok) if not o])}
    stop_conf_threshold = 0.9
    confidence["policy_stops"] = {
        "stopped_k2_correct": sum(1 for d in decisions if d["final_k"] == 2 and d["correct"]),
        "stopped_k2_incorrect": sum(1 for d in decisions if d["final_k"] == 2 and not d["correct"]),
        "stopped_k4_correct": sum(1 for d in decisions if d["final_k"] == 4 and d["correct"]),
        "stopped_k4_incorrect": sum(1 for d in decisions if d["final_k"] == 4 and not d["correct"]),
        "reached_k8_correct": sum(1 for d in decisions if d["final_k"] == 8 and d["correct"]),
        "reached_k8_incorrect": sum(1 for d in decisions if d["final_k"] == 8 and not d["correct"]),
        "escalated_unnecessarily": sum(1 for d in decisions if d["final_k"] > d["oracle_k"] and d["correct_by_k"][d["oracle_k"]]),
        "stopped_too_early": sum(1 for d in decisions if not d["correct"] and any(d["correct_by_k"][k] for k in p2.STAGE_ORDER if k > d["final_k"])),
        "incorrect_even_at_k8": sum(1 for d in decisions if not d["correct_by_k"][8]),
        "high_confidence_failures": [{"sample_id": d["sample_id"], "final_k": d["final_k"], "stop_confidence": d["stop_confidence"], "prediction": d["prediction"], "truth": d["intent_truth"], "correct_at_k8": d["correct_by_k"][8]} for d in decisions if not d["correct"] and d["final_k"] < 8 and (d["stop_confidence"] or 0) >= stop_conf_threshold],
        "high_confidence_threshold": stop_conf_threshold,
        "all_failures": [{"sample_id": d["sample_id"], "final_k": d["final_k"], "stop_reason": d["stop_reason"], "stop_confidence": d["stop_confidence"], "prediction": d["prediction"], "truth": d["intent_truth"], "correct_by_k": d["correct_by_k"]} for d in decisions if not d["correct"]],
    }

    # ---- Sensibilidad (sin retune): umbrales vecinos ±0,05 y guarda
    sensitivity = []
    t2, t4 = rule.threshold_for(2), rule.threshold_for(4)
    variants = [("elegida", rule)]
    for d2 in (-0.05, 0.0, 0.05):
        for d4 in (-0.05, 0.0, 0.05):
            if d2 == 0 and d4 == 0:
                continue
            variants.append((f"t2{d2:+.2f} t4{d4:+.2f}", p2.PolicyRule(name=f"sens_t2={t2 + d2:.2f}_t4={t4 + d4:.2f}", feature=rule.feature, thresholds=((2, round(t2 + d2, 4)), (4, round(t4 + d4, 4))), guard=rule.guard, guard_min=rule.guard_min)))
    variants.append(("sin guarda" if rule.guard else "guarda avg_logprob≥-0.7", p2.PolicyRule(name="sens_guard", feature=rule.feature, thresholds=rule.thresholds, guard=None if rule.guard else "avg_logprob", guard_min=None if rule.guard else -0.7)))
    for label, variant in variants:
        preds, ks, bts, bps = [], [], [], []
        for s in samples:
            sim = p2.simulate_policy(variant, {k: by_sample[s][k]["features"] for k in p2.STAGE_ORDER}, {k: by_sample[s][k]["vote_prediction"] for k in p2.STAGE_ORDER})
            preds.append(sim["prediction"]); ks.append(sim["final_k"]); bts.append(incremental[s][sim["final_k"]]["total_bytes"]); bps.append(incremental[s][sim["final_k"]]["effective_bps"])
        sensitivity.append({"variant": label, "rule": variant.name, "accuracy": float(np.mean([p == truths[s] for p, s in zip(preds, samples)])), "mean_k": float(np.mean(ks)), "mean_total_bytes": float(np.mean(bts)), "mean_effective_bps": float(np.mean(bps)), "note": "evaluado en sellado solo como sensibilidad; la política elegida no cambia"})
    _write_csv(out_dir / "sensitivity.csv", sensitivity)

    # ---- Objetivos a priori
    verdict = {
        "accuracy_drop_pp": 100 * (fixed_summ["8"]["accuracy"] - adaptive["accuracy"]),
        "accuracy_target_met": (fixed_summ["8"]["accuracy"] - adaptive["accuracy"]) * 100 <= targets["accuracy_drop_vs_k8_max_pp"],
        "mean_k": adaptive["mean_k"],
        "mean_k_target_met": adaptive["mean_k"] <= targets["mean_k_max"],
        "beats_budget_matched_mean": adaptive["accuracy"] > permutations["accuracy_mean"],
        "beats_budget_matched_ci_upper": adaptive["accuracy"] > permutations["accuracy_ci95"][1],
        "targets": targets,
    }
    verdict["all_targets_met"] = bool(verdict["accuracy_target_met"] and verdict["mean_k_target_met"] and verdict["beats_budget_matched_mean"])

    summary = {
        "kind": "phase2a-sealed-evaluation",
        "title": p2.PHASE_TITLE,
        "scope_note": p2.PHASE_SCOPE_NOTE,
        "created_utc": p1.utc_now_iso(),
        "sealed_evaluation_opened_utc": p1.utc_now_iso(),
        "inputs": inputs,
        "policy": policy["rule"],
        "policy_manifest": manifest,
        "n": n,
        "adaptive": {k: v for k, v in adaptive.items() if k != "correct_flags"},
        "fixed": {k: {kk: vv for kk, vv in v.items() if kk != "correct_flags"} for k, v in fixed_summ.items()},
        "k1_diagnostic": k1,
        "oracle": {k: v for k, v in oracle.items() if k != "correct_flags"},
        "budget_matched_permutations": permutations,
        "opus_6k_reference": opus,
        "paired_vs_k8": paired_vs_k8,
        "oracle_gap": oracle_gap,
        "confidence": confidence,
        "sensitivity": sensitivity,
        "verdict": verdict,
        "container": p2.CONTAINER_SPEC_DOC,
        "bootstrap": {"n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed, "stratification": "intención"},
        "figures": [],
    }
    try:
        summary["figures"] = make_figures(out_dir, summary, decisions, by_sample, samples)
    except Exception as exc:  # noqa: BLE001
        summary["figures_error"] = f"{type(exc).__name__}: {exc}"
    if args.gallery:
        try:
            summary["gallery"] = build_gallery(out_dir.parent / "gallery", run, decisions, by_sample, samples)
        except Exception as exc:  # noqa: BLE001
            summary["gallery_error"] = f"{type(exc).__name__}: {exc}"
    p1.write_json(out_dir / "summary.json", summary)
    (out_dir / "SUMMARY.md").write_text(render_summary(summary), encoding="utf-8")
    np.savetxt(out_dir / "confusion_adaptive.csv", np.asarray(adaptive["confusion"]["matrix"]), fmt="%d", delimiter=",", header="rows=truth:" + "|".join(adaptive["confusion"]["rows_truth"]) + " cols=pred:" + "|".join(adaptive["confusion"]["cols_pred"]), comments="# ")
    _write_csv(out_dir / "per_class_accuracy.csv", [{"policy": name, **{lbl: v[lbl]["accuracy"] for lbl in labels}} for name, v in (("adaptive", adaptive["per_class_accuracy"]), *[(f"fixed_k{k}", fixed_summ[k]["per_class_accuracy"]) for k in ("2", "4", "8")], ("oracle", oracle["per_class_accuracy"]))])
    p1.write_json(out_dir / "sealed_evaluation_record.json", {"opened_utc": summary["sealed_evaluation_opened_utc"], "policy_sha256": policy_sha, "policy_frozen_utc": manifest["frozen_utc"], "features_sha256": inputs["features_sha256"], "note": "La política no se modificó tras abrir la evaluación sellada."})
    print(json.dumps({"adaptive": {"accuracy": adaptive["accuracy"], "wilson": adaptive["accuracy_wilson"], "macro_f1": adaptive["macro_f1"], "mean_k": adaptive["mean_k"], "k_distribution": adaptive["k_distribution"], "mean_effective_bps": adaptive["mean_effective_bps"], "overhead_fraction": adaptive["overhead_fraction"]}, "fixed_k8": {"accuracy": fixed_summ["8"]["accuracy"], "bps": fixed_summ["8"]["mean_effective_bps"]}, "fixed_k4": {"accuracy": fixed_summ["4"]["accuracy"], "bps": fixed_summ["4"]["mean_effective_bps"]}, "fixed_k2": {"accuracy": fixed_summ["2"]["accuracy"]}, "oracle": {"accuracy": oracle["accuracy"], "mean_k": oracle["mean_k"], "bps": oracle["mean_effective_bps"]}, "permutations": {k: permutations[k] for k in ("accuracy_mean", "accuracy_ci95", "semantic_percentile", "fraction_permutations_at_or_above_semantic")}, "paired_vs_k8": {k: paired_vs_k8[k] for k in ("adaptive_only_correct", "k8_only_correct", "bytes_reduction_fraction_vs_k8", "mean_k_reduction_fraction_vs_k8")}, "verdict": verdict, "figures_error": summary.get("figures_error"), "gallery_error": summary.get("gallery_error")}, ensure_ascii=False, indent=2, default=str))
    return 0


def _mean(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in keys})


def make_figures(out_dir: Path, summary: dict[str, Any], decisions: list[dict[str, Any]], by_sample: dict[str, dict[int, dict[str, Any]]], samples: list[str]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def style(ax, title, xlabel, ylabel):
        ax.set_facecolor(COLORS["surface"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=COLORS["grid"], linewidth=1.0)
        ax.set_axisbelow(True)
        ax.tick_params(colors=COLORS["text2"], labelsize=9)
        ax.set_xlabel(xlabel, color=COLORS["text2"], fontsize=10)
        ax.set_ylabel(ylabel, color=COLORS["text2"], fontsize=10)
        ax.set_title(title, color=COLORS["text"], fontsize=11, loc="left")

    made = []
    # Frontera accuracy–bitrate
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150, facecolor=COLORS["surface"])
    for k in ("2", "4", "8"):
        f = summary["fixed"][k]
        ax.errorbar([f["mean_effective_bps"]], [f["accuracy"]], yerr=[[f["accuracy"] - f["accuracy_wilson"]["ci_low"]], [f["accuracy_wilson"]["ci_high"] - f["accuracy"]]], fmt="s", color=COLORS["mimi"], markersize=8, capsize=3, elinewidth=1, zorder=3)
        ax.annotate(f"MIMI K={k} fijo", (f["mean_effective_bps"], f["accuracy"]), textcoords="offset points", xytext=(6, -14), fontsize=8, color=COLORS["text2"])
    a = summary["adaptive"]
    ax.errorbar([a["mean_effective_bps"]], [a["accuracy"]], yerr=[[a["accuracy"] - a["accuracy_wilson"]["ci_low"]], [a["accuracy_wilson"]["ci_high"] - a["accuracy"]]], fmt="*", color=COLORS["accent"], markersize=14, capsize=3, elinewidth=1, zorder=5, markeredgecolor=COLORS["surface"])
    ax.annotate("adaptativa K=2→4→8", (a["mean_effective_bps"], a["accuracy"]), textcoords="offset points", xytext=(8, 6), fontsize=8, color=COLORS["text"])
    o = summary["oracle"]
    ax.scatter([o["mean_effective_bps"]], [o["accuracy"]], marker="D", s=60, color=COLORS["reference"], zorder=4)
    ax.annotate("oracle (no implementable)", (o["mean_effective_bps"], o["accuracy"]), textcoords="offset points", xytext=(8, -4), fontsize=8, color=COLORS["text2"])
    perm = summary["budget_matched_permutations"]
    perm_bps = perm["mean_bits_mean"] / np.mean([d["duration_seconds"] for d in decisions])
    ax.errorbar([a["mean_effective_bps"]], [perm["accuracy_mean"]], yerr=[[perm["accuracy_mean"] - perm["accuracy_ci95"][0]], [perm["accuracy_ci95"][1] - perm["accuracy_mean"]]], fmt="o", color=COLORS["warn"], markersize=8, capsize=4, elinewidth=1, zorder=4, markeredgecolor=COLORS["surface"])
    ax.annotate("baseline no semántico (misma distribución de K)", (a["mean_effective_bps"], perm["accuracy_mean"]), textcoords="offset points", xytext=(8, -16), fontsize=8, color=COLORS["text2"])
    op = summary["opus_6k_reference"]
    ax.scatter([op["payload_bps_measured_mean"]], [op["accuracy"]], marker="o", s=70, color=COLORS["opus"], zorder=4, edgecolor=COLORS["surface"])
    ax.annotate("Opus 6 kbit/s (payload; referencia)", (op["payload_bps_measured_mean"], op["accuracy"]), textcoords="offset points", xytext=(-150, -14), fontsize=8, color=COLORS["text2"])
    ax.set_xscale("log")
    ax.set_ylim(0.4, 1.02)
    style(ax, f"Evaluación sellada MInDS-14 (n={summary['n']}) · accuracy frente a bitrate efectivo (contenedor MIMI-LAYERED-v1; IC Wilson 95 %)", "bitrate efectivo medio (bit/s, log) · MIMI: tokens+cabeceras+feedback · Opus: payload", "accuracy de intención")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_frontier_eval.png")
    plt.close(fig)
    made.append("fig_frontier_eval.png")
    # Distribución de K y confianza al parar
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150, facecolor=COLORS["surface"])
    ax = axes[0]
    ks = [2, 4, 8]
    correct_counts = [sum(1 for d in decisions if d["final_k"] == k and d["correct"]) for k in ks]
    wrong_counts = [sum(1 for d in decisions if d["final_k"] == k and not d["correct"]) for k in ks]
    oracle_counts = [sum(1 for d in decisions if d["oracle_k"] == k) for k in ks]
    x = np.arange(3)
    ax.bar(x - 0.2, correct_counts, width=0.36, color=COLORS["accent"], label="política: correcta")
    ax.bar(x - 0.2, wrong_counts, width=0.36, bottom=correct_counts, color=COLORS["warn"], label="política: incorrecta")
    ax.bar(x + 0.2, oracle_counts, width=0.36, color=COLORS["reference"], alpha=0.5, label="oracle")
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    style(ax, "K final por audio: política adaptativa frente a oracle", "K final", "audios")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for k, color in ((2, "#6da7ec"), (4, "#2a78d6"), (8, "#104281")):
        conf_ok = [by_sample[s][k]["features"]["p_max"] for s in samples if by_sample[s][k]["vote_correct"]]
        conf_bad = [by_sample[s][k]["features"]["p_max"] for s in samples if not by_sample[s][k]["vote_correct"]]
        ax.scatter(conf_ok, [k + 0.15] * len(conf_ok), s=18, color=color, alpha=0.7, label=f"K={k} correcta" if k == 2 else None)
        ax.scatter(conf_bad, [k - 0.15] * len(conf_bad), s=22, color=COLORS["warn"], marker="x", label="incorrecta" if k == 2 else None)
    for k, t in dict(summary["policy"]["thresholds"]).items():
        ax.axvline(t, color=COLORS["reference"], linestyle="--", linewidth=1)
        ax.annotate(f"umbral K={k}: {t:g}", (t, 8.6), fontsize=7, color=COLORS["text2"], rotation=90, va="top")
    ax.set_yticks([2, 4, 8])
    ax.set_yticklabels(["K=2", "K=4", "K=8"])
    style(ax, "p_max del clasificador por etapa (aciertos arriba, fallos abajo)", "p_max (media de 3 repeticiones)", "etapa")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_k_distribution_confidence.png")
    plt.close(fig)
    made.append("fig_k_distribution_confidence.png")
    return made


def build_gallery(gallery_dir: Path, run: Path, decisions: list[dict[str, Any]], by_sample: dict[str, dict[int, dict[str, Any]]], samples: list[str]) -> dict[str, Any]:
    gallery_dir.mkdir(parents=True, exist_ok=True)
    by_id = {d["sample_id"]: d for d in decisions}

    def pick(pred, key=None, reverse=True):
        cands = [d for d in decisions if pred(d)]
        if not cands:
            return None
        return sorted(cands, key=key or (lambda d: d["stop_confidence"] or 0), reverse=reverse)[0]

    high_conf_failure = pick(lambda d: not d["correct"] and d["final_k"] < 8 and (d["stop_confidence"] or 0) >= 0.9)
    early_failure = pick(lambda d: not d["correct"] and d["final_k"] < 8)
    residual_failure = pick(lambda d: not d["correct"], key=lambda d: d["p_max_by_k"][8])
    if high_conf_failure:
        failure_slot, failure_case = "04_fallo_alta_confianza", high_conf_failure
    elif early_failure:
        failure_slot, failure_case = "04_fallo_parada_temprana_sin_alta_confianza", early_failure
    else:
        failure_slot, failure_case = "04_fallo_residual_en_k8_sin_fallos_de_alta_confianza", residual_failure
    slots = {
        "01_parada_k2_correcta": pick(lambda d: d["final_k"] == 2 and d["correct"]),
        "02_parada_k4_correcta": pick(lambda d: d["final_k"] == 4 and d["correct"]),
        "03_llega_k8": pick(lambda d: d["final_k"] == 8, key=lambda d: (d["correct"], d["p_max_by_k"][8])),
        failure_slot: failure_case,
        "05_comparacion_baseline_fijo_k2": pick(lambda d: d["final_k"] > 2 and d["correct"] and not d["correct_by_k"][2], key=lambda d: d["p_max_by_k"][2]),
    }
    lines = ["# Galería pública · Fase 2A (MInDS-14, CC BY 4.0)", "", p2.PHASE_SCOPE_NOTE, "", "Cada carpeta contiene el mismo audio en `original`, `mimi_k2`, `mimi_k4`, `mimi_k8` y `opus_6k` (WAV reutilizados de la Fase 1). Se indica la decisión de la política por etapa.", ""]
    copied = {}
    for slot, d in slots.items():
        if not d:
            lines += [f"## {slot}", "", "Sin ejemplo disponible.", ""]
            continue
        target = gallery_dir / slot
        target.mkdir(exist_ok=True)
        files = {}
        for cond in ("original", "mimi_k2", "mimi_k4", "mimi_k8", "opus_6k"):
            src = run / "variants" / d["sample_id"] / f"{cond}.wav"
            if src.is_file():
                dst = target / f"{d['sample_id']}__{cond}.wav"
                shutil.copyfile(src, dst)
                files[cond] = dst.name
        copied[slot] = {"sample_id": d["sample_id"], "files": files}
        stages = by_sample[d["sample_id"]]
        lines += [f"## {slot} · `{d['sample_id']}` · intención de referencia **{d['intent_truth']}**", "", f"Decisión: K final = {d['final_k']} ({d['stop_reason']}); predicción `{d['prediction']}` → {'correcta' if d['correct'] else 'INCORRECTA'}. Bytes transmitidos {d['bits_total_bytes']} ({d['bits_effective_bps']:.0f} bit/s efectivos).", "", "| Etapa | p_max | Predicción | Correcta | Hipótesis ASR (rep. 1) | Archivo |", "|---|---|---|---|---|---|"]
        for k in (2, 4, 8):
            r = stages[k]
            lines.append(f"| K={k} | {r['features']['p_max']:.3f} | {r['vote_prediction']} | {r['vote_correct']} | {r['texts_normalized'][0][:90]} | `{slot}/{files.get(f'mimi_k{k}', '—')}` |")
        lines.append(f"| original | — | — | — | — | `{slot}/{files.get('original', '—')}` |")
        lines.append(f"| opus_6k | — | — | — | — | `{slot}/{files.get('opus_6k', '—')}` |")
        lines.append("")
    (gallery_dir / "GALLERY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"dir": str(gallery_dir), "index": str(gallery_dir / "GALLERY.md"), "slots": copied}


def render_summary(s: dict[str, Any]) -> str:
    a, f8, f4, f2, o, perm, op, pv, v = s["adaptive"], s["fixed"]["8"], s["fixed"]["4"], s["fixed"]["2"], s["oracle"], s["budget_matched_permutations"], s["opus_6k_reference"], s["paired_vs_k8"], s["verdict"]

    def w(d):
        return f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"

    lines = [f"# {s['title']} · evaluación sellada (n={s['n']})", "", s["scope_note"], "", f"- Política: `{s['policy']['name']}` (característica `{s['policy']['feature']}`, umbrales {s['policy']['thresholds']}, guarda {s['policy'].get('guard')}). Hash de policy.json verificado contra el manifiesto congelado el {s['policy_manifest']['frozen_utc']}.", "", "## Políticas comparadas", "", "| Política | Accuracy [Wilson 95 %] | Macro-F1 [IC estrat.] | K medio | % K=2 / 4 / 8 | Bytes medios | Bitrate efectivo medio (bit/s) | Overhead |", "|---|---|---|---|---|---|---|---|"]
    for name, d in (("MIMI K=2 fijo", f2), ("MIMI K=4 fijo", f4), ("MIMI K=8 fijo", f8), ("Adaptativa K=2→4→8", a), ("Oracle (diagnóstico)", o)):
        kf = d["k_fraction"]
        lines.append(f"| {name} | {w(d['accuracy_wilson'])} | {w(d['macro_f1_stratified_bootstrap'])} | {d['mean_k']:.2f} | {100 * kf['2']:.0f} / {100 * kf['4']:.0f} / {100 * kf['8']:.0f} | {d['mean_total_bytes']:.0f} | {d['mean_effective_bps']:.0f} | {100 * d['overhead_fraction']:.1f} % |")
    lines += [f"| Baseline no semántico (misma distribución de K, {perm['n_perm']} permutaciones) | media {perm['accuracy_mean']:.3f} [{perm['accuracy_ci95'][0]:.3f}, {perm['accuracy_ci95'][1]:.3f}] | — | {a['mean_k']:.2f} | igual que adaptativa | {perm['mean_bits_mean'] / 8:.0f} | — | — |", f"| Opus CBR 6 kbit/s (Fase 1, referencia) | {w(op['accuracy_wilson'])} | — | — | — | — | {op['payload_bps_measured_mean']:.0f} (payload) | — |", ""]
    lines += ["## Adaptativa frente a K=8 fijo", "", f"- Δaccuracy (adaptativa − K8) = {pv['accuracy_difference_adaptive_minus_k8']['estimate']:+.3f} [{pv['accuracy_difference_adaptive_minus_k8']['ci_low']:+.3f}, {pv['accuracy_difference_adaptive_minus_k8']['ci_high']:+.3f}] (bootstrap estratificado); McNemar exacto p = {pv['mcnemar_exact']['p_value']:.3f} (solo adaptativa {pv['adaptive_only_correct']}, solo K8 {pv['k8_only_correct']}, ambas {pv['both_correct']}, ninguna {pv['neither']}).", f"- Reducción de bytes frente a K=8: {100 * pv['bytes_reduction_fraction_vs_k8']:.1f} %; reducción de K medio: {100 * pv['mean_k_reduction_fraction_vs_k8']:.1f} %; reducción de bits brutos de tokens: {100 * pv['raw_token_bits_reduction_vs_k8']:.1f} %.", f"- Distancia al oracle: K medio +{s['oracle_gap']['mean_k_adaptive_minus_oracle']:.2f}, bytes +{s['oracle_gap']['mean_bytes_adaptive_minus_oracle']:.0f}, accuracy {s['oracle_gap']['accuracy_adaptive_minus_oracle']:+.3f}; la política usó más K que el oracle en {s['oracle_gap']['samples_where_policy_used_more_k_than_oracle']} audios y paró por debajo en {s['oracle_gap']['samples_where_policy_stopped_below_oracle']}.", f"- Baseline no semántico: la adaptativa queda en el percentil {perm['semantic_percentile']:.1f} de la distribución de permutaciones ({100 * perm['fraction_permutations_at_or_above_semantic']:.1f} % de permutaciones igualan o superan su accuracy).", ""]
    c = s["confidence"]["policy_stops"]
    lines += ["## Confianza y paradas", "", f"- Paradas en K=2: {c['stopped_k2_correct']} correctas / {c['stopped_k2_incorrect']} incorrectas; en K=4: {c['stopped_k4_correct']} / {c['stopped_k4_incorrect']}; llegan a K=8: {c['reached_k8_correct']} / {c['reached_k8_incorrect']}.", f"- Escaladas innecesarias (el oracle acertaba antes): {c['escalated_unnecessarily']}; paradas demasiado tempranas (una capa posterior habría acertado): {c['stopped_too_early']}; incorrectas incluso en K=8: {c['incorrect_even_at_k8']}.", f"- Fallos de alta confianza (parada con confianza ≥ {c['high_confidence_threshold']} e incorrecta): {len(c['high_confidence_failures'])} → {[(x['sample_id'], x['final_k'], round(x['stop_confidence'], 3), x['prediction'], x['truth']) for x in c['high_confidence_failures']]}.", ""]
    for k in ("2", "4", "8"):
        d = s["confidence"][k]
        lines.append(f"- K={k}: accuracy {d['accuracy']:.3f}, ECE(p_max) {d['ece_p_max']:.3f}, Brier {d['brier']:.3f}, p_max medio aciertos {d['mean_p_max_correct'] if d['mean_p_max_correct'] is None else round(d['mean_p_max_correct'], 3)} / fallos {d['mean_p_max_incorrect'] if d['mean_p_max_incorrect'] is None else round(d['mean_p_max_incorrect'], 3)}.")
    lines += ["", "## Sensibilidad a umbrales vecinos (sin retune; la política no cambia)", "", "| Variante | Regla | Accuracy | K medio | Bitrate efectivo |", "|---|---|---|---|---|"]
    for row in s["sensitivity"]:
        lines.append(f"| {row['variant']} | {row['rule']} | {row['accuracy']:.3f} | {row['mean_k']:.2f} | {row['mean_effective_bps']:.0f} |")
    lines += ["", "## Objetivos fijados a priori", "", f"- Caída de accuracy frente a K=8: {v['accuracy_drop_pp']:.1f} pp (máximo {v['targets']['accuracy_drop_vs_k8_max_pp']} pp) → {'cumple' if v['accuracy_target_met'] else 'NO cumple'}.", f"- K medio {v['mean_k']:.2f} (máximo {v['targets']['mean_k_max']}) → {'cumple' if v['mean_k_target_met'] else 'NO cumple'}.", f"- Mejor que el baseline no semántico medio → {'sí' if v['beats_budget_matched_mean'] else 'no'} (por encima del límite superior de su IC: {'sí' if v['beats_budget_matched_ci_upper'] else 'no'}).", f"- **Veredicto: {'objetivos cumplidos' if v['all_targets_met'] else 'política no suficientemente efectiva según los objetivos a priori'}.**", "", "## Figuras", ""] + [f"- `{f}`" for f in s.get("figures", [])]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
