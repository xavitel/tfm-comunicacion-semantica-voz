"""Fase 2A · Calibración de la política incremental K=2→4→8 **solo con validación MInDS-14**.

1. Lee las señales del receptor de validación (`phase2-extract-features.py --split validation`) y los tokens
   ``mimi_codes8.npy`` de validación para contabilizar bytes reales del contenedor ``MIMI-LAYERED-v1``.
2. Evalúa una rejilla determinista de reglas (característica × umbral K=2 × umbral K=4 × guarda opcional):
   accuracy, macro-F1, K medio, bytes y bitrate efectivo medios, distribución de paradas.
3. Aplica el criterio de selección fijado a priori (`select_rule`): entre las reglas con accuracy ≥ K=8 fijo − tolerancia
   y K medio ≤ máximo, la de menor bitrate efectivo medio; empates → más sencilla → mayor accuracy → nombre.
4. Escribe la rejilla completa, la política elegida (``policy.json``) y su manifiesto con hash
   (``policy_manifest.json``), además de diagnósticos de calibración (confiabilidad, Brier, ECE, accuracy–cobertura,
   fallos de alta confianza) y figuras. Nunca lee las 70 muestras selladas.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2 as p2  # noqa: E402

COLORS = {"mimi": "#2a78d6", "opus": "#eb6834", "reference": "#52514e", "grid": "#e6e5e1", "text": "#0b0b0b", "text2": "#52514e", "surface": "#fcfcfb", "accent": "#1baf7a"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True, help="features JSONL de validación")
    parser.add_argument("--variants-dir", required=True, help="variants/ de validación con mimi_codes8.npy")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[round(x, 2) for x in np.arange(0.30, 1.0001, 0.05)])
    parser.add_argument("--features-grid", nargs="+", default=["p_max", "margin"])
    parser.add_argument("--guard-mins", nargs="+", type=float, default=[-1.0, -0.7, -0.5])
    parser.add_argument("--tolerance", type=float, default=0.02, help="accuracy ≥ K8 fijo − tolerancia (fijado a priori)")
    parser.add_argument("--max-mean-k", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser


def load_features(path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    by_sample: dict[str, dict[int, dict[str, Any]]] = {}
    for row in p1.read_jsonl(path):
        if row["k"] is None:
            continue
        by_sample.setdefault(row["sample_id"], {})[int(row["k"])] = row
    return by_sample


def bits_tables(by_sample: dict[str, dict[int, dict[str, Any]]], variants_dir: Path) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[int, dict[str, Any]]], dict[str, str]]:
    """Contabilidad real por audio: política incremental hasta K y política fija K, desde los tokens serializados."""
    incremental: dict[str, dict[int, dict[str, Any]]] = {}
    fixed: dict[str, dict[int, dict[str, Any]]] = {}
    hashes: dict[str, str] = {}
    for index, sample_id in enumerate(sorted(by_sample)):
        codes_path = variants_dir / sample_id / "mimi_codes8.npy"
        codes = np.load(codes_path)
        hashes[sample_id] = p1.sha256_file(codes_path)
        duration = float(next(iter(by_sample[sample_id].values()))["duration_seconds"])
        incremental[sample_id] = {}
        fixed[sample_id] = {}
        for k in p2.STAGE_ORDER:
            _, _, acc = p2.transmit_incremental(codes, k, segment_id=index, duration_seconds=duration)
            incremental[sample_id][k] = acc.to_dict()
            fixed[sample_id][k] = p2.transmit_fixed(codes, k, segment_id=index, duration_seconds=duration).to_dict()
    return incremental, fixed, hashes


def evaluate_rule(rule: p2.PolicyRule, by_sample: dict[str, dict[int, dict[str, Any]]], incremental: dict[str, dict[int, dict[str, Any]]], labels: list[str]) -> dict[str, Any]:
    decisions = []
    for sample_id in sorted(by_sample):
        stages = by_sample[sample_id]
        sim = p2.simulate_policy(rule, {k: stages[k]["features"] for k in p2.STAGE_ORDER}, {k: stages[k]["vote_prediction"] for k in p2.STAGE_ORDER})
        acc = incremental[sample_id][sim["final_k"]]
        decisions.append({"sample_id": sample_id, "final_k": sim["final_k"], "prediction": sim["prediction"], "truth": stages[8]["intent_truth"], "correct": sim["prediction"] == stages[8]["intent_truth"], "stop_reason": sim["stop_reason"], "total_bytes": acc["total_bytes"], "effective_bps": acc["effective_bps"], "raw_token_bits": acc["raw_token_bits"]})
    y_true = [d["truth"] for d in decisions]
    y_pred = [d["prediction"] for d in decisions]
    stops = Counter(d["final_k"] for d in decisions)
    return {
        "name": rule.name,
        "rule": rule.to_dict(),
        "complexity": p2.rule_complexity(rule),
        "n": len(decisions),
        "accuracy": float(np.mean([d["correct"] for d in decisions])),
        "macro_f1": p1.macro_f1(y_true, y_pred, labels),
        "mean_k": float(np.mean([d["final_k"] for d in decisions])),
        "stop_fraction": {str(k): stops.get(k, 0) / len(decisions) for k in p2.STAGE_ORDER},
        "mean_total_bytes": float(np.mean([d["total_bytes"] for d in decisions])),
        "mean_effective_bps": float(np.mean([d["effective_bps"] for d in decisions])),
        "mean_raw_token_bits": float(np.mean([d["raw_token_bits"] for d in decisions])),
        "decisions": decisions,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    features_path = Path(args.features)
    by_sample = load_features(features_path)
    if any(row["split"] != "validation" for stages in by_sample.values() for row in stages.values()):
        raise SystemExit("La calibración solo admite el split de validación")
    labels = list(p1.MINDS14_INTENTS)
    variants_dir = Path(args.variants_dir)
    incremental, fixed, code_hashes = bits_tables(by_sample, variants_dir)
    n = len(by_sample)

    # ---- Baselines fijos en validación
    fixed_results = {}
    for k in (1, 2, 4, 8):
        correct = [by_sample[s][k]["vote_correct"] for s in sorted(by_sample) if k in by_sample[s]]
        preds = [by_sample[s][k]["vote_prediction"] for s in sorted(by_sample) if k in by_sample[s]]
        truths = [by_sample[s][k]["intent_truth"] for s in sorted(by_sample) if k in by_sample[s]]
        entry = {"k": k, "n": len(correct), "accuracy": float(np.mean(correct)) if correct else None, "wilson": p2.wilson_interval(sum(correct), len(correct)), "macro_f1": p1.macro_f1(truths, preds, labels)}
        if k in p2.STAGE_ORDER:
            entry.update({"mean_total_bytes": float(np.mean([fixed[s][k]["total_bytes"] for s in sorted(by_sample)])), "mean_effective_bps": float(np.mean([fixed[s][k]["effective_bps"] for s in sorted(by_sample)]))})
        fixed_results[str(k)] = entry
    reference_accuracy = fixed_results["8"]["accuracy"]

    # ---- Rejilla
    guards = [(None, None)] + [("avg_logprob", g) for g in args.guard_mins]
    grid = p2.candidate_grid(args.thresholds, features=tuple(args.features_grid), guards=guards)
    results = [evaluate_rule(rule, by_sample, incremental, labels) for rule in grid]
    selection = p2.select_rule(results, reference_accuracy=reference_accuracy, tolerance=args.tolerance, max_mean_k=args.max_mean_k)
    chosen = selection["chosen"]
    grid_rows = [{k: v for k, v in r.items() if k != "decisions"} for r in results]
    p1.write_json(out_dir / "calibration_grid.json", {"reference_accuracy_k8_fixed": reference_accuracy, "criterion": selection["criterion"], "grid": grid_rows})
    import pandas as pd

    pd.DataFrame([{**{k: v for k, v in r.items() if k not in ("rule", "stop_fraction")}, **{f"stop_{k}": v for k, v in r["stop_fraction"].items()}} for r in grid_rows]).to_csv(out_dir / "calibration_grid.csv", index=False)

    # ---- Oracle y permutaciones en validación (diagnóstico)
    correct_by_k = [{k: bool(by_sample[s][k]["vote_correct"]) for k in p2.STAGE_ORDER} for s in sorted(by_sample)]
    oracle_ks = [p2.oracle_min_k(c) for c in correct_by_k]
    oracle = {"mean_k": float(np.mean(oracle_ks)), "accuracy": float(np.mean([c[8] or any(c.values()) for c in correct_by_k])), "stop_fraction": {str(k): oracle_ks.count(k) / n for k in p2.STAGE_ORDER}, "mean_total_bytes": float(np.mean([incremental[s][k]["total_bytes"] for s, k in zip(sorted(by_sample), oracle_ks)]))}

    policy_payload = None
    if chosen:
        rule = p2.PolicyRule.from_dict(chosen["rule"])
        bits_by_k = [{k: incremental[s][k]["total_bytes"] * 8 for k in p2.STAGE_ORDER} for s in sorted(by_sample)]
        perm = p2.budget_matched_permutations([d["final_k"] for d in chosen["decisions"]], correct_by_k, bits_by_k, n_perm=2000, seed=args.seed, semantic_accuracy=chosen["accuracy"], semantic_bits=chosen["mean_total_bytes"] * 8)
        policy_payload = {
            "kind": "phase2a-policy",
            "title": p2.PHASE_TITLE,
            "container": p2.CONTAINER_SPEC_DOC,
            "rule": rule.to_dict(),
            "decision_inputs_allowed": list(p2.ALLOWED_FEATURES),
            "decision_inputs_forbidden": sorted(p2.FORBIDDEN_DECISION_KEYS),
            "receiver": {"asr": "faster-whisper large-v3-turbo (Fase 1), 3 repeticiones, voto mayoritario", "classifier": "TF-IDF char_wb 3-5 + LogisticRegression (Fase 1, model.joblib)", "probabilities": "media de predict_proba sobre las 3 repeticiones", "note": "en Fase 1 el ASR fue determinista entre repeticiones"},
            "calibration": {"split": "validation (85 audios MInDS-14, Fase 1)", "features_file": str(features_path), "features_sha256": p1.sha256_file(features_path), "reference_accuracy_k8_fixed": reference_accuracy, "criterion": selection["criterion"], "validation_metrics": {k: v for k, v in chosen.items() if k != "decisions"}, "validation_budget_matched_permutations": perm, "validation_oracle": oracle, "validation_fixed": fixed_results, "codes8_sha256": code_hashes},
            "a_priori_success_targets": {"accuracy_drop_vs_k8_max_pp": 3.0, "mean_k_max": 6.0, "must_beat_budget_matched_baseline": True, "note": "fijados antes de abrir la evaluación sellada; no se modifican después"},
            "frozen_utc": p1.utc_now_iso(),
        }
        policy_path = out_dir / "policy.json"
        p1.write_json(policy_path, policy_payload)
        manifest = {"kind": "phase2a-policy-manifest", "policy_file": policy_path.name, "policy_sha256": p1.sha256_file(policy_path), "frozen_utc": policy_payload["frozen_utc"], "rule_name": rule.name, "sealed_evaluation_opened": False, "note": "Generado antes de abrir las 70 muestras selladas. La evaluación verifica este hash y no modifica la política."}
        p1.write_json(out_dir / "policy_manifest.json", manifest)

    # ---- Diagnósticos de calibración por etapa
    diagnostics: dict[str, Any] = {}
    class_index = {c: i for i, c in enumerate(next(iter(by_sample.values()))[8]["classes"])}
    for k in (1, 2, 4, 8):
        rows_k = [by_sample[s][k] for s in sorted(by_sample) if k in by_sample[s]]
        if not rows_k:
            continue
        conf = [r["features"]["p_max"] for r in rows_k]
        correct = [bool(r["vote_correct"]) for r in rows_k]
        probs = np.asarray([r["mean_probs"] for r in rows_k])
        truth_idx = [class_index[r["intent_truth"]] for r in rows_k]
        diagnostics[str(k)] = {
            "n": len(rows_k),
            "accuracy": float(np.mean(correct)),
            "reliability_p_max": p2.reliability_table(conf, correct, n_bins=10),
            "ece_p_max": p2.expected_calibration_error(conf, correct, n_bins=10),
            "brier": p2.brier_score(probs, truth_idx),
            "accuracy_coverage_p_max": p2.accuracy_coverage_curve(conf, correct),
            "high_confidence_errors_p_max_ge_0_9": [{"sample_id": r["sample_id"], "p_max": r["features"]["p_max"], "prediction": r["vote_prediction"], "truth": r["intent_truth"], "avg_logprob": r["features"]["avg_logprob"]} for r in rows_k if r["features"]["p_max"] >= 0.9 and not r["vote_correct"]],
            "mean_p_max_correct": float(np.mean([c for c, ok in zip(conf, correct) if ok])) if any(correct) else None,
            "mean_p_max_incorrect": float(np.mean([c for c, ok in zip(conf, correct) if not ok])) if not all(correct) else None,
            "mean_avg_logprob_correct": _mean([r["features"]["avg_logprob"] for r in rows_k if r["vote_correct"]]),
            "mean_avg_logprob_incorrect": _mean([r["features"]["avg_logprob"] for r in rows_k if not r["vote_correct"]]),
        }
    if chosen:
        d = chosen["decisions"]
        diagnostics["chosen_policy_validation"] = {
            "stopped_k2_correct": sum(1 for x in d if x["final_k"] == 2 and x["correct"]),
            "stopped_k2_incorrect": sum(1 for x in d if x["final_k"] == 2 and not x["correct"]),
            "stopped_k4_correct": sum(1 for x in d if x["final_k"] == 4 and x["correct"]),
            "stopped_k4_incorrect": sum(1 for x in d if x["final_k"] == 4 and not x["correct"]),
            "reached_k8_correct": sum(1 for x in d if x["final_k"] == 8 and x["correct"]),
            "reached_k8_incorrect": sum(1 for x in d if x["final_k"] == 8 and not x["correct"]),
            "escalated_unnecessarily": sum(1 for x, c in zip(d, correct_by_k) if x["final_k"] > p2.oracle_min_k(c) and c[p2.oracle_min_k(c)]),
            "stopped_too_early": sum(1 for x, c in zip(d, correct_by_k) if not x["correct"] and any(c[k] for k in p2.STAGE_ORDER if k > x["final_k"])),
        }
    p1.write_json(out_dir / "calibration_diagnostics.json", diagnostics)
    p1.write_json(out_dir / "validation_incremental_bits.json", {"incremental": incremental, "fixed": fixed})
    summary = {"kind": "phase2a-calibration-summary", "created_utc": p1.utc_now_iso(), "n_validation": n, "fixed": fixed_results, "oracle": oracle, "grid_size": len(results), "criterion": selection["criterion"], "chosen": ({k: v for k, v in chosen.items() if k != "decisions"} if chosen else None), "top10_by_bps_within_tolerance": sorted([{k: v for k, v in r.items() if k not in ("decisions", "rule")} for r in results if r["accuracy"] >= reference_accuracy - args.tolerance], key=lambda r: (r["mean_effective_bps"], r["complexity"]))[:10], "diagnostics_keys": list(diagnostics)}
    p1.write_json(out_dir / "calibration_summary.json", summary)
    try:
        make_figures(out_dir, results, fixed_results, oracle, chosen, diagnostics)
    except Exception as exc:  # noqa: BLE001
        summary["figures_error"] = f"{type(exc).__name__}: {exc}"
        p1.write_json(out_dir / "calibration_summary.json", summary)
    print(json.dumps({"n": n, "fixed": {k: {"acc": v["accuracy"], "bps": v.get("mean_effective_bps")} for k, v in fixed_results.items()}, "oracle": oracle, "chosen": summary["chosen"], "criterion": selection["criterion"]}, ensure_ascii=False, indent=2, default=str))
    return 0 if chosen else 4


def _mean(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


def make_figures(out_dir: Path, results: list[dict[str, Any]], fixed_results: dict[str, Any], oracle: dict[str, Any], chosen: dict[str, Any] | None, diagnostics: dict[str, Any]) -> None:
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

    # Frontera accuracy–bitrate (validación)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150, facecolor=COLORS["surface"])
    ax.scatter([r["mean_effective_bps"] for r in results], [r["accuracy"] for r in results], s=12, color=COLORS["mimi"], alpha=0.35, label="reglas candidatas (rejilla)", zorder=2)
    for k in ("2", "4", "8"):
        f = fixed_results[k]
        ax.scatter([f["mean_effective_bps"]], [f["accuracy"]], s=80, color=COLORS["reference"], marker="s", zorder=4)
        ax.annotate(f"K={k} fijo", (f["mean_effective_bps"], f["accuracy"]), textcoords="offset points", xytext=(6, -12), fontsize=8, color=COLORS["text2"])
    if chosen:
        ax.scatter([chosen["mean_effective_bps"]], [chosen["accuracy"]], s=110, color=COLORS["accent"], marker="*", zorder=5, label="política elegida")
        ax.annotate(chosen["name"], (chosen["mean_effective_bps"], chosen["accuracy"]), textcoords="offset points", xytext=(8, 6), fontsize=8, color=COLORS["text"])
    style(ax, "Validación MInDS-14 (n=85) · accuracy frente a bitrate efectivo medio del contenedor MIMI-LAYERED-v1", "bitrate efectivo medio (bit/s, tokens + cabeceras + feedback)", "accuracy de intención")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_validation_frontier.png")
    plt.close(fig)
    # Confiabilidad por etapa
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150, facecolor=COLORS["surface"])
    for ax, k in zip(axes, ("2", "4", "8")):
        rows = diagnostics[k]["reliability_p_max"]
        xs = [r["mean_confidence"] for r in rows if r["n"]]
        ys = [r["accuracy"] for r in rows if r["n"]]
        ns = [r["n"] for r in rows if r["n"]]
        ax.plot([0, 1], [0, 1], color=COLORS["reference"], linewidth=1, linestyle="--")
        ax.scatter(xs, ys, s=[20 + 6 * n for n in ns], color=COLORS["mimi"], edgecolor=COLORS["surface"], linewidth=1.5, zorder=3)
        style(ax, f"K={k} · ECE {diagnostics[k]['ece_p_max']:.3f} · Brier {diagnostics[k]['brier']:.3f}", "p_max medio del bin", "accuracy del bin")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    fig.suptitle("Diagramas de confiabilidad (validación): tamaño del punto ∝ n del bin", fontsize=10, color=COLORS["text"], x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_validation_reliability.png")
    plt.close(fig)
    # Accuracy–cobertura
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150, facecolor=COLORS["surface"])
    for k, color in (("2", "#6da7ec"), ("4", "#2a78d6"), ("8", "#104281")):
        curve = diagnostics[k]["accuracy_coverage_p_max"]
        ax.plot([c["coverage"] for c in curve], [c["accuracy_on_accepted"] for c in curve], linewidth=2, color=color, label=f"K={k}")
    style(ax, "Validación · accuracy sobre aceptados frente a cobertura al aceptar por p_max", "cobertura (fracción aceptada)", "accuracy en los aceptados")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_validation_accuracy_coverage.png")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
