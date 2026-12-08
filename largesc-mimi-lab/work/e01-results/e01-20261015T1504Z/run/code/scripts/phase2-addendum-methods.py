"""Fase 2A · Addendum metodológico (run derivado; no modifica ``public/`` de la evaluación sellada).

1. **Baseline no semántico igualado en bytes** (±1 %, estratificado por cuartil de duración, definido sin mirar
   aciertos, confianza ni etiquetas): distribución de accuracy y bits de las asignaciones factibles, sesgo de la
   restricción (distribución de K, correlación K–duración, tasa de rechazo, método). Se conserva el baseline
   «misma distribución de K» para comparar.
2. **Coste de inferencia y rondas** de la política evaluada: decodificaciones, llamadas ASR (3 repeticiones y
   1 repetición), clasificador, mensajes y feedbacks, latencia añadida simulada para RTT de 20/50/100 ms.
3. **2A-bis**: probabilidades calibradas (escalado de temperatura) frente a sin calibrar, con el mismo protocolo de
   validación cruzada dentro de los 85 audios de validación (umbrales y temperatura elegidos en los pliegues de
   entrenamiento, evaluados en el pliegue reservado). Diagnóstico: las 70 muestras selladas no se tocan.
4. **Comprobación de cifras**: recalcula los números citados en el informe desde los JSON/CSV.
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

COLORS = {"mimi": "#2a78d6", "opus": "#eb6834", "reference": "#52514e", "grid": "#e6e5e1", "text": "#0b0b0b", "text2": "#52514e", "surface": "#fcfcfb", "accent": "#1baf7a", "warn": "#eda100"}
PROCESSING = {"mimi_decode_seconds": 0.02, "asr_seconds_per_call": 0.28, "classifier_seconds": 0.002, "note": "tiempos medidos en L4 (Fase 1/2A): decodificación MIMI ≈0,02 s por llamada, ASR faster-whisper ≈0,28 s por transcripción"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--public", required=True, help="public/ de la ejecución phase2a (solo lectura)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-assign", type=int, default=2000)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    public = Path(args.public).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((public / "eval" / "summary.json").read_text(encoding="utf-8"))
    decisions = p1.read_jsonl(public / "eval" / "decisions.jsonl")
    inputs = {name: p1.sha256_file(public / name) for name in ("eval/summary.json", "eval/decisions.jsonl", "features_eval.jsonl", "features_validation.jsonl", "policy/policy.json")}
    samples = [d["sample_id"] for d in decisions]
    durations = [float(d["duration_seconds"]) for d in decisions]
    correct_by_k = [{int(k): bool(v) for k, v in d["correct_by_k"].items()} for d in decisions]
    # bits por audio y K (política incremental) recalculados desde los tokens de Fase 1 no están en decisions: usamos
    # la contabilidad incremental de la evaluación (mismo contenedor) reconstruida desde features_eval + codes
    eval_rows = p1.read_jsonl(public / "features_eval.jsonl")
    n_frames = {r["sample_id"]: int(r["n_frames"]) for r in eval_rows if r["n_frames"]}
    bits_by_k = []
    for d in decisions:
        T = n_frames[d["sample_id"]]
        entry = {}
        for k in p2.STAGE_ORDER:
            # mismo cálculo que transmit_incremental: payload por franja + 32 B por mensaje + 16 B por feedback
            stages = [s for s in p2.STAGE_ORDER if s <= k]
            payload = sum(p2.packed_size_bytes((p2.STAGE_LAYERS[s][1] - p2.STAGE_LAYERS[s][0] + 1) * T) for s in stages)
            entry[k] = (payload + p2.HEADER_BYTES * len(stages) + p2.FEEDBACK_BYTES * len(stages)) * 8
        bits_by_k.append(entry)
    # sanity: coincide con los bytes registrados de la política
    mismatch = [d["sample_id"] for d in decisions if bits_by_k[samples.index(d["sample_id"])][d["final_k"]] != d["bits_total_bytes"] * 8]
    adaptive_total_bits = sum(d["bits_total_bytes"] * 8 for d in decisions)
    adaptive_acc = summary["adaptive"]["accuracy"]

    # ---- 1. Baseline igualado en bytes
    strat = p2.bytes_matched_assignments([d["final_k"] for d in decisions], durations, bits_by_k, target_bits_total=adaptive_total_bits, tolerance=args.tolerance, n_assign=args.n_assign, seed=args.seed, n_strata=4)
    strat_eval = p2.evaluate_assignments(strat["assignments"], correct_by_k, bits_by_k, semantic_accuracy=adaptive_acc)
    # variante sin estratificar (un solo estrato) para ver el efecto de la estratificación
    unstrat = p2.bytes_matched_assignments([d["final_k"] for d in decisions], durations, bits_by_k, target_bits_total=adaptive_total_bits, tolerance=args.tolerance, n_assign=args.n_assign, seed=args.seed + 1, n_strata=1, method="permutation_then_swaps_unstratified")
    unstrat_eval = p2.evaluate_assignments(unstrat["assignments"], correct_by_k, bits_by_k, semantic_accuracy=adaptive_acc)
    # sesgo: distribución de K de las asignaciones frente a la de la política
    policy_k = Counter(d["final_k"] for d in decisions)
    bytes_matched = {
        "definition": "Asignación de K por audio usando solo duración y aleatoriedad, con total de bits del contenedor MIMI-LAYERED-v1 (incremental) dentro de ±1 % del total de la política adaptativa; evaluada después con las predicciones que cada audio habría dado en el K asignado. Es una distribución de asignaciones factibles, no un test de permutación exacto.",
        "target_bits_total": adaptive_total_bits,
        "policy_k_multiset": {str(k): v for k, v in sorted(policy_k.items())},
        "policy_accuracy": adaptive_acc,
        "stratified_by_duration_quartile": {**{k: v for k, v in strat.items() if k != "assignments"}, "evaluation": strat_eval},
        "unstratified": {**{k: v for k, v in unstrat.items() if k != "assignments"}, "evaluation": unstrat_eval},
        "same_k_distribution_baseline_from_sealed": summary["budget_matched_permutations"],
        "bits_sanity_mismatches": mismatch,
    }
    p1.write_json(out / "bytes_matched_baseline.json", bytes_matched)

    # ---- 2. Coste de inferencia y rondas
    msgs = np.array([d["bits_messages"] for d in decisions])
    fbs = np.array([d["bits_feedback_messages"] for d in decisions])
    cost = {
        "per_audio_mean": {"mimi_decodes": float(msgs.mean()), "asr_calls_3_reps": float(3 * msgs.mean()), "asr_calls_1_rep": float(msgs.mean()), "classifier_calls_3_reps": float(3 * msgs.mean()), "feedback_messages": float(fbs.mean()), "round_trips_extra": float((msgs - 1).mean())},
        "distribution_messages": {str(k): int((msgs == k).sum()) for k in (1, 2, 3)},
        "fixed_k8_reference": {"mimi_decodes": 1, "asr_calls_3_reps": 3, "feedback_messages": 0, "round_trips_extra": 0},
        "processing": PROCESSING,
        "latency_added_seconds_mean_by_rtt": {},
        "note": "Latencia añadida por enunciado (esquema por enunciado, no streaming) = rondas extra × RTT + procesamiento por etapa (decodificación + ASR con 1 repetición + clasificador). No incluye la latencia de codificación ni la del primer envío, comunes a todas las políticas.",
    }
    for rtt_ms in (20, 50, 100):
        per_stage = PROCESSING["mimi_decode_seconds"] + PROCESSING["asr_seconds_per_call"] + PROCESSING["classifier_seconds"]
        adaptive_latency = (msgs - 1) * rtt_ms / 1000 + msgs * per_stage
        cost["latency_added_seconds_mean_by_rtt"][str(rtt_ms)] = {"adaptive_mean": float(adaptive_latency.mean()), "adaptive_max": float(adaptive_latency.max()), "fixed_k8": per_stage}
    p1.write_json(out / "inference_cost.json", cost)

    # ---- 3. 2A-bis: calibración por validación cruzada
    val_rows = p1.read_jsonl(public / "features_validation.jsonl")
    by_sample: dict[str, dict[int, dict[str, Any]]] = {}
    for r in val_rows:
        if r["k"] in p2.STAGE_ORDER:
            by_sample.setdefault(r["sample_id"], {})[int(r["k"])] = r
    vids = sorted(by_sample)
    val_bits = json.loads((public / "policy" / "validation_incremental_bits.json").read_text(encoding="utf-8"))["incremental"]
    classes = by_sample[vids[0]][8]["classes"]
    class_index = {c: i for i, c in enumerate(classes)}
    thresholds = [round(x, 2) for x in np.arange(0.15, 1.0001, 0.05)]
    grid = p2.candidate_grid(thresholds, features=("p_max",), guards=((None, None),))
    cv_results: dict[str, list[dict[str, Any]]] = {"uncalibrated": [], "calibrated": []}
    fold_records = []
    for repeat in range(args.repeats):
        folds = p2.kfold_indices(len(vids), args.folds, args.seed + repeat)
        for fold_idx, test_idx in enumerate(folds):
            test_ids = [vids[i] for i in test_idx]
            train_ids = [v for v in vids if v not in set(test_ids)]
            assert not set(test_ids) & set(train_ids)
            for variant in ("uncalibrated", "calibrated"):
                temperature = 1.0
                if variant == "calibrated":
                    probs = np.array([by_sample[s][k]["mean_probs"] for s in train_ids for k in p2.STAGE_ORDER])
                    truth = [class_index[by_sample[s][k]["intent_truth"]] for s in train_ids for k in p2.STAGE_ORDER]
                    temperature = p2.fit_temperature(probs, truth)["temperature"]

                def feats(sample_id: str, k: int) -> dict[str, Any]:
                    row = by_sample[sample_id][k]
                    if variant == "calibrated":
                        calibrated = p2.apply_temperature(row["mean_probs"], temperature)
                        return p2.receiver_features(calibrated, row["texts_normalized"][0], row["asr_signals"], stage_k=k)
                    return row["features"]

                def run_rule(rule: p2.PolicyRule, ids: list[str]) -> dict[str, Any]:
                    ks, correct, bits = [], [], []
                    for s in ids:
                        sim = p2.simulate_policy(rule, {k: feats(s, k) for k in p2.STAGE_ORDER}, {k: by_sample[s][k]["vote_prediction"] for k in p2.STAGE_ORDER})
                        ks.append(sim["final_k"])
                        correct.append(sim["prediction"] == by_sample[s][8]["intent_truth"])
                        bits.append(val_bits[s][str(sim["final_k"])]["total_bytes"] * 8)
                    return {"accuracy": float(np.mean(correct)), "mean_k": float(np.mean(ks)), "mean_bits": float(np.mean(bits)), "mean_effective_bps": float(np.mean([b / by_sample[s][8]["duration_seconds"] for b, s in zip(bits, ids)]))}

                ref_acc = float(np.mean([by_sample[s][8]["vote_correct"] for s in train_ids]))
                train_results = []
                for rule in grid:
                    res = run_rule(rule, train_ids)
                    train_results.append({"name": rule.name, "rule": rule.to_dict(), "accuracy": res["accuracy"], "mean_k": res["mean_k"], "mean_effective_bps": res["mean_effective_bps"], "complexity": p2.rule_complexity(rule)})
                chosen = p2.select_rule(train_results, reference_accuracy=ref_acc, tolerance=0.02, max_mean_k=6.0)["chosen"]
                if chosen is None:
                    continue
                rule = p2.PolicyRule.from_dict(chosen["rule"])
                held = run_rule(rule, test_ids)
                k8_held = float(np.mean([by_sample[s][8]["vote_correct"] for s in test_ids]))
                record = {"repeat": repeat, "fold": fold_idx, "variant": variant, "temperature": temperature, "rule": rule.name, "train_accuracy": chosen["accuracy"], "heldout_accuracy": held["accuracy"], "heldout_k8_accuracy": k8_held, "heldout_mean_k": held["mean_k"], "heldout_mean_effective_bps": held["mean_effective_bps"], "n_test": len(test_ids)}
                cv_results[variant].append(record)
                fold_records.append(record)
    cv_summary = {}
    for variant, recs in cv_results.items():
        acc = np.array([r["heldout_accuracy"] for r in recs])
        k8 = np.array([r["heldout_k8_accuracy"] for r in recs])
        cv_summary[variant] = {"folds": len(recs), "heldout_accuracy_mean": float(acc.mean()), "heldout_accuracy_minus_k8_mean": float((acc - k8).mean()), "heldout_mean_k_mean": float(np.mean([r["heldout_mean_k"] for r in recs])), "heldout_bps_mean": float(np.mean([r["heldout_mean_effective_bps"] for r in recs])), "temperature_mean": float(np.mean([r["temperature"] for r in recs])), "temperature_range": [float(min(r["temperature"] for r in recs)), float(max(r["temperature"] for r in recs))], "rules_chosen": dict(Counter(r["rule"] for r in recs))}
    cv = {"protocol": f"{args.folds} pliegues × {args.repeats} repeticiones sobre los 85 audios de validación; temperatura ajustada en los pliegues de entrenamiento (etapas K=2,4,8 agrupadas, NLL) y umbrales elegidos con el criterio de la Fase 2A también en entrenamiento; se evalúa el pliegue reservado. Las 70 muestras selladas no intervienen.", "grid_thresholds": thresholds, "summary": cv_summary, "records": fold_records}
    p1.write_json(out / "cv_calibration_2a_bis.json", cv)

    # ---- 4. Comprobación de cifras del informe
    d_bytes = [d["bits_total_bytes"] for d in decisions]
    numbers = {
        "adaptive_accuracy": adaptive_acc,
        "adaptive_mean_k": summary["adaptive"]["mean_k"],
        "adaptive_k_distribution": summary["adaptive"]["k_distribution"],
        "adaptive_mean_bytes": float(np.mean(d_bytes)),
        "adaptive_median_bytes": float(np.median(d_bytes)),
        "adaptive_min_max_bytes": [int(min(d_bytes)), int(max(d_bytes))],
        "adaptive_mean_effective_bps_per_audio": summary["adaptive"]["mean_effective_bps"],
        "adaptive_aggregate_bps": float(sum(d_bytes) * 8 / sum(durations)),
        "k8_aggregate_bps": float(summary["fixed"]["8"]["total_bytes_sum"] * 8 / sum(durations)),
        "k8_mean_effective_bps_per_audio": summary["fixed"]["8"]["mean_effective_bps"],
        "bytes_reduction_vs_k8": summary["paired_vs_k8"]["bytes_reduction_fraction_vs_k8"],
        "permutations_same_k_min_max": [summary["budget_matched_permutations"]["accuracy_min"], summary["budget_matched_permutations"]["accuracy_max"]],
        "permutations_same_k_mean_ci": [summary["budget_matched_permutations"]["accuracy_mean"], summary["budget_matched_permutations"]["accuracy_ci95"]],
        "oracle_mean_k": summary["oracle"]["mean_k"],
        "overhead_fraction_adaptive": summary["adaptive"]["overhead_fraction"],
    }
    p1.write_json(out / "numbers_check.json", numbers)
    report = {"kind": "phase2a-methodological-addendum", "created_utc": p1.utc_now_iso(), "inputs_sha256": inputs, "public_dir": str(public), "bytes_matched": {k: v for k, v in bytes_matched.items() if k not in ("same_k_distribution_baseline_from_sealed",)}, "inference_cost": cost, "cv_calibration_summary": cv_summary, "numbers": numbers}
    try:
        report["figures"] = make_figures(out, summary, bytes_matched, decisions)
    except Exception as exc:  # noqa: BLE001
        report["figures_error"] = f"{type(exc).__name__}: {exc}"
    p1.write_json(out / "addendum_summary.json", report)
    print(json.dumps({"bytes_matched_stratified": strat_eval | {"rejection_rate": strat["rejection_rate"], "k_dur_corr": strat["k_duration_correlation_mean"], "k_counts": strat["k_multiset_mean_counts"]}, "bytes_matched_unstratified": unstrat_eval | {"rejection_rate": unstrat["rejection_rate"]}, "cost": cost["per_audio_mean"], "latency": cost["latency_added_seconds_mean_by_rtt"], "cv": cv_summary, "numbers": numbers, "figures_error": report.get("figures_error")}, ensure_ascii=False, indent=2, default=str))
    return 0


def make_figures(out: Path, summary: dict[str, Any], bytes_matched: dict[str, Any], decisions: list[dict[str, Any]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150, facecolor=COLORS["surface"])
    ax.set_facecolor(COLORS["surface"])
    a = summary["adaptive"]
    same = summary["budget_matched_permutations"]
    strat = bytes_matched["stratified_by_duration_quartile"]["evaluation"]
    unstrat = bytes_matched["unstratified"]["evaluation"]
    dur = sum(d["duration_seconds"] for d in decisions)
    n = len(decisions)
    # Eje común: tráfico agregado (bits totales / segundos totales) para todos los puntos
    xs = [sum(d["bits_total_bytes"] for d in decisions) * 8 / dur, same["mean_bits_mean"] * n / dur, strat["mean_bits_mean"] * n / dur, unstrat["mean_bits_mean"] * n / dur]
    ys = [a["accuracy"], same["accuracy_mean"], strat["accuracy_mean"], unstrat["accuracy_mean"]]
    errs = [[a["accuracy"] - a["accuracy_wilson"]["ci_low"], same["accuracy_mean"] - same["accuracy_ci95"][0], strat["accuracy_mean"] - strat["accuracy_ci95"][0], unstrat["accuracy_mean"] - unstrat["accuracy_ci95"][0]], [a["accuracy_wilson"]["ci_high"] - a["accuracy"], same["accuracy_ci95"][1] - same["accuracy_mean"], strat["accuracy_ci95"][1] - strat["accuracy_mean"], unstrat["accuracy_ci95"][1] - unstrat["accuracy_mean"]]]
    labels = ["adaptativa (Wilson)", "misma distribución de K", "igualado en bytes, estratificado", "igualado en bytes, sin estratos"]
    colors = [COLORS["accent"], COLORS["warn"], COLORS["mimi"], "#6da7ec"]
    for x, y, lo, hi, lab, col in zip(xs, ys, errs[0], errs[1], labels, colors):
        ax.errorbar([x], [y], yerr=[[lo], [hi]], fmt="o", color=col, markersize=9, capsize=4, elinewidth=1, markeredgecolor=COLORS["surface"], label=lab)
    for k in ("2", "4", "8"):
        f = summary["fixed"][k]
        x_fixed = f["total_bytes_sum"] * 8 / dur
        ax.scatter([x_fixed], [f["accuracy"]], marker="s", s=60, color=COLORS["reference"], zorder=3)
        ax.annotate(f"K={k} fijo", (x_fixed, f["accuracy"]), textcoords="offset points", xytext=(6, -12), fontsize=8, color=COLORS["text2"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", color=COLORS["grid"], linewidth=1.0)
    ax.set_axisbelow(True)
    ax.set_xlabel("tráfico agregado (bits totales / segundos totales, bit/s)", color=COLORS["text2"])
    ax.set_ylabel("accuracy de intención (n=70 sellado)", color=COLORS["text2"])
    ax.set_title("Baselines no semánticos: misma distribución de K frente a igualado en bytes (±1 %)", loc="left", color=COLORS["text"], fontsize=11)
    ax.set_ylim(0.5, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_addendum_baselines.png")
    plt.close(fig)
    return ["fig_addendum_baselines.png"]


if __name__ == "__main__":
    raise SystemExit(main())
