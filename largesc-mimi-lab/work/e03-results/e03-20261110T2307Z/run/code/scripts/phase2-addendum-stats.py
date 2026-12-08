"""Fase 2A · Paso 0 · Apéndice estadístico de la Fase 1, recalculado desde los CSV (sin repetir inferencia).

- Intervalos Wilson y Clopper-Pearson para proporciones (puertas 1 y 2, accuracy por condición).
- Macro-F1 con bootstrap estratificado por intención.
- Comparaciones emparejadas directas MIMI K=8 frente a Opus 6 kbit/s (FLEURS: WER/CER por audio; MInDS:
  pares discordantes + McNemar exacto + diferencia de accuracy con bootstrap estratificado).
- Monotonicidad individual K=1→2→4→8 (FLEURS: WER no crece; MInDS: la corrección no empeora).
Escribe un Markdown y un JSON. No modifica el informe original de Fase 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2 as p2  # noqa: E402

MIMI_ORDER = ("mimi_k1", "mimi_k2", "mimi_k4", "mimi_k8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1-run", required=True, help="Directorio run/ de la Fase 1 (copia íntegra del remoto)")
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _bool(value: str) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    run = Path(args.phase1_run).resolve()
    rows = _read_csv(run / "eval" / "per_sample_condition.csv")
    gates = json.loads((run / "receiver" / "gates_report.json").read_text(encoding="utf-8"))
    receiver = json.loads((run / "receiver" / "receiver_report.json").read_text(encoding="utf-8"))
    labels = list(p1.MINDS14_INTENTS)
    out: dict[str, Any] = {"kind": "phase1-statistical-addendum", "created_utc": p1.utc_now_iso(), "phase1_run": str(run), "inputs": {}, "n_boot": args.n_boot, "seed": args.seed}
    for rel in ("eval/per_sample_condition.csv", "receiver/gates_report.json", "receiver/receiver_report.json", "eval/long_table.csv"):
        out["inputs"][rel] = p1.sha256_file(run / rel)

    # ---- 1. Proporciones con Wilson y Clopper-Pearson
    g1_n = int(receiver["data"]["validation_rows"])
    g1_k = int(round(float(gates["gate1"]["value"]) * g1_n))
    g2_n = int(gates["validation_samples"])
    g2_k = int(round(float(gates["gate2"]["value"]) * g2_n))
    proportions: dict[str, Any] = {
        "gate1_reference_text_to_classifier": {"k": g1_k, "n": g1_n, "wilson": p2.wilson_interval(g1_k, g1_n), "clopper_pearson": p2.clopper_pearson(g1_k, g1_n), "phase1_bootstrap": receiver["validation_text"]["accuracy_bootstrap_ci95"]},
        "gate2_validation_audio_asr_to_classifier": {"k": g2_k, "n": g2_n, "wilson": p2.wilson_interval(g2_k, g2_n), "clopper_pearson": p2.clopper_pearson(g2_k, g2_n), "phase1_bootstrap": gates["gate2_details"]["accuracy_bootstrap_ci95"], "note": "El bootstrap por audio degenera en [1, 1] con 85/85; Wilson y Clopper-Pearson dan la incertidumbre real."},
    }
    minds = [r for r in rows if r["dataset"] == "minds14"]
    fleurs = [r for r in rows if r["dataset"] == "fleurs"]
    by_cond_minds: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in minds:
        by_cond_minds[r["condition"]][r["sample_id"]] = r
    sample_ids = sorted(by_cond_minds["original"])
    truth = {sid: by_cond_minds["original"][sid]["intent_truth"] for sid in sample_ids}
    per_condition: dict[str, Any] = {}
    for cond in p1.CONDITIONS:
        items = by_cond_minds.get(cond, {})
        correct = [_bool(items[sid]["intent_correct"]) for sid in sample_ids]
        preds = [items[sid]["intent_pred"] for sid in sample_ids]
        k = sum(correct)
        per_condition[cond] = {
            "k": k,
            "n": len(correct),
            "accuracy": k / len(correct),
            "wilson": p2.wilson_interval(k, len(correct)),
            "clopper_pearson": p2.clopper_pearson(k, len(correct)),
            "macro_f1_stratified_bootstrap": p2.stratified_bootstrap_macro_f1([truth[s] for s in sample_ids], preds, labels, n_boot=args.n_boot, seed=args.seed),
            "accuracy_delta_vs_original_stratified": p2.stratified_bootstrap_ci(np.asarray(correct, dtype=float) - np.asarray([_bool(by_cond_minds["original"][sid]["intent_correct"]) for sid in sample_ids], dtype=float), [truth[s] for s in sample_ids], n_boot=args.n_boot, seed=args.seed) if cond != "original" else None,
        }
    out["proportions"] = proportions
    out["minds14_per_condition"] = per_condition

    # ---- 2. Comparaciones emparejadas K=8 frente a Opus 6k
    by_cond_fleurs: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in fleurs:
        by_cond_fleurs[r["condition"]][r["sample_id"]] = r
    f_ids = sorted(by_cond_fleurs["original"])
    wer_k8 = [float(by_cond_fleurs["mimi_k8"][s]["wer_median"]) for s in f_ids]
    wer_op6 = [float(by_cond_fleurs["opus_6k"][s]["wer_median"]) for s in f_ids]
    cer_k8 = [float(by_cond_fleurs["mimi_k8"][s]["cer_median"]) for s in f_ids]
    cer_op6 = [float(by_cond_fleurs["opus_6k"][s]["cer_median"]) for s in f_ids]
    genders = [by_cond_fleurs["original"][s]["gender"] for s in f_ids]
    paired_fleurs = {
        "wer": p2.paired_comparison(wer_k8, wer_op6, strata=genders, n_boot=args.n_boot, seed=args.seed, higher_is_better=False),
        "cer": p2.paired_comparison(cer_k8, cer_op6, strata=genders, n_boot=args.n_boot, seed=args.seed, higher_is_better=False),
        "note": "A = MIMI K=8, B = Opus 6 kbit/s; diferencia A − B (negativa favorece a MIMI). Bootstrap estratificado por género. No es una comparación a igual bitrate de transporte.",
    }
    c_k8 = [_bool(by_cond_minds["mimi_k8"][s]["intent_correct"]) for s in sample_ids]
    c_op6 = [_bool(by_cond_minds["opus_6k"][s]["intent_correct"]) for s in sample_ids]
    b = sum(1 for a, o in zip(c_k8, c_op6) if a and not o)
    c = sum(1 for a, o in zip(c_k8, c_op6) if o and not a)
    paired_minds = {
        "both_correct": sum(1 for a, o in zip(c_k8, c_op6) if a and o),
        "k8_only": b,
        "opus6k_only": c,
        "neither": sum(1 for a, o in zip(c_k8, c_op6) if not a and not o),
        "mcnemar_exact": p2.mcnemar_exact(b, c),
        "accuracy_difference_k8_minus_opus6k": p2.stratified_bootstrap_ci(np.asarray(c_k8, dtype=float) - np.asarray(c_op6, dtype=float), [truth[s] for s in sample_ids], n_boot=args.n_boot, seed=args.seed),
        "k8_only_samples": [s for s, a, o in zip(sample_ids, c_k8, c_op6) if a and not o],
        "opus6k_only_samples": [s for s, a, o in zip(sample_ids, c_k8, c_op6) if o and not a],
    }
    out["paired_k8_vs_opus6k"] = {"fleurs": paired_fleurs, "minds14": paired_minds}

    # ---- 3. Monotonicidad individual
    fleurs_mono = []
    for s in f_ids:
        seq = [float(by_cond_fleurs[c][s]["wer_median"]) for c in MIMI_ORDER]
        fleurs_mono.append({"sample_id": s, "wer_k1_k2_k4_k8": seq, "non_increasing": p2.is_monotone_non_increasing(seq)})
    minds_mono = []
    for s in sample_ids:
        seq = [1 if _bool(by_cond_minds[c][s]["intent_correct"]) else 0 for c in MIMI_ORDER]
        minds_mono.append({"sample_id": s, "correct_k1_k2_k4_k8": seq, "non_decreasing": p2.is_monotone_non_decreasing(seq)})
    out["monotonicity"] = {
        "fleurs_wer_non_increasing": {"count": sum(1 for m in fleurs_mono if m["non_increasing"]), "n": len(fleurs_mono), "violations": [m for m in fleurs_mono if not m["non_increasing"]]},
        "minds14_correctness_non_decreasing": {"count": sum(1 for m in minds_mono if m["non_decreasing"]), "n": len(minds_mono), "violations": [m for m in minds_mono if not m["non_decreasing"]]},
    }
    # ---- 4. FLEURS: proporciones de audios con WER ≥ 1 por condición con Wilson
    out["fleurs_wer_ge_1_wilson"] = {c: p2.wilson_interval(sum(1 for s in f_ids if float(by_cond_fleurs[c][s]["wer_median"]) >= 1.0), len(f_ids)) for c in p1.CONDITIONS}

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(render_md(out), encoding="utf-8")
    print(json.dumps({"gate2_wilson": proportions["gate2_validation_audio_asr_to_classifier"]["wilson"], "fleurs_k8_vs_opus6k_wer": {k: v for k, v in paired_fleurs["wer"].items() if k != "ci95"} | {"ci": paired_fleurs["wer"]["ci95"]}, "minds_k8_vs_opus6k": {k: v for k, v in paired_minds.items() if not k.endswith("_samples")}, "monotonicity": {k: (v["count"], v["n"]) for k, v in out["monotonicity"].items()}}, ensure_ascii=False, indent=2, default=str))
    return 0


def _ci(d: dict[str, Any], digits: int = 3) -> str:
    if not d or d.get("ci_low") is None:
        return "—"
    return f"[{d['ci_low']:.{digits}f}, {d['ci_high']:.{digits}f}]"


def render_md(out: dict[str, Any]) -> str:
    p = out["proportions"]
    lines = [
        "# Apéndice estadístico de la Fase 1 (recalculado desde los CSV)",
        "",
        f"- Generado: {out['created_utc']} · fuente: `{out['phase1_run']}` · bootstrap {out['n_boot']} remuestreos, semilla {out['seed']}.",
        "- Este apéndice complementa, sin modificarlo, `phase1-clean-semantic-benchmark.md`. Hashes de las entradas en el JSON adjunto.",
        "",
        "## 1. Proporciones con intervalos no degenerados",
        "",
        "| Proporción | k/n | Wilson 95 % | Clopper-Pearson 95 % | Bootstrap de Fase 1 |",
        "|---|---|---|---|---|",
    ]
    for name, d in p.items():
        lines.append(f"| {name} | {d['k']}/{d['n']} | {_ci(d['wilson'])} | {_ci(d['clopper_pearson'])} | {_ci(d['phase1_bootstrap'])} |")
    lines += ["", "La puerta 2 (85/85) no es una certeza: el límite inferior de Wilson es 0,957 y el exacto 0,958.", "", "## 2. MInDS-14 · accuracy por condición (Wilson y exacto) y macro-F1 con bootstrap estratificado por intención", "", "| Condición | k/n | Accuracy | Wilson | Clopper-Pearson | Macro-F1 [IC estratificado] | Δacc vs original [IC estratificado] |", "|---|---|---|---|---|---|---|"]
    for cond, d in out["minds14_per_condition"].items():
        f1 = d["macro_f1_stratified_bootstrap"]
        delta = d["accuracy_delta_vs_original_stratified"]
        lines.append(f"| {cond} | {d['k']}/{d['n']} | {d['accuracy']:.3f} | {_ci(d['wilson'])} | {_ci(d['clopper_pearson'])} | {f1['estimate']:.3f} {_ci(f1)} | {('%+.3f ' % delta['estimate'] + _ci(delta)) if delta else '—'} |")
    pf, pm = out["paired_k8_vs_opus6k"]["fleurs"], out["paired_k8_vs_opus6k"]["minds14"]
    lines += ["", "## 3. Comparación emparejada directa · MIMI K=8 frente a Opus 6 kbit/s", "", pf["note"], "", "| Corpus · métrica | Diferencia media (K8 − Opus6k) | IC 95 % | K8 mejor | Opus mejor | Empates | Test de signos p |", "|---|---|---|---|---|---|---|"]
    for metric in ("wer", "cer"):
        d = pf[metric]
        lines.append(f"| FLEURS · {metric.upper()} | {d['mean_difference_a_minus_b']:+.4f} | {_ci(d['ci95'], 4)} | {d['a_better']} | {d['b_better']} | {d['ties']} | {d['sign_test']['p_value']:.3f} |")
    lines += ["", f"MInDS-14 · intención: ambos aciertan {pm['both_correct']}, solo K=8 {pm['k8_only']}, solo Opus 6k {pm['opus6k_only']}, ninguno {pm['neither']}. McNemar exacto p = {pm['mcnemar_exact']['p_value']:.3f}. Diferencia de accuracy K8 − Opus6k = {pm['accuracy_difference_k8_minus_opus6k']['estimate']:+.3f} {_ci(pm['accuracy_difference_k8_minus_opus6k'])} (bootstrap estratificado por intención).", f"Audios: solo K=8 acierta {pm['k8_only_samples']}; solo Opus 6k acierta {pm['opus6k_only_samples']}.", ""]
    m = out["monotonicity"]
    lines += ["## 4. Monotonicidad individual K=1→2→4→8", "", f"- FLEURS: el WER por audio no aumenta en {m['fleurs_wer_non_increasing']['count']}/{m['fleurs_wer_non_increasing']['n']} audios. Violaciones: " + (", ".join(f"{v['sample_id']} {['%.3f' % x for x in v['wer_k1_k2_k4_k8']]}" for v in m["fleurs_wer_non_increasing"]["violations"]) or "ninguna") + ".", f"- MInDS-14: la corrección de la intención no empeora al aumentar K en {m['minds14_correctness_non_decreasing']['count']}/{m['minds14_correctness_non_decreasing']['n']} audios. Violaciones: " + (", ".join(f"{v['sample_id']} {v['correct_k1_k2_k4_k8']}" for v in m["minds14_correctness_non_decreasing"]["violations"]) or "ninguna") + ".", "", "## 5. FLEURS · fracción de audios con WER ≥ 1 (Wilson)", "", "| Condición | k/n | Wilson 95 % |", "|---|---|---|"]
    for cond, d in out["fleurs_wer_ge_1_wilson"].items():
        lines.append(f"| {cond} | {d['k']}/{d['n']} | {_ci(d)} |")
    lines += ["", "Nota: los valores previamente citados en el encargo (−0,0011; 6/8/16; 67/1/1/1; 27/30; 65/70) se han recalculado aquí desde los CSV y se comparan en el informe de la Fase 2A.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
