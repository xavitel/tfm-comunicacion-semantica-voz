"""Fase 2B-Lite · Addendum estadístico por audio (paso L2 de `02_PLAN_2C_PROTECCION.md`, §3 y §9).

Sustituye, como cálculo derivado, el McNemar exacto sobre 210 filas audio×semilla de
`work/claude-runs/phase2b-lite-loss-resilience.md` §3.1: esas 210 filas no son observaciones
independientes (cada uno de los 70 audios aparece 3 veces, una por semilla).

Para cada condición con pérdidas (iid05/iid10/ge05/ge10) y cada contraste sobre los 70 MInDS-14
(``adaptive-k8``, ``adaptive-k4``, ``adaptive-opus_6k``, ``k8-k8wp``; métrica ``intent_correct``) y sobre
los 30 FLEURS (``k8-k8wp``, ``k8-opus_6k``; métrica ``wer``):

1. Diferencia media pareada por audio, promediando primero las 3 semillas de cada audio y brazo.
2. Bootstrap de 2000 remuestreos por audio con reemplazo (semilla 20260902): al elegir un audio en el
   remuestreo se arrastran todas sus filas (las 3 semillas de ambos brazos), porque la diferencia por
   audio ya las promedia; remuestrear el índice del audio equivale a remuestrear su bloque completo.
3. Intervalo de confianza 95 % percentil y fracción de remuestreos con diferencia ≤ 0.
4. El mismo cálculo (media puntual + bootstrap) por separado para cada una de las 3 semillas.

Entrada única: ``eval/rows.csv`` del run ``phase2b-lite-20260902T2150Z`` (solo lectura; no se modifica
ningún archivo de ese run). No recalcula accuracies observadas ni altera el run: es un addendum derivado
(ver nota en `work/claude-runs/phase2b-lite-statistical-addendum.md`).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

MINDS_DATASET = "minds14"
FLEURS_DATASET = "fleurs"
MINDS_METRIC = "intent_correct"
FLEURS_METRIC = "wer"
CONDITIONS = ("iid05", "iid10", "ge05", "ge10")
MINDS_CONTRASTS = (("adaptive", "k8"), ("adaptive", "k4"), ("adaptive", "opus_6k"), ("k8", "k8wp"))
FLEURS_CONTRASTS = (("k8", "k8wp"), ("k8", "opus_6k"))
DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 20260902
RUN_ID = "phase2b-lite-20260902T2150Z"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows-csv", required=True, help="ruta a eval/rows.csv del run 2B-Lite (solo lectura)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric_value(row: dict[str, Any], metric: str) -> float:
    if metric == "intent_correct":
        return 1.0 if row["intent_correct"] == "True" else 0.0
    return float(row[metric])


def build_matrix(rows: list[dict[str, Any]], dataset: str, condition: str, arm: str, metric: str) -> dict[str, dict[int, float]]:
    """``sample_id -> {seed: valor de la métrica}`` filtrado a un dataset/condición/brazo."""
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for r in rows:
        if r["dataset"] == dataset and r["condition"] == condition and r["arm"] == arm:
            out[r["sample_id"]][int(r["seed"])] = metric_value(r, metric)
    return out


def paired_diffs(matrix_a: dict[str, dict[int, float]], matrix_b: dict[str, dict[int, float]]) -> tuple[list[str], list[int], np.ndarray, dict[int, np.ndarray]]:
    """Diferencia A-B por audio (media de semillas primero) y por semilla, sobre audios/semillas comunes."""
    ids = sorted(set(matrix_a) & set(matrix_b))
    if not ids:
        raise ValueError("sin audios en común entre los dos brazos")
    seeds = sorted(set.intersection(*(set(matrix_a[i]) for i in ids), *(set(matrix_b[i]) for i in ids)))
    if not seeds:
        raise ValueError("sin semillas en común entre los dos brazos")
    avg_diff = np.array([np.mean([matrix_a[i][s] for s in seeds]) - np.mean([matrix_b[i][s] for s in seeds]) for i in ids], dtype=np.float64)
    per_seed = {s: np.array([matrix_a[i][s] - matrix_b[i][s] for i in ids], dtype=np.float64) for s in seeds}
    return ids, seeds, avg_diff, per_seed


def bootstrap_by_audio(diffs: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    """Bootstrap por audio con reemplazo, IC percentil 95 % y fracción de remuestreos con diferencia <= 0.

    ``diffs[i]`` ya arrastra todas las filas del audio ``i`` (semillas promediadas, ambos brazos):
    remuestrear el índice del audio equivale a remuestrear su bloque completo de filas.
    """
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))
    return {
        "n_audio": n,
        "n_boot": n_boot,
        "seed": seed,
        "point_estimate_mean_diff": float(diffs.mean()),
        "bootstrap_mean_diff": float(boot_means.mean()),
        "ci95_percentile": [lo, hi],
        "fraction_resamples_diff_le_zero": float(np.mean(boot_means <= 0)),
    }


def compute_contrast(rows: list[dict[str, Any]], dataset: str, condition: str, arm_a: str, arm_b: str, metric: str, n_boot: int, seed: int) -> dict[str, Any]:
    matrix_a = build_matrix(rows, dataset, condition, arm_a, metric)
    matrix_b = build_matrix(rows, dataset, condition, arm_b, metric)
    ids, seeds, avg_diff, per_seed = paired_diffs(matrix_a, matrix_b)
    pooled = bootstrap_by_audio(avg_diff, n_boot, seed)
    by_seed = {str(s): bootstrap_by_audio(per_seed[s], n_boot, seed) for s in seeds}
    return {
        "dataset": dataset,
        "condition": condition,
        "contrast": f"{arm_a}-{arm_b}",
        "arm_a": arm_a,
        "arm_b": arm_b,
        "metric": metric,
        "diff_definition": f"{metric}({arm_a}) - {metric}({arm_b})",
        "n_audio": len(ids),
        "seeds": seeds,
        "pooled_seed_averaged": pooled,
        "per_seed": by_seed,
    }


def flatten_records(results: dict[str, dict[str, dict[str, dict[str, Any]]]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for dataset, by_condition in results.items():
        for condition, by_contrast in by_condition.items():
            for _, entry in by_contrast.items():
                scopes: list[tuple[str, dict[str, Any]]] = [("pooled", entry["pooled_seed_averaged"])]
                scopes += [(f"seed_{s}", entry["per_seed"][s]) for s in entry["per_seed"]]
                for scope, stat in scopes:
                    records.append(
                        {
                            "dataset": dataset,
                            "condition": condition,
                            "contrast": entry["contrast"],
                            "metric": entry["metric"],
                            "scope": scope,
                            "n_audio": stat["n_audio"],
                            "n_boot": stat["n_boot"],
                            "seed": stat["seed"],
                            "point_estimate_mean_diff": stat["point_estimate_mean_diff"],
                            "bootstrap_mean_diff": stat["bootstrap_mean_diff"],
                            "ci95_lo": stat["ci95_percentile"][0],
                            "ci95_hi": stat["ci95_percentile"][1],
                            "fraction_resamples_diff_le_zero": stat["fraction_resamples_diff_le_zero"],
                        }
                    )
    return records


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Fase 2B-Lite · Addendum estadístico por audio (bootstrap, sustituye §3.1)",
        "",
        f"- Run evaluado: `{report['run_id']}` (no modificado; `eval/rows.csv` sha256 `{report['inputs_sha256']['eval/rows.csv'][:16]}…`)",
        f"- Método: {report['method']['unit_of_resampling']}; {report['method']['n_boot']} remuestreos, semilla {report['method']['seed']}, IC {report['method']['ci']}.",
        "- **Nota**: este es un addendum derivado de desarrollo; no altera las accuracies/WER observados ni ningún artefacto de `phase2b-lite-20260902T2150Z/`. Sustituye el McNemar sobre 210 filas audio×semilla (no independientes) de `phase2b-lite-loss-resilience.md` §3.1 por bootstrap por audio, conservando juntas las 3 semillas.",
        "",
        "## MInDS-14 (70 audios, intención) — diferencia = métrica(A) − métrica(B)",
        "",
        "| Cond. | Contraste | n audio | Δ media (3 semillas) | IC 95 % percentil | fracción ≤ 0 | por semilla (Δ) |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition in CONDITIONS:
        for arm_a, arm_b in MINDS_CONTRASTS:
            entry = report["minds14"][condition][f"{arm_a}-{arm_b}"]
            pooled = entry["pooled_seed_averaged"]
            per_seed = " / ".join(f"s{s}:{entry['per_seed'][str(s)]['point_estimate_mean_diff']:+.3f}" for s in entry["seeds"])
            lines.append(
                f"| {condition} | {entry['contrast']} | {entry['n_audio']} | {pooled['point_estimate_mean_diff']:+.4f} "
                f"| [{pooled['ci95_percentile'][0]:+.4f}, {pooled['ci95_percentile'][1]:+.4f}] | {pooled['fraction_resamples_diff_le_zero']:.3f} | {per_seed} |"
            )
    lines += [
        "",
        "## FLEURS (30 audios, WER) — diferencia = WER(A) − WER(B), negativo favorece a A",
        "",
        "| Cond. | Contraste | n audio | Δ media (3 semillas) | IC 95 % percentil | fracción ≤ 0 | por semilla (Δ) |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition in CONDITIONS:
        for arm_a, arm_b in FLEURS_CONTRASTS:
            entry = report["fleurs"][condition][f"{arm_a}-{arm_b}"]
            pooled = entry["pooled_seed_averaged"]
            per_seed = " / ".join(f"s{s}:{entry['per_seed'][str(s)]['point_estimate_mean_diff']:+.4f}" for s in entry["seeds"])
            lines.append(
                f"| {condition} | {entry['contrast']} | {entry['n_audio']} | {pooled['point_estimate_mean_diff']:+.4f} "
                f"| [{pooled['ci95_percentile'][0]:+.4f}, {pooled['ci95_percentile'][1]:+.4f}] | {pooled['fraction_resamples_diff_le_zero']:.3f} | {per_seed} |"
            )
    lines += [
        "",
        "Lectura: un IC que no incluye 0 respalda una diferencia sistemática en la dirección de su signo; un IC que incluye 0, o una fracción de remuestreos ≤ 0 alejada de 0/1, se etiqueta inconcluso (§10 del plan 2C), aunque la media puntual favorezca a un brazo. `fracción ≤ 0` es la proporción de los remuestreos cuya diferencia A−B no fue positiva.",
        "",
        f"Reproducción: `../voice-manifold-explorer/.venv/Scripts/python.exe scripts/phase2b-stats-addendum.py --rows-csv work/phase2-results/{report['run_id']}/eval/rows.csv --out-dir work/phase2-results/{report['run_id']}-addendum`",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    rows_csv = Path(args.rows_csv).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(rows_csv)

    results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {"minds14": {}, "fleurs": {}}
    for condition in CONDITIONS:
        results["minds14"][condition] = {}
        for arm_a, arm_b in MINDS_CONTRASTS:
            entry = compute_contrast(rows, MINDS_DATASET, condition, arm_a, arm_b, MINDS_METRIC, args.n_boot, args.seed)
            results["minds14"][condition][entry["contrast"]] = entry
        results["fleurs"][condition] = {}
        for arm_a, arm_b in FLEURS_CONTRASTS:
            entry = compute_contrast(rows, FLEURS_DATASET, condition, arm_a, arm_b, FLEURS_METRIC, args.n_boot, args.seed)
            results["fleurs"][condition][entry["contrast"]] = entry

    report = {
        "kind": "phase2b-lite-statistical-addendum",
        "created_utc": p1.utc_now_iso(),
        "run_id": RUN_ID,
        "inputs_sha256": {"eval/rows.csv": p1.sha256_file(rows_csv)},
        "method": {
            "unit_of_resampling": "audio: cada remuestreo elige 70 (MInDS) o 30 (FLEURS) audios con reemplazo y arrastra las filas de sus 3 semillas (la diferencia por audio ya las promedia)",
            "n_boot": args.n_boot,
            "seed": args.seed,
            "ci": "percentil 95 % (2,5/97,5)",
            "replaces": "work/claude-runs/phase2b-lite-loss-resilience.md §3.1 (McNemar exacto sobre 210 filas audio×semilla no independientes)",
            "note": "Addendum derivado: no altera las accuracies/WER observados ni el run phase2b-lite-20260902T2150Z. No se presentan p-valores sobre las 210 filas como si fueran observaciones independientes.",
        },
        "minds14": results["minds14"],
        "fleurs": results["fleurs"],
    }
    p1.write_json(out / "bootstrap_by_audio.json", report)
    write_csv(out / "bootstrap_by_audio.csv", flatten_records(results))
    (out.parent.parent / "claude-runs" / "phase2b-lite-statistical-addendum.md").write_text(render_markdown(report), encoding="utf-8")
    p1.write_sha256sums(out, [p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS"])

    print(f"OK: {out}")
    for condition in CONDITIONS:
        for arm_a, arm_b in MINDS_CONTRASTS:
            e = results["minds14"][condition][f"{arm_a}-{arm_b}"]
            pooled = e["pooled_seed_averaged"]
            print(f"minds14 {condition:6s} {e['contrast']:20s} diff={pooled['point_estimate_mean_diff']:+.4f} ci95=[{pooled['ci95_percentile'][0]:+.4f},{pooled['ci95_percentile'][1]:+.4f}] frac_le0={pooled['fraction_resamples_diff_le_zero']:.3f}")
        for arm_a, arm_b in FLEURS_CONTRASTS:
            e = results["fleurs"][condition][f"{arm_a}-{arm_b}"]
            pooled = e["pooled_seed_averaged"]
            print(f"fleurs  {condition:6s} {e['contrast']:20s} diff={pooled['point_estimate_mean_diff']:+.4f} ci95=[{pooled['ci95_percentile'][0]:+.4f},{pooled['ci95_percentile'][1]:+.4f}] frac_le0={pooled['fraction_resamples_diff_le_zero']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
