"""Fase 2H-0 · Calibración del intervalo de la ventaja humana de intención (humano − receptor).

Una auditoría independiente midió que el IC 95 % bootstrap percentil cruzado del contraste
``minds_intent_delta__mimi_k2`` infracubre (25/30 con efecto +0,15; 26/30 con efecto nulo). Este
script mide, con **cientos de pilotos simulados** por escenario, la cobertura, la anchura media y la
potencia de varios métodos de intervalo sobre el **mismo** estadístico publicado (media por
audio-condición, receptor una vez por celda, contraste pareado por enunciado), y sobre el mismo
generador (:func:`humanstats.simulate_pilot`) y la misma construcción de ensayos
(:func:`humanstats.build_trials`) que el análisis real.

Para que ≥ 300 pilotos × varios métodos sean viables, el bootstrap del contraste se evalúa con una
versión vectorizada del remuestreo cruzado que reproduce **exactamente** los sorteos de
:func:`humanstats.bootstrap_crossed` (misma semilla, mismo orden de estratos). La opción ``--verify``
comprueba esa igualdad contra el módulo antes de calibrar.

Métodos evaluados (todos con el mismo remuestreo cruzado salvo donde se indica):

- ``percentil_colapsado``   — método vigente antes de la calibración: al remuestrear, los enunciados
  sorteados varias veces se colapsan en una sola celda para las medias macro (defecto diagnosticado).
- ``percentil``             — percentil cruzado con multiplicidad correcta de enunciados.
- ``percentil_enunciado``   — percentil remuestreando solo enunciados (oyentes fijos).
- ``basico``                — intervalo *basic* (2·θ̂ − cuantiles) cruzado.
- ``bca``                   — BCa cruzado (aceleración por jackknife de enunciados).
- ``percentil_t``           — bootstrap-t cruzado; error típico por réplica = jackknife de enunciados.
- ``normal_t_boot``         — θ̂ ± t(n−1)·sd bootstrap cruzada.
- ``jackknife_t``           — θ̂ ± t(n−1)·se jackknife por enunciado (sin bootstrap).

Uso::

    python scripts/phase2h0-calibrate-ci.py --verify
    python scripts/phase2h0-calibrate-ci.py --n-pilots 300 --n-boot 2000 --workers 8 \
        --out-dir work/phase2h0-results/ci-calibration-<UTC>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import humanstats as hs  # noqa: E402
from largesc_mimi_lab.phase0 import utc_now_iso  # noqa: E402

CONDITIONS_OF_INTEREST = ("mimi_k2", "mimi_k4")
METHODS = ("percentil_colapsado", "percentil", "percentil_enunciado", "basico", "bca", "percentil_t", "normal_t_boot", "jackknife_t")
SCENARIOS = {
    "efecto_0.15": {"human_intent_gain": {"original": 0.0, "mimi_k2": 0.15, "mimi_k4": 0.0}, "human_wer_gain": {"original": 0.0, "mimi_k2": 0.10, "mimi_k4": 0.0}},
    "nulo": {"human_intent_gain": {"original": 0.0, "mimi_k2": 0.0, "mimi_k4": 0.0}, "human_wer_gain": {"original": 0.0, "mimi_k2": 0.0, "mimi_k4": 0.0}},
}


# --------------------------------------------------------------------------- #
# Diseño compacto del contraste de intención
# --------------------------------------------------------------------------- #
def simulate_and_build(seed: int, scenario: str, *, n_minds: int, n_fleurs: int, n_listeners: int):
    """Mismo generador y misma construcción de ensayos que ``phase2h0-analyze.py --simulate``."""
    simulation = hs.simulate_pilot(
        seed=seed,
        n_minds=n_minds,
        n_fleurs=n_fleurs,
        n_listeners=n_listeners,
        incident_rate=0.0,
        **SCENARIOS[scenario],
    )
    trials, _ = hs.build_trials(simulation["responses"], simulation["assignment"], simulation["reference"])
    receiver = hs.simulated_receiver_rows(simulation)
    return trials, receiver


def extract_design(trials, receiver) -> dict[str, Any]:
    """Matrices por condición: ``Y[u, l]`` acierto humano (NaN si el oyente no juzgó esa celda) y ``r[u]``.

    Conserva el orden de sorteo de :func:`humanstats.bootstrap_crossed`: enunciados por corpus en orden
    alfabético de corpus y de ``sample_id``; oyentes por lista en orden de (seudónimo, lista).
    """
    samples_by_dataset: dict[str, list[str]] = {}
    for sample_id in sorted({t["sample_id"] for t in trials}):
        samples_by_dataset.setdefault(hs.dataset_of(sample_id), []).append(sample_id)
    listeners_by_list: dict[str, list[str]] = {}
    for pseudonym, list_id in sorted({(t["participant_pseudonym"], t["list_id"]) for t in trials}):
        listeners_by_list.setdefault(list_id, []).append(pseudonym)
    listener_order = [p for list_id in sorted(listeners_by_list) for p in listeners_by_list[list_id]]
    listener_index = {p: i for i, p in enumerate(listener_order)}
    minds = samples_by_dataset["minds14"]
    minds_index = {s: i for i, s in enumerate(minds)}
    per_condition: dict[str, dict[str, np.ndarray]] = {}
    for condition in CONDITIONS_OF_INTEREST:
        Y = np.full((len(minds), len(listener_order)), np.nan)
        for t in trials:
            if t["condition"] == condition and t["dataset"] == "minds14" and t["intent_truth"]:
                Y[minds_index[t["sample_id"]], listener_index[t["participant_pseudonym"]]] = float(t["intent_correct"])
        r = np.full(len(minds), np.nan)
        for row in receiver:
            if row["condition"] == condition and row["dataset"] == "minds14" and row["receiver_correct"] is not None:
                r[minds_index[row["sample_id"]]] = float(row["receiver_correct"])
        per_condition[condition] = {"Y": Y, "r": r}
    return {
        "dataset_pool_sizes": [(d, len(samples_by_dataset[d])) for d in sorted(samples_by_dataset)],
        "list_pool_sizes": [(l, len(listeners_by_list[l])) for l in sorted(listeners_by_list)],
        "per_condition": per_condition,
    }


def _delta(Y: np.ndarray, r: np.ndarray, u_counts: np.ndarray, l_counts: np.ndarray, *, collapse_human: bool) -> float:
    """Contraste humano − receptor de una réplica dada por multiplicidades de enunciados y oyentes."""
    mask = ~np.isnan(Y)
    weights = mask * l_counts[None, :]
    denominator = weights.sum(axis=1)
    cell_means = np.where(denominator > 0, np.nansum(Y * weights, axis=1) / np.where(denominator > 0, denominator, 1), np.nan)
    present = u_counts > 0
    if collapse_human:
        human = float(np.nanmean(cell_means[present]))
    else:
        human = float(np.nansum(cell_means * u_counts) / u_counts[~np.isnan(cell_means)].sum())
    receiver = float(np.sum(r * u_counts) / u_counts.sum())
    return human - receiver


def _cluster_se(Y: np.ndarray, r: np.ndarray, u_counts: np.ndarray, l_counts: np.ndarray) -> float:
    """Error típico jackknife por enunciado (dejar uno fuera) del contraste dentro de una réplica.

    Los enunciados se expanden por multiplicidad: cada copia sorteada es un clúster. Los oyentes quedan
    fijos con sus multiplicidades (es el error típico *condicional* que necesita el bootstrap-t).
    """
    mask = ~np.isnan(Y)
    weights = mask * l_counts[None, :]
    denominator = weights.sum(axis=1)
    cell_means = np.nansum(Y * weights, axis=1) / np.where(denominator > 0, denominator, 1)
    d = np.repeat(cell_means - r, u_counts.astype(int))
    n = d.size
    if n < 2:
        return float("nan")
    # jackknife de la media = sd/sqrt(n) exactamente
    return float(np.std(d, ddof=1) / math.sqrt(n))


def crossed_draws(rng: np.random.Generator, design: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Un sorteo cruzado con el mismo orden de llamadas al generador que ``bootstrap_crossed``."""
    n_minds = dict(design["dataset_pool_sizes"])["minds14"]
    u_counts = np.zeros(n_minds)
    for dataset, size in design["dataset_pool_sizes"]:
        idx = rng.integers(0, size, size=size)
        if dataset == "minds14":
            u_counts = np.bincount(idx, minlength=size).astype(float)
    l_counts: list[np.ndarray] = []
    for _, size in design["list_pool_sizes"]:
        idx = rng.integers(0, size, size=size)
        l_counts.append(np.bincount(idx, minlength=size).astype(float))
    return u_counts, np.concatenate(l_counts)


def utterance_only_draws(rng: np.random.Generator, design: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    n_minds = dict(design["dataset_pool_sizes"])["minds14"]
    idx = rng.integers(0, n_minds, size=n_minds)
    n_listeners = sum(size for _, size in design["list_pool_sizes"])
    return np.bincount(idx, minlength=n_minds).astype(float), np.ones(n_listeners)


# --------------------------------------------------------------------------- #
# Intervalos
# --------------------------------------------------------------------------- #
def _t_quantile(p: float, df: int) -> float:
    from scipy.stats import t as student_t

    return float(student_t.ppf(p, df))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(p))


def jackknife_values(Y: np.ndarray, r: np.ndarray) -> np.ndarray:
    n = Y.shape[0]
    ones_l = np.ones(Y.shape[1])
    values = np.empty(n)
    for i in range(n):
        u = np.ones(n)
        u[i] = 0.0
        values[i] = _delta(Y, r, u, ones_l, collapse_human=False)
    return values


def bca_interval(theta: float, boot: np.ndarray, jack: np.ndarray, alpha: float) -> tuple[float, float]:
    """BCa de Efron: z0 por la fracción de réplicas < θ̂, aceleración por jackknife de enunciados."""
    boot = boot[np.isfinite(boot)]
    proportion = float(np.mean(boot < theta))
    proportion = min(max(proportion, 1e-6), 1 - 1e-6)
    z0 = _norm_ppf(proportion)
    centred = jack.mean() - jack
    denominator = 6.0 * (np.sum(centred**2) ** 1.5)
    acceleration = float(np.sum(centred**3) / denominator) if denominator > 0 else 0.0
    z_lo, z_hi = _norm_ppf(alpha / 2), _norm_ppf(1 - alpha / 2)

    def adjusted(z: float) -> float:
        return _norm_cdf(z0 + (z0 + z) / (1 - acceleration * (z0 + z)))

    return float(np.percentile(boot, 100 * adjusted(z_lo))), float(np.percentile(boot, 100 * adjusted(z_hi)))


def intervals_for_condition(Y: np.ndarray, r: np.ndarray, design: dict[str, Any], *, n_boot: int, seed: int, alpha: float) -> dict[str, Any]:
    n = Y.shape[0]
    ones_u, ones_l = np.ones(n), np.ones(Y.shape[1])
    theta = _delta(Y, r, ones_u, ones_l, collapse_human=False)
    se_hat = _cluster_se(Y, r, ones_u, ones_l)

    # Réplicas cruzadas: mismos sorteos para la variante colapsada y la correcta.
    rng = np.random.default_rng(seed)
    collapsed = np.empty(n_boot)
    crossed = np.empty(n_boot)
    crossed_t = np.empty(n_boot)
    for b in range(n_boot):
        u_counts, l_counts = crossed_draws(rng, design)
        collapsed[b] = _delta(Y, r, u_counts, l_counts, collapse_human=True)
        crossed[b] = _delta(Y, r, u_counts, l_counts, collapse_human=False)
        se_b = _cluster_se(Y, r, u_counts, l_counts)
        crossed_t[b] = (crossed[b] - theta) / se_b if se_b > 0 else np.nan
    rng_u = np.random.default_rng(seed)
    utterance_only = np.empty(n_boot)
    for b in range(n_boot):
        u_counts, l_counts = utterance_only_draws(rng_u, design)
        utterance_only[b] = _delta(Y, r, u_counts, l_counts, collapse_human=False)

    lo_p, hi_p = 100 * alpha / 2, 100 * (1 - alpha / 2)
    jack = jackknife_values(Y, r)
    se_jack = math.sqrt((n - 1) / n * np.sum((jack - jack.mean()) ** 2))
    t_crit = _t_quantile(1 - alpha / 2, n - 1)
    finite_t = crossed_t[np.isfinite(crossed_t)]
    out: dict[str, Any] = {
        "estimate": theta,
        "n_clusters": int(n),
        "percentil_colapsado": (float(np.percentile(collapsed, lo_p)), float(np.percentile(collapsed, hi_p))),
        "percentil": (float(np.percentile(crossed, lo_p)), float(np.percentile(crossed, hi_p))),
        "percentil_enunciado": (float(np.percentile(utterance_only, lo_p)), float(np.percentile(utterance_only, hi_p))),
        "basico": (float(2 * theta - np.percentile(crossed, hi_p)), float(2 * theta - np.percentile(crossed, lo_p))),
        "bca": bca_interval(theta, crossed, jack, alpha),
        "percentil_t": (
            float(theta - np.percentile(finite_t, hi_p) * se_hat),
            float(theta - np.percentile(finite_t, lo_p) * se_hat),
        ),
        "normal_t_boot": (float(theta - t_crit * crossed.std(ddof=1)), float(theta + t_crit * crossed.std(ddof=1))),
        "jackknife_t": (float(theta - t_crit * se_jack), float(theta + t_crit * se_jack)),
        "sd_boot_colapsado": float(collapsed.std(ddof=1)),
        "sd_boot": float(crossed.std(ddof=1)),
        "sd_boot_enunciado": float(utterance_only.std(ddof=1)),
        "se_jackknife": se_jack,
    }
    return out


# --------------------------------------------------------------------------- #
# Un piloto (función de trabajo para los procesos)
# --------------------------------------------------------------------------- #
def run_pilot(task: dict[str, Any]) -> dict[str, Any]:
    trials, receiver = simulate_and_build(
        task["seed"], task["scenario"], n_minds=task["n_minds"], n_fleurs=task["n_fleurs"], n_listeners=task["n_listeners"]
    )
    design = extract_design(trials, receiver)
    result: dict[str, Any] = {"seed": task["seed"], "scenario": task["scenario"], "conditions": {}}
    for condition in CONDITIONS_OF_INTEREST:
        Y, r = design["per_condition"][condition]["Y"], design["per_condition"][condition]["r"]
        result["conditions"][condition] = intervals_for_condition(
            Y, r, design, n_boot=task["n_boot"], seed=task["boot_seed"], alpha=task["alpha"]
        )
    return result


def verify_against_module(seed: int, *, n_boot: int, n_minds: int, n_fleurs: int, n_listeners: int) -> dict[str, Any]:
    """El método ``percentil_colapsado`` debe reproducir exactamente ``bootstrap_crossed`` del módulo."""
    trials, receiver = simulate_and_build(seed, "efecto_0.15", n_minds=n_minds, n_fleurs=n_fleurs, n_listeners=n_listeners)
    design = extract_design(trials, receiver)
    module = hs.bootstrap_crossed(trials, receiver, n_boot=n_boot, seed=seed + 1)
    report: dict[str, Any] = {"seed": seed, "n_boot": n_boot}
    for condition in CONDITIONS_OF_INTEREST:
        Y, r = design["per_condition"][condition]["Y"], design["per_condition"][condition]["r"]
        fast = intervals_for_condition(Y, r, design, n_boot=n_boot, seed=seed + 1, alpha=0.05)
        entry = module["metrics"][f"minds_intent_delta__{condition}"]
        module_ci = (entry["ci_low"], entry["ci_high"])
        module_secondary = (entry.get("ci_low_secondary"), entry.get("ci_high_secondary"))
        report[condition] = {
            "estimate_module": entry["estimate"],
            "estimate_fast": fast["estimate"],
            "module_main_ci": module_ci,
            "module_method": module.get("ci_method"),
            "fast_percentil": fast["percentil"],
            "module_secondary_ci": module_secondary,
            "module_method_secondary": module.get("ci_method_secondary"),
            "fast_percentil_colapsado": fast["percentil_colapsado"],
            "main_matches_fast_percentil": bool(np.allclose(module_ci, fast["percentil"], atol=1e-9)),
            "secondary_matches_fast_percentil_colapsado": (
                None if module_secondary[0] is None else bool(np.allclose(module_secondary, fast["percentil_colapsado"], atol=1e-9))
            ),
        }
    return report


# --------------------------------------------------------------------------- #
# Agregación
# --------------------------------------------------------------------------- #
def summarize(results: list[dict[str, Any]], truth: dict[str, dict[str, float]]) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for scenario in SCENARIOS:
        rows = [r for r in results if r["scenario"] == scenario]
        table[scenario] = {}
        for condition in CONDITIONS_OF_INTEREST:
            true_value = truth[scenario][condition]
            estimates = np.array([r["conditions"][condition]["estimate"] for r in rows])
            block: dict[str, Any] = {
                "n_pilots": len(rows),
                "truth": true_value,
                "estimate_mean": float(estimates.mean()),
                "estimate_sd": float(estimates.std(ddof=1)),
                "sd_boot_colapsado_mean": float(np.mean([r["conditions"][condition]["sd_boot_colapsado"] for r in rows])),
                "sd_boot_mean": float(np.mean([r["conditions"][condition]["sd_boot"] for r in rows])),
                "sd_boot_enunciado_mean": float(np.mean([r["conditions"][condition]["sd_boot_enunciado"] for r in rows])),
                "se_jackknife_mean": float(np.mean([r["conditions"][condition]["se_jackknife"] for r in rows])),
                "methods": {},
            }
            for method in METHODS:
                cis = np.array([r["conditions"][condition][method] for r in rows])
                lo, hi = cis[:, 0], cis[:, 1]
                covered = (lo <= true_value) & (true_value <= hi)
                n = len(rows)
                coverage = float(covered.mean())
                block["methods"][method] = {
                    "coverage": coverage,
                    "coverage_mc_se": float(math.sqrt(coverage * (1 - coverage) / n)) if n else None,
                    "covered": int(covered.sum()),
                    "width_mean": float((hi - lo).mean()),
                    "excludes_zero_rate": float(np.mean(lo > 0.0)),
                    "includes_zero_rate": float(np.mean((lo <= 0.0) & (0.0 <= hi))),
                }
            table[scenario][condition] = block
    return table


def markdown_table(summary: dict[str, Any]) -> str:
    lines = ["| Método | Escenario | Condición | n pilotos | Cobertura | (EMC) | Anchura media | Potencia / tasa IC>0 |", "|---|---|---|---|---|---|---|---|"]
    for method in METHODS:
        for scenario, conditions in summary.items():
            for condition, block in conditions.items():
                m = block["methods"][method]
                lines.append(
                    f"| {method} | {scenario} | {condition} | {block['n_pilots']} | {m['coverage']:.3f} | ±{m['coverage_mc_se']:.3f} "
                    f"| {m['width_mean']:.3f} | {m['excludes_zero_rate']:.3f} |"
                )
    return "\n".join(lines).replace(".", ",")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibra el IC de la ventaja humana de intención (2H-0).")
    parser.add_argument("--n-pilots", type=int, default=300)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed-start", type=int, default=101, help="Semillas de simulación S, S+1, … (la auditoría usó 101..130).")
    parser.add_argument("--boot-seed", type=int, default=hs.DEFAULT_SEED)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--n-minds", type=int, default=28)
    parser.add_argument("--n-fleurs", type=int, default=14)
    parser.add_argument("--n-listeners", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--verify", action="store_true", help="Solo comprobar que el bootstrap vectorizado reproduce al módulo.")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify:
        for seed in (args.seed_start, args.seed_start + 1):
            report = verify_against_module(seed, n_boot=300, n_minds=args.n_minds, n_fleurs=args.n_fleurs, n_listeners=args.n_listeners)
            print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    tasks = [
        {
            "seed": seed,
            "scenario": scenario,
            "n_boot": args.n_boot,
            "boot_seed": args.boot_seed + seed,
            "alpha": args.alpha,
            "n_minds": args.n_minds,
            "n_fleurs": args.n_fleurs,
            "n_listeners": args.n_listeners,
        }
        for scenario in SCENARIOS
        for seed in range(args.seed_start, args.seed_start + args.n_pilots)
    ]
    started = time.time()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(run_pilot, tasks, chunksize=4), start=1):
            results.append(result)
            if index % 50 == 0 or index == len(tasks):
                print(f"[{index}/{len(tasks)}] {time.time() - started:.0f}s", file=sys.stderr, flush=True)
    truth = {scenario: dict(SCENARIOS[scenario]["human_intent_gain"]) for scenario in SCENARIOS}
    summary = summarize(results, truth)
    payload = {
        "generated_at": utc_now_iso(),
        "n_pilots_per_scenario": args.n_pilots,
        "n_boot": args.n_boot,
        "seed_start": args.seed_start,
        "boot_seed_base": args.boot_seed,
        "alpha": args.alpha,
        "design": {"n_minds": args.n_minds, "n_fleurs": args.n_fleurs, "n_listeners": args.n_listeners},
        "methods": list(METHODS),
        "summary": summary,
        "elapsed_seconds": time.time() - started,
    }
    print(markdown_table(summary))
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "calibration_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
        (args.out_dir / "calibration_pilots.json").write_text(json.dumps(results, ensure_ascii=False, default=float), encoding="utf-8", newline="\n")
        (args.out_dir / "calibration_table.md").write_text(markdown_table(summary) + "\n", encoding="utf-8", newline="\n")
        print(f"Salida: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
