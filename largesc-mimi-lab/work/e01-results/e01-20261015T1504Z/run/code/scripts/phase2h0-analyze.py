"""Fase 2H-0 · Análisis reproducible del piloto humano (plan `01_PLAN_2H0_PILOTO_HUMANO.md` §8–§9).

Lee las respuestas anonimizadas del piloto, la clave de asignación, la referencia adjudicada y las
transcripciones ASR **históricas** de Fase 1/2A, aplica el clasificador congelado y escribe tablas CSV,
`summary.json`, figuras opcionales y `report.md` en el directorio indicado por ``--out-dir``.

Reglas heredadas del plan:

- La salida del receptor entra **una vez por audio-condición**; nunca se duplica cinco veces.
- Dos normalizaciones de texto (``historic`` y ``numeric``) aplicadas por igual a referencia, humano y
  ASR; macro por enunciado y micro por palabras se publican como estadísticas distintas.
- Bootstrap cruzado por oyente y enunciado, 2000 réplicas, semilla publicada; sensibilidad por lista. Intervalo
  principal ``percentil_cruzado_multiplicidad`` (calibrado en ``docs/PHASE2H0_CI_CALIBRATION.md``) e intervalo
  secundario ``percentil_cruzado_colapsado`` (método previo), ambos en ``summary.json`` y ``tables/metrics.csv``.
- Solo condiciones ``original``, ``mimi_k2`` y ``mimi_k4``.

Modo ``--simulate``: genera un piloto sintético con efecto humano conocido y lo analiza de punta a
punta. Sirve para verificar la cadena sin personas; los ficheros quedan marcados como simulados y **no
cuentan como participantes reales** (plan §10).

Uso típico (datos reales, cuando existan):

    python scripts/phase2h0-analyze.py --out-dir work/phase2h0-results/<run> \
        --responses <ruta>/responses.jsonl \
        --assignment-key <ruta>/assignment_key.csv \
        --reference-adjudication <ruta>/reference_adjudication.csv \
        --model work/phase1-results/phase1-20260902T1630Z/run/receiver/model.joblib
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import humanstats as hs  # noqa: E402
from largesc_mimi_lab import textnorm as tn  # noqa: E402
from largesc_mimi_lab.phase0 import sha256_file, utc_now_iso  # noqa: E402

#: Transcripciones ASR históricas del receptor congelado. ``validation_original.jsonl`` es
#: imprescindible para la condición ``original`` de los 28 MInDS de validación.
DEFAULT_ASR_PATHS = (
    "work/phase2-results/phase2a-20260902T1900Z/public/validation-vm/asr/validation_mimi.jsonl",
    "work/phase1-results/phase1-20260902T1630Z/run/asr/validation_original.jsonl",
    "work/phase1-results/phase1-20260902T1630Z/run/asr/campaign.jsonl",
)
DEFAULT_MODEL = "work/phase1-results/phase1-20260902T1630Z/run/receiver/model.joblib"


# --------------------------------------------------------------------------- #
# Clasificador congelado
# --------------------------------------------------------------------------- #
def load_predictor(model_path: str | Path) -> tuple[Callable[[Sequence[str]], list[str]], dict[str, Any]]:
    """Carga el `Pipeline` de sklearn y lo envuelve en ``predict_texts``; sin él el análisis sigue."""
    import joblib  # importación local: el módulo de análisis no depende de sklearn

    path = Path(model_path)
    model = joblib.load(path)

    def predict_texts(texts: Sequence[str]) -> list[str]:
        return [str(label) for label in model.predict(list(texts))]

    return predict_texts, {"path": str(path), "sha256": sha256_file(path), "class": type(model).__name__}


# --------------------------------------------------------------------------- #
# Escritura de tablas
# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    if columns is None:
        seen: list[str] = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        columns = seen
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in columns})
    return path


def _csv_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else value


def metrics_rows(bootstrap: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, entry in sorted(bootstrap["metrics"].items()):
        metric, _, condition = name.partition("__")
        rows.append(
            {
                "metric": metric,
                "condition": condition,
                "estimate": entry["estimate"],
                "ci_low": entry["ci_low"],
                "ci_high": entry["ci_high"],
                "boot_mean": entry["boot_mean"],
                "boot_std": entry["boot_std"],
                "n_replicates": entry["n_replicates"],
                "ci_method": entry.get("ci_method"),
                "ci_low_secondary": entry.get("ci_low_secondary"),
                "ci_high_secondary": entry.get("ci_high_secondary"),
                "boot_std_secondary": entry.get("boot_std_secondary"),
                "ci_method_secondary": entry.get("ci_method_secondary"),
            }
        )
    return rows


def trial_rows(trials: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensayos sin texto libre: la transcripción individual no se publica (plan §11)."""
    drop = {"transcript_raw", "transcript_historic", "transcript_numeric", "critical_items"}
    return [{k: v for k, v in trial.items() if k not in drop} for trial in trials]


# --------------------------------------------------------------------------- #
# Figuras (opcionales)
# --------------------------------------------------------------------------- #
def make_figures(bootstrap: dict[str, Any], cells: Sequence[dict[str, Any]], out_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # pragma: no cover - depende del entorno
        print(f"[figuras] matplotlib no disponible ({error}); se omiten las figuras", file=sys.stderr)
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    metrics = bootstrap["metrics"]

    def bars(axis, prefix: str, label: str) -> None:
        values, lows, highs = [], [], []
        for condition in hs.CONDITIONS:
            entry = metrics.get(f"{prefix}__{condition}", {})
            estimate = entry.get("estimate")
            values.append(0.0 if estimate is None else estimate)
            lows.append(0.0 if entry.get("ci_low") is None else estimate - entry["ci_low"])
            highs.append(0.0 if entry.get("ci_high") is None else entry["ci_high"] - estimate)
        axis.bar(list(hs.CONDITIONS), values, yerr=[lows, highs], capsize=4, color="#444444")
        axis.set_title(label, fontsize=9)
        axis.tick_params(labelsize=8)

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    bars(axes[0], "minds_intent_human_macro", "MInDS · intención humana (macro)")
    bars(axes[1], "minds_intent_receiver", "MInDS · intención del receptor")
    bars(axes[2], "minds_intent_delta", "MInDS · ventaja humana (humano − receptor)")
    axes[2].axhline(0.0, color="#999999", linewidth=0.8)
    figure.suptitle("Fase 2H-0 · intención por condición (IC 95 % bootstrap cruzado)", fontsize=10)
    figure.tight_layout()
    path = out_dir / "fig_intent_by_condition.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    written.append(path.name)

    figure, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    bars(axes[0], "fleurs_wer_human_macro_numeric", "FLEURS · WER humano (macro, numérica)")
    bars(axes[1], "fleurs_wer_asr_macro_numeric", "FLEURS · WER ASR (macro, numérica)")
    figure.suptitle("Fase 2H-0 · WER FLEURS por condición (canonicalización numérica)", fontsize=10)
    figure.tight_layout()
    path = out_dir / "fig_fleurs_wer.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    written.append(path.name)

    points = [(row["asr_wer_numeric"], row["human_wer_numeric"], row["condition"]) for row in cells if row.get("asr_wer_numeric") is not None]
    if points:
        figure, axis = plt.subplots(figsize=(4.6, 4.4))
        markers = {"original": "o", "mimi_k2": "s", "mimi_k4": "^"}
        for condition in hs.CONDITIONS:
            xs = [p[0] for p in points if p[2] == condition]
            ys = [p[1] for p in points if p[2] == condition]
            axis.scatter(xs, ys, s=18, marker=markers[condition], label=condition, alpha=0.75, edgecolor="none")
        limit = max([p[0] for p in points] + [p[1] for p in points] + [1.0])
        axis.plot([0, limit], [0, limit], color="#999999", linewidth=0.8)
        axis.set_xlabel("WER ASR (numérica)")
        axis.set_ylabel("WER humano medio de la celda (numérica)")
        axis.set_title("Por audio-condición: humano frente a ASR", fontsize=9)
        axis.legend(fontsize=8)
        figure.tight_layout()
        path = out_dir / "fig_human_vs_asr_by_cell.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        written.append(path.name)
    return written


# --------------------------------------------------------------------------- #
# Informe
# --------------------------------------------------------------------------- #
def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/d"
    if isinstance(value, bool):
        return "sí" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}".replace(".", ",")
    return str(value)


def _ci(entry: dict[str, Any] | None, digits: int = 3) -> str:
    if not entry:
        return "n/d"
    return f"{_fmt(entry.get('estimate'), digits)} [{_fmt(entry.get('ci_low'), digits)}; {_fmt(entry.get('ci_high'), digits)}]"


def write_report(path: Path, payload: dict[str, Any], bootstrap: dict[str, Any], counts: dict[str, Any], figures: Sequence[str]) -> Path:
    metrics = bootstrap["metrics"]
    validity = payload["validity"]
    lines: list[str] = []
    add = lines.append
    add(f"# {hs.PHASE_TITLE} · análisis")
    add("")
    if payload["simulated"]:
        add("> **DATOS SIMULADOS.** Este informe procede del generador sintético de `humanstats.simulate_pilot`.")
        add("> No hay participantes reales; sirve para verificar la cadena de análisis (plan §10).")
        add("")
    add(f"Generado: {payload['generated_at']}. Semilla del bootstrap: {bootstrap['seed']}. Réplicas: {bootstrap['n_boot']}.")
    add(f"Reglas de canonicalización numérica: `{payload['textnorm']['id']}`, huella `{payload['textnorm']['sha256'][:16]}…`.")
    add("")

    add("## 1. Validez operativa (§9)")
    add("")
    add(f"Puertas: **{'PASA' if validity['passed'] else 'NO PASA'}**.")
    add("")
    add("| Comprobación | Resultado |")
    add("|---|---|")
    for name, ok in validity["checks"].items():
        add(f"| {name} | {'sí' if ok else 'no'} |")
    add("")
    add(
        f"Enunciados: {validity['utterances']}. Audio-condiciones: {validity['audio_conditions']}. "
        f"Ensayos válidos: {validity['trials']}. Excluidos: {validity['excluded']} {validity['exclusion_reasons'] or ''}. "
        f"Oyentes: {validity['listeners']}. Celdas del receptor: {validity['receiver_cells']} (una por audio-condición). "
        f"Ensayos con reproducción repetida observada: {validity['repeated_playback_trials']}."
    )
    add("")

    add("## 2. MInDS · intención (principal)")
    add("")
    add("| Condición | Humano macro | Receptor | Ventaja humana | Abstenciones | Clasificador sobre texto humano |")
    add("|---|---|---|---|---|---|")
    for condition in hs.CONDITIONS:
        add(
            f"| {condition} | {_ci(metrics.get(f'minds_intent_human_macro__{condition}'))} "
            f"| {_ci(metrics.get(f'minds_intent_receiver__{condition}'))} "
            f"| {_ci(metrics.get(f'minds_intent_delta__{condition}'))} "
            f"| {_ci(metrics.get(f'minds_abstention_rate__{condition}'))} "
            f"| {_ci(metrics.get(f'minds_clf_on_human_macro__{condition}'))} |"
        )
    add("")
    add("El receptor aporta **una** observación por audio-condición; su columna no se replica por los cinco oyentes.")
    add("")

    add("## 3. WER (macro por enunciado y micro por palabras)")
    add("")
    for dataset in hs.DATASETS:
        add(f"### {dataset}")
        add("")
        add("| Normalización | Condición | Humano macro | Humano micro | ASR macro | ASR micro | Humano − ASR (macro) |")
        add("|---|---|---|---|---|---|---|")
        for mode in tn.NORMALIZATIONS:
            for condition in hs.CONDITIONS:
                add(
                    f"| {mode} | {condition} "
                    f"| {_ci(metrics.get(f'{dataset}_wer_human_macro_{mode}__{condition}'))} "
                    f"| {_ci(metrics.get(f'{dataset}_wer_human_micro_{mode}__{condition}'))} "
                    f"| {_ci(metrics.get(f'{dataset}_wer_asr_macro_{mode}__{condition}'))} "
                    f"| {_ci(metrics.get(f'{dataset}_wer_asr_micro_{mode}__{condition}'))} "
                    f"| {_ci(metrics.get(f'{dataset}_wer_delta_{mode}__{condition}'))} |"
                )
        add("")
    add(
        "Macro y micro **no** son dos estimaciones de lo mismo: la primera promedia por enunciado, la segunda divide "
        "errores totales entre palabras de referencia totales. Los denominadores también difieren entre normalizaciones "
        "(`8 %` es 1 palabra en histórica y 2 en numérica). El WER no se recorta en 1."
    )
    add("")

    add("## 4. Recuentos pareados (§8)")
    add("")
    add("| Condición | Celdas evaluadas | Humano recupera / receptor falla | Receptor recupera / mayoría humana falla | Neto |")
    add("|---|---|---|---|---|")
    for condition in hs.CONDITIONS:
        entry = counts[condition]
        add(
            f"| {condition} | {entry['evaluated_cells']} | {entry['human_recovers_receiver_fails']} "
            f"| {entry['receiver_recovers_human_fails']} | {entry['net']:+d} |"
        )
    add("")
    add(
        f"Definición preespecificada: al menos {int(round(hs.HUMAN_MAJORITY_THRESHOLD * 5))}/5 oyentes aciertan la "
        "intención y el receptor falla. Las tasas se calculan sobre toda la selección aleatoria, no solo sobre los "
        "ejemplos discrepantes. No se exige que el recuento inverso sea cero."
    )
    add("")

    add("## 5. Secundarias y sensibilidades")
    add("")
    add("| Condición | Confianza (1–5) | Tiempo de respuesta (s) | Repeticiones observadas | Ítems críticos |")
    add("|---|---|---|---|---|")
    for condition in hs.CONDITIONS:
        add(
            f"| {condition} | {_ci(metrics.get(f'confidence_mean__{condition}'), 2)} "
            f"| {_ci(metrics.get(f'response_seconds_mean__{condition}'), 1)} "
            f"| {_ci(metrics.get(f'repeated_playback_rate__{condition}'))} "
            f"| {_ci(metrics.get(f'critical_accuracy__{condition}'))} |"
        )
    add("")
    add("Sensibilidad por lista (ventaja humana de intención, sin intervalo):")
    add("")
    add("| Lista | Ensayos | original | mimi_k2 | mimi_k4 |")
    add("|---|---|---|---|---|")
    for row in payload["sensitivity_by_list"]:
        add(
            f"| {row['list_id']} | {row['trials']} "
            + "".join(f"| {_fmt(row.get(f'minds_intent_delta__{c}'))} " for c in hs.CONDITIONS)
            + "|"
        )
    add("")
    excluding = payload["sensitivity_excluding_repeats"]
    add(
        f"Excluyendo los {excluding['excluded_trials']} ensayos con reproducción repetida observada quedan "
        f"{excluding['kept_trials']} ensayos; la ventaja humana en K=2 pasa a "
        f"{_fmt(excluding['estimates'].get('minds_intent_delta__mimi_k2'))}."
    )
    if payload["classifier_on_reference"]:
        correct = sum(1 for row in payload["classifier_on_reference"] if row["clf_on_reference_correct"])
        total = len(payload["classifier_on_reference"])
        add("")
        add(
            f"Clasificador congelado sobre la referencia adjudicada (techo textual, diagnóstico auxiliar §5): "
            f"{correct}/{total} = {_fmt(correct / total if total else None)}."
        )
    add("")

    add("## 6. Decisión (§9)")
    add("")
    verdict = payload["decision"]
    add(f"**{verdict['status']}** — {verdict['note']}")
    add("")
    add("| Condición | Ventaja de intención | ≥ 0,10 | ΔWER FLEURS (numérica) | ≤ −0,10 | Pareados concordantes | IC excluye 0 |")
    add("|---|---|---|---|---|---|---|")
    for finding in verdict["findings"]:
        add(
            f"| {finding['condition']} | {_fmt(finding['intent_delta'])} "
            f"[{_fmt(finding['intent_ci'][0])}; {_fmt(finding['intent_ci'][1])}] "
            f"| {_fmt(finding['intent_gate_met'])} | {_fmt(finding['fleurs_wer_delta_numeric'])} "
            f"| {_fmt(finding['wer_gate_met'])} "
            f"| {_fmt(finding['paired_gate_met'])} ({finding['human_recovers_receiver_fails']} vs "
            f"{finding['receiver_recovers_human_fails']}) | {_fmt(finding['intent_interval_excludes_zero'])} |"
        )
    add("")
    add(
        "Los umbrales son exploratorios y sirven para priorizar trabajo, no como prueba estadística universal. Si el "
        "intervalo incluye el cero o es amplio, el resultado es INCONCLUSIVE. Si no hay diferencia, **no** se afirma "
        "equivalencia humano–máquina: el panel puede ser insuficiente."
    )
    add("")

    add("## 7. Método del bootstrap")
    add("")
    add(bootstrap["algorithm"] + ".")
    add("")
    add(
        f"Réplicas: {bootstrap['n_boot']}. Semilla: {bootstrap['seed']}. Intervalos percentil al "
        f"{int((1 - bootstrap['alpha']) * 100)} %. Intervalo principal (todas las columnas `[a; b]` de este informe y la "
        f"regla INCONCLUSIVE): `{bootstrap.get('ci_method', hs.CI_METHOD_MAIN)}`. Intervalo secundario, publicado en "
        f"`summary.json` y `tables/metrics.csv` (`ci_low_secondary`/`ci_high_secondary`): "
        f"`{bootstrap.get('ci_method_secondary', hs.CI_METHOD_SECONDARY)}`. Calibración: `docs/PHASE2H0_CI_CALIBRATION.md`."
    )
    add("")
    add("| Condición | Ventaja humana de intención | IC principal | IC secundario (percentil colapsado) |")
    add("|---|---|---|---|")
    for condition in hs.CONDITIONS:
        entry = metrics.get(f"minds_intent_delta__{condition}", {})
        add(
            f"| {condition} | {_fmt(entry.get('estimate'))} | [{_fmt(entry.get('ci_low'))}; {_fmt(entry.get('ci_high'))}] "
            f"| [{_fmt(entry.get('ci_low_secondary'))}; {_fmt(entry.get('ci_high_secondary'))}] |"
        )
    add("")

    if figures:
        add("## 8. Figuras")
        add("")
        for name in figures:
            add(f"![{name}](figures/{name})")
        add("")

    add("## 9. Entradas")
    add("")
    add("| Papel | Ruta | SHA-256 |")
    add("|---|---|---|")
    for entry in payload["inputs"]:
        add(f"| {entry['role']} | `{entry['path']}` | `{(entry.get('sha256') or '')[:16]}` |")
    add("")
    if payload["model"]:
        add(f"Clasificador congelado: `{payload['model']['path']}` (`{payload['model']['sha256'][:16]}…`, {payload['model']['class']}).")
    elif payload["simulated"]:
        add(
            "Sin clasificador real: en modo simulado el acierto del receptor lo fija el generador, y las columnas del "
            "clasificador aplicado al texto humano quedan a *n/d*."
        )
    else:
        add("Sin clasificador cargado: las columnas de intención del receptor quedan a *n/d* y las de WER siguen siendo válidas.")
    add("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_checksums(out_dir: Path) -> Path:
    entries = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    path = out_dir / "SHA256SUMS"
    path.write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in entries),
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analiza el piloto humano 2H-0 (plan §8–§9).")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directorio de salida (tablas, figuras, report.md).")
    parser.add_argument("--responses", type=Path, help="responses.jsonl del piloto.")
    parser.add_argument("--assignment-key", type=Path, help="assignment_key.csv (estímulo neutro → sample_id/condición).")
    parser.add_argument("--reference-adjudication", type=Path, help="reference_adjudication.csv.")
    parser.add_argument("--asr", type=Path, action="append", default=None, help="JSONL de transcripciones ASR históricas (repetible).")
    parser.add_argument("--asr-rep", type=int, default=1, help="Repetición del ASR usada como pasada única (por defecto 1).")
    parser.add_argument("--model", type=Path, default=None, help="model.joblib del clasificador congelado.")
    parser.add_argument("--no-model", action="store_true", help="No cargar clasificador (solo métricas de WER).")
    parser.add_argument("--n-boot", type=int, default=hs.DEFAULT_N_BOOT, help=f"Réplicas del bootstrap (por defecto {hs.DEFAULT_N_BOOT}).")
    parser.add_argument("--seed", type=int, default=hs.DEFAULT_SEED, help=f"Semilla publicada (por defecto {hs.DEFAULT_SEED}).")
    parser.add_argument("--expected-utterances", type=int, default=42)
    parser.add_argument("--expected-judgements", type=int, default=5)
    parser.add_argument("--no-figures", action="store_true", help="No generar figuras (matplotlib es opcional).")
    parser.add_argument("--simulate", action="store_true", help="Analizar un piloto SIMULADO en lugar de datos reales.")
    parser.add_argument("--simulate-seed", type=int, default=hs.DEFAULT_SEED)
    parser.add_argument("--simulate-listeners", type=int, default=15)
    parser.add_argument("--simulate-minds", type=int, default=28)
    parser.add_argument("--simulate-fleurs", type=int, default=14)
    parser.add_argument("--simulate-human-gain-k2", type=float, default=0.15, help="Ventaja humana verdadera en mimi_k2.")
    parser.add_argument("--simulate-human-gain-k4", type=float, default=0.0)
    parser.add_argument("--simulate-human-wer-gain-k2", type=float, default=0.10)
    parser.add_argument("--simulate-incident-rate", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs: list[dict[str, Any]] = []
    predict_texts: Callable[[Sequence[str]], list[str]] | None = None
    model_info: dict[str, Any] | None = None

    if args.simulate:
        simulation = hs.simulate_pilot(
            seed=args.simulate_seed,
            n_minds=args.simulate_minds,
            n_fleurs=args.simulate_fleurs,
            n_listeners=args.simulate_listeners,
            human_intent_gain={"original": 0.0, "mimi_k2": args.simulate_human_gain_k2, "mimi_k4": args.simulate_human_gain_k4},
            human_wer_gain={"original": 0.0, "mimi_k2": args.simulate_human_wer_gain_k2, "mimi_k4": 0.0},
            incident_rate=args.simulate_incident_rate,
        )
        simulated_dir = out_dir / "simulated-inputs"
        written = hs.write_simulated_inputs(simulation, simulated_dir)
        responses, assignment, reference = simulation["responses"], simulation["assignment"], simulation["reference"]
        receiver = hs.simulated_receiver_rows(simulation)
        inputs = [{"role": role, "path": path.relative_to(out_dir).as_posix(), "sha256": sha256_file(path)} for role, path in written.items()]
        expected_utterances = args.simulate_minds + args.simulate_fleurs
    else:
        missing = [name for name in ("responses", "assignment_key", "reference_adjudication") if getattr(args, name) is None]
        if missing:
            print(f"Faltan entradas obligatorias: {', '.join(missing)} (o usa --simulate).", file=sys.stderr)
            return 2
        asr_paths = [Path(p) for p in (args.asr or [ROOT / p for p in DEFAULT_ASR_PATHS])]
        absent = [str(p) for p in [args.responses, args.assignment_key, args.reference_adjudication, *asr_paths] if not Path(p).exists()]
        if absent:
            print("No existen estas entradas:\n  " + "\n  ".join(absent), file=sys.stderr)
            return 2
        responses = hs.load_responses(args.responses)
        assignment = hs.load_assignment_key(args.assignment_key)
        reference = hs.load_reference_adjudication(args.reference_adjudication)
        asr = hs.load_asr_texts(asr_paths, rep=args.asr_rep)
        model_path = None if args.no_model else Path(args.model or (ROOT / DEFAULT_MODEL))
        if model_path is not None and model_path.exists():
            predict_texts, model_info = load_predictor(model_path)
        elif model_path is not None:
            print(f"[aviso] no existe {model_path}; se continúa sin clasificador", file=sys.stderr)
        receiver = hs.receiver_rows(asr, reference, predict_texts=predict_texts)
        needed = {(entry["sample_id"], entry["condition"]) for entry in assignment.values()}
        have = {(row["sample_id"], row["condition"]) for row in receiver}
        if needed - have:
            print(f"[aviso] sin ASR histórico para {len(needed - have)} audio-condiciones: {sorted(needed - have)[:5]}", file=sys.stderr)
        inputs = [
            {"role": role, "path": str(path), "sha256": sha256_file(path)}
            for role, path in [
                ("responses", args.responses),
                ("assignment_key", args.assignment_key),
                ("reference_adjudication", args.reference_adjudication),
                *[("asr", p) for p in asr_paths],
            ]
        ]
        expected_utterances = args.expected_utterances

    trials, excluded = hs.build_trials(responses, assignment, reference, predict_texts=predict_texts)
    if not trials:
        print("No hay ensayos válidos que analizar.", file=sys.stderr)
        return 1
    expected_judgements = args.expected_judgements if not args.simulate else max(1, args.simulate_listeners // 3)

    validity = hs.validity_report(
        trials, excluded, assignment, receiver, expected_utterances=expected_utterances, expected_judgements=expected_judgements
    )
    bootstrap = hs.bootstrap_crossed(trials, receiver, n_boot=args.n_boot, seed=args.seed)
    counts = hs.paired_counts(trials, receiver)
    cells = hs.paired_cell_table(trials, receiver)
    payload: dict[str, Any] = {
        "phase": "2H-0",
        "title": hs.PHASE_TITLE,
        "generated_at": utc_now_iso(),
        "simulated": bool(args.simulate),
        "textnorm": tn.rules_fingerprint(),
        "conditions": list(hs.CONDITIONS),
        "inputs": inputs,
        "model": model_info,
        "validity": validity,
        "point_estimates": bootstrap["point"],
        "bootstrap": {k: bootstrap[k] for k in ("n_boot", "seed", "alpha", "algorithm", "ci_method", "ci_method_secondary")},
        "metrics": bootstrap["metrics"],
        "paired_counts": counts,
        "sensitivity_by_list": hs.sensitivity_by_list(trials, receiver),
        "sensitivity_excluding_repeats": hs.sensitivity_excluding_repeats(trials, receiver),
        "sensitivity_by_variety": hs.sensitivity_by_variety(trials, receiver),
        "critical_items_by_type": hs.critical_items_by_type(trials),
        "classifier_on_reference": (hs.classifier_on_reference(reference, predict_texts=predict_texts) if predict_texts else []),
    }
    payload["decision"] = hs.decision(bootstrap, counts)

    tables = out_dir / "tables"
    write_csv(tables / "metrics.csv", metrics_rows(bootstrap))
    write_csv(tables / "cells.csv", cells)
    write_csv(tables / "trials.csv", trial_rows(trials))
    write_csv(tables / "exclusions.csv", list(excluded))
    write_csv(tables / "paired_counts.csv", [counts[c] for c in hs.CONDITIONS])
    write_csv(tables / "receiver.csv", [{k: v for k, v in row.items() if k != "asr_text_raw"} for row in receiver])
    write_csv(tables / "sensitivity_by_list.csv", payload["sensitivity_by_list"])
    write_csv(tables / "sensitivity_by_variety.csv", payload["sensitivity_by_variety"])
    write_csv(tables / "critical_items_by_type.csv", payload["critical_items_by_type"])
    if payload["classifier_on_reference"]:
        write_csv(tables / "classifier_on_reference.csv", payload["classifier_on_reference"])
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    figures = [] if args.no_figures else make_figures(bootstrap, cells, out_dir / "figures")
    write_report(out_dir / "report.md", payload, bootstrap, counts, figures)
    write_checksums(out_dir)

    print(f"{'[SIMULADO] ' if args.simulate else ''}{len(trials)} ensayos, {len(excluded)} exclusiones, {len(receiver)} celdas del receptor")
    print(f"Validez §9: {'PASA' if validity['passed'] else 'NO PASA'} · decisión: {payload['decision']['status']}")
    print(f"Salida: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
