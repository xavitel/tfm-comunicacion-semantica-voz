"""Fase 2H-0 · Análisis del piloto de comprensión humana frente al receptor automático.

Utilidades puras (sin ``sklearn``, ``torch`` ni red) que implementan las métricas del plan 2H-0 §8 y
las puertas de §9. El clasificador congelado entra como una función ``predict_texts`` inyectada por el
script, de modo que este módulo se puede probar sin modelos.

Convenciones fijadas antes de mirar datos reales:

- Tres condiciones: ``original``, ``mimi_k2``, ``mimi_k4``. 42 enunciados × 3 × 5 = 630 ensayos.
- **Celda** = (enunciado, condición). Cinco juicios humanos por celda y **una sola** salida del
  receptor. La salida del receptor nunca se duplica cinco veces: entra una vez por celda.
- **Macro** = promedio sobre celdas del promedio de sus oyentes. **Micro** = errores totales / palabras
  de referencia totales (para el humano, sobre ensayos; para el ASR, sobre celdas). Son dos
  estadísticas distintas y se publican por separado.
- Dos normalizaciones de texto, ``historic`` y ``numeric`` (:mod:`largesc_mimi_lab.textnorm`),
  aplicadas por igual a referencia, humano y ASR. El WER puede superar 1 y no se recorta.
- Bootstrap **cruzado**: se remuestrean a la vez enunciados (con reemplazo, estratificado por corpus)
  y oyentes (con reemplazo, estratificado por lista), conservando las observaciones existentes. Las
  cantidades del receptor heredan solo la multiplicidad de enunciados.
- ``humano recupera / receptor falla`` = al menos 4 de 5 oyentes aciertan la intención y el receptor
  falla (umbral expresado como proporción ≥ 0,8 para que sobreviva al remuestreo). Se informa también
  el recuento pareado inverso y la diferencia neta.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import textnorm as tn
from .phase1 import MINDS14_INTENTS, read_jsonl
from .phase2 import critical_recall_soft, critical_recall_strict

PHASE_TITLE = "Piloto de comprensión humana frente al receptor automático (Fase 2H-0)"

CONDITIONS: tuple[str, ...] = ("original", "mimi_k2", "mimi_k4")
CONDITION_K: dict[str, int | None] = {"original": None, "mimi_k2": 2, "mimi_k4": 4}
DATASETS: tuple[str, ...] = ("fleurs", "minds14")
DEFAULT_SEED = 20260904
DEFAULT_N_BOOT = 2000
#: Intervalo PRINCIPAL (calibrado en ``docs/PHASE2H0_CI_CALIBRATION.md``): percentil cruzado en el que cada
#: copia sorteada de un enunciado cuenta como una celda propia, de modo que la réplica calcula exactamente el
#: estadístico publicado (media por audio-condición con la multiplicidad del sorteo).
CI_METHOD_MAIN = "percentil_cruzado_multiplicidad"
#: Intervalo SECUNDARIO: el percentil cruzado original, en el que las copias de un mismo enunciado se colapsan
#: en una sola celda para las medias macro (submuestreo efectivo del lado humano). Se publica por trazabilidad.
CI_METHOD_SECONDARY = "percentil_cruzado_colapsado"
#: ≥ 4 de 5 oyentes; como proporción para que la regla no dependa del tamaño de la celda remuestreada.
HUMAN_MAJORITY_THRESHOLD = 0.8
#: Umbrales exploratorios del plan §9.
GATE_INTENT_ADVANTAGE = 0.10
GATE_WER_REDUCTION = 0.10
GATE_MIN_PAIRED_CASES = 4

#: Respuestas de intención que cuentan como abstención (nunca como acierto).
ABSTENTION_VALUES: frozenset[str] = frozenset(
    {"", "no_puedo_determinarlo", "no puedo determinarlo", "no_lo_se", "no lo sé", "unknown", "abstain", "none", "null"}
)
#: Marcas admitidas en ítems críticos para "no entendido".
NOT_UNDERSTOOD_VALUES: frozenset[str] = frozenset(
    {"", "no entendido", "no_entendido", "no entendi", "no entendí", "unintelligible", "xxx", "???"}
)
#: Incidencias que invalidan el ensayo (se reprograma; nunca se excluye por fallar un audio difícil).
BLOCKING_INCIDENTS: frozenset[str] = frozenset({"playback_failed", "audio_error", "aborted", "interrupted"})


# --------------------------------------------------------------------------- #
# 1. Carga y validación de entradas
# --------------------------------------------------------------------------- #
def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _first(row: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return default


def _as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return None if number is None else int(round(number))


def _as_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value in (None, ""):
        return default
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "sí", "si", "yes", "y"):
        return True
    if text in ("0", "false", "f", "no", "n"):
        return False
    return default


def dataset_of(sample_id: str) -> str:
    """``fleurs-01520`` → ``fleurs``; ``minds-6026…`` → ``minds14``."""
    if sample_id.startswith("fleurs"):
        return "fleurs"
    if sample_id.startswith("minds"):
        return "minds14"
    raise ValueError(f"No se puede deducir el corpus de {sample_id!r}")


def _parse_json_field(value: Any) -> Any:
    if value in (None, ""):
        return None
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def load_assignment_key(path: str | Path) -> dict[str, dict[str, Any]]:
    """``assignment_key.csv`` → ``{neutral_stimulus_id: {sample_id, condition, dataset}}``."""
    out: dict[str, dict[str, Any]] = {}
    for row in _read_csv(path):
        neutral = str(_first(row, "neutral_stimulus_id", "stimulus_id", default="")).strip()
        sample_id = str(_first(row, "sample_id", default="")).strip()
        condition = str(_first(row, "condition", default="")).strip()
        if not neutral:
            continue
        if condition not in CONDITIONS:
            raise ValueError(f"Condición no permitida en 2H-0: {condition!r} ({neutral})")
        if neutral in out:
            raise ValueError(f"neutral_stimulus_id duplicado en la clave de asignación: {neutral}")
        out[neutral] = {"neutral_stimulus_id": neutral, "sample_id": sample_id, "condition": condition, "dataset": dataset_of(sample_id)}
    return out


def load_reference_adjudication(path: str | Path) -> dict[str, dict[str, Any]]:
    """``reference_adjudication.csv`` → ``{sample_id: {...}}`` con referencia adjudicada e ítems."""
    out: dict[str, dict[str, Any]] = {}
    for row in _read_csv(path):
        sample_id = str(_first(row, "sample_id", default="")).strip()
        if not sample_id:
            continue
        reference = str(_first(row, "reference_text_adjudicated", "reference_text", "adjudicated_text", default="") or "")
        items = _parse_json_field(_first(row, "critical_items", "critical_items_json")) or []
        out[sample_id] = {
            "sample_id": sample_id,
            "dataset": str(_first(row, "dataset", default=dataset_of(sample_id))),
            "reference_text": reference,
            "reference_text_dataset": str(_first(row, "reference_text_dataset", "reference_text_original", default="") or ""),
            "reference_kind": str(_first(row, "reference_kind", default="") or ""),
            "reference_status": str(_first(row, "reference_status", "reference_label", default="valid")).strip().lower(),
            "reference_note": str(_first(row, "reference_note", "reference_notes", "motivo", default="") or ""),
            "intent": (str(_first(row, "intent", "intent_official", default="") or "") or None),
            "critical_items": [_normalize_critical_item(item, index) for index, item in enumerate(items)],
            "duration_seconds": _as_float(_first(row, "duration_seconds")),
            "n_words": _as_int(_first(row, "n_words")),
            "in_gallery": _as_bool(_first(row, "in_gallery", "gallery"), default=False),
        }
    return out


def _normalize_critical_item(item: Any, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        item = {"text": str(item)}
    accepted = item.get("accepted") or item.get("accepted_variants") or []
    if isinstance(accepted, str):
        accepted = [accepted]
    return {
        "item_id": str(item.get("item_id") or item.get("id") or f"item{index + 1}"),
        "text": str(item.get("text") or item.get("value") or ""),
        "type": str(item.get("type") or "other"),
        "accepted": [str(a) for a in accepted],
    }


def load_responses(path: str | Path) -> list[dict[str, Any]]:
    """``responses.jsonl`` con el esquema declarado en el encargo; campos de tiempo opcionales."""
    rows: list[dict[str, Any]] = []
    for raw in read_jsonl(path):
        critical = raw.get("critical_items")
        rows.append(
            {
                "participant_pseudonym": str(raw.get("participant_pseudonym") or ""),
                "list_id": str(raw.get("list_id") or ""),
                "participant_slot": _as_int(raw.get("participant_slot")),
                "trial_order": _as_int(raw.get("trial_order")),
                "neutral_stimulus_id": str(raw.get("neutral_stimulus_id") or ""),
                "play_attempts": _as_int(raw.get("play_attempts")) or 0,
                "play_completed": _as_bool(raw.get("play_completed"), default=True),
                "transcript_raw": raw.get("transcript_raw") or "",
                "intent_choice": raw.get("intent_choice"),
                "critical_items": critical if isinstance(critical, (list, dict)) else _parse_json_field(critical),
                "confidence": _as_int(raw.get("confidence")),
                "incidents": _as_incidents(raw.get("incidents")),
                "response_seconds": _as_float(_first(raw, "response_seconds", "elapsed_seconds", "duration_seconds")),
                "listener_variety": raw.get("listener_variety") or raw.get("variety") or "",
            }
        )
    return rows


def _as_incidents(value: Any) -> list[str]:
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        return [value.strip().lower()]
    if isinstance(value, dict):
        return [str(k).strip().lower() for k, v in value.items() if v]
    return [str(v).strip().lower() for v in value if str(v).strip()]


def load_asr_texts(paths: Sequence[str | Path], *, rep: int = 1) -> dict[tuple[str, str], dict[str, Any]]:
    """Transcripciones ASR históricas por (``sample_id``, condición) para la repetición ``rep``.

    Se guardan además todas las repeticiones disponibles (``texts_all_reps``) para la sensibilidad de
    voto mayoritario; el análisis principal usa una sola pasada, igual que el oyente escucha una vez.
    """
    grouped: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    sources: dict[tuple[str, str], str] = {}
    for path in paths:
        for row in read_jsonl(path):
            condition = str(row.get("condition") or "")
            if condition not in CONDITIONS:
                continue
            key = (str(row.get("sample_id") or ""), condition)
            grouped[key][int(row.get("rep") or 1)] = row.get("text") or ""
            sources[key] = str(path)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for key, by_rep in grouped.items():
        if rep not in by_rep:
            continue
        out[key] = {
            "sample_id": key[0],
            "condition": key[1],
            "rep": rep,
            "text": by_rep[rep],
            "texts_all_reps": [by_rep[r] for r in sorted(by_rep)],
            "source": sources[key],
        }
    return out


# --------------------------------------------------------------------------- #
# 2. Receptor congelado (ASR + clasificador) sobre las celdas
# --------------------------------------------------------------------------- #
def receiver_rows(
    asr: Mapping[tuple[str, str], Mapping[str, Any]],
    reference: Mapping[str, Mapping[str, Any]],
    *,
    predict_texts: Callable[[Sequence[str]], Sequence[str]] | None = None,
) -> list[dict[str, Any]]:
    """Una fila por celda (enunciado, condición) con WER del ASR y predicción de intención.

    ``predict_texts`` es el clasificador congelado inyectado (lista de textos → lista de etiquetas).
    Sin él, las columnas de intención quedan a ``None``: las de WER siguen siendo válidas.
    """
    keys = sorted(k for k in asr if k[0] in reference)
    # El clasificador congelado se entrenó sobre la normalización histórica: se le da esa, no la numérica.
    historic = [tn.normalize_historic(asr[k]["text"]) for k in keys]
    predictions: list[str | None]
    if predict_texts is not None and keys:
        predictions = [None if not historic[i] else str(p) for i, p in enumerate(predict_texts([t or " " for t in historic]))]
    else:
        predictions = [None] * len(keys)
    out: list[dict[str, Any]] = []
    for index, key in enumerate(keys):
        sample_id, condition = key
        info = reference[sample_id]
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "condition": condition,
            "k": CONDITION_K[condition],
            "dataset": info["dataset"],
            "asr_text_raw": asr[key]["text"],
            "asr_rep": asr[key]["rep"],
            "asr_source": asr[key]["source"],
            "intent_truth": info["intent"],
            "receiver_prediction": predictions[index],
        }
        for mode in tn.NORMALIZATIONS:
            metrics = tn.wer_cer(info["reference_text"], asr[key]["text"], mode=mode)
            row[f"asr_wer_{mode}"] = metrics["wer"]
            row[f"asr_cer_{mode}"] = metrics["cer"]
            row[f"asr_word_errors_{mode}"] = metrics["word_errors"]
            row[f"asr_char_errors_{mode}"] = metrics["char_errors"]
            row[f"reference_words_{mode}"] = metrics["reference_words"]
            row[f"reference_chars_{mode}"] = len(tn.normalize(info["reference_text"], mode).replace(" ", ""))
        row["receiver_correct"] = (
            None if info["intent"] is None or predictions[index] is None else bool(predictions[index] == info["intent"])
        )
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
# 3. Ensayos humanos
# --------------------------------------------------------------------------- #
def _intent_choice_normalized(value: Any) -> tuple[str | None, bool]:
    """``(etiqueta, abstuvo)``. Cualquier valor de :data:`ABSTENTION_VALUES` es abstención."""
    if value is None:
        return None, True
    text = str(value).strip()
    if text.lower() in ABSTENTION_VALUES:
        return None, True
    return text, False


def score_critical_item(item: Mapping[str, Any], answer: Any) -> dict[str, Any]:
    """Puntúa un ítem crítico con las mismas equivalencias numéricas congeladas del WER numérico."""
    raw = "" if answer is None else str(answer)
    not_understood = raw.strip().lower() in NOT_UNDERSTOOD_VALUES
    expected = [item["text"], *item["accepted"]]
    canonical_answer = tn.canonicalize_numeric(raw)
    correct = False
    if not not_understood:
        for candidate in expected:
            if not candidate:
                continue
            if tn.canonicalize_numeric(candidate) == canonical_answer and canonical_answer:
                correct = True
                break
            if critical_recall_strict(candidate, raw) or critical_recall_soft(candidate, item["type"], raw):
                correct = True
                break
            if _numeric_equivalent(candidate, raw):
                correct = True
                break
    return {
        "item_id": item["item_id"],
        "type": item["type"],
        "expected": item["text"],
        "answer_raw": raw,
        "answer_numeric": canonical_answer,
        "not_understood": not_understood,
        "correct": bool(correct),
    }


#: Códigos canónicos que cuentan como parte del contenido numérico de un ítem crítico.
_NUMERIC_CODES: frozenset[str] = frozenset(
    set(tn.UNIT_WORDS.values()) | set(tn.CURRENCY_WORDS.values()) | {"pct", "punto", "grados", "c", "f", "gbp", "jpy"}
)


def _numeric_key(text: str) -> list[str]:
    return [t for t in tn.canonicalize_numeric(text).split() if any(ch.isdigit() for ch in t) or t in _NUMERIC_CODES]


def _numeric_equivalent(expected: str, answer: str) -> bool:
    """Compara la parte numérica canónica, **con su unidad** (``ocho por ciento`` ≡ ``8 %``).

    Exige la unidad: para el ítem ``veinticinco euros``, responder ``veinticinco`` no cuenta. Así el
    ítem crítico mide lo que se preguntó y no solo la cifra.
    """
    expected_key = _numeric_key(expected)
    return bool(expected_key) and expected_key == _numeric_key(answer)


def _answers_by_item(critical: Any) -> dict[str, Any]:
    if isinstance(critical, dict):
        return {str(k): v for k, v in critical.items()}
    if isinstance(critical, list):
        out: dict[str, Any] = {}
        for index, entry in enumerate(critical):
            if isinstance(entry, dict):
                key = str(entry.get("item_id") or entry.get("id") or f"item{index + 1}")
                out[key] = entry.get("answer", entry.get("value"))
            else:
                out[f"item{index + 1}"] = entry
        return out
    return {}


def build_trials(
    responses: Sequence[Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
    reference: Mapping[str, Mapping[str, Any]],
    *,
    predict_texts: Callable[[Sequence[str]], Sequence[str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(ensayos_válidos, exclusiones)``. Nunca se excluye por acertar o fallar."""
    trials: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for response in responses:
        neutral = response["neutral_stimulus_id"]
        key = assignment.get(neutral)
        if key is None:
            excluded.append({"participant_pseudonym": response["participant_pseudonym"], "neutral_stimulus_id": neutral, "reason": "estimulo_no_en_clave_de_asignacion"})
            continue
        info = reference.get(key["sample_id"])
        if info is None:
            excluded.append({"participant_pseudonym": response["participant_pseudonym"], "neutral_stimulus_id": neutral, "reason": "sin_referencia_adjudicada"})
            continue
        blocking = sorted(set(response["incidents"]) & BLOCKING_INCIDENTS)
        transcript = str(response["transcript_raw"] or "")
        choice, abstained = _intent_choice_normalized(response["intent_choice"])
        if blocking or not response["play_completed"]:
            excluded.append(
                {
                    "participant_pseudonym": response["participant_pseudonym"],
                    "neutral_stimulus_id": neutral,
                    "reason": "incidencia_reproduccion" if blocking else "reproduccion_incompleta",
                    "incidents": ";".join(blocking),
                }
            )
            continue
        if not transcript.strip() and abstained:
            excluded.append({"participant_pseudonym": response["participant_pseudonym"], "neutral_stimulus_id": neutral, "reason": "respuesta_vacia"})
            continue
        trial: dict[str, Any] = {
            "participant_pseudonym": response["participant_pseudonym"],
            "list_id": response["list_id"],
            "participant_slot": response["participant_slot"],
            "trial_order": response["trial_order"],
            "neutral_stimulus_id": neutral,
            "sample_id": key["sample_id"],
            "condition": key["condition"],
            "k": CONDITION_K[key["condition"]],
            "dataset": info["dataset"],
            "reference_status": info["reference_status"],
            "transcript_raw": transcript,
            "intent_truth": info["intent"],
            "intent_choice": choice,
            "intent_abstained": abstained,
            "intent_correct": (None if info["intent"] is None else bool(choice is not None and choice == info["intent"])),
            "confidence": response["confidence"],
            "play_attempts": response["play_attempts"],
            "repeated_playback": bool((response["play_attempts"] or 0) > 1),
            "response_seconds": response["response_seconds"],
            "incidents": ";".join(sorted(set(response["incidents"]))),
            "listener_variety": response["listener_variety"],
        }
        for mode in tn.NORMALIZATIONS:
            metrics = tn.wer_cer(info["reference_text"], transcript, mode=mode)
            trial[f"transcript_{mode}"] = tn.normalize(transcript, mode)
            trial[f"human_wer_{mode}"] = metrics["wer"]
            trial[f"human_cer_{mode}"] = metrics["cer"]
            trial[f"human_word_errors_{mode}"] = metrics["word_errors"]
            trial[f"human_char_errors_{mode}"] = metrics["char_errors"]
            trial[f"reference_words_{mode}"] = metrics["reference_words"]
            trial[f"reference_chars_{mode}"] = len(tn.normalize(info["reference_text"], mode).replace(" ", ""))
        answers = _answers_by_item(response["critical_items"])
        scored = [score_critical_item(item, answers.get(item["item_id"])) for item in info["critical_items"]]
        trial["critical_items"] = scored
        trial["critical_correct"] = sum(1 for s in scored if s["correct"])
        trial["critical_total"] = len(scored)
        trials.append(trial)
    if predict_texts is not None:
        _attach_classifier_on_human(trials, predict_texts)
    return trials, excluded


def _attach_classifier_on_human(trials: list[dict[str, Any]], predict_texts: Callable[[Sequence[str]], Sequence[str]]) -> None:
    """Diagnóstico auxiliar §5: clasificador congelado sobre la transcripción del oyente."""
    index = [i for i, t in enumerate(trials) if t["dataset"] == "minds14"]
    if not index:
        return
    texts = [trials[i]["transcript_historic"] or " " for i in index]
    predictions = list(predict_texts(texts))
    for position, i in enumerate(index):
        trial = trials[i]
        prediction = None if not trials[i]["transcript_historic"] else str(predictions[position])
        trial["clf_on_human_prediction"] = prediction
        trial["clf_on_human_correct"] = (
            None if trial["intent_truth"] is None or prediction is None else bool(prediction == trial["intent_truth"])
        )


def classifier_on_reference(
    reference: Mapping[str, Mapping[str, Any]], *, predict_texts: Callable[[Sequence[str]], Sequence[str]]
) -> list[dict[str, Any]]:
    """Diagnóstico auxiliar §5: clasificador congelado sobre la referencia adjudicada (techo textual)."""
    ids = sorted(s for s, info in reference.items() if info["dataset"] == "minds14" and info["intent"])
    if not ids:
        return []
    texts = [tn.normalize_historic(reference[s]["reference_text"]) or " " for s in ids]
    predictions = list(predict_texts(texts))
    return [
        {
            "sample_id": s,
            "intent_truth": reference[s]["intent"],
            "clf_on_reference_prediction": str(predictions[i]),
            "clf_on_reference_correct": bool(str(predictions[i]) == reference[s]["intent"]),
        }
        for i, s in enumerate(ids)
    ]


# --------------------------------------------------------------------------- #
# 4. Puertas de validez operativa (§9)
# --------------------------------------------------------------------------- #
def validity_report(
    trials: Sequence[Mapping[str, Any]],
    excluded: Sequence[Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
    receiver: Sequence[Mapping[str, Any]],
    *,
    expected_utterances: int = 42,
    expected_judgements: int = 5,
) -> dict[str, Any]:
    samples = sorted({row["sample_id"] for row in assignment.values()})
    cells = Counter((t["sample_id"], t["condition"]) for t in trials)
    expected_cells = {(row["sample_id"], row["condition"]) for row in assignment.values()}
    per_listener_samples: dict[str, Counter[str]] = defaultdict(Counter)
    for trial in trials:
        per_listener_samples[trial["participant_pseudonym"]][trial["sample_id"]] += 1
    repeats = {p: [s for s, n in counter.items() if n > 1] for p, counter in per_listener_samples.items()}
    duplicated = {p: v for p, v in repeats.items() if v}
    receiver_cells = {(row["sample_id"], row["condition"]) for row in receiver}
    checks = {
        "utterances": len(samples) == expected_utterances,
        "audio_conditions": len(expected_cells) == expected_utterances * len(CONDITIONS),
        "cells_with_expected_judgements": all(cells.get(cell, 0) == expected_judgements for cell in expected_cells),
        "no_listener_hears_two_variants": not duplicated,
        "receiver_covers_every_cell": expected_cells <= receiver_cells,
        "only_frozen_conditions": {row["condition"] for row in assignment.values()} <= set(CONDITIONS),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "utterances": len(samples),
        "audio_conditions": len(expected_cells),
        "trials": len(trials),
        "excluded": len(excluded),
        "exclusion_reasons": dict(sorted(Counter(row["reason"] for row in excluded).items())),
        "listeners": len({t["participant_pseudonym"] for t in trials}),
        "lists": dict(sorted(Counter(t["list_id"] for t in trials).items())),
        "judgements_per_cell": dict(sorted(Counter(cells.values()).items())),
        "cells_missing": sorted(str(c) for c in expected_cells - set(cells)),
        "listeners_with_repeated_utterance": {p: sorted(v) for p, v in sorted(duplicated.items())},
        "receiver_cells": len(receiver_cells),
        "repeated_playback_trials": sum(1 for t in trials if t["repeated_playback"]),
    }


# --------------------------------------------------------------------------- #
# 5. Estimadores puntuales
# --------------------------------------------------------------------------- #
def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def estimate_all(trials: Sequence[Mapping[str, Any]], receiver: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Todas las métricas escalares del plan §8, con las mismas definiciones para dato y réplica.

    Una única implementación sirve al estimador puntual y al bootstrap, de modo que el intervalo
    describe exactamente el estadístico publicado.
    """
    out: dict[str, float | None] = {}
    human_cells: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for trial in trials:
        human_cells[(trial["sample_id"], trial["condition"])].append(trial)
    receiver_by_condition: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in receiver:
        receiver_by_condition[row["condition"]].append(row)

    # --- intención MInDS -------------------------------------------------- #
    human_intent_macro: dict[str, float | None] = {}
    receiver_intent: dict[str, float | None] = {}
    for condition in CONDITIONS:
        cell_means = [
            float(np.mean([t["intent_correct"] for t in cell_trials]))
            for (sample_id, cond), cell_trials in human_cells.items()
            if cond == condition and cell_trials and cell_trials[0]["dataset"] == "minds14" and cell_trials[0]["intent_truth"]
        ]
        human_intent_macro[condition] = _mean(cell_means)
        pooled = [t["intent_correct"] for t in trials if t["condition"] == condition and t["dataset"] == "minds14" and t["intent_truth"]]
        values = [row["receiver_correct"] for row in receiver_by_condition[condition] if row["dataset"] == "minds14" and row["receiver_correct"] is not None]
        receiver_intent[condition] = _mean(values)
        out[f"minds_intent_human_macro__{condition}"] = human_intent_macro[condition]
        out[f"minds_intent_human_pooled__{condition}"] = _mean(pooled)
        out[f"minds_intent_receiver__{condition}"] = receiver_intent[condition]
        out[f"minds_intent_delta__{condition}"] = _difference(human_intent_macro[condition], receiver_intent[condition])
        out[f"minds_abstention_rate__{condition}"] = _mean(
            [1.0 if t["intent_abstained"] else 0.0 for t in trials if t["condition"] == condition and t["dataset"] == "minds14"]
        )
        out[f"minds_clf_on_human_macro__{condition}"] = _mean(
            [
                float(np.mean([t["clf_on_human_correct"] for t in cell_trials if t.get("clf_on_human_correct") is not None]))
                for (sample_id, cond), cell_trials in human_cells.items()
                if cond == condition and any(t.get("clf_on_human_correct") is not None for t in cell_trials)
            ]
        )
    for condition in ("mimi_k2", "mimi_k4"):
        out[f"minds_intent_human_vs_original__{condition}"] = _difference(human_intent_macro[condition], human_intent_macro["original"])
        out[f"minds_intent_receiver_vs_original__{condition}"] = _difference(receiver_intent[condition], receiver_intent["original"])

    # --- WER y CER -------------------------------------------------------- #
    for dataset in DATASETS:
        for mode in tn.NORMALIZATIONS:
            human_macro: dict[str, float | None] = {}
            asr_macro: dict[str, float | None] = {}
            for condition in CONDITIONS:
                cell_values = [
                    float(np.mean([t[f"human_wer_{mode}"] for t in cell_trials]))
                    for (sample_id, cond), cell_trials in human_cells.items()
                    if cond == condition and cell_trials and cell_trials[0]["dataset"] == dataset
                ]
                human_macro[condition] = _mean(cell_values)
                cell_cer = [
                    float(np.mean([t[f"human_cer_{mode}"] for t in cell_trials]))
                    for (sample_id, cond), cell_trials in human_cells.items()
                    if cond == condition and cell_trials and cell_trials[0]["dataset"] == dataset
                ]
                asr_rows = [row for row in receiver_by_condition[condition] if row["dataset"] == dataset]
                asr_macro[condition] = _mean([row[f"asr_wer_{mode}"] for row in asr_rows])
                dataset_trials = [t for t in trials if t["dataset"] == dataset and t["condition"] == condition]
                out[f"{dataset}_wer_human_macro_{mode}__{condition}"] = human_macro[condition]
                out[f"{dataset}_cer_human_macro_{mode}__{condition}"] = _mean(cell_cer)
                out[f"{dataset}_wer_human_micro_{mode}__{condition}"] = _ratio(
                    sum(t[f"human_word_errors_{mode}"] for t in dataset_trials), sum(t[f"reference_words_{mode}"] for t in dataset_trials)
                )
                out[f"{dataset}_wer_asr_macro_{mode}__{condition}"] = asr_macro[condition]
                out[f"{dataset}_cer_asr_macro_{mode}__{condition}"] = _mean([row[f"asr_cer_{mode}"] for row in asr_rows])
                out[f"{dataset}_wer_asr_micro_{mode}__{condition}"] = _ratio(
                    sum(row[f"asr_word_errors_{mode}"] for row in asr_rows), sum(row[f"reference_words_{mode}"] for row in asr_rows)
                )
                out[f"{dataset}_wer_delta_{mode}__{condition}"] = _difference(human_macro[condition], asr_macro[condition])
            for condition in ("mimi_k2", "mimi_k4"):
                out[f"{dataset}_wer_human_vs_original_{mode}__{condition}"] = _difference(human_macro[condition], human_macro["original"])
                out[f"{dataset}_wer_asr_vs_original_{mode}__{condition}"] = _difference(asr_macro[condition], asr_macro["original"])

    # --- confianza, tiempos, repeticiones, ítems críticos ------------------ #
    for condition in CONDITIONS:
        subset = [t for t in trials if t["condition"] == condition]
        out[f"confidence_mean__{condition}"] = _mean([t["confidence"] for t in subset if t["confidence"] is not None])
        out[f"response_seconds_mean__{condition}"] = _mean([t["response_seconds"] for t in subset if t["response_seconds"] is not None])
        out[f"repeated_playback_rate__{condition}"] = _mean([1.0 if t["repeated_playback"] else 0.0 for t in subset])
        totals = sum(t["critical_total"] for t in subset)
        out[f"critical_accuracy__{condition}"] = _ratio(sum(t["critical_correct"] for t in subset), totals)

    # --- recuentos pareados ----------------------------------------------- #
    counts = paired_counts(trials, receiver)
    for condition in CONDITIONS:
        entry = counts[condition]
        out[f"human_recovers_receiver_fails__{condition}"] = float(entry["human_recovers_receiver_fails"])
        out[f"receiver_recovers_human_fails__{condition}"] = float(entry["receiver_recovers_human_fails"])
        out[f"paired_net__{condition}"] = float(entry["net"])
        out[f"human_recovers_rate__{condition}"] = entry["human_recovers_rate"]
        out[f"receiver_recovers_rate__{condition}"] = entry["receiver_recovers_rate"]
    return out


def _difference(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else float(a - b)


def paired_counts(
    trials: Sequence[Mapping[str, Any]], receiver: Sequence[Mapping[str, Any]], *, threshold: float = HUMAN_MAJORITY_THRESHOLD
) -> dict[str, dict[str, Any]]:
    """Recuentos pareados por condición, sobre **toda** la selección aleatoria (§8).

    ``humano recupera / receptor falla``: proporción de oyentes correctos ≥ ``threshold`` (4/5) y
    receptor incorrecto. Se informa el inverso y la diferencia neta; no se exige que el inverso sea 0.
    """
    receiver_map = {(row["sample_id"], row["condition"]): row for row in receiver}
    cells: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for trial in trials:
        if trial["dataset"] == "minds14" and trial["intent_truth"]:
            cells[(trial["sample_id"], trial["condition"])].append(trial)
    out: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        human_recovers, receiver_recovers, evaluated = 0, 0, 0
        for (sample_id, cond), cell_trials in cells.items():
            if cond != condition:
                continue
            row = receiver_map.get((sample_id, condition))
            if row is None or row["receiver_correct"] is None:
                continue
            evaluated += 1
            human_rate = float(np.mean([t["intent_correct"] for t in cell_trials]))
            if human_rate >= threshold and not row["receiver_correct"]:
                human_recovers += 1
            if human_rate < threshold and row["receiver_correct"]:
                receiver_recovers += 1
        out[condition] = {
            "condition": condition,
            "k": CONDITION_K[condition],
            "evaluated_cells": evaluated,
            "human_recovers_receiver_fails": human_recovers,
            "receiver_recovers_human_fails": receiver_recovers,
            "net": human_recovers - receiver_recovers,
            "human_recovers_rate": _ratio(human_recovers, evaluated),
            "receiver_recovers_rate": _ratio(receiver_recovers, evaluated),
            "threshold": threshold,
        }
    return out


def paired_cell_table(trials: Sequence[Mapping[str, Any]], receiver: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Tabla por celda: promedio humano, salida del receptor y clasificación del desacuerdo."""
    receiver_map = {(row["sample_id"], row["condition"]): row for row in receiver}
    cells: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for trial in trials:
        cells[(trial["sample_id"], trial["condition"])].append(trial)
    out: list[dict[str, Any]] = []
    for (sample_id, condition), cell_trials in sorted(cells.items()):
        row = receiver_map.get((sample_id, condition), {})
        dataset = cell_trials[0]["dataset"]
        intent_values = [t["intent_correct"] for t in cell_trials if t["intent_correct"] is not None]
        human_rate = float(np.mean(intent_values)) if intent_values else None
        receiver_correct = row.get("receiver_correct")
        disagreement = "na"
        if human_rate is not None and receiver_correct is not None:
            if human_rate >= HUMAN_MAJORITY_THRESHOLD and not receiver_correct:
                disagreement = "human_recovers_receiver_fails"
            elif human_rate < HUMAN_MAJORITY_THRESHOLD and receiver_correct:
                disagreement = "receiver_recovers_human_fails"
            else:
                disagreement = "agree"
        entry = {
            "sample_id": sample_id,
            "dataset": dataset,
            "condition": condition,
            "k": CONDITION_K[condition],
            "n_judgements": len(cell_trials),
            "human_intent_rate": human_rate,
            "human_abstention_rate": float(np.mean([1.0 if t["intent_abstained"] else 0.0 for t in cell_trials])),
            "receiver_prediction": row.get("receiver_prediction"),
            "receiver_correct": receiver_correct,
            "intent_truth": cell_trials[0]["intent_truth"],
            "disagreement": disagreement,
            "confidence_mean": _mean([t["confidence"] for t in cell_trials if t["confidence"] is not None]),
            "repeated_playback": sum(1 for t in cell_trials if t["repeated_playback"]),
        }
        for mode in tn.NORMALIZATIONS:
            entry[f"human_wer_{mode}"] = _mean([t[f"human_wer_{mode}"] for t in cell_trials])
            entry[f"asr_wer_{mode}"] = row.get(f"asr_wer_{mode}")
        out.append(entry)
    return out


# --------------------------------------------------------------------------- #
# 6. Bootstrap cruzado por oyente y enunciado
# --------------------------------------------------------------------------- #
def bootstrap_crossed(
    trials: Sequence[Mapping[str, Any]],
    receiver: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    secondary: bool = True,
) -> dict[str, Any]:
    """Bootstrap percentil remuestreando **a la vez** enunciados y oyentes.

    - Enunciados: con reemplazo, estratificado por corpus (mantiene 28 MInDS + 14 FLEURS).
    - Oyentes: con reemplazo, estratificado por lista (mantiene el diseño de tres listas).
    - Se conservan las observaciones existentes: la réplica es el subconjunto de ensayos cuyo par
      (enunciado, oyente) fue sorteado, con su multiplicidad.
    - Las filas del receptor heredan **solo** la multiplicidad de enunciados: su salida jamás se
      multiplica por el número de oyentes.

    Se calculan dos intervalos con los **mismos sorteos** (``docs/PHASE2H0_CI_CALIBRATION.md``):

    - **Principal** (:data:`CI_METHOD_MAIN`): cada copia sorteada de un enunciado recibe una etiqueta propia,
      así que las medias macro y los recuentos pareados de la réplica ponderan cada enunciado por su
      multiplicidad, igual que el receptor. La réplica calcula el mismo estadístico que el punto.
    - **Secundario** (:data:`CI_METHOD_SECONDARY`): las copias se colapsan en una sola celda (clave
      ``(sample_id, condición)``) para las medias macro, mientras el receptor sí conserva la multiplicidad;
      es el comportamiento anterior a la calibración y se conserva por trazabilidad.

    ``ci_low``/``ci_high`` de cada métrica son el intervalo principal; el secundario va en
    ``ci_low_secondary``/``ci_high_secondary``. Con ``secondary=False`` se omite su cálculo (mitad de coste;
    los campos secundarios quedan a ``None``); el análisis publicado siempre calcula ambos.
    """
    point = estimate_all(trials, receiver)
    if not trials:
        return {
            "n_boot": 0,
            "seed": seed,
            "alpha": alpha,
            "metrics": {},
            "point": point,
            "ci_method": CI_METHOD_MAIN,
            "ci_method_secondary": CI_METHOD_SECONDARY,
        }
    by_pair: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for trial in trials:
        by_pair[(trial["sample_id"], trial["participant_pseudonym"])].append(trial)
    receiver_by_sample: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in receiver:
        receiver_by_sample[row["sample_id"]].append(row)
    samples_by_dataset: dict[str, list[str]] = defaultdict(list)
    for sample_id in sorted({t["sample_id"] for t in trials}):
        samples_by_dataset[dataset_of(sample_id)].append(sample_id)
    listeners_by_list: dict[str, list[str]] = defaultdict(list)
    for pseudonym, list_id in sorted({(t["participant_pseudonym"], t["list_id"]) for t in trials}):
        listeners_by_list[list_id].append(pseudonym)

    # Copias etiquetadas por (enunciado, número de copia), creadas una sola vez y reutilizadas entre réplicas.
    tagged_trials: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    tagged_receiver: dict[tuple[str, int], list[Mapping[str, Any]]] = {}

    def _tagged(sample_id: str, pseudonym: str, copy: int) -> list[Mapping[str, Any]]:
        key = (sample_id, pseudonym, copy)
        cached = tagged_trials.get(key)
        if cached is None:
            tag = f"{sample_id}#b{copy}"
            cached = [{**t, "sample_id": tag} for t in by_pair.get((sample_id, pseudonym), ())]
            tagged_trials[key] = cached
        return cached

    def _tagged_receiver(sample_id: str, copy: int) -> list[Mapping[str, Any]]:
        key = (sample_id, copy)
        cached = tagged_receiver.get(key)
        if cached is None:
            tag = f"{sample_id}#b{copy}"
            cached = [{**row, "sample_id": tag} for row in receiver_by_sample.get(sample_id, ())]
            tagged_receiver[key] = cached
        return cached

    rng = np.random.default_rng(seed)
    replicates: dict[str, list[float]] = defaultdict(list)
    replicates_secondary: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        drawn_samples: list[str] = []
        for dataset in sorted(samples_by_dataset):
            pool = samples_by_dataset[dataset]
            drawn_samples += [pool[i] for i in rng.integers(0, len(pool), size=len(pool))]
        drawn_listeners: list[str] = []
        for list_id in sorted(listeners_by_list):
            pool = listeners_by_list[list_id]
            drawn_listeners += [pool[i] for i in rng.integers(0, len(pool), size=len(pool))]
        replicate_trials: list[Mapping[str, Any]] = []
        replicate_receiver: list[Mapping[str, Any]] = []
        collapsed_trials: list[Mapping[str, Any]] = []
        collapsed_receiver: list[Mapping[str, Any]] = []
        copies: Counter[str] = Counter()
        for sample_id in drawn_samples:
            copy = copies[sample_id]
            copies[sample_id] += 1
            replicate_receiver += _tagged_receiver(sample_id, copy)
            if secondary:
                collapsed_receiver += receiver_by_sample.get(sample_id, [])
            for pseudonym in drawn_listeners:
                replicate_trials += _tagged(sample_id, pseudonym, copy)
                if secondary:
                    collapsed_trials += by_pair.get((sample_id, pseudonym), ())
        for name, value in estimate_all(replicate_trials, replicate_receiver).items():
            if value is not None and math.isfinite(value):
                replicates[name].append(float(value))
        if secondary:
            for name, value in estimate_all(collapsed_trials, collapsed_receiver).items():
                if value is not None and math.isfinite(value):
                    replicates_secondary[name].append(float(value))
    metrics: dict[str, Any] = {}
    for name, estimate in point.items():
        values = np.asarray(replicates.get(name, []), dtype=np.float64)
        secondary_values = np.asarray(replicates_secondary.get(name, []), dtype=np.float64)
        metrics[name] = {
            "estimate": estimate,
            "ci_low": float(np.percentile(values, 100 * alpha / 2)) if values.size else None,
            "ci_high": float(np.percentile(values, 100 * (1 - alpha / 2))) if values.size else None,
            "boot_mean": float(values.mean()) if values.size else None,
            "boot_std": float(values.std(ddof=1)) if values.size > 1 else None,
            "n_replicates": int(values.size),
            "ci_method": CI_METHOD_MAIN,
            "ci_low_secondary": float(np.percentile(secondary_values, 100 * alpha / 2)) if secondary_values.size else None,
            "ci_high_secondary": float(np.percentile(secondary_values, 100 * (1 - alpha / 2))) if secondary_values.size else None,
            "boot_std_secondary": float(secondary_values.std(ddof=1)) if secondary_values.size > 1 else None,
            "n_replicates_secondary": int(secondary_values.size),
            "ci_method_secondary": CI_METHOD_SECONDARY if secondary else None,
        }
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": alpha,
        "ci_method": CI_METHOD_MAIN,
        "ci_method_secondary": CI_METHOD_SECONDARY if secondary else None,
        "algorithm": (
            "bootstrap percentil cruzado: enunciados con reemplazo estratificados por corpus y oyentes con reemplazo "
            "estratificados por lista; la réplica conserva los ensayos observados del producto sorteado y las filas del "
            "receptor heredan solo la multiplicidad de enunciados. Intervalo principal "
            f"`{CI_METHOD_MAIN}`: cada copia sorteada de un enunciado es una celda propia, de modo que la réplica "
            "calcula exactamente el estadístico publicado (calibrado en docs/PHASE2H0_CI_CALIBRATION.md). Intervalo "
            f"secundario `{CI_METHOD_SECONDARY}`: las copias de un enunciado se colapsan en una celda para las medias "
            "macro (método previo, publicado por trazabilidad)"
        ),
        "point": point,
        "metrics": metrics,
    }


# --------------------------------------------------------------------------- #
# 7. Sensibilidades
# --------------------------------------------------------------------------- #
def sensitivity_by_list(trials: Sequence[Mapping[str, Any]], receiver: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Estimaciones repetidas usando solo los oyentes de cada lista (§8)."""
    out: list[dict[str, Any]] = []
    for list_id in sorted({t["list_id"] for t in trials}):
        subset = [t for t in trials if t["list_id"] == list_id]
        samples = {t["sample_id"] for t in subset}
        estimates = estimate_all(subset, [row for row in receiver if row["sample_id"] in samples])
        out.append({"list_id": list_id, "trials": len(subset), **estimates})
    return out


def sensitivity_excluding_repeats(trials: Sequence[Mapping[str, Any]], receiver: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Repite el estimador dejando fuera los ensayos con reproducción repetida observada (§7)."""
    kept = [t for t in trials if not t["repeated_playback"]]
    return {
        "excluded_trials": len(trials) - len(kept),
        "kept_trials": len(kept),
        "estimates": estimate_all(kept, receiver),
    }


def sensitivity_by_variety(trials: Sequence[Mapping[str, Any]], receiver: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Descriptivo exploratorio por variedad declarada; sin causalidad ni muchos estratos (§5)."""
    out: list[dict[str, Any]] = []
    for variety in sorted({(t["listener_variety"] or "sin_declarar") for t in trials}):
        subset = [t for t in trials if (t["listener_variety"] or "sin_declarar") == variety]
        samples = {t["sample_id"] for t in subset}
        out.append(
            {
                "listener_variety": variety,
                "listeners": len({t["participant_pseudonym"] for t in subset}),
                "trials": len(subset),
                **{k: v for k, v in estimate_all(subset, [r for r in receiver if r["sample_id"] in samples]).items() if k.startswith("minds_intent")},
            }
        )
    return out


def critical_items_by_type(trials: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Exactitud de ítems críticos por tipo y condición, con denominadores explícitos (§5)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for trial in trials:
        for item in trial["critical_items"]:
            grouped[(item["type"], trial["condition"])].append(item)
    return [
        {
            "type": item_type,
            "condition": condition,
            "n_items": len(items),
            "correct": sum(1 for i in items if i["correct"]),
            "not_understood": sum(1 for i in items if i["not_understood"]),
            "accuracy": _ratio(sum(1 for i in items if i["correct"]), len(items)),
        }
        for (item_type, condition), items in sorted(grouped.items())
    ]


# --------------------------------------------------------------------------- #
# 8. Decisión (§9)
# --------------------------------------------------------------------------- #
def decision(bootstrap: Mapping[str, Any], counts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Aplica los umbrales exploratorios de §9. Nunca afirma equivalencia humano–máquina."""
    metrics = bootstrap["metrics"]
    findings: list[dict[str, Any]] = []
    for condition in ("mimi_k2", "mimi_k4"):
        intent = metrics.get(f"minds_intent_delta__{condition}", {})
        wer = metrics.get(f"fleurs_wer_delta_numeric__{condition}", {})
        entry = counts.get(condition, {})
        intent_gate = intent.get("estimate") is not None and intent["estimate"] >= GATE_INTENT_ADVANTAGE
        wer_gate = wer.get("estimate") is not None and wer["estimate"] <= -GATE_WER_REDUCTION
        paired_gate = (
            entry.get("human_recovers_receiver_fails", 0) >= GATE_MIN_PAIRED_CASES
            and entry.get("human_recovers_receiver_fails", 0) > entry.get("receiver_recovers_human_fails", 0)
        )
        interval_excludes_zero = (
            intent.get("ci_low") is not None and intent["ci_low"] > 0.0
        )
        findings.append(
            {
                "condition": condition,
                "intent_delta": intent.get("estimate"),
                "intent_ci": [intent.get("ci_low"), intent.get("ci_high")],
                "intent_gate_met": bool(intent_gate),
                "fleurs_wer_delta_numeric": wer.get("estimate"),
                "fleurs_wer_ci": [wer.get("ci_low"), wer.get("ci_high")],
                "wer_gate_met": bool(wer_gate),
                "paired_gate_met": bool(paired_gate),
                "intent_interval_excludes_zero": bool(interval_excludes_zero),
                "human_recovers_receiver_fails": entry.get("human_recovers_receiver_fails"),
                "receiver_recovers_human_fails": entry.get("receiver_recovers_human_fails"),
            }
        )
    relevant = [f for f in findings if (f["intent_gate_met"] or f["wer_gate_met"]) and f["paired_gate_met"] and f["intent_interval_excludes_zero"]]
    inconclusive = [f for f in findings if (f["intent_gate_met"] or f["wer_gate_met"]) and not (f["paired_gate_met"] and f["intent_interval_excludes_zero"])]
    if relevant:
        status, note = "DISCREPANCY_RELEVANT", "Al menos un K supera un umbral con evidencia pareada concordante e intervalo que excluye el cero."
    elif inconclusive:
        status, note = "INCONCLUSIVE", "Algún umbral se supera puntualmente pero el intervalo incluye el cero o los recuentos pareados no concuerdan."
    else:
        status, note = "NO_DISCREPANCY_DETECTED", (
            "Ningún K supera los umbrales exploratorios. No se afirma equivalencia humano–máquina: el panel puede ser insuficiente."
        )
    return {
        "status": status,
        "note": note,
        "ci_method": bootstrap.get("ci_method", CI_METHOD_MAIN),
        "thresholds": {
            "intent_advantage": GATE_INTENT_ADVANTAGE,
            "fleurs_wer_reduction": GATE_WER_REDUCTION,
            "min_paired_cases": GATE_MIN_PAIRED_CASES,
            "human_majority": HUMAN_MAJORITY_THRESHOLD,
        },
        "findings": findings,
    }


# --------------------------------------------------------------------------- #
# 9. Generador de datos simulados (validación del análisis)
# --------------------------------------------------------------------------- #
def simulate_pilot(
    *,
    seed: int = DEFAULT_SEED,
    n_minds: int = 28,
    n_fleurs: int = 14,
    n_listeners: int = 15,
    n_lists: int = 3,
    receiver_intent_accuracy: Mapping[str, float] | None = None,
    human_intent_gain: Mapping[str, float] | None = None,
    asr_wer: Mapping[str, float] | None = None,
    human_wer_gain: Mapping[str, float] | None = None,
    listener_sd: float = 0.05,
    utterance_sd: float = 0.05,
    with_critical_items: bool = True,
    repeated_playback_rate: float = 0.02,
    incident_rate: float = 0.01,
) -> dict[str, Any]:
    """Piloto sintético con efecto humano **conocido**, para validar que el análisis lo recupera.

    ``human_intent_gain[condición]`` es la ventaja humana verdadera en puntos de proporción sobre la
    accuracy del receptor en esa condición (p. ej. ``{"mimi_k2": 0.15}``). ``human_wer_gain`` es la
    reducción verdadera de WER humano frente al ASR (positiva = el humano mejora).

    Devuelve ``responses``, ``assignment``, ``reference``, ``asr`` y ``truth`` ya en el formato que
    consumen :func:`load_responses` y compañía, más los ficheros escribibles con
    :func:`write_simulated_inputs`.
    """
    receiver_intent_accuracy = dict(receiver_intent_accuracy or {"original": 0.95, "mimi_k2": 0.70, "mimi_k4": 0.85})
    human_intent_gain = dict(human_intent_gain or {"original": 0.0, "mimi_k2": 0.0, "mimi_k4": 0.0})
    asr_wer = dict(asr_wer or {"original": 0.10, "mimi_k2": 0.45, "mimi_k4": 0.25})
    human_wer_gain = dict(human_wer_gain or {"original": 0.0, "mimi_k2": 0.0, "mimi_k4": 0.0})
    rng = np.random.default_rng(seed)

    samples: list[dict[str, Any]] = []
    for index in range(n_minds):
        intent = MINDS14_INTENTS[index % len(MINDS14_INTENTS)]
        samples.append({"sample_id": f"minds-sim{index:04d}", "dataset": "minds14", "intent": intent})
    for index in range(n_fleurs):
        samples.append({"sample_id": f"fleurs-sim{index:04d}", "dataset": "fleurs", "intent": None})

    reference: dict[str, dict[str, Any]] = {}
    for sample in samples:
        words = _simulated_reference_words(rng, sample["dataset"])
        items: list[dict[str, Any]] = []
        if with_critical_items:
            items = _simulated_critical_items(words)
        reference[sample["sample_id"]] = {
            "sample_id": sample["sample_id"],
            "dataset": sample["dataset"],
            "reference_text": " ".join(words),
            "reference_text_dataset": " ".join(words),
            "reference_kind": "human_transcription" if sample["dataset"] == "fleurs" else "dataset_transcription_google_asr_1best",
            "reference_status": "valid",
            "reference_note": "",
            "intent": sample["intent"],
            "critical_items": [_normalize_critical_item(item, i) for i, item in enumerate(items)],
            "duration_seconds": float(len(words) / 2.5),
            "n_words": len(words),
            "in_gallery": False,
        }

    # Diseño: rotación latina de condiciones por lista y enunciado.
    lists = [f"L{i + 1}" for i in range(n_lists)]
    assignment: dict[str, dict[str, Any]] = {}
    neutral_by_pair: dict[tuple[str, str], str] = {}
    for s_index, sample in enumerate(samples):
        for l_index, list_id in enumerate(lists):
            condition = CONDITIONS[(s_index + l_index) % len(CONDITIONS)]
            neutral = f"stim-{s_index:03d}-{l_index}"
            assignment[neutral] = {
                "neutral_stimulus_id": neutral,
                "sample_id": sample["sample_id"],
                "condition": condition,
                "dataset": sample["dataset"],
            }
            neutral_by_pair[(sample["sample_id"], list_id)] = neutral

    # Efectos aleatorios de oyente y enunciado (afectan a ambos lados por igual salvo el efecto humano).
    listeners: list[dict[str, Any]] = []
    per_list = max(1, n_listeners // n_lists)
    for index in range(n_listeners):
        list_id = lists[index // per_list] if index // per_list < n_lists else lists[-1]
        listeners.append(
            {
                "participant_pseudonym": f"P{index + 1:02d}",
                "list_id": list_id,
                "participant_slot": index % per_list + 1,
                "skill": float(rng.normal(0.0, listener_sd)),
                "variety": ["es-ES", "es-419", "otra"][index % 3],
            }
        )
    utterance_effect = {s["sample_id"]: float(rng.normal(0.0, utterance_sd)) for s in samples}

    asr_rows: list[dict[str, Any]] = []
    for sample in samples:
        for condition in CONDITIONS:
            target = float(np.clip(asr_wer[condition] + utterance_effect[sample["sample_id"]], 0.0, 1.0))
            text = _corrupt(rng, reference[sample["sample_id"]]["reference_text"].split(), target)
            correct = bool(rng.random() < np.clip(receiver_intent_accuracy[condition] - utterance_effect[sample["sample_id"]], 0.0, 1.0))
            asr_rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "condition": condition,
                    "rep": 1,
                    "text": text,
                    "dataset": sample["dataset"],
                    "simulated_receiver_correct": correct,
                    "intent_truth": sample["intent"],
                }
            )

    responses: list[dict[str, Any]] = []
    for listener in listeners:
        order = rng.permutation(len(samples))
        for trial_order, s_index in enumerate(order, start=1):
            sample = samples[int(s_index)]
            neutral = neutral_by_pair[(sample["sample_id"], listener["list_id"])]
            condition = assignment[neutral]["condition"]
            reference_words = reference[sample["sample_id"]]["reference_text"].split()
            human_target = float(
                np.clip(asr_wer[condition] - human_wer_gain[condition] + utterance_effect[sample["sample_id"]] + listener["skill"], 0.0, 1.0)
            )
            transcript = _corrupt(rng, reference_words, human_target)
            probability = float(
                np.clip(receiver_intent_accuracy[condition] + human_intent_gain[condition] - utterance_effect[sample["sample_id"]] + listener["skill"], 0.01, 0.99)
            )
            correct = bool(rng.random() < probability)
            if sample["intent"] is None:
                choice: str | None = None
            elif correct:
                choice = sample["intent"]
            else:
                alternatives = [i for i in MINDS14_INTENTS if i != sample["intent"]]
                choice = "no_puedo_determinarlo" if rng.random() < 0.25 else alternatives[int(rng.integers(0, len(alternatives)))]
            attempts = 2 if rng.random() < repeated_playback_rate else 1
            incident = rng.random() < incident_rate
            responses.append(
                {
                    "participant_pseudonym": listener["participant_pseudonym"],
                    "list_id": listener["list_id"],
                    "participant_slot": listener["participant_slot"],
                    "trial_order": trial_order,
                    "neutral_stimulus_id": neutral,
                    "play_attempts": attempts,
                    "play_completed": not incident,
                    "transcript_raw": "" if incident else transcript,
                    "intent_choice": choice,
                    "critical_items": _simulated_item_answers(rng, reference[sample["sample_id"]]["critical_items"], human_target),
                    "confidence": int(np.clip(round(5 - 4 * human_target + rng.normal(0, 0.4)), 1, 5)),
                    "incidents": ["playback_failed"] if incident else [],
                    "response_seconds": float(max(3.0, rng.normal(25.0 + 20.0 * human_target, 5.0))),
                    "listener_variety": listener["variety"],
                }
            )
    return {
        "responses": responses,
        "assignment": assignment,
        "reference": reference,
        "asr": asr_rows,
        "truth": {
            "seed": seed,
            "receiver_intent_accuracy": receiver_intent_accuracy,
            "human_intent_gain": human_intent_gain,
            "asr_wer": asr_wer,
            "human_wer_gain": human_wer_gain,
            "n_minds": n_minds,
            "n_fleurs": n_fleurs,
            "n_listeners": n_listeners,
            "listener_sd": listener_sd,
            "utterance_sd": utterance_sd,
        },
    }


_SIM_VOCABULARY = (
    "necesito", "mi", "tarjeta", "para", "pagar", "una", "factura", "no", "puedo", "hacer", "la", "transferencia",
    "porque", "el", "banco", "dice", "que", "hay", "un", "problema", "con", "la", "aplicación", "gracias", "quiero",
    "saber", "el", "saldo", "de", "la", "cuenta", "conjunta", "y", "los", "últimos", "movimientos",
)
_SIM_NUMERIC = ("veinticinco euros", "el ocho por ciento", "las tres y media de la tarde", "mil cuatrocientos", "tres coma cinco kilos")


def _simulated_reference_words(rng: np.random.Generator, dataset: str) -> list[str]:
    length = int(rng.integers(9, 16)) if dataset == "minds14" else int(rng.integers(16, 26))
    words = [_SIM_VOCABULARY[int(i)] for i in rng.integers(0, len(_SIM_VOCABULARY), size=length)]
    words += _SIM_NUMERIC[int(rng.integers(0, len(_SIM_NUMERIC)))].split()
    return words


def _simulated_critical_items(words: Sequence[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    numeric = [w for w in words if any(ch.isdigit() for ch in tn.canonicalize_numeric(w))]
    if numeric:
        items.append({"item_id": "num1", "text": " ".join(words[-3:]), "type": "number", "accepted": []})
    if "no" in words:
        items.append({"item_id": "neg1", "text": "no", "type": "negation", "accepted": []})
    return items


def _simulated_item_answers(rng: np.random.Generator, items: Sequence[Mapping[str, Any]], error_rate: float) -> list[dict[str, Any]]:
    answers: list[dict[str, Any]] = []
    for item in items:
        if rng.random() < error_rate:
            answers.append({"item_id": item["item_id"], "answer": "no entendido"})
        else:
            answers.append({"item_id": item["item_id"], "answer": item["text"]})
    return answers


def _corrupt(rng: np.random.Generator, words: Sequence[str], error_rate: float) -> str:
    """Corrompe la referencia con sustituciones y borrados hasta un WER esperado ``error_rate``."""
    out: list[str] = []
    for word in words:
        draw = rng.random()
        if draw < error_rate * 0.75:
            out.append(_SIM_VOCABULARY[int(rng.integers(0, len(_SIM_VOCABULARY)))])
        elif draw < error_rate:
            continue
        else:
            out.append(word)
    return " ".join(out)


def write_simulated_inputs(simulation: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Escribe el piloto simulado con los nombres de fichero del plan §10 (marcado como simulado)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    responses_path = out / "responses.jsonl"
    with responses_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in simulation["responses"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    assignment_path = out / "assignment_key.csv"
    with assignment_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["neutral_stimulus_id", "sample_id", "condition"])
        for entry in simulation["assignment"].values():
            writer.writerow([entry["neutral_stimulus_id"], entry["sample_id"], entry["condition"]])
    reference_path = out / "reference_adjudication.csv"
    with reference_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        columns = ["sample_id", "dataset", "reference_text", "reference_kind", "reference_status", "reference_note", "intent", "critical_items", "duration_seconds", "n_words"]
        writer.writerow(columns)
        for info in simulation["reference"].values():
            writer.writerow(
                [
                    info["sample_id"], info["dataset"], info["reference_text"], info["reference_kind"], info["reference_status"],
                    info["reference_note"], info["intent"] or "", json.dumps(info["critical_items"], ensure_ascii=False),
                    info["duration_seconds"], info["n_words"],
                ]
            )
    asr_path = out / "asr_simulated.jsonl"
    with asr_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in simulation["asr"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    truth_path = out / "simulation_truth.json"
    truth_path.write_text(json.dumps({"simulated": True, **simulation["truth"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "responses": responses_path,
        "assignment_key": assignment_path,
        "reference_adjudication": reference_path,
        "asr": asr_path,
        "truth": truth_path,
    }


def simulated_receiver_rows(simulation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Filas del receptor para el piloto simulado, sin clasificador: la corrección viene del generador."""
    reference = {s: dict(info) for s, info in simulation["reference"].items()}
    asr = {
        (row["sample_id"], row["condition"]): {"sample_id": row["sample_id"], "condition": row["condition"], "rep": 1, "text": row["text"], "texts_all_reps": [row["text"]], "source": "simulado"}
        for row in simulation["asr"]
    }
    rows = receiver_rows(asr, reference)
    truth = {(row["sample_id"], row["condition"]): row["simulated_receiver_correct"] for row in simulation["asr"]}
    for row in rows:
        key = (row["sample_id"], row["condition"])
        if row["intent_truth"]:
            row["receiver_correct"] = bool(truth[key])
            row["receiver_prediction"] = row["intent_truth"] if truth[key] else "<simulado_incorrecto>"
    return rows
