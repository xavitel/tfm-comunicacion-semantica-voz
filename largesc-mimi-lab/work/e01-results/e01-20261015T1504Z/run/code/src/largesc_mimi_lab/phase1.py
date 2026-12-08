"""Fase 1 · Benchmark de preservación lingüística y semántica en canal limpio.

Utilidades puras (sin torch/moshi a nivel de módulo) compartidas por los scripts
``scripts/phase1-*.py``. Todo lo que aquí se calcula es determinista y testeable en
CPU sin modelos ni red.

Reglas del módulo:

- No importa ``torch``, ``moshi``, ``sklearn`` ni ``faster_whisper``.
- No toca la red ni audio privado.
- Terminología fijada: ``frame_rate × bits_por_token × K`` es la **tasa teórica
  bruta de tokens MIMI**, nunca un bitrate efectivo de transmisión. Para Opus se
  distingue el **bitrate CBR solicitado** del **bitrate de payload medido**
  (bytes de paquetes × 8 / duración), ninguno incluye cabeceras de transporte.
- Esta fase es una evaluación orientada a tarea; no constituye por sí sola un
  sistema completo de comunicación semántica.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .phase0 import edit_distance, raw_token_rate_bps, rms_dbfs, sha256_bytes, sha256_file, utc_now_iso, write_sha256sums  # noqa: F401
from .vad import detect_voice

PHASE_TITLE = "Benchmark de preservación lingüística y semántica en canal limpio (Fase 1)"
PHASE_SCOPE_NOTE = (
    "Evaluación orientada a tarea de cuánta información lingüística y de intención queda "
    "disponible en distintos puntos de la representación jerárquica de MIMI, con Opus CBR como "
    "control clásico y canal limpio. No constituye por sí sola un sistema completo de "
    "comunicación semántica."
)

# --------------------------------------------------------------------------- #
# Condiciones experimentales y tasas
# --------------------------------------------------------------------------- #
CONDITIONS: tuple[str, ...] = ("original", "mimi_k1", "mimi_k2", "mimi_k4", "mimi_k8", "opus_6k", "opus_12k", "opus_24k")
MIMI_CODEBOOKS: dict[str, int] = {"mimi_k1": 1, "mimi_k2": 2, "mimi_k4": 4, "mimi_k8": 8}
OPUS_BITRATES: dict[str, int] = {"opus_6k": 6_000, "opus_12k": 12_000, "opus_24k": 24_000}
MIMI_FRAME_RATE = 12.5
MIMI_BITS_PER_TOKEN = 11.0
CANONICAL_SAMPLE_RATE = 24_000

MIMI_RATE_LABEL = "tasa teórica bruta de tokens MIMI (12,5 Hz × 11 bit × K); no es bitrate efectivo de transmisión"
OPUS_REQUESTED_LABEL = "bitrate CBR solicitado a libopus (payload; sin cabeceras RTP/UDP/IP)"
OPUS_MEASURED_LABEL = "bitrate de payload Opus medido (bytes de paquetes × 8 / duración rellenada); sin cabeceras"


def condition_rate_info(condition: str) -> dict[str, Any]:
    if condition == "original":
        return {"condition": condition, "family": "reference", "rate_kind": None, "nominal_bps": None, "label": "referencia canónica sin códec"}
    if condition in MIMI_CODEBOOKS:
        k = MIMI_CODEBOOKS[condition]
        return {
            "condition": condition,
            "family": "mimi",
            "codebooks": k,
            "rate_kind": MIMI_RATE_LABEL,
            "nominal_bps": raw_token_rate_bps(codebooks=k, frame_rate=MIMI_FRAME_RATE, bits_per_token=MIMI_BITS_PER_TOKEN),
            "label": f"MIMI K={k}",
        }
    if condition in OPUS_BITRATES:
        return {
            "condition": condition,
            "family": "opus",
            "bitrate_requested_bps": OPUS_BITRATES[condition],
            "rate_kind": OPUS_REQUESTED_LABEL,
            "nominal_bps": float(OPUS_BITRATES[condition]),
            "label": f"Opus CBR {OPUS_BITRATES[condition] // 1000} kbit/s",
        }
    raise ValueError(f"Condición desconocida: {condition}")


def rate_table() -> list[dict[str, Any]]:
    """Tabla que separa tasa teórica de tokens (MIMI) y bitrate de payload (Opus)."""
    rows = []
    for condition in CONDITIONS:
        info = condition_rate_info(condition)
        rows.append(
            {
                "condition": condition,
                "family": info["family"],
                "nominal_bps": info["nominal_bps"],
                "rate_kind": info["rate_kind"],
                "comparable_as_transport_bitrate": info["family"] == "opus",
                "note": (
                    "Índices de codebook a 12,5 Hz; sin framing, índices de paquete, protección, cabeceras ni transporte."
                    if info["family"] == "mimi"
                    else "Payload de paquetes Opus de 20 ms; sin cabeceras RTP/UDP/IP." if info["family"] == "opus" else "Sin códec."
                ),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Datasets públicos fijados
# --------------------------------------------------------------------------- #
MINDS14_INTENTS: tuple[str, ...] = (
    "abroad", "address", "app_error", "atm_limit", "balance", "business_loan", "card_issues",
    "cash_deposit", "direct_debit", "freeze", "high_value_payment", "joint_account", "latest_transactions", "pay_bill",
)
FLEURS_GENDER = {0: "male", 1: "female", 2: "other"}

DATASETS: dict[str, dict[str, Any]] = {
    "fleurs": {
        "repo_id": "google/fleurs",
        "revision": "437d9e667fa3a2a08a1957f810bf2c3b5050d221",
        "config": "es_419",
        "split": "validation",
        "shard": "es_419/validation-00000-of-00001.parquet",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://huggingface.co/datasets/google/fleurs",
        "paper": "https://arxiv.org/abs/2205.12446",
        "citation": "Conneau et al. (2022). FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.",
        "source_sample_rate": 16_000,
        "reference_kind": "human_transcription",
        "reference_field": "transcription",
    },
    "minds14": {
        "repo_id": "PolyAI/minds14",
        "revision": "40ce77cb32a384e4d50a568e1ec39ac804019d33",
        "config": "es-ES",
        "split": "train",
        "shard": "es-ES/train-00000-of-00001.parquet",
        "expected_sha256": "989bf2f90676a5eb5852fe785a03b1d9b97763e0febbd0fd0a3f489afd83badf",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": "https://huggingface.co/datasets/PolyAI/minds14",
        "paper": "https://aclanthology.org/2021.emnlp-main.591/",
        "citation": "Gerz et al. (2021). Multilingual and Cross-Lingual Intent Detection from Spoken Data. EMNLP.",
        "source_sample_rate": 8_000,
        "reference_kind": "dataset_transcription_google_asr_1best",
        "reference_field": "transcription",
        "reference_caveat": (
            "Según el artículo de MInDS-14, las transcripciones se obtuvieron con Google ASR (1-best); "
            "no son transcripciones humanas. Las etiquetas de intención sí son de referencia (tarea asignada al hablante)."
        ),
    },
}


# --------------------------------------------------------------------------- #
# Texto: normalización, WER/CER
# --------------------------------------------------------------------------- #
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)

TEXT_NORMALIZATION_SPEC: dict[str, Any] = {
    "name": "phase1-es-v1",
    "steps": [
        "unicodedata.normalize('NFC')",
        "str.lower()",
        "sustituir por espacio todo carácter que no sea letra, dígito o espacio (regex [^\\w\\s]); el guion bajo también se sustituye",
        "colapsar espacios y recortar",
    ],
    "keeps": ["tildes, diéresis y ñ", "dígitos tal cual: no se convierten a palabras ni al revés", "palabras negativas y cantidades: nunca se eliminan"],
    "removes": ["puntuación, incluidas ¿ y ¡", "mayúsculas"],
    "caveat": "Si el ASR escribe una cifra con dígitos y la referencia con palabras (o al revés), cuenta como error de palabra; se documenta y no se corrige.",
}


def normalize_text(text: str | None) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    text = _NON_WORD.sub(" ", text).replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def wer_cer(reference: str, hypothesis: str) -> dict[str, Any]:
    ref_n, hyp_n = normalize_text(reference), normalize_text(hypothesis)
    ref_words, hyp_words = ref_n.split(), hyp_n.split()
    ref_chars, hyp_chars = ref_n.replace(" ", ""), hyp_n.replace(" ", "")
    word_errors = edit_distance(ref_words, hyp_words)
    char_errors = edit_distance(ref_chars, hyp_chars)
    return {
        "wer": word_errors / max(len(ref_words), 1),
        "cer": char_errors / max(len(ref_chars), 1),
        "word_errors": word_errors,
        "char_errors": char_errors,
        "reference_words": len(ref_words),
        "hypothesis_words": len(hyp_words),
        "hyp_ref_word_ratio": len(hyp_words) / max(len(ref_words), 1),
        "empty_hypothesis": not hyp_n,
    }


# --------------------------------------------------------------------------- #
# Selección determinista
# --------------------------------------------------------------------------- #
def stable_key(seed: int | str, *parts: Any) -> str:
    """Clave de ordenación reproducible: sha256 de ``seed|parte1|parte2…``."""
    return sha256_bytes("|".join([str(seed), *[str(p) for p in parts]]).encode("utf-8"))


def select_fleurs(candidates: Sequence[dict[str, Any]], *, per_gender: int, seed: int, genders: Sequence[str] = ("female", "male")) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Elige ``per_gender`` grabaciones por género, una sola por id de frase.

    Cada candidato: ``{"uid", "sentence_id", "gender", "qc_ok", "qc_failed": [...]}``. Se recorren en
    orden de ``stable_key(seed, 'fleurs', sentence_id, uid)``; una frase ya usada (en cualquier
    género) se omite. Devuelve (seleccionados, decisiones) donde decisiones registra cada candidato
    recorrido con su resultado (accepted / rejected_qc / skipped_sentence_used).
    """
    used_sentences: set[Any] = set()
    selected: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for gender in genders:
        pool = sorted((c for c in candidates if c.get("gender") == gender), key=lambda c: stable_key(seed, "fleurs", c["sentence_id"], c["uid"]))
        count = 0
        for rank, candidate in enumerate(pool):
            if count >= per_gender:
                break
            decision = {"uid": candidate["uid"], "sentence_id": candidate["sentence_id"], "gender": gender, "rank": rank}
            if candidate["sentence_id"] in used_sentences:
                decision["decision"] = "skipped_sentence_used"
            elif not candidate.get("qc_ok", False):
                decision["decision"] = "rejected_qc"
                decision["qc_failed"] = list(candidate.get("qc_failed", []))
            else:
                decision["decision"] = "accepted"
                used_sentences.add(candidate["sentence_id"])
                selected.append(candidate)
                count += 1
            decisions.append(decision)
        if count < per_gender:
            decisions.append({"gender": gender, "decision": "quota_not_met", "accepted": count, "requested": per_gender})
    return selected, decisions


def group_by_text(rows: Iterable[dict[str, Any]], field: str = "norm_text") -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return dict(groups)


def select_minds_eval(rows: Sequence[dict[str, Any]], *, per_class: int, seed: int, classes: Sequence[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Elige ``per_class`` audios por intención entre filas con QC ok y texto normalizado único.

    Cada fila: ``{"uid", "intent", "norm_text", "qc_ok", "qc_failed"}``; ``group_size`` se calcula aquí.
    Orden: ``stable_key(seed, 'minds14', uid)``. Devuelve (seleccionados, decisiones).
    """
    groups = group_by_text(rows)
    selected: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    classes = list(classes) if classes is not None else sorted({r["intent"] for r in rows})
    for intent in classes:
        pool = sorted((r for r in rows if r["intent"] == intent), key=lambda r: stable_key(seed, "minds14", r["uid"]))
        count = 0
        for rank, row in enumerate(pool):
            if count >= per_class:
                break
            decision = {"uid": row["uid"], "intent": intent, "rank": rank}
            group_size = len(groups[row["norm_text"]])
            if not row.get("qc_ok", False):
                decision["decision"] = "rejected_qc"
                decision["qc_failed"] = list(row.get("qc_failed", []))
            elif group_size > 1:
                decision["decision"] = "skipped_duplicate_text_group"
                decision["group_size"] = group_size
            else:
                decision["decision"] = "accepted"
                selected.append(row)
                count += 1
            decisions.append(decision)
        if count < per_class:
            decisions.append({"intent": intent, "decision": "quota_not_met", "accepted": count, "requested": per_class})
    return selected, decisions


def split_minds_validation(remaining: Sequence[dict[str, Any]], *, per_class: int, seed: int, classes: Sequence[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Reparte las filas restantes en validación (``per_class`` por intención, con audio QC ok) y entrenamiento.

    Consciente de grupos: al aceptar una fila se lleva todo su grupo de texto normalizado; si el grupo
    mezcla intenciones o contiene filas sin QC, el grupo entero va a entrenamiento. Todo lo no
    asignado a validación va a entrenamiento (incluidas filas sin QC, que solo aportan texto).
    Devuelve (validation, train, decisiones).
    """
    groups = group_by_text(remaining)
    assigned: dict[str, str] = {}
    decisions: list[dict[str, Any]] = []
    classes = list(classes) if classes is not None else sorted({r["intent"] for r in remaining})
    validation: list[dict[str, Any]] = []
    for intent in classes:
        pool = sorted((r for r in remaining if r["intent"] == intent), key=lambda r: stable_key(seed, "minds14-validation", r["uid"]))
        count = 0
        for row in pool:
            if count >= per_class:
                break
            if row["uid"] in assigned:
                continue
            group = groups[row["norm_text"]]
            if any(g["intent"] != intent for g in group) or not all(g.get("qc_ok", False) for g in group):
                for g in group:
                    assigned.setdefault(g["uid"], "train")
                decisions.append({"uid": row["uid"], "intent": intent, "decision": "group_to_train", "group_size": len(group)})
                continue
            for g in group:
                assigned[g["uid"]] = "validation"
                validation.append(g)
                count += 1
            decisions.append({"uid": row["uid"], "intent": intent, "decision": "accepted_validation", "group_size": len(group)})
        if count < per_class:
            decisions.append({"intent": intent, "decision": "quota_not_met", "accepted": count, "requested": per_class})
    train = [r for r in remaining if assigned.get(r["uid"], "train") == "train"]
    return validation, train, decisions


def check_overlaps(splits: dict[str, Sequence[dict[str, Any]]], fields: Sequence[str] = ("uid", "source_sha256", "norm_text")) -> dict[str, Any]:
    """Detecta valores compartidos entre particiones para cada campo (ID, hash de audio, texto)."""
    overlaps: list[dict[str, Any]] = []
    for field in fields:
        seen: dict[Any, set[str]] = defaultdict(set)
        for name, rows in splits.items():
            for row in rows:
                value = row.get(field)
                if value in (None, ""):
                    continue
                seen[value].add(name)
        for value, names in seen.items():
            if len(names) > 1:
                overlaps.append({"field": field, "value": str(value)[:120], "splits": sorted(names)})
    return {"ok": not overlaps, "fields": list(fields), "overlaps": overlaps, "counts": {name: len(rows) for name, rows in splits.items()}}


# --------------------------------------------------------------------------- #
# Audio: controles de calidad, remuestreo canónico
# --------------------------------------------------------------------------- #
QC_THRESHOLDS: dict[str, float] = {
    "min_seconds": 1.5,
    "max_seconds": 20.0,
    "max_clipped_fraction": 0.01,
    "clip_threshold": 0.999,
    "min_speech_ratio": 0.5,
    "silence_dbfs": -60.0,
}


def audio_quality_checks(samples: np.ndarray, sample_rate: int, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """Gates de calidad del corpus. ``speech_ratio`` usa el VAD energético local (medida aproximada)."""
    t = {**QC_THRESHOLDS, **(thresholds or {})}
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
    checks["non_empty"] = bool(x.size > 0)
    checks["finite"] = bool(x.size > 0 and np.all(np.isfinite(x)))
    if not checks["finite"]:
        checks.update({"not_silent": False, "duration_min": False, "duration_max": False, "clipping": False, "speech_ratio": False})
        failed = [k for k, v in checks.items() if not v]
        return {"ok": False, "checks": checks, "metrics": metrics, "failed": failed, "thresholds": t}
    duration = x.size / sample_rate
    rms = rms_dbfs(x)
    clipped = float(np.mean(np.abs(x) >= t["clip_threshold"]))
    vad = detect_voice(x, sample_rate)
    metrics.update(
        {
            "duration_seconds": duration,
            "rms_dbfs": rms,
            "peak_abs": float(np.max(np.abs(x))),
            "clipped_fraction": clipped,
            "speech_ratio": float(vad.speech_ratio),
            "speech_seconds": float(sum(e - s for s, e in vad.speech_segments)),
            "vad_method": vad.method,
        }
    )
    checks["not_silent"] = bool(rms > t["silence_dbfs"])
    checks["duration_min"] = bool(duration >= t["min_seconds"])
    checks["duration_max"] = bool(duration <= t["max_seconds"])
    checks["clipping"] = bool(clipped <= t["max_clipped_fraction"])
    checks["speech_ratio"] = bool(vad.speech_ratio >= t["min_speech_ratio"])
    failed = [k for k, v in checks.items() if not v]
    return {"ok": not failed, "checks": checks, "metrics": metrics, "failed": failed, "thresholds": t}


def speech_ratio_policy(qc_results: Sequence[dict[str, Any]], *, max_reject_fraction: float = 0.30) -> dict[str, Any]:
    """Decide si el gate de proporción de habla es fiable en este pool.

    Si el VAD energético rechazaría, por sí solo, más de ``max_reject_fraction`` del pool, la medida se
    declara poco fiable: pasa a advertencia y esos candidatos se readmiten (``enforced=False``).
    """
    total = len(qc_results)
    only_speech = sum(1 for r in qc_results if r["failed"] == ["speech_ratio"])
    fraction = only_speech / total if total else 0.0
    return {"total": total, "rejected_only_by_speech_ratio": only_speech, "fraction": fraction, "max_reject_fraction": max_reject_fraction, "enforced": fraction <= max_reject_fraction}


def effective_qc(qc: dict[str, Any], speech_enforced: bool) -> tuple[bool, list[str]]:
    failed = list(qc["failed"])
    if not speech_enforced and "speech_ratio" in failed:
        failed.remove("speech_ratio")
    return (not failed), failed


def decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Decodifica bytes de audio (WAV PCM/µ-law…) con soundfile; devuelve float32 [n] o [n, ch]."""
    import io

    import soundfile as sf

    with sf.SoundFile(io.BytesIO(data)) as handle:
        info = {"format": handle.format, "subtype": handle.subtype, "channels": int(handle.channels), "sample_rate": int(handle.samplerate), "frames": int(handle.frames)}
        samples = handle.read(dtype="float32", always_2d=False)
    return samples, info["sample_rate"], info


def resample_audio(samples: np.ndarray, sr_in: int, sr_out: int) -> tuple[np.ndarray, str]:
    if sr_in == sr_out:
        return np.asarray(samples, dtype=np.float32), "none"
    try:
        import soxr

        out = soxr.resample(np.asarray(samples, dtype=np.float32), sr_in, sr_out, quality="VHQ")
        return np.asarray(out, dtype=np.float32), f"soxr {getattr(soxr, '__version__', '?')} VHQ"
    except ImportError:
        import scipy
        from scipy.signal import resample_poly

        g = math.gcd(sr_in, sr_out)
        out = resample_poly(np.asarray(samples, dtype=np.float64), sr_out // g, sr_in // g)
        return np.asarray(out, dtype=np.float32), f"scipy.signal.resample_poly {scipy.__version__}"


def to_canonical(samples: np.ndarray, sr_in: int, sr_out: int = CANONICAL_SAMPLE_RATE) -> dict[str, Any]:
    """Mono (media de canales), remuestreo a ``sr_out`` y escalado solo si el pico supera 1,0.

    Sin denoise, sin normalización de sonoridad ni mejora neuronal. El remuestreo no recupera
    contenido ausente en la fuente (p. ej. > 4 kHz en audio de 8 kHz).
    """
    x = np.asarray(samples, dtype=np.float32)
    channels = 1
    if x.ndim > 1:
        channels = int(x.shape[1])
        x = x.mean(axis=1).astype(np.float32)
    y, method = resample_audio(x, sr_in, sr_out)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    scaled = False
    if peak > 1.0:
        y = (y / peak).astype(np.float32)
        scaled = True
    return {"samples": y, "sample_rate": sr_out, "resample_method": method, "source_channels": channels, "peak_before_scaling": peak, "peak_scaled": scaled}


# --------------------------------------------------------------------------- #
# Intención: voto mayoritario, inestabilidad, métricas
# --------------------------------------------------------------------------- #
EMPTY_LABEL = "<empty>"
UNSTABLE_LABEL = "<unstable>"


def majority_vote(predictions: Sequence[str]) -> dict[str, Any]:
    """Voto mayoritario sobre R predicciones. Si todas difieren, ``prediction`` es ``<unstable>``."""
    counts = Counter(predictions)
    if not predictions:
        return {"prediction": UNSTABLE_LABEL, "stable": False, "unanimous": False, "counts": {}}
    top, top_count = counts.most_common(1)[0]
    if top_count == 1 and len(predictions) > 1:
        return {"prediction": UNSTABLE_LABEL, "stable": False, "unanimous": False, "counts": dict(counts)}
    return {"prediction": top, "stable": True, "unanimous": top_count == len(predictions), "counts": dict(counts)}


def intent_outcome(predictions: Sequence[str], transcripts_normalized: Sequence[str], truth: str) -> dict[str, Any]:
    """Resultado de intención por audio y condición.

    Una transcripción vacía se etiqueta ``<empty>`` (nunca correcta). Predicción inestable (tres
    distintas) ⇒ incorrecta. Registra si el ASR produjo exactamente el mismo texto en las R repeticiones.
    """
    labels = [EMPTY_LABEL if not t else p for p, t in zip(predictions, transcripts_normalized)]
    vote = majority_vote(labels)
    correct = bool(vote["stable"] and vote["prediction"] == truth)
    return {
        "truth": truth,
        "predictions": list(labels),
        "prediction": vote["prediction"],
        "correct": correct,
        "unstable": not vote["stable"],
        "unanimous": vote["unanimous"],
        "n_empty": sum(1 for t in transcripts_normalized if not t),
        "identical_asr_outputs": len(set(transcripts_normalized)) == 1,
    }


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], extra_pred_labels: Sequence[str] = (UNSTABLE_LABEL, EMPTY_LABEL)) -> tuple[np.ndarray, list[str], list[str]]:
    rows = list(labels)
    cols = list(labels) + [l for l in extra_pred_labels if l not in labels]
    matrix = np.zeros((len(rows), len(cols)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t not in rows:
            continue
        j = cols.index(p) if p in cols else cols.index(UNSTABLE_LABEL)
        matrix[rows.index(t), j] += 1
    return matrix, rows, cols


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    """Macro-F1 sobre las etiquetas de ``labels`` presentes en ``y_true``; predicciones fuera del conjunto
    (``<unstable>``, ``<empty>``) solo cuentan como falsos negativos."""
    present = [label for label in labels if label in set(y_true)]
    scores = []
    for label in present:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def per_class_accuracy(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for label in labels:
        idx = [i for i, t in enumerate(y_true) if t == label]
        correct = sum(1 for i in idx if y_pred[i] == label)
        out[label] = {"n": len(idx), "correct": correct, "accuracy": correct / len(idx) if idx else None}
    return out


# --------------------------------------------------------------------------- #
# Bootstrap por audio
# --------------------------------------------------------------------------- #
def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(values: Sequence[float], *, statistic: Callable[[np.ndarray], float] = np.mean, n_boot: int = 2000, seed: int = 20260902, alpha: float = 0.05, indices: np.ndarray | None = None) -> dict[str, Any]:
    """IC percentil remuestreando por observación (aquí, por audio original)."""
    x = np.asarray(values, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n": 0, "n_boot": n_boot}
    idx = indices if indices is not None else bootstrap_indices(n, n_boot, seed)
    estimates = np.array([statistic(x[row]) for row in idx])
    return {
        "estimate": float(statistic(x)),
        "ci_low": float(np.percentile(estimates, 100 * alpha / 2)),
        "ci_high": float(np.percentile(estimates, 100 * (1 - alpha / 2))),
        "n": n,
        "n_boot": int(idx.shape[0]),
        "std": float(np.std(x, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(x)),
    }


def paired_difference_ci(values: Sequence[float], reference: Sequence[float], **kwargs: Any) -> dict[str, Any]:
    a, b = np.asarray(values, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Las series emparejadas deben tener la misma longitud")
    result = bootstrap_ci(a - b, **kwargs)
    result["direction"] = "condición − original"
    return result


def bootstrap_macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], *, n_boot: int = 2000, seed: int = 20260902, alpha: float = 0.05) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n": 0}
    idx = bootstrap_indices(n, n_boot, seed)
    yt, yp = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    estimates = np.array([macro_f1(yt[row], yp[row], labels) for row in idx])
    return {"estimate": macro_f1(y_true, y_pred, labels), "ci_low": float(np.percentile(estimates, 100 * alpha / 2)), "ci_high": float(np.percentile(estimates, 100 * (1 - alpha / 2))), "n": n, "n_boot": n_boot}


def paired_change_counts(correct_condition: Sequence[bool], correct_original: Sequence[bool]) -> dict[str, int]:
    pairs = list(zip(correct_condition, correct_original))
    return {
        "both_correct": sum(1 for c, o in pairs if c and o),
        "original_only": sum(1 for c, o in pairs if o and not c),
        "condition_only": sum(1 for c, o in pairs if c and not o),
        "neither": sum(1 for c, o in pairs if not c and not o),
        "n": len(pairs),
    }


# --------------------------------------------------------------------------- #
# Opus: byte TOC
# --------------------------------------------------------------------------- #
def parse_opus_toc(first_byte: int) -> dict[str, Any]:
    """Decodifica el byte TOC (RFC 6716 §3.1): modo, ancho de banda y duración de trama."""
    config = (first_byte >> 3) & 0x1F
    stereo = bool((first_byte >> 2) & 0x01)
    code = first_byte & 0x03
    if config <= 11:
        mode = "SILK"
        bandwidth = ["NB", "MB", "WB"][config // 4]
        frame_ms = [10.0, 20.0, 40.0, 60.0][config % 4]
    elif config <= 15:
        mode = "Hybrid"
        bandwidth = "SWB" if config <= 13 else "FB"
        frame_ms = [10.0, 20.0][config % 2]
    else:
        mode = "CELT"
        bandwidth = ["NB", "WB", "SWB", "FB"][(config - 16) // 4]
        frame_ms = [2.5, 5.0, 10.0, 20.0][(config - 16) % 4]
    return {"config": config, "mode": mode, "bandwidth": bandwidth, "frame_duration_ms": frame_ms, "stereo": stereo, "frame_count_code": code}


# --------------------------------------------------------------------------- #
# Entorno y sombreado
# --------------------------------------------------------------------------- #
def environment_snapshot(modules: Sequence[str] = (), forbidden_path_fragments: Sequence[str] = ("/opt/largesc-web/site-packages",)) -> dict[str, Any]:
    """Registra intérprete, sys.path, versiones importadas y comprueba sombreado de paquetes."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "sys_path": list(sys.path),
        "env": {k: os.environ.get(k) for k in ("PYTHONPATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "VIRTUAL_ENV")},
        "modules": {},
        "utc": utc_now_iso(),
    }
    for name in modules:
        try:
            module = __import__(name)
            info["modules"][name] = {"version": getattr(module, "__version__", None), "location": os.path.dirname(getattr(module, "__file__", "") or "")}
        except Exception as exc:  # noqa: BLE001
            info["modules"][name] = {"version": None, "error": f"{type(exc).__name__}: {exc}"[:200]}
    loaded_from_forbidden = sorted(
        {name for name, module in list(sys.modules.items()) if getattr(module, "__file__", None) and any(frag in module.__file__ for frag in forbidden_path_fragments)}
    )
    info["shadowing_check"] = {"forbidden_path_fragments": list(forbidden_path_fragments), "modules_loaded_from_forbidden_paths": loaded_from_forbidden, "ok": not loaded_from_forbidden}
    return info


# --------------------------------------------------------------------------- #
# Manifiestos y utilidades de archivo
# --------------------------------------------------------------------------- #
def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
    return path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def gate_result(name: str, value: float | None, threshold: float, description: str) -> dict[str, Any]:
    return {"name": name, "value": value, "threshold": threshold, "passed": bool(value is not None and value >= threshold), "description": description}


def summarize_distribution(values: Sequence[float]) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "min": float(np.min(x)),
        "p10": float(np.percentile(x, 10)),
        "p25": float(np.percentile(x, 25)),
        "p75": float(np.percentile(x, 75)),
        "p90": float(np.percentile(x, 90)),
        "max": float(np.max(x)),
    }
