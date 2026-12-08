"""E03 · Segundo receptor ASR para el run inglés (sección ``receiver_2`` de ``work/e03-prep/protocol.json``).

Mismo tratamiento que el anexo 01 de E01 (``e01a1``), con el modelo inglés de la misma familia y autor: XLS-R 1B
ajustado para inglés, CTC voraz sin modelo de lenguaje, lista cerrada de ficheros con tamaño y SHA-256 fijados desde el
Hub y sin ``language_model/``. Evaluador secundario y descriptivo: sin Holm ni veredicto.

Reutiliza sin modificarlas las funciones puras de ``e01a1`` (decodificación CTC voraz, verificación de la instantánea,
concordancia, puerta de aptitud y comprobación de determinismo); aquí solo cambian el receptor, las semillas de E03 y
las etiquetas de la muestra y del bootstrap.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import e01a1, e03
from . import phase1 as p1

RECEIVER: dict[str, Any] = {
    **{k: v for k, v in e01a1.RECEIVER.items() if k not in ("repo_id", "revision", "finetuning", "fleurs_independence", "declared_wer_greedy", "files", "files_source", "allow_patterns")},
    "repo_id": "jonatasgrosman/wav2vec2-xls-r-1b-english",
    "revision": "24ee09749bb6c198a8c90ae24e2d0b5a43efd533",
    "finetuning": "inglés; la cabecera YAML de la ficha en la revisión fijada declara solo mozilla-foundation/common_voice_8_0; el texto de la misma ficha dice train y validation de Common Voice 8.0, Multilingual LibriSpeech, TED-LIUM v3 y VoxPopuli. Ninguna de las dos menciona FLEURS",
    "fleurs_independence": "pytorch_model.bin se subió el 7/2/2022 (commit 14359da378fd, 'add model'; mismo oid LFS a89f9eaf… en todos los commits posteriores hasta la revisión fijada); FLEURS se publicó el 25/5/2022 (arXiv 2205.12446), así que el modelo no pudo ver FLEURS",
    "declared_wer_greedy": {"common_voice_8_0_en_test": 21.05, "robust_speech_event_dev_en": 20.53, "source": "model-index de la ficha (README.md) en la revisión fijada; sin modelo de lenguaje"},
    "files": {
        "pytorch_model.bin": {"size": 3850481841, "sha256": "a89f9eaf110691dbb7d717a7dc1ce8a23825ff31404da81abebcda49c8a8ddd3"},
        "vocab.json": {"size": 300, "sha256": "1ec5eeced764da0e4a4d2e95c1c3470c3235222db0182088beac3e7c67eda8ff"},
        "config.json": {"size": 2037, "sha256": "4c4537a86a504a859d250a2fae28cc96be4b4be74dc07b9d75235491b2cdb3bf"},
        "preprocessor_config.json": {"size": 260, "sha256": "8f9f560daa144e525174a9ce159ac4d168e010006d6c3e46cad02cae72a6c5ad"},
        "special_tokens_map.json": {"size": 85, "sha256": "bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675"},
    },
    "files_source": "SHA-256 de pytorch_model.bin = oid LFS del Hub; los demás, de los ficheros de la revisión fijada, cuyo id de blob git coincide con el del Hub (consulta del 10/11/2026). La revisión no tiene tokenizer_config.json: el tokenizador se construye con vocab.json y special_tokens_map.json",
    "allow_patterns": ["config.json", "preprocessor_config.json", "vocab.json", "special_tokens_map.json", "pytorch_model.bin"],
}

ASR_SUBDIR = f"asr/{RECEIVER['key']}"
CLEAN_ARMS: tuple[str, ...] = e01a1.CLEAN_ARMS
LOSSY_ARMS: tuple[str, ...] = e01a1.LOSSY_ARMS
EXCLUDED_ARMS: tuple[str, ...] = e01a1.EXCLUDED_ARMS + ("K2_clean", "K4_clean")
CONTRASTS: tuple[tuple[str, str], ...] = e01a1.CONTRASTS
SPOT_LABEL = "e03a1-spot"
SPOT_N = e01a1.SPOT_N
SPOT_REPETITIONS = e01a1.SPOT_REPETITIONS
BOOTSTRAP_LABEL = "e03a1"
FITNESS_MAX_ORIGINAL_WER = e01a1.FITNESS_MAX_ORIGINAL_WER

if set(CLEAN_ARMS) | set(LOSSY_ARMS) != set(e03.RECEIVER2_ARMS):
    raise RuntimeError("brazos del segundo receptor incoherentes con e03")
_SUFFIX_TO_ARM = {suffix: arm for arm, (_, suffix) in e03.ARMS.items()}


def parse_job_id(job_id: str) -> tuple[str, str, int | None]:
    """``(brazo, condición, semilla)`` de un job_id de ``e03-jobs.py``; ``ValueError`` si no sigue su esquema."""
    parts = str(job_id).split("__")
    if len(parts) == 3 and parts[1] == "clean" and parts[2] in e03.CLEAN_ARMS:
        return parts[2], "clean", None
    if len(parts) == 4 and parts[1] in e03.CONDITIONS and parts[2].startswith("s") and parts[2][1:].isdigit() and int(parts[2][1:]) in e03.MASK_SEEDS and parts[3] in _SUFFIX_TO_ARM:
        return _SUFFIX_TO_ARM[parts[3]], parts[1], int(parts[2][1:])
    raise ValueError(f"job_id inesperado para E03: {job_id}")


def filter_jobs(jobs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keep = set(CLEAN_ARMS) | set(LOSSY_ARMS)
    out = []
    for job in jobs:
        arm, _, _ = parse_job_id(job["job_id"])
        if job.get("arm") is not None and job["arm"] != arm:
            raise ValueError(f"brazo incoherente en {job['job_id']}: {job['arm']} frente a {arm}")
        if arm in keep:
            out.append(dict(job))
    return out


def expected_job_ids(sample_ids: Sequence[str]) -> set[str]:
    ids = {f"{s}__clean__{arm}" for s in sample_ids for arm in CLEAN_ARMS}
    ids |= {f"{s}__{e03.job_tag(c, sd)}__{e03.ARMS[arm][1]}" for s in sample_ids for c in e03.CONDITIONS for sd in e03.MASK_SEEDS for arm in LOSSY_ARMS}
    return ids


def spot_jobs(jobs: Sequence[Mapping[str, Any]], n: int = SPOT_N) -> list[Mapping[str, Any]]:
    return e03.spot_jobs(jobs, n=n, label=SPOT_LABEL)


def spot_job_ids(job_ids: Iterable[str], n: int = SPOT_N) -> list[str]:
    return e03.spot_job_ids(job_ids, n=n, label=SPOT_LABEL)


def bootstrap_rng(condition: str, a: str, b: str) -> np.random.Generator:
    return np.random.default_rng(int(p1.stable_key(e03.BOOTSTRAP_SEED, BOOTSTRAP_LABEL, condition, a, b)[:16], 16))


# Reutilizadas tal cual del anexo 01 de E01
ctc_greedy_decode = e01a1.ctc_greedy_decode
verify_snapshot = e01a1.verify_snapshot
classify_concordance = e01a1.classify_concordance
fitness_gate = e01a1.fitness_gate
determinism_check = e01a1.determinism_check
ci_sign = e01a1.ci_sign
CONCORDANCE_LABELS = e01a1.CONCORDANCE_LABELS
