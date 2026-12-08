"""E01 · Evaluación automática independiente sobre FLEURS es_419 test (protocolo ``work/e01-prep/protocol.json``).

Funciones puras (sin torch ni red) para la selección del corpus con exclusiones, el filtrado de trabajos ASR a los
brazos del protocolo y la estadística congelada: diferencias por audio promediando las tres semillas, bootstrap por
audio, p bilateral del bootstrap y ajuste de Holm sobre la familia primaria.

Pregunta principal (H1): media por audio de WER(U8) − WER(R8) > 0 en iid10 y ge10. Solo WER en brazos fijos: FLEURS no
tiene tarea de intención y la política adaptativa queda fuera (evidencia de desarrollo de 2A–2C).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import phase1 as p1

PROTOCOL_ID = "e01-fleurs-es419-test-v1"
CORPUS_SEED = 20261011
MASK_SEEDS: tuple[int, ...] = (101, 102, 103)
BOOTSTRAP_SEED = 20261012
N_BOOT = 2000
ALPHA = 0.05
CONDITIONS: tuple[str, ...] = ("iid05", "iid10", "ge05", "ge10")
PRIMARY_CONDITIONS: tuple[str, ...] = ("iid10", "ge10")

FLEURS_TEST: dict[str, Any] = {
    **{k: v for k, v in p1.DATASETS["fleurs"].items() if k not in ("split", "shard")},
    "split": "test",
    "shard": "es_419/test-00000-of-00001.parquet",
    "expected_sha256": "f1e8b7f6eecb91d16b79d91bc1838d8b0e5ebc0b37b317e2b58eb8694c64d3c0",
    "expected_rows": 908,
}

# Brazo del protocolo -> (subdirectorio del run E01, sufijo del job_id de los generadores existentes)
ARMS: dict[str, tuple[str, str]] = {
    "F8": ("lossy", "k8"),
    "K2": ("lossy", "k2"),
    "K4": ("lossy", "k4"),
    "O6": ("lossy", "opus_6k"),
    "T1P": ("protect", "t1p"),
    "R8": ("protect", "r8"),
    "U8": ("protect", "u8"),
}
# Referencias en canal limpio (descriptivas): variantes de fase 1 del propio corpus E01
CLEAN_ARMS: dict[str, str] = {"original": "original", "K8_clean": "mimi_k8", "O6_clean": "opus_6k"}
# Esquema de contabilidad v3 por brazo MIMI (T1P es diagnóstico: se contabiliza como F8)
SCHEME_OF: dict[str, tuple[str, int]] = {"F8": ("none", 8), "K2": ("none", 2), "K4": ("none", 4), "T1P": ("none", 8), "R8": ("repeat", 8), "U8": ("uniform", 8)}

PRIMARY_CONTRAST = ("U8", "R8")  # WER(U8) − WER(R8): positivo favorece a la protección del tier 1
SECONDARY_CONTRASTS: tuple[tuple[str, str], ...] = (("F8", "R8"), ("U8", "R8"), ("F8", "T1P"), ("R8", "T1P"))
EXPLORATORY_CONTRASTS: tuple[tuple[str, str], ...] = (("F8", "O6"), ("R8", "O6"))


# --------------------------------------------------------------------------- #
# Exclusiones y selección
# --------------------------------------------------------------------------- #
def build_exclusion_index(items: Iterable[Mapping[str, Any]]) -> dict[str, set[Any]]:
    """Índice de todo lo usado antes: ``sentence_id``, ``uid``, hashes de audio y texto normalizado."""
    index: dict[str, set[Any]] = {"sentence_id": set(), "uid": set(), "sha256": set(), "text": set()}
    for item in items:
        if item.get("sentence_id") not in (None, ""):
            index["sentence_id"].add(int(item["sentence_id"]))
        if item.get("uid"):
            index["uid"].add(str(item["uid"]))
        for key in ("source_sha256", "canonical_sha256"):
            if item.get(key):
                index["sha256"].add(str(item[key]))
        text = item.get("reference_text_normalized") or item.get("text")
        if text:
            index["text"].add(p1.normalize_text(str(text)))
    return index


def exclusion_reasons(candidate: Mapping[str, Any], index: Mapping[str, set[Any]]) -> list[str]:
    reasons = []
    if int(candidate["sentence_id"]) in index["sentence_id"]:
        reasons.append("sentence_id_used")
    if str(candidate["uid"]) in index["uid"]:
        reasons.append("uid_used")
    if candidate.get("source_sha256") and candidate["source_sha256"] in index["sha256"]:
        reasons.append("audio_hash_used")
    if candidate.get("norm_text") and candidate["norm_text"] in index["text"]:
        reasons.append("text_used")
    return reasons


def select_one_per_sentence(candidates: Sequence[Mapping[str, Any]], *, seed: int, exclusion: Mapping[str, set[Any]]) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
    """Una grabación por frase: la primera que pasa el QC en el orden ``stable_key(seed, 'fleurs-e01', sentence_id, uid)``.

    Una frase con cualquier coincidencia con lo usado antes (id, uid, hash o texto) se excluye entera. El tamaño lo fija
    la regla: se toman todas las frases elegibles.
    """
    by_sentence: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_sentence[int(c["sentence_id"])].append(c)
    selected: list[Mapping[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for sentence_id in sorted(by_sentence):
        pool = sorted(by_sentence[sentence_id], key=lambda c: p1.stable_key(seed, "fleurs-e01", sentence_id, c["uid"]))
        hits = sorted({r for c in pool for r in exclusion_reasons(c, exclusion)})
        if hits:
            decisions.append({"sentence_id": sentence_id, "decision": "excluded_prior_use", "reasons": hits, "uids": [c["uid"] for c in pool]})
            continue
        chosen = None
        for rank, c in enumerate(pool):
            if chosen is None and c.get("qc_ok", False):
                chosen = c
                decisions.append({"sentence_id": sentence_id, "uid": c["uid"], "gender": c.get("gender"), "rank": rank, "decision": "accepted"})
            elif chosen is None:
                decisions.append({"sentence_id": sentence_id, "uid": c["uid"], "gender": c.get("gender"), "rank": rank, "decision": "rejected_qc", "qc_failed": list(c.get("qc_failed", []))})
            else:
                decisions.append({"sentence_id": sentence_id, "uid": c["uid"], "gender": c.get("gender"), "rank": rank, "decision": "not_needed"})
        if chosen is None:
            decisions.append({"sentence_id": sentence_id, "decision": "sentence_without_eligible_recording"})
        else:
            selected.append(chosen)
    return selected, decisions


# --------------------------------------------------------------------------- #
# Trabajos ASR
# --------------------------------------------------------------------------- #
def job_tag(condition: str, seed: int) -> str:
    return f"{condition}__s{seed}"


def expected_job_ids(sample_ids: Sequence[str]) -> set[str]:
    ids = {f"{s}__clean__{arm}" for s in sample_ids for arm in CLEAN_ARMS}
    ids |= {f"{s}__{job_tag(c, sd)}__{suffix}" for s in sample_ids for c in CONDITIONS for sd in MASK_SEEDS for _, suffix in ARMS.values()}
    return ids


def filter_jobs(jobs: Iterable[Mapping[str, Any]], source: str, prefix: str) -> list[dict[str, Any]]:
    """Conserva solo los brazos del protocolo de un generador y reescribe ``wav`` relativo a la raíz del run E01."""
    keep = {suffix: arm for arm, (src, suffix) in ARMS.items() if src == source}
    out = []
    for job in jobs:
        suffix = str(job["job_id"]).rsplit("__", 1)[-1]
        if suffix not in keep:
            continue
        parts = str(job["job_id"]).split("__")
        if len(parts) != 4 or parts[1] not in CONDITIONS or int(parts[2].lstrip("s")) not in MASK_SEEDS:
            raise ValueError(f"job_id inesperado para E01: {job['job_id']}")
        out.append({**job, "arm": keep[suffix], "loss_condition": parts[1], "seed": int(parts[2].lstrip("s")), "wav": f"{prefix}/{job['wav']}", "role": "eval"})
    return out


def clean_jobs(manifest: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"job_id": f"{r['sample_id']}__clean__{arm}", "sample_id": r["sample_id"], "condition": f"clean__{arm}", "arm": arm, "loss_condition": "clean", "seed": None, "role": "eval", "dataset": r["dataset"], "wav": f"variants/{r['sample_id']}/{name}.wav"}
        for r in sorted(manifest, key=lambda r: r["sample_id"])
        for arm, name in CLEAN_ARMS.items()
    ]


def spot_jobs(jobs: Sequence[Mapping[str, Any]], n: int = 24, seed: int = CORPUS_SEED) -> list[Mapping[str, Any]]:
    """Muestra determinista para la comprobación de determinismo del ASR (3 repeticiones)."""
    return sorted(jobs, key=lambda j: p1.stable_key(seed, "e01-spot", j["job_id"]))[:n]


# --------------------------------------------------------------------------- #
# Estadística congelada
# --------------------------------------------------------------------------- #
def per_audio_differences(rows_a: Mapping[tuple[str, int], float], rows_b: Mapping[tuple[str, int], float], seeds: Sequence[int] = MASK_SEEDS) -> tuple[list[str], np.ndarray]:
    """Diferencia a − b por audio, promediando las semillas presentes en ambos brazos."""
    samples = sorted({s for s, _ in rows_a} & {s for s, _ in rows_b})
    ids, diffs = [], []
    for s in samples:
        pairs = [(rows_a[(s, sd)], rows_b[(s, sd)]) for sd in seeds if (s, sd) in rows_a and (s, sd) in rows_b]
        if pairs:
            ids.append(s)
            diffs.append(float(np.mean([a for a, _ in pairs]) - np.mean([b for _, b in pairs])))
    return ids, np.asarray(diffs, dtype=np.float64)


def bootstrap_mean(diffs: np.ndarray, *, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    """Bootstrap por audio de la media de diferencias; IC percentil 95 % y p bilateral = 2·min(P(≤0), P(≥0))."""
    if diffs.size == 0:
        raise ValueError("sin audios emparejados")
    boots = np.array([diffs[rng.integers(0, diffs.size, diffs.size)].mean() for _ in range(n_boot)])
    p_two = float(min(1.0, 2.0 * min(np.mean(boots <= 0), np.mean(boots >= 0))))
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {"n_audio": int(diffs.size), "diff_mean": float(diffs.mean()), "ci95": [lo, hi], "p_two_sided": p_two, "excludes_zero": bool(lo > 0 or hi < 0), "boot_quantiles": {"q0125": float(np.percentile(boots, 1.25)), "q9875": float(np.percentile(boots, 98.75))}}


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni: p ajustadas, monótonas y acotadas en 1."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(order)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def h1_verdict(diff_mean: float, p_holm: float, alpha: float = ALPHA) -> str:
    """confirmada: favorable a R8 con p de Holm < alpha; desfavorable: en contra con p < alpha; si no, inconclusa."""
    if p_holm < alpha and diff_mean > 0:
        return "confirmada"
    if p_holm < alpha and diff_mean < 0:
        return "desfavorable"
    return "inconclusa"
