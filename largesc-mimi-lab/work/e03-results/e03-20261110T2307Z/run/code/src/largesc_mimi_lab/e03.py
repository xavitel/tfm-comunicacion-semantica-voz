"""E03 · Control de lengua: réplica de E01 sobre FLEURS en_us test (protocolo ``work/e03-prep/protocol.json``).

Funciones puras (sin torch ni red). Reutiliza sin modificarlos ``e01`` (estadística congelada: diferencias por audio
promediando semillas, bootstrap, p bilateral, Holm, veredicto de H1) y ``phase1`` (normalización, WER/CER, claves
estables). Lo propio de E03 está aquí:

- corpus: FLEURS en_us test en la misma revisión que E01 y regla de selección de E01 con semilla y etiqueta propias,
  sin listas de exclusión (el laboratorio nunca ha usado inglés), con comprobación del rango de frases de test;
- trabajos ASR: los de E01 con las semillas de máscara de E03 (201–203) más K2 y K4 en canal limpio;
- análisis B: contraste entre lenguas emparejado por ``sentence_id`` (español − inglés de un mismo contraste dentro de
  cada audio), bootstrap por frase y Holm sobre la familia primaria de cinco (L1; L2 y L3 en iid10 y ge10).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import e01
from . import phase1 as p1

PROTOCOL_ID = "e03-fleurs-enus-test-v1"
LANGUAGE = "en"  # Whisper (faster-whisper) del run inglés
ES_CLEAN_LANGUAGE = "es"  # paso condicional sobre los WAV K2/K4 limpios del run de E01
CORPUS_SEED = 20261110
SELECTION_LABEL = "fleurs-e03"
SPOT_LABEL = "e03-spot"
SPOT_N = 24
MASK_SEEDS: tuple[int, ...] = (201, 202, 203)
BOOTSTRAP_SEED = 20261111
LANG_LABEL = "e03-lang"
N_BOOT = e01.N_BOOT
ALPHA = e01.ALPHA
CONDITIONS: tuple[str, ...] = e01.CONDITIONS
PRIMARY_CONDITIONS: tuple[str, ...] = e01.PRIMARY_CONDITIONS
TEST_SENTENCE_ID_RANGE: tuple[int, int] = (1660, 2009)

FLEURS_EN_TEST: dict[str, Any] = {
    **{k: v for k, v in p1.DATASETS["fleurs"].items() if k not in ("config", "split", "shard")},
    "config": "en_us",
    "split": "test",
    "shard": "en_us/test-00000-of-00001.parquet",
    "expected_sha256": "6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d",
    "expected_size_bytes": 401722686,
    "expected_rows": 647,
}

# Brazos con pérdidas y contabilidad: idénticos a E01
ARMS: dict[str, tuple[str, str]] = dict(e01.ARMS)
SCHEME_OF: dict[str, tuple[str, int]] = dict(e01.SCHEME_OF)
# Referencias limpias: las de E01 más K2 y K4 en canal limpio (descriptivos; variantes de fase 1)
CLEAN_ARMS: dict[str, str] = {**e01.CLEAN_ARMS, "K2_clean": "mimi_k2", "K4_clean": "mimi_k4"}
ES_CLEAN_ARMS: dict[str, str] = {"K2_clean": "mimi_k2", "K4_clean": "mimi_k4"}
ES_CLEAN_SPOT_N = 8
ES_CLEAN_SPOT_LABEL = "e03-es-clean-spot"

PRIMARY_CONTRAST = e01.PRIMARY_CONTRAST
SECONDARY_CONTRASTS = e01.SECONDARY_CONTRASTS
EXPLORATORY_CONTRASTS = e01.EXPLORATORY_CONTRASTS
CLEAN_CONTRASTS: tuple[tuple[str, str], ...] = (("K8_clean", "original"), ("K2_clean", "K8_clean"), ("K4_clean", "K8_clean"), ("K8_clean", "O6_clean"))

# Run de E01 del que se leen los valores por audio de español (sin recalcular su evaluación)
E01_RUN_ID = "e01-20261015T1504Z"
E01_PROTOCOL_SHA256 = "2de8f15f55b8f1adab2890631769bb27018c95cda64406100794934f8b7bcd51"
E01_AMENDMENT_SHA256 = "4e2912e11515184644eb9033d5c329b0565cf1cc256f1f2d81a51dba27222aec"
E01_MASK_SEEDS: tuple[int, ...] = e01.MASK_SEEDS

if set(CLEAN_ARMS) - set(e01.CLEAN_ARMS) != set(ES_CLEAN_ARMS):
    raise RuntimeError("brazos limpios de E03 incoherentes")


# --------------------------------------------------------------------------- #
# Selección del corpus
# --------------------------------------------------------------------------- #
def select_one_per_sentence(candidates: Sequence[Mapping[str, Any]], *, seed: int = CORPUS_SEED, label: str = SELECTION_LABEL) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
    """Regla de E01 sin exclusiones: por frase, la primera grabación que pasa el QC en el orden
    ``stable_key(seed, label, sentence_id, uid)``. Se toman todas las frases elegibles."""
    by_sentence: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_sentence[int(c["sentence_id"])].append(c)
    selected: list[Mapping[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for sentence_id in sorted(by_sentence):
        pool = sorted(by_sentence[sentence_id], key=lambda c: p1.stable_key(seed, label, sentence_id, c["uid"]))
        chosen = None
        for rank, c in enumerate(pool):
            base = {"sentence_id": sentence_id, "uid": c["uid"], "gender": c.get("gender"), "rank": rank}
            if chosen is None and c.get("qc_ok", False):
                chosen = c
                decisions.append({**base, "decision": "accepted"})
            elif chosen is None:
                decisions.append({**base, "decision": "rejected_qc", "qc_failed": list(c.get("qc_failed", []))})
            else:
                decisions.append({**base, "decision": "not_needed"})
        if chosen is None:
            decisions.append({"sentence_id": sentence_id, "decision": "sentence_without_eligible_recording"})
        else:
            selected.append(chosen)
    return selected, decisions


def sentence_range_check(sentence_ids: Iterable[int], bounds: tuple[int, int] = TEST_SENTENCE_ID_RANGE) -> dict[str, Any]:
    ids = sorted({int(s) for s in sentence_ids})
    outside = [s for s in ids if not bounds[0] <= s <= bounds[1]]
    return {"range": list(bounds), "n_sentences": len(ids), "min": ids[0] if ids else None, "max": ids[-1] if ids else None, "outside": outside[:20], "n_outside": len(outside), "ok": bool(ids) and not outside}


def shared_sentences(selected_ids: Iterable[int], other_ids: Iterable[int]) -> dict[str, Any]:
    a, b = {int(s) for s in selected_ids}, {int(s) for s in other_ids}
    return {"n_this": len(a), "n_other": len(b), "n_shared": len(a & b), "only_this": sorted(a - b)[:50], "n_only_this": len(a - b), "only_other": sorted(b - a)[:50], "n_only_other": len(b - a)}


# --------------------------------------------------------------------------- #
# Trabajos ASR (Whisper)
# --------------------------------------------------------------------------- #
def job_tag(condition: str, seed: int) -> str:
    return e01.job_tag(condition, seed)


def expected_job_ids(sample_ids: Sequence[str]) -> set[str]:
    ids = {f"{s}__clean__{arm}" for s in sample_ids for arm in CLEAN_ARMS}
    ids |= {f"{s}__{job_tag(c, sd)}__{suffix}" for s in sample_ids for c in CONDITIONS for sd in MASK_SEEDS for _, suffix in ARMS.values()}
    return ids


def filter_jobs(jobs: Iterable[Mapping[str, Any]], source: str, prefix: str) -> list[dict[str, Any]]:
    """Como ``e01.filter_jobs`` pero con las semillas de E03; rechaza job_id de otras semillas."""
    keep = {suffix: arm for arm, (src, suffix) in ARMS.items() if src == source}
    out = []
    for job in jobs:
        suffix = str(job["job_id"]).rsplit("__", 1)[-1]
        if suffix not in keep:
            continue
        parts = str(job["job_id"]).split("__")
        if len(parts) != 4 or parts[1] not in CONDITIONS or not parts[2].startswith("s") or int(parts[2][1:]) not in MASK_SEEDS:
            raise ValueError(f"job_id inesperado para E03: {job['job_id']}")
        out.append({**job, "arm": keep[suffix], "loss_condition": parts[1], "seed": int(parts[2][1:]), "wav": f"{prefix}/{job['wav']}", "role": "eval"})
    return out


def clean_jobs(manifest: Iterable[Mapping[str, Any]], arms: Mapping[str, str] = CLEAN_ARMS, wav_root: str = "variants") -> list[dict[str, Any]]:
    return [
        {"job_id": f"{r['sample_id']}__clean__{arm}", "sample_id": r["sample_id"], "condition": f"clean__{arm}", "arm": arm, "loss_condition": "clean", "seed": None, "role": "eval", "dataset": r["dataset"], "wav": f"{wav_root}/{r['sample_id']}/{name}.wav"}
        for r in sorted(manifest, key=lambda r: r["sample_id"])
        for arm, name in arms.items()
    ]


def spot_jobs(jobs: Sequence[Mapping[str, Any]], n: int = SPOT_N, label: str = SPOT_LABEL) -> list[Mapping[str, Any]]:
    return sorted(jobs, key=lambda j: p1.stable_key(CORPUS_SEED, label, j["job_id"]))[:n]


def spot_job_ids(job_ids: Iterable[str], n: int, label: str) -> list[str]:
    return sorted(job_ids, key=lambda j: p1.stable_key(CORPUS_SEED, label, j))[:n]


# --------------------------------------------------------------------------- #
# Sellos (SHA256SUMS) y paso condicional de capas en limpio en español
# --------------------------------------------------------------------------- #
def parse_sums(text: str) -> dict[str, str]:
    """``SHA256SUMS`` de ``sha256sum``: ruta (sin ``./`` ni ``*``) → hash."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        out[rel[2:] if rel.startswith("./") else rel] = sha
    return out


def es_clean_expected(sample_ids: Sequence[str]) -> dict[str, str]:
    """WAV de E01 que necesita el paso: ruta relativa al run de E01 → brazo."""
    return {f"variants/{s}/{name}.wav": arm for s in sample_ids for arm, name in ES_CLEAN_ARMS.items()}


def es_clean_eligibility(sample_ids: Sequence[str], sums: Mapping[str, str], actual: Mapping[str, str | None]) -> dict[str, Any]:
    """Condición del paso: todos los WAV K2/K4 limpios de E01 presentes y con el SHA-256 del sello de E01.

    ``actual``: ruta relativa → SHA-256 calculado (``None`` si falta el fichero). Todo o nada.
    """
    expected = es_clean_expected(sample_ids)
    not_sealed = sorted(p for p in expected if p not in sums)
    missing = sorted(p for p in expected if actual.get(p) is None)
    mismatch = sorted(p for p in expected if actual.get(p) is not None and p in sums and actual[p] != sums[p])
    ok = bool(expected) and not (not_sealed or missing or mismatch)
    reason = None if ok else ("sin muestras" if not expected else "WAV ausentes del disco" if missing else "SHA-256 distinto del sello de E01" if mismatch else "WAV no sellados en el SHA256SUMS de E01")
    return {"n_expected": len(expected), "n_present": sum(1 for p in expected if actual.get(p) is not None), "n_not_sealed": len(not_sealed), "n_missing": len(missing), "n_mismatch": len(mismatch), "missing": missing[:20], "mismatch": mismatch[:20], "not_sealed": not_sealed[:20], "eligible": ok, "reason": reason}


# --------------------------------------------------------------------------- #
# Análisis B · contraste entre lenguas
# --------------------------------------------------------------------------- #
Term = tuple[str, str]  # (condición, brazo); condición "clean" para las referencias limpias


def _lang_contrasts() -> tuple[dict[str, Any], ...]:
    out: list[dict[str, Any]] = [{"id": "L1", "family": "L1", "a": ("clean", "K8_clean"), "b": ("clean", "original"), "role": "primaria"}]
    for c in CONDITIONS:
        out.append({"id": f"L2@{c}", "family": "L2", "a": (c, "F8"), "b": ("clean", "K8_clean"), "role": "primaria" if c in PRIMARY_CONDITIONS else "secundaria"})
    for c in CONDITIONS:
        out.append({"id": f"L3@{c}", "family": "L3", "a": (c, "U8"), "b": (c, "R8"), "role": "primaria" if c in PRIMARY_CONDITIONS else "secundaria"})
    out.append({"id": "OPUS_clean", "family": "opus", "a": ("clean", "K8_clean"), "b": ("clean", "O6_clean"), "role": "secundaria"})
    for c in CONDITIONS:
        out.append({"id": f"F8-O6@{c}", "family": "opus", "a": (c, "F8"), "b": (c, "O6"), "role": "secundaria"})
        out.append({"id": f"R8-O6@{c}", "family": "opus", "a": (c, "R8"), "b": (c, "O6"), "role": "secundaria"})
    out.append({"id": "K2-K8_clean", "family": "layers", "a": ("clean", "K2_clean"), "b": ("clean", "K8_clean"), "role": "secundaria_condicional"})
    out.append({"id": "K4-K8_clean", "family": "layers", "a": ("clean", "K4_clean"), "b": ("clean", "K8_clean"), "role": "secundaria_condicional"})
    return tuple(out)


LANG_CONTRASTS: tuple[dict[str, Any], ...] = _lang_contrasts()
LANG_PRIMARY_IDS: tuple[str, ...] = tuple(c["id"] for c in LANG_CONTRASTS if c["role"] == "primaria")
LANG_METRICS: tuple[str, ...] = ("wer", "cer")
RECEIVER2_ARMS: frozenset[str] = frozenset({"original", "K8_clean", "O6_clean", "F8", "R8", "U8", "O6"})
if LANG_PRIMARY_IDS != ("L1", "L2@iid10", "L2@ge10", "L3@iid10", "L3@ge10"):
    raise RuntimeError("familia primaria del análisis B distinta de la del protocolo")


def contrast_arms(contrast: Mapping[str, Any]) -> set[str]:
    return {contrast["a"][1], contrast["b"][1]}


def term_values(values: Mapping[tuple[str, str, int | None, str], float], term: Term) -> dict[tuple[str, int | None], float]:
    """``{(sample, seed): valor}`` de un término a partir de ``{(sample, condición, semilla, brazo): valor}``."""
    cond, arm = term
    return {(s, sd): v for (s, c, sd, a), v in values.items() if c == cond and a == arm}


def within_audio_contrast(values: Mapping[tuple[str, str, int | None, str], float], a: Term, b: Term, seeds: Sequence[int]) -> dict[str, float]:
    """Contraste a − b dentro de cada audio, promediando semillas.

    Misma condición con pérdidas: ``e01.per_audio_differences`` (semillas presentes en ambos brazos, como en E01).
    Si un término es limpio: media del término con pérdidas sobre sus semillas menos el valor limpio.
    """
    ra, rb = term_values(values, a), term_values(values, b)
    if a[0] == b[0] and a[0] != "clean":
        ids, diffs = e01.per_audio_differences(ra, rb, seeds)
        return dict(zip(ids, (float(d) for d in diffs)))

    def mean_by_sample(r: Mapping[tuple[str, int | None], float]) -> dict[str, float]:
        acc: dict[str, list[float]] = defaultdict(list)
        for (s, sd), v in r.items():
            if sd is None or sd in seeds:
                acc[s].append(float(v))
        return {s: float(np.mean(v)) for s, v in acc.items()}

    ma, mb = mean_by_sample(ra), mean_by_sample(rb)
    return {s: ma[s] - mb[s] for s in sorted(set(ma) & set(mb))}


def pair_by_sentence(es: Mapping[str, float], en: Mapping[str, float], es_sentence: Mapping[str, int], en_sentence: Mapping[str, int]) -> tuple[list[int], np.ndarray, dict[str, Any]]:
    """Frases con valor en ambas lenguas; diferencia español − inglés del contraste dentro del audio."""
    by_es = {int(es_sentence[s]): v for s, v in es.items()}
    by_en = {int(en_sentence[s]): v for s, v in en.items()}
    shared = sorted(set(by_es) & set(by_en))
    diffs = np.asarray([by_es[k] - by_en[k] for k in shared], dtype=np.float64)
    info = {"n_paired": len(shared), "n_only_es": len(set(by_es) - set(by_en)), "n_only_en": len(set(by_en) - set(by_es)), "mean_es": float(np.mean([by_es[k] for k in shared])) if shared else None, "mean_en": float(np.mean([by_en[k] for k in shared])) if shared else None}
    return shared, diffs, info


def lang_rng(receiver: str, contrast_id: str) -> np.random.Generator:
    """Generador por contraste con el esquema de E01 (``stable_key(semilla, …)[:16]``) y etiqueta ``e03-lang``.

    WER y CER de un mismo contraste comparten remuestreo (mismas frases en cada réplica)."""
    return np.random.default_rng(int(p1.stable_key(BOOTSTRAP_SEED, LANG_LABEL, receiver, contrast_id)[:16], 16))


def a_rng(condition: str, a: str, b: str) -> np.random.Generator:
    """Generador del análisis A: el de E01 (``stable_key(semilla, cond, a, b)``) con la semilla de E03."""
    return np.random.default_rng(int(p1.stable_key(BOOTSTRAP_SEED, condition, a, b)[:16], 16))


def lang_verdict(p_holm: float, valid: bool, alpha: float = ALPHA) -> str:
    """Sin dirección ni margen: «diferencia entre lenguas» si p de Holm < alpha; si no, «inconclusa» (no indica igualdad)."""
    if not valid:
        return "no válida (fallo técnico)"
    return "diferencia entre lenguas" if p_holm < alpha else "inconclusa"


def bootstrap_lang(diffs: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict[str, Any]:
    """``e01.bootstrap_mean`` sobre frases (la unidad es la frase emparejada, no el audio)."""
    if diffs.size == 0:
        return {"n_sentences": 0, "diff_mean": None, "ci95": None, "p_two_sided": None, "excludes_zero": False}
    res = e01.bootstrap_mean(diffs, n_boot=n_boot, rng=rng)
    res["n_sentences"] = res.pop("n_audio")
    return res
