"""E03 · Anexo 01 (``work/e03-prep/amendment-01/amendment.json``): igualación de nivel del inglés.

Funciones puras (sin torch ni red). Cambio único respecto al protocolo de E03: antes del control de calidad y de la
conversión canónica, cada grabación inglesa se multiplica por la ganancia que lleva su RMS a ``TARGET_RMS_DBFS``
(mediana de los 337 audios de E01) y las muestras que superen la escala completa se limitan a ±1. La RMS se mide como
la mide el QC de fase 1: ``p1.rms_dbfs`` sobre la señal mono (media de canales, float32) que devuelve
``p1.decode_audio_bytes``.

Sensibilidad descriptiva: la familia primaria del análisis B en el subconjunto de frases cuya grabación inglesa tenía
una RMS original de al menos ``SENSITIVITY_MIN_ORIGINAL_DBFS`` (mínimo de E01), con IC por bootstrap por frase, sin Holm
ni veredicto.

Las dos constantes de nivel se pueden cambiar aquí; ``amendment.json`` debe llevar los mismos valores (lo comprueban
los scripts y las pruebas).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from . import e03
from . import phase1 as p1

AMENDMENT_ID = "e03-fleurs-enus-test-v1-amendment-01"
PARENT_PROTOCOL_ID = e03.PROTOCOL_ID
PARENT_PROTOCOL_SHA256 = "fbb2b4bacfee1570dd26f5d71cfe6c62b1d39627c32261c7cd24c48ddecfe9e9"

TARGET_RMS_DBFS = -24.2  # mediana de la RMS de los 337 audios de E01
SENSITIVITY_MIN_ORIGINAL_DBFS = -32.9  # mínimo de la RMS de los 337 audios de E01
FULL_SCALE = 1.0
SENSITIVITY_LABEL = "e03-level-sens"
SENSITIVITY_SEED = e03.BOOTSTRAP_SEED
N_BOOT = e03.N_BOOT
SILENT_RMS_DBFS = -200.0  # por debajo (señal nula), no se aplica ganancia: el QC la rechaza por silencio


def mono(samples: np.ndarray) -> np.ndarray:
    """Mono como en ``p1.audio_quality_checks`` y ``p1.to_canonical``: float32 y media de canales."""
    x = np.asarray(samples, dtype=np.float32)
    return x.mean(axis=1).astype(np.float32) if x.ndim > 1 else x


def equalize(samples: np.ndarray, target_dbfs: float = TARGET_RMS_DBFS) -> tuple[np.ndarray, dict[str, Any]]:
    """Ganancia hasta ``target_dbfs`` de RMS y límite a ±1 de lo que supere la escala completa.

    Devuelve la señal mono igualada (float32) y ``level_rms_original_dbfs``, ``level_gain_db``,
    ``level_clipped_fraction`` (muestras que superaban ±1 tras la ganancia y se limitaron), ``level_fullscale_fraction``
    (muestras ≥ ``p1.QC_THRESHOLDS['clip_threshold']`` tras el límite, la medida del QC) y ``level_rms_after_dbfs``.
    Señal vacía, no finita o nula: sin ganancia (el QC la rechaza).
    """
    x = mono(samples)
    rms = p1.rms_dbfs(x) if x.size else None
    if not x.size or not np.all(np.isfinite(x)) or rms is None or rms <= SILENT_RMS_DBFS:
        return x, {"level_target_rms_dbfs": target_dbfs, "level_rms_original_dbfs": rms, "level_gain_db": 0.0, "level_clipped_fraction": 0.0, "level_fullscale_fraction": None, "level_rms_after_dbfs": rms, "level_gain_applied": False}
    gain_db = float(target_dbfs - rms)
    y = x.astype(np.float64) * (10.0 ** (gain_db / 20.0))
    over = np.abs(y) > FULL_SCALE
    y = np.clip(y, -FULL_SCALE, FULL_SCALE).astype(np.float32)
    return y, {
        "level_target_rms_dbfs": target_dbfs,
        "level_rms_original_dbfs": float(rms),
        "level_gain_db": gain_db,
        "level_clipped_fraction": float(np.mean(over)),
        "level_fullscale_fraction": float(np.mean(np.abs(y) >= p1.QC_THRESHOLDS["clip_threshold"])),
        "level_rms_after_dbfs": float(p1.rms_dbfs(y)),
        "level_gain_applied": True,
    }


def level_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Medianas de ganancia por sexo, grabaciones con muestras limitadas y fracción máxima."""
    out: dict[str, Any] = {"n": len(rows)}
    for g in ("female", "male"):
        gains = [r["level"]["level_gain_db"] for r in rows if r.get("gender") == g and (r.get("level") or {}).get("level_gain_applied", True) and (r.get("level") or {}).get("level_rms_original_dbfs") is not None]
        rms = [r["level"]["level_rms_original_dbfs"] for r in rows if r.get("gender") == g and (r.get("level") or {}).get("level_rms_original_dbfs") is not None]
        out[g] = {"n": len(gains), "gain_db_median": float(np.median(gains)) if gains else None, "rms_original_dbfs_median": float(np.median(rms)) if rms else None}
    clipped = [r["level"]["level_clipped_fraction"] for r in rows if r.get("level")]
    fullscale = [r["level"]["level_fullscale_fraction"] or 0.0 for r in rows if r.get("level")]
    out.update({"n_with_clipped_samples": int(sum(1 for c in clipped if c > 0)), "clipped_fraction_max": float(max(clipped)) if clipped else None, "n_with_fullscale_samples": int(sum(1 for c in fullscale if c > 0)), "fullscale_fraction_max": float(max(fullscale)) if fullscale else None, "n_below_sensitivity_threshold": int(sum(1 for r in rows if ((r.get("level") or {}).get("level_rms_original_dbfs") or -1e9) < SENSITIVITY_MIN_ORIGINAL_DBFS))})
    return out


# --------------------------------------------------------------------------- #
# Sensibilidad descriptiva
# --------------------------------------------------------------------------- #
def sensitivity_rng(receiver: str, contrast_id: str) -> np.random.Generator:
    """Esquema de E01 con la semilla de E03 y etiqueta propia; WER y CER comparten remuestreo."""
    return np.random.default_rng(int(p1.stable_key(SENSITIVITY_SEED, SENSITIVITY_LABEL, receiver, contrast_id)[:16], 16))


def eligible_sentences(level_by_sentence: Mapping[int, float | None], threshold: float = SENSITIVITY_MIN_ORIGINAL_DBFS) -> set[int]:
    return {int(s) for s, v in level_by_sentence.items() if v is not None and v >= threshold}


def sensitivity_contrast(diffs_by_sentence: Mapping[int, float], keep: set[int], rng: np.random.Generator, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Media de español − inglés en el subconjunto, IC 95 % por bootstrap por frase; sin Holm ni veredicto."""
    sub = np.asarray([diffs_by_sentence[s] for s in sorted(diffs_by_sentence) if s in keep], dtype=np.float64)
    full = np.asarray(list(diffs_by_sentence.values()), dtype=np.float64)
    res = e03.bootstrap_lang(sub, rng, n_boot=n_boot)
    res = {k: res[k] for k in ("n_sentences", "diff_mean", "ci95", "p_two_sided", "excludes_zero") if k in res}
    res.update({"n_sentences_full": int(full.size), "diff_mean_full": float(full.mean()) if full.size else None, "n_excluded": int(full.size - sub.size)})
    return res


__all__ = ["AMENDMENT_ID", "PARENT_PROTOCOL_SHA256", "TARGET_RMS_DBFS", "SENSITIVITY_MIN_ORIGINAL_DBFS", "equalize", "level_summary", "sensitivity_rng", "eligible_sentences", "sensitivity_contrast"]


# --------------------------------------------------------------------------- #
# Congelación del anexo y del protocolo padre
# --------------------------------------------------------------------------- #
def verify_frozen_amendment(amendment_path, protocol_path, root) -> dict[str, Any]:
    """Anexo y protocolo padre congelados y conformes a sus sellos; código de ambos sin cambios. ``SystemExit`` si no."""
    import json
    from pathlib import Path

    amendment_path, protocol_path, root = Path(amendment_path), Path(protocol_path), Path(root)

    def sums(path: Path) -> dict[str, str]:
        return e03.parse_sums(path.read_text(encoding="utf-8")) if path.is_file() else {}

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = p1.sha256_file(protocol_path)
    if not str(protocol.get("status", "")).startswith("FROZEN") or sums(protocol_path.parent / "SHA256SUMS").get("protocol.json") != protocol_sha:
        raise SystemExit("protocolo E03 no congelado o distinto de su SHA256SUMS")
    if protocol_sha != PARENT_PROTOCOL_SHA256 or protocol.get("protocol_id") != PARENT_PROTOCOL_ID:
        raise SystemExit("protocol.json no es el protocolo padre del anexo")
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    if not str(amendment.get("status", "")).startswith("FROZEN"):
        raise SystemExit("anexo 01 de E03 no congelado")
    amendment_sha = p1.sha256_file(amendment_path)
    a_sums = sums(amendment_path.parent / "SHA256SUMS")
    code_file = amendment_path.parent / "code.sha256"
    if a_sums.get("amendment.json") != amendment_sha or a_sums.get("code.sha256") != p1.sha256_file(code_file) or sums(code_file) != amendment.get("code_sha256"):
        raise SystemExit("amendment.json o code.sha256 no coinciden con el SHA256SUMS del anexo")
    if amendment.get("amendment_id") != AMENDMENT_ID or amendment.get("parent_protocol_sha256") != protocol_sha:
        raise SystemExit("identificador o padre del anexo distintos de los del código")
    lv = amendment.get("level", {})
    if lv.get("target_rms_dbfs") != TARGET_RMS_DBFS or lv.get("full_scale_limit") != FULL_SCALE or amendment.get("sensitivity", {}).get("min_original_rms_dbfs") != SENSITIVITY_MIN_ORIGINAL_DBFS:
        raise SystemExit("constantes de nivel del anexo distintas de las del código")
    for rel, expected in {**protocol["code_sha256"], **amendment["code_sha256"]}.items():
        if p1.sha256_file(root / rel) != expected:
            raise SystemExit(f"{rel} no coincide con el hash congelado")
    return {"protocol": protocol, "protocol_sha256": protocol_sha, "amendment": amendment, "amendment_sha256": amendment_sha}
