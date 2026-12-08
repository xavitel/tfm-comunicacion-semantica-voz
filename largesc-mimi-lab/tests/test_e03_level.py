"""E03 · Anexo 01 · pruebas puras (sin torch ni red): ganancia, límite, resumen de nivel, sensibilidad y coherencia del anexo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from largesc_mimi_lab import e03, e03_level
from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]
AM_DIR = ROOT / "work" / "e03-prep" / "amendment-01"


def _tone(rms_dbfs: float, n: int = 16000, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal(n)
    return (x / np.sqrt(np.mean(x**2)) * 10 ** (rms_dbfs / 20)).astype(np.float32)


def test_gain_reaches_target_as_qc_measures_it() -> None:
    for level in (-62.0, -27.0, -18.0):
        y, info = e03_level.equalize(_tone(level))
        assert info["level_rms_original_dbfs"] == pytest.approx(level, abs=0.01)
        assert info["level_gain_db"] == pytest.approx(e03_level.TARGET_RMS_DBFS - level, abs=0.01)
        assert y.dtype == np.float32 and y.ndim == 1
        assert p1.audio_quality_checks(y, 16000)["metrics"]["rms_dbfs"] == pytest.approx(e03_level.TARGET_RMS_DBFS, abs=0.01)


def test_stereo_is_measured_as_mono_mean() -> None:
    left = _tone(-40.0)
    st = np.stack([left, left], axis=1)
    y, info = e03_level.equalize(st)
    assert y.ndim == 1 and info["level_rms_original_dbfs"] == pytest.approx(-40.0, abs=0.01)


def test_limit_to_full_scale_before_canonical() -> None:
    x = _tone(-50.0)
    x[100] = 0.5  # pico aislado: tras +25,8 dB supera la escala completa
    y, info = e03_level.equalize(x)
    assert float(np.max(np.abs(y))) <= 1.0 and info["level_clipped_fraction"] == pytest.approx(1 / x.size)
    assert info["level_fullscale_fraction"] >= info["level_clipped_fraction"]
    # el límite evita el reescalado global de to_canonical (misma frecuencia: sin remuestreo)
    assert p1.to_canonical(y, 24000, 24000)["peak_scaled"] is False


def test_silent_or_empty_signal_gets_no_gain() -> None:
    y, info = e03_level.equalize(np.zeros(1000, dtype=np.float32))
    assert info["level_gain_applied"] is False and not np.any(y)
    assert p1.audio_quality_checks(y, 16000)["checks"]["not_silent"] is False
    _, info = e03_level.equalize(np.zeros(0, dtype=np.float32))
    assert info["level_gain_applied"] is False


def test_level_summary() -> None:
    rows = [{"gender": "female", "level": e03_level.equalize(_tone(-62.0, seed=i))[1]} for i in range(3)] + [{"gender": "male", "level": e03_level.equalize(_tone(-27.0))[1]}]
    s = e03_level.level_summary(rows)
    assert s["female"]["gain_db_median"] == pytest.approx(37.8, abs=0.05) and s["male"]["gain_db_median"] == pytest.approx(2.8, abs=0.05)
    assert s["n_below_sensitivity_threshold"] == 3 and s["n_with_clipped_samples"] == 0


def test_sensitivity_subset_and_rng() -> None:
    keep = e03_level.eligible_sentences({1700: -30.0, 1701: -32.9, 1702: -40.0, 1703: None})
    assert keep == {1700, 1701}
    diffs = {1700: 0.2, 1701: 0.1, 1702: 5.0}
    res = e03_level.sensitivity_contrast(diffs, keep, e03_level.sensitivity_rng("whisper", "L1"))
    assert res["n_sentences"] == 2 and res["diff_mean"] == pytest.approx(0.15) and res["n_excluded"] == 1 and res["n_sentences_full"] == 3
    assert "p_holm" not in res and "verdict" not in res
    a = e03_level.sensitivity_rng("whisper", "L1").integers(0, 10**9)
    assert a == e03_level.sensitivity_rng("whisper", "L1").integers(0, 10**9) != e03.lang_rng("whisper", "L1").integers(0, 10**9)


def test_amendment_candidate_coherent_with_code() -> None:
    am = json.loads((AM_DIR / "amendment.json").read_text(encoding="utf-8"))
    assert am["amendment_id"] == e03_level.AMENDMENT_ID and am["parent_protocol_sha256"] == e03_level.PARENT_PROTOCOL_SHA256
    assert p1.sha256_file(ROOT / "work" / "e03-prep" / "protocol.json") == e03_level.PARENT_PROTOCOL_SHA256
    assert am["status"].startswith(("CANDIDATO", "FROZEN")) and ("frozen_utc" in am) == am["status"].startswith("FROZEN")
    assert am["level"]["target_rms_dbfs"] == e03_level.TARGET_RMS_DBFS and am["level"]["full_scale_limit"] == e03_level.FULL_SCALE
    assert am["sensitivity"]["min_original_rms_dbfs"] == e03_level.SENSITIVITY_MIN_ORIGINAL_DBFS
    assert am["sensitivity"]["bootstrap"]["seed"] == e03_level.SENSITIVITY_SEED and am["sensitivity"]["bootstrap"]["label"] == e03_level.SENSITIVITY_LABEL
    listed = e03.parse_sums((AM_DIR / "code.sha256").read_text(encoding="utf-8"))
    assert listed == am["code_sha256"]
    for rel, sha in listed.items():
        assert p1.sha256_file(ROOT / rel) == sha, rel
    parent = json.loads((ROOT / "work" / "e03-prep" / "protocol.json").read_text(encoding="utf-8"))
    assert not set(listed) & set(parent["code_sha256"])  # el anexo solo añade ficheros nuevos
