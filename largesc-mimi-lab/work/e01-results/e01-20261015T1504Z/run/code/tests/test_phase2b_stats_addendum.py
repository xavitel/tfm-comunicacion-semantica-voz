"""Tests del addendum estadístico de 2B-Lite: bootstrap por audio con datos sintéticos de efecto conocido."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load():
    spec = importlib.util.spec_from_file_location("p2b_stats", ROOT / "scripts" / "phase2b-stats-addendum.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = _load()


def _synthetic_rows(n_audio: int, seeds: tuple[int, ...], acc_a: float, acc_b: float, seed: int = 0) -> list[dict[str, object]]:
    """Filas sintéticas para dos brazos ('a','b') de un dataset/condición, con accuracy fija (no aleatoria
    en torno a un valor esperado) para tener un efecto conocido: cada audio i acierta el brazo 'a' si
    ``i < round(acc_a * n_audio)`` (idéntico para las 3 semillas del mismo audio, como el receptor
    determinista de 2B-Lite: mismo texto ASR -> misma predicción -> mismo intent_correct por semilla si
    no cambia el brazo)."""
    rng = np.random.default_rng(seed)
    order_a = rng.permutation(n_audio)
    order_b = rng.permutation(n_audio)
    correct_a = set(order_a[: round(acc_a * n_audio)].tolist())
    correct_b = set(order_b[: round(acc_b * n_audio)].tolist())
    rows = []
    for i in range(n_audio):
        sample_id = f"aud-{i:03d}"
        for s in seeds:
            rows.append({"dataset": "minds14", "condition": "iid10", "arm": "a", "seed": str(s), "sample_id": sample_id, "intent_correct": "True" if i in correct_a else "False", "wer": "0.1"})
            rows.append({"dataset": "minds14", "condition": "iid10", "arm": "b", "seed": str(s), "sample_id": sample_id, "intent_correct": "True" if i in correct_b else "False", "wer": "0.2"})
    return rows


def test_metric_value_parses_bool_string_and_float():
    assert MOD.metric_value({"intent_correct": "True"}, "intent_correct") == 1.0
    assert MOD.metric_value({"intent_correct": "False"}, "intent_correct") == 0.0
    assert MOD.metric_value({"wer": "0.234"}, "wer") == pytest.approx(0.234)


def test_build_matrix_groups_by_sample_and_seed():
    rows = _synthetic_rows(5, (1, 2, 3), acc_a=1.0, acc_b=0.0)
    matrix = MOD.build_matrix(rows, "minds14", "iid10", "a", "intent_correct")
    assert set(matrix) == {f"aud-{i:03d}" for i in range(5)}
    assert set(matrix["aud-000"]) == {1, 2, 3}
    assert all(v == 1.0 for sample in matrix.values() for v in sample.values())


def test_paired_diffs_averages_seeds_before_subtracting():
    rows = [
        {"dataset": "d", "condition": "c", "arm": "a", "seed": "1", "sample_id": "x", "intent_correct": "True"},
        {"dataset": "d", "condition": "c", "arm": "a", "seed": "2", "sample_id": "x", "intent_correct": "False"},
        {"dataset": "d", "condition": "c", "arm": "b", "seed": "1", "sample_id": "x", "intent_correct": "False"},
        {"dataset": "d", "condition": "c", "arm": "b", "seed": "2", "sample_id": "x", "intent_correct": "False"},
    ]
    ma = MOD.build_matrix(rows, "d", "c", "a", "intent_correct")
    mb = MOD.build_matrix(rows, "d", "c", "b", "intent_correct")
    ids, seeds, avg_diff, per_seed = MOD.paired_diffs(ma, mb)
    assert ids == ["x"]
    assert seeds == [1, 2]
    # a: (1+0)/2=0.5, b: (0+0)/2=0 -> diff 0.5
    assert avg_diff[0] == pytest.approx(0.5)
    assert per_seed[1][0] == pytest.approx(1.0)  # semilla 1: 1 - 0 = 1
    assert per_seed[2][0] == pytest.approx(0.0)  # semilla 2: 0 - 0 = 0


def test_bootstrap_by_audio_no_effect_gives_degenerate_ci():
    diffs = np.zeros(50)
    out = MOD.bootstrap_by_audio(diffs, n_boot=500, seed=20260902)
    assert out["point_estimate_mean_diff"] == pytest.approx(0.0)
    assert out["ci95_percentile"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert out["fraction_resamples_diff_le_zero"] == pytest.approx(1.0)


def test_bootstrap_by_audio_is_deterministic_given_seed():
    rng = np.random.default_rng(1)
    diffs = rng.normal(loc=0.1, scale=0.3, size=70)
    out1 = MOD.bootstrap_by_audio(diffs, n_boot=2000, seed=20260902)
    out2 = MOD.bootstrap_by_audio(diffs, n_boot=2000, seed=20260902)
    assert out1 == out2


def test_bootstrap_by_audio_detects_known_strong_positive_effect():
    diffs = np.full(70, 0.5)  # A siempre mejor que B en todos los audios: efecto sin ruido
    out = MOD.bootstrap_by_audio(diffs, n_boot=2000, seed=20260902)
    assert out["ci95_percentile"][0] > 0  # el IC excluye 0 y queda por encima
    assert out["fraction_resamples_diff_le_zero"] == pytest.approx(0.0)


def test_bootstrap_by_audio_ci_excludes_zero_for_clear_effect_with_noise():
    rng = np.random.default_rng(7)
    diffs = rng.normal(loc=0.15, scale=0.05, size=70)  # efecto claro con algo de ruido entre audios
    out = MOD.bootstrap_by_audio(diffs, n_boot=2000, seed=20260902)
    assert out["ci95_percentile"][0] > 0
    assert out["fraction_resamples_diff_le_zero"] < 0.05


def test_bootstrap_resamples_at_audio_level_not_row_level():
    """Con una sola semilla y una diferencia por audio de +1/-1 en bloques grandes, el bootstrap por
    audio debe poder producir medias de remuestreo iguales a +1 o -1 (bloques completos), lo que no
    ocurriría si mezclara filas de audios distintos de forma independiente por fila."""
    diffs = np.array([1.0] * 35 + [-1.0] * 35)
    out = MOD.bootstrap_by_audio(diffs, n_boot=2000, seed=20260902)
    assert out["point_estimate_mean_diff"] == pytest.approx(0.0)
    assert -0.5 < out["ci95_percentile"][0] < 0.5
    assert -0.5 < out["ci95_percentile"][1] < 0.5


def test_compute_contrast_end_to_end_with_known_effect():
    rows = _synthetic_rows(70, (1, 2, 3), acc_a=0.9, acc_b=0.6, seed=42)
    entry = MOD.compute_contrast(rows, "minds14", "iid10", "a", "b", "intent_correct", n_boot=2000, seed=20260902)
    assert entry["n_audio"] == 70
    assert entry["seeds"] == [1, 2, 3]
    pooled = entry["pooled_seed_averaged"]
    assert pooled["point_estimate_mean_diff"] == pytest.approx(0.3, abs=1e-9)
    assert pooled["ci95_percentile"][0] > 0  # 30 pp de diferencia sin ruido entre semillas: IC no cruza 0
    assert set(entry["per_seed"]) == {"1", "2", "3"}
    for s in ("1", "2", "3"):
        assert entry["per_seed"][s]["point_estimate_mean_diff"] == pytest.approx(0.3, abs=1e-9)


def test_compute_contrast_raises_on_no_common_audio():
    rows_a = [{"dataset": "d", "condition": "c", "arm": "a", "seed": "1", "sample_id": "x", "intent_correct": "True"}]
    rows_b = [{"dataset": "d", "condition": "c", "arm": "b", "seed": "1", "sample_id": "y", "intent_correct": "True"}]
    with pytest.raises(ValueError):
        MOD.compute_contrast(rows_a + rows_b, "d", "c", "a", "b", "intent_correct", n_boot=10, seed=1)


def test_flatten_records_includes_pooled_and_all_seeds():
    rows = _synthetic_rows(10, (1, 2, 3), acc_a=1.0, acc_b=0.0, seed=3)
    entry = MOD.compute_contrast(rows, "minds14", "iid10", "a", "b", "intent_correct", n_boot=100, seed=20260902)
    results = {"minds14": {"iid10": {entry["contrast"]: entry}}}
    records = MOD.flatten_records(results)
    scopes = {r["scope"] for r in records}
    assert scopes == {"pooled", "seed_1", "seed_2", "seed_3"}
    assert all(r["n_audio"] == 10 for r in records)
