"""Tests del addendum metodológico: baseline igualado en bytes sin etiquetas, escalado de temperatura, pliegues sin fuga."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from largesc_mimi_lab import phase2 as p2


def _bits(n: int, frames: list[int]) -> list[dict[int, int]]:
    out = []
    for T in frames:
        entry = {}
        for k in p2.STAGE_ORDER:
            stages = [s for s in p2.STAGE_ORDER if s <= k]
            payload = sum(p2.packed_size_bytes((p2.STAGE_LAYERS[s][1] - p2.STAGE_LAYERS[s][0] + 1) * T) for s in stages)
            entry[k] = (payload + 32 * len(stages) + 16 * len(stages)) * 8
        out.append(entry)
    return out


def test_bytes_matched_assignments_respect_budget_and_use_no_labels() -> None:
    rng = np.random.default_rng(0)
    frames = rng.integers(40, 250, size=40).tolist()
    durations = [T / 12.5 for T in frames]
    bits = _bits(40, frames)
    final_ks = [2] * 12 + [4] * 20 + [8] * 8
    target = sum(bits[i][final_ks[i]] for i in range(40))
    sig = inspect.signature(p2.bytes_matched_assignments)
    assert not any(name in sig.parameters for name in ("correct", "truth", "labels", "predictions"))
    out = p2.bytes_matched_assignments(final_ks, durations, bits, target_bits_total=target, tolerance=0.01, n_assign=200, seed=3)
    assert out["n_accepted"] > 0
    for a in out["assignments"]:
        total = sum(bits[i][a[i]] for i in range(40))
        assert abs(total - target) <= 0.01 * target
        assert set(a) <= {2, 4, 8}
    again = p2.bytes_matched_assignments(final_ks, durations, bits, target_bits_total=target, tolerance=0.01, n_assign=200, seed=3)
    assert again["assignments"] == out["assignments"]
    correct = [{k: bool(rng.random() < 0.5) for k in p2.STAGE_ORDER} for _ in range(40)]
    ev = p2.evaluate_assignments(out["assignments"], correct, bits, semantic_accuracy=0.9)
    assert 0 <= ev["accuracy_min"] <= ev["accuracy_mean"] <= ev["accuracy_max"] <= 1
    assert abs(ev["mean_bits_mean"] * 40 - target) <= 0.01 * target + 1


def test_duration_strata_are_balanced() -> None:
    strata = p2.duration_strata(list(range(1, 41)), 4)
    assert sorted(set(strata)) == [0, 1, 2, 3]
    assert max(strata.count(s) for s in set(strata)) - min(strata.count(s) for s in set(strata)) <= 1


def test_temperature_scaling_reduces_nll_and_recovers_unit_temperature() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(400, 5)) * 2.0
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    truth = [int(rng.choice(5, p=p)) for p in probs]
    fit = p2.fit_temperature(probs, truth)
    assert 0.7 <= fit["temperature"] <= 1.4  # muestras generadas por el propio modelo: T ≈ 1
    over = probs ** 3
    over = over / over.sum(axis=1, keepdims=True)  # sobreconfianza artificial → T > 1 la corrige
    fit2 = p2.fit_temperature(over, truth)
    assert fit2["temperature"] > 1.5 and fit2["nll"] < fit2["nll_at_1"]
    calibrated = p2.apply_temperature([0.6, 0.3, 0.1], 2.0)
    assert calibrated.sum() == pytest.approx(1.0) and calibrated[0] < 0.6


def test_kfold_indices_partition_without_overlap() -> None:
    folds = p2.kfold_indices(85, 5, seed=7)
    flat = np.concatenate(folds)
    assert sorted(flat.tolist()) == list(range(85))
    assert all(16 <= len(f) <= 17 for f in folds)
    assert not set(folds[0]) & set(folds[1])
