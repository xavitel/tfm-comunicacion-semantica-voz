"""Ayudas puras de la sonda 2B-0 (schedules, fronteras, crossfade, métricas) sin torch ni modelo."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _probe():
    spec = importlib.util.spec_from_file_location("phase2b0_probe", ROOT / "scripts" / "phase2b0-latent-mix-probe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_schedules_transitions_and_segments() -> None:
    p = _probe()
    assert p.build_schedule(6, "const4") == [4] * 6
    half = p.build_schedule(10, "half_2_8")
    assert half == [2] * 5 + [8] * 5 and p.transitions(half) == [5] and p.segments(half) == [(0, 5, 2), (5, 10, 8)]
    alt = p.build_schedule(25, "alt_8_2", block_frames=10)
    assert alt[:10] == [8] * 10 and alt[10:20] == [2] * 10 and alt[20:] == [8] * 5 and p.transitions(alt) == [10, 20]
    hole = p.build_schedule(20, "hole_mid", hole_frames=5)
    assert hole.count(0) == 5 and hole[10:15] == [0] * 5 and p.segments(hole) == [(0, 10, 8), (10, 15, 0), (15, 20, 8)]
    start = p.build_schedule(20, "hole_start", hole_frames=3)
    assert start[:3] == [0] * 3 and start[3] == 8 and p.transitions(start) == [3]
    with pytest.raises(ValueError):
        p.build_schedule(5, "nope")


def test_crossfade_concat_length_and_blend() -> None:
    p = _probe()
    a = np.ones(100, dtype=np.float32)  # incluye 10 muestras extra de solape al final
    b = np.zeros(90, dtype=np.float32)
    out = p.crossfade_concat([a, b], overlap=10)
    assert len(out) == 90 + 90 - 10 + 10  # 100 + 90 - 10
    assert out[89] == pytest.approx(1.0) and out[99] == pytest.approx(0.0) and 0 < out[94] < 1
    assert p.crossfade_concat([], 10).size == 0


def test_spectral_and_energy_metrics() -> None:
    p = _probe()
    rng = np.random.default_rng(0)
    x = rng.normal(scale=0.1, size=24_000).astype(np.float32)
    assert p.log_spectral_distance(x, x) == pytest.approx(0.0)
    assert p.log_spectral_distance(x, x * 0.1) == pytest.approx(20.0, abs=0.5)
    jump = np.concatenate([np.full(1000, 0.01, dtype=np.float32), np.full(1000, 0.1, dtype=np.float32)])
    assert p.energy_jump_db(jump, 1000) == pytest.approx(20.0, abs=0.1)
    assert p.energy_jump_db(np.full(2000, 0.05, dtype=np.float32), 1000) == pytest.approx(0.0)
    ref = np.zeros(48_000, dtype=np.float32)
    out = ref.copy()
    out[20_000:26_000] = 0.5  # región alterada termina en 24 000 → 2 000 muestras de propagación = 83,3 ms
    assert p.spillover_ms(out, ref, 24_000) == pytest.approx(2000 * 1000 / 24_000)
    assert p.spillover_ms(ref, ref, 24_000) == 0.0


def test_boundary_metrics_zero_for_reference_itself() -> None:
    p = _probe()
    rng = np.random.default_rng(1)
    T = 40
    refs = {k: rng.normal(scale=0.1, size=T * p.FRAME).astype(np.float32) for k in (2, 8)}
    schedule = p.build_schedule(T, "half_2_8")
    exact = np.concatenate([refs[2][: 20 * p.FRAME], refs[8][20 * p.FRAME :]])
    m = p.boundary_metrics(exact, refs, schedule)
    assert m["n_transitions"] == 1 and m["lsd_boundary_mean_db"] == pytest.approx(0.0) and m["lsd_interior_mean_db"] == pytest.approx(0.0)
