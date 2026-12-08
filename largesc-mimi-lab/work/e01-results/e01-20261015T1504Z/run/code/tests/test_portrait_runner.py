from __future__ import annotations

import numpy as np
import io
import wave

from largesc_mimi_lab.runner import MimiRunner
from largesc_mimi_lab.types import TestConfig as LabConfig


def make_runner() -> MimiRunner:
    runner = object.__new__(MimiRunner)
    runner.config = LabConfig(sample_rate=100, codebooks=2)
    runner.device = "cpu"

    def embedding(signal: np.ndarray) -> np.ndarray:
        values = np.asarray(signal, dtype=np.float64)
        return np.array([
            values.mean(),
            values.std(),
            np.mean(values * values),
            values.max(),
            values.min(),
            np.mean(np.abs(np.diff(values))) if len(values) > 1 else 0.0,
        ])

    runner._embedding = embedding
    return runner


def test_portrait_contains_real_ellipsoid_surfaces_and_window_metrics() -> None:
    runner = make_runner()
    rng = np.random.default_rng(42)
    first = rng.normal(size=350).astype(np.float32)
    second = (first * 0.85 + rng.normal(scale=0.15, size=350)).astype(np.float32)

    portrait = runner._speaker_portrait(first, second)

    assert portrait is not None
    assert portrait.warning is None
    assert len(portrait.times_seconds) >= 2
    assert set(portrait.input_surface) == {"x", "y", "z"}
    assert set(portrait.output_surface) == {"x", "y", "z"}
    assert len(portrait.input_similarity) == len(portrait.times_seconds)
    assert len(portrait.output_distance) == len(portrait.times_seconds)
    assert np.isfinite(np.asarray(portrait.input_surface["x"])).all()


def test_multi_portrait_uses_one_shared_projection() -> None:
    runner = make_runner()
    rng = np.random.default_rng(7)
    records = [
        ("a", rng.normal(size=350).astype(np.float32)),
        ("b", (rng.normal(size=350) + 0.5).astype(np.float32)),
    ]

    portrait = runner.build_multi_portrait(records)

    assert portrait.warning is None
    assert portrait.labels == ["a", "b"]
    assert len(portrait.coordinates) == 2
    assert len(portrait.centers) == 2
    assert len(portrait.surfaces) == 2
    assert len(portrait.explained_variance) == 3
    assert np.isfinite(np.asarray(portrait.centers)).all()


def test_run_emits_ordered_stage_trace_with_token_details(tmp_path) -> None:
    import torch

    runner = make_runner()
    runner.torch = torch

    class FakeModel:
        def encode(self, waveform):
            frames = max(2, waveform.shape[-1] // 8)
            return torch.arange(2 * frames, dtype=torch.long).reshape(1, 2, frames)

        def decode(self, codes):
            return torch.zeros((1, 1, codes.shape[-1] * 8), dtype=torch.float32)

    runner.model = FakeModel()
    buffer = io.BytesIO()
    samples = (np.sin(np.linspace(0, 8 * np.pi, 300)) * 0.25).astype(np.float32)
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(100)
        stream.writeframes((samples * 32767).astype("<i2").tobytes())

    events = []
    result = runner.run(buffer.getvalue(), "demo.wav", tmp_path, include_asr=False, progress_callback=events.append)

    keys = [event.key for event in result.process_trace]
    assert keys.index("encode") < keys.index("decode_mimi")
    assert all(event.status in {"complete", "warning"} for event in result.process_trace)
    encoded = next(event for event in result.process_trace if event.key == "encode")
    assert encoded.details["token_count"] == result.metrics.token_count
    assert events and events[0].status == "running"
