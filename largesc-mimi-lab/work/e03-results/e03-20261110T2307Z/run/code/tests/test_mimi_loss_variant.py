from types import SimpleNamespace

import numpy as np

from largesc_mimi_lab.benchmark import run_mimi_loss_variant
from largesc_mimi_lab.types import ChannelConfig


class FakeMimiRunner:
    """CPU-only stand-in proving that the MIMI path receives the channel mask."""

    config = SimpleNamespace(sample_rate=24_000, frame_duration_ms=80)

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.missing_frames: set[int] | None = None
        self.concealment: str | None = None

    def run(self, _data, _filename, _destination, **_kwargs):
        codes_path = self.output_dir / "fake-codes.npy"
        np.save(codes_path, np.arange(8 * 13, dtype=np.int64).reshape(8, 13))
        return SimpleNamespace(codes_path=codes_path, metrics=SimpleNamespace(encode_seconds=0.01))

    def decode_token_frames(self, _codes, missing_frames, concealment):
        self.missing_frames = set(missing_frames)
        self.concealment = concealment
        return np.zeros(24_000, dtype=np.float32)


def test_mimi_loss_variant_applies_independent_and_burst_masks(tmp_path):
    signal = np.zeros(24_000, dtype=np.float32)
    independent = ChannelConfig(loss_rate=0.4, burst_length=1, seed=7, concealment="zero", packet_duration_ms=80)
    burst = ChannelConfig(loss_rate=0.4, burst_length=3, seed=7, concealment="zero", packet_duration_ms=80)

    iid_runner = FakeMimiRunner(tmp_path / "iid")
    _, iid_metrics, iid_mask = run_mimi_loss_variant(iid_runner, signal, "source.wav", tmp_path / "iid", channel=independent)
    burst_runner = FakeMimiRunner(tmp_path / "burst")
    _, burst_metrics, burst_mask = run_mimi_loss_variant(burst_runner, signal, "source.wav", tmp_path / "burst", channel=burst)

    assert iid_metrics.lost_packets == int(iid_mask.sum())
    assert burst_metrics.lost_packets == int(burst_mask.sum())
    assert iid_runner.missing_frames
    assert burst_runner.missing_frames
    assert iid_runner.concealment == "zero"
    assert burst_runner.concealment == "zero"
    assert not np.array_equal(iid_mask, burst_mask)
    assert any(burst_mask[index:index + 3].all() for index in range(len(burst_mask) - 2) if burst_mask[index])
