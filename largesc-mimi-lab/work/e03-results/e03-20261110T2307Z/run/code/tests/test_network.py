from __future__ import annotations

import numpy as np

from largesc_mimi_lab.network import effective_bitrate, loss_mask, packetize_array
from largesc_mimi_lab.opus import OpusCodec, run_opus_variant
from largesc_mimi_lab.types import ChannelConfig
from largesc_mimi_lab.vad import detect_voice, metric_applicability


def test_loss_mask_is_reproducible_and_bursting() -> None:
    config = ChannelConfig(loss_rate=0.2, burst_length=3, seed=7)
    first = loss_mask(30, config)
    second = loss_mask(30, config)
    assert np.array_equal(first, second)
    assert any(first[index:index + 3].all() for index in range(len(first) - 2) if first[index])


def test_effective_bitrate_includes_packet_overhead() -> None:
    assert effective_bitrate(100, 2, 1.0, overhead_bytes=50) == 1600


def test_vad_gates_metrics_for_short_vocalization() -> None:
    signal = np.zeros(24_000, dtype=np.float32)
    signal[8_000:12_000] = 0.2
    vad = detect_voice(signal, 24_000)
    assert vad.method == "energy"
    assert metric_applicability(vad)["ecapa"] is False


def test_packetization_preserves_frame_order() -> None:
    values = np.arange(16, dtype=np.int16).reshape(2, 8)
    packets = packetize_array(values, frames_per_packet=3)
    assert [packet.start_frame for packet in packets] == [0, 3, 6]
    assert np.array_equal(np.concatenate([packet.payload for packet in packets], axis=-1), values)


def test_opus_round_trip_and_logical_80ms_loss() -> None:
    signal = (0.15 * np.sin(np.linspace(0, 20 * np.pi, 24_000, dtype=np.float32))).astype(np.float32)
    decoded, metrics, packets = run_opus_variant(signal, ChannelConfig(loss_rate=0, packet_duration_ms=80), 12_000)
    assert len(decoded) == len(signal)
    assert metrics.packet_count == 13
    assert metrics.lost_packets == 0
    assert len(packets) == 50
    assert metrics.bitrate_effective_bps > metrics.bitrate_payload_bps
