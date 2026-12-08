from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import ChannelConfig


def canonical_loss_mask(
    packet_count: int,
    *,
    model: str = "iid",
    loss_rate: float = 0.0,
    seed: int = 42,
    mean_burst_packets: float = 4.0,
) -> tuple[np.ndarray, dict[str, object]]:
    """Generate the M0--M4 packet mask contract used by the batch experiment.

    A packet contains two Mimi frames (160 ms at the current 80 ms frame rate).
    The returned metadata makes the target and observed PLR explicit so a burst
    process is never mistaken for an exact requested loss percentage.
    """
    if packet_count < 0:
        raise ValueError("packet_count must be non-negative")
    if not 0.0 <= loss_rate <= 1.0:
        raise ValueError("loss_rate must be in [0, 1]")
    if model not in {"iid", "gilbert_elliott"}:
        raise ValueError("model must be iid or gilbert_elliott")
    if model == "iid":
        lost = np.random.default_rng(seed).random(packet_count) < loss_rate
    elif loss_rate == 0.0:
        lost = np.zeros(packet_count, dtype=bool)
    else:
        if mean_burst_packets <= 1.0:
            raise ValueError("mean_burst_packets must exceed 1")
        bad_to_good = 1.0 / mean_burst_packets
        good_to_bad = loss_rate * bad_to_good / (1.0 - loss_rate)
        if good_to_bad > 1.0:
            raise ValueError("invalid Gilbert--Elliott transition probabilities")
        rng = np.random.default_rng(seed)
        bad = bool(rng.random() < loss_rate)
        lost = np.zeros(packet_count, dtype=bool)
        for index in range(packet_count):
            lost[index] = bad
            if bad:
                bad = not bool(rng.random() < bad_to_good)
            else:
                bad = bool(rng.random() < good_to_bad)
    metadata = {
        "model": model,
        "target_loss_rate": float(loss_rate),
        "observed_loss_rate": float(lost.mean()) if packet_count else 0.0,
        "seed": int(seed),
        "mean_burst_packets": float(mean_burst_packets) if model == "gilbert_elliott" else None,
        "packet_frames": 2,
        "packet_duration_ms": 160,
    }
    return lost.astype(bool), metadata


@dataclass(frozen=True)
class Packet:
    index: int
    payload: bytes | np.ndarray
    start_frame: int
    frame_count: int
    lost: bool = False


def loss_mask(packet_count: int, config: ChannelConfig) -> np.ndarray:
    """Generate an exactly reproducible independent or burst loss mask."""
    if packet_count <= 0 or config.loss_rate <= 0:
        return np.zeros(max(0, packet_count), dtype=bool)
    if config.loss_rate >= 1:
        return np.ones(packet_count, dtype=bool)
    rng = np.random.default_rng(config.seed)
    mask = rng.random(packet_count) < config.loss_rate
    if config.burst_length > 1:
        starts = np.flatnonzero(mask)
        for start in starts:
            mask[start:min(packet_count, start + config.burst_length)] = True
    return mask


def effective_bitrate(payload_bytes: int, packet_count: int, duration_seconds: float, *, overhead_bytes: int = 50) -> float:
    if duration_seconds <= 0:
        return 0.0
    return (payload_bytes + packet_count * overhead_bytes) * 8.0 / duration_seconds


def packetize_array(values: np.ndarray, frames_per_packet: int = 1) -> list[Packet]:
    matrix = np.asarray(values)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    frame_count = matrix.shape[-1]
    return [
        Packet(index, matrix[:, start:min(frame_count, start + frames_per_packet)].copy(), start, min(frames_per_packet, frame_count - start))
        for index, start in enumerate(range(0, frame_count, frames_per_packet))
    ]


def apply_mask(packets: list[Packet], config: ChannelConfig) -> tuple[list[Packet], np.ndarray]:
    mask = loss_mask(len(packets), config)
    return [Packet(packet.index, packet.payload, packet.start_frame, packet.frame_count, bool(mask[packet.index])) for packet in packets], mask
