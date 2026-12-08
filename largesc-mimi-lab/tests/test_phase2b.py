from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from largesc_mimi_lab import phase2 as p2  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402


def _codes(T: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2048, size=(8, T), dtype=np.int64)


def test_packet_round_trip_and_sizes():
    codes = _codes(7)
    for tier, layers in ((1, 2), (2, 2), (3, 4)):
        packets = pb.packetize_tier(codes, tier)
        assert len(packets) == 4  # 7 frames → 4 slots (último con 1 frame)
        got, mask = pb.reassemble_tier(packets, 7, tier)
        first, last = pb.TIER_LAYERS[tier]
        assert mask.all() and np.array_equal(got, codes[first - 1 : last])
        full = p2.packed_size_bytes(layers * 2)
        assert len(packets[0]) == pb.PACKET_HEADER_BYTES + full
        assert len(packets[-1]) == pb.PACKET_HEADER_BYTES + p2.packed_size_bytes(layers)
        assert pb.decode_packet(packets[-1])["flags"] & pb.FLAG_SINGLE_FRAME
    header = pb.encode_session_header(n_frames=7, segment_id=3)
    assert len(header) == pb.SESSION_BYTES == 26
    assert pb.decode_session_header(header)["n_frames"] == 7


def test_packet_crc_detects_corruption():
    packets = pb.packetize_tier(_codes(4), 1)
    bad = bytearray(packets[0])
    bad[-1] ^= 0x01
    with pytest.raises(p2.ContainerError):
        pb.decode_packet(bytes(bad))
    with pytest.raises(p2.ContainerError):
        pb.encode_packet(np.array([[2048, 0], [0, 0]]), tier=1, slot=0)


def test_masks_reproducible_and_rates():
    a = pb.plan_masks("s1", 4000, "iid10", 1)
    b = pb.plan_masks("s1", 4000, "iid10", 1)
    assert a == b
    assert a["tier_lost_slots"]["1"] != pb.plan_masks("s1", 4000, "iid10", 2)["tier_lost_slots"]["1"]
    assert a["tier_lost_slots"]["1"] != a["tier_lost_slots"]["2"]  # streams independientes
    for tier in ("1", "2", "3"):
        assert abs(a["realized_loss"][tier] - 0.10) < 0.02
    g = pb.plan_masks("s1", 40000, "ge10", 1)
    assert abs(g["realized_loss"]["1"] - 0.10) < 0.01
    bursts = pb.burst_lengths(g["tier_lost_slots"]["1"])
    assert abs(np.mean(bursts) - 2.0) < 0.15
    clean = pb.plan_masks("s1", 100, "clean", 1)
    assert clean["tier_lost_slots"] == {"1": [], "2": [], "3": []}
    p, r = pb.gilbert_params(0.10, 2.0)
    assert r == 0.5 and abs(p / (p + r) - 0.10) < 1e-12


def test_received_k_prefix_rule_and_holes():
    lost = {"1": [0], "2": [2], "3": [3]}
    k = pb.received_k_per_frame(lost, 8, 9)
    # slot0 hueco; slot1 completo; slot2 pierde tier2 → K=2 (tier3 llegó pero no es usable); slot3 pierde tier3 → K=4; slot4 (1 frame) completo
    assert k == [0, 0, 8, 8, 2, 2, 4, 4, 8]
    assert pb.received_k_per_frame(lost, 2, 9) == [0, 0, 2, 2, 2, 2, 2, 2, 2]
    assert pb.received_k_per_frame(lost, 4, 9)[4:8] == [2, 2, 4, 4]
    assert pb.hole_runs(k) == [(0, 2)]
    assert pb.hole_runs([0, 8, 0, 0]) == [(0, 1), (2, 4)]
    om = pb.opus_lost_frames([1], 20)
    assert om.sum() == 8 and om[8:16].all() and not om[:8].any()


def test_accounting_wire_and_app():
    codes = _codes(10)  # 5 slots
    lost = {"1": [1], "2": [], "3": [4]}
    acc, kpf = pb.account_transmission(codes, 8, lost, duration_seconds=0.8, segment_id=1)
    d = acc.to_dict()
    assert d["messages"] == 3 and d["packets_sent"] == 15 and d["packets_lost"] == 2
    assert acc.feedback_messages == 3 and acc.feedback_bytes == 3 * p2.FEEDBACK_BYTES
    payload = 5 * (p2.packed_size_bytes(4) * 2 + p2.packed_size_bytes(8))
    assert d["app_bytes_sent"] == pb.SESSION_BYTES + payload + 15 * pb.PACKET_HEADER_BYTES + 3 * p2.FEEDBACK_BYTES
    assert d["wire_bytes_sent"] == d["app_bytes_sent"] + 40 * (15 + 3)
    assert d["wire_bytes_sent_rohc"] == d["app_bytes_sent"] + 4 * (15 + 3)
    assert d["app_bytes_received"] < d["app_bytes_sent"]
    assert d["raw_token_bits_sent"] == 8 * 10 * 11
    assert kpf == pb.received_k_per_frame(lost, 8, 10)
    fixed, _ = pb.account_fixed(codes, 4, lost, duration_seconds=0.8, segment_id=1)
    assert fixed.feedback_messages == 0 and fixed.to_dict()["messages"] == 2
    opus = pb.account_opus([15] * 40, [1], duration_seconds=0.8)
    assert opus["packets_sent"] == 10 and opus["packets_lost"] == 2 and opus["frames_lost"] == 8
    assert opus["wire_bytes_sent"] == 600 + 400 and opus["app_bytes_received"] == 600 - 120
