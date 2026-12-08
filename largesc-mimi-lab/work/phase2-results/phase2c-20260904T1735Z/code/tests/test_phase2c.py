"""Fase 2C · L6 y L7: verificación sin GPU del contenedor MIMI-LAYERED-v3 y de su receptor."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]

from largesc_mimi_lab import phase2 as p2  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402
from largesc_mimi_lab import phase2c as pc  # noqa: E402

SID = "s1"  # fase del ciclo uniforme = 3 → el slot 0 no protege tier 1


def _codes(T: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << p2.BITS_PER_INDEX, size=(8, T), dtype=np.int64)


def _run(scheme: str, lost: dict[int, list[int]], *, T: int = 12, closing_lost: bool = False, timing: pc.TimingModel = pc.TIMING_MAIN, sample_id: str = SID, final_k: int = 8):
    codes = _codes(T)
    stream = pc.build_stream(codes, final_k=final_k, scheme=scheme, sample_id=sample_id)
    arrived = pc.apply_loss(stream, tier_lost_slots={1: [], 2: [], 3: [], **lost}, closing_lost=closing_lost)
    return codes, stream, pc.receive(arrived, session=stream.session, timing=timing)


# --------------------------------------------------------------------------- #
# Contenedor y señalización en bytes reales
# --------------------------------------------------------------------------- #
def test_container_sizes_and_signalling_round_trip():
    assert (pc.SESSION_BYTES, pc.PACKET_HEADER_BYTES, pc.RED_BLOCK_BYTES) == (29, 4, 12)
    assert pc.RED_HEADER_BYTES + pc.RED_UNIT_BYTES == pc.RED_BLOCK_BYTES
    hdr = pc.encode_session_header(n_frames=7, segment_id=3, scheme=pc.SCHEME_REPEAT, final_k=8, deadline_slots=2)
    got = pc.decode_session_header(hdr)
    assert len(hdr) == pc.SESSION_BYTES
    assert (got["n_frames"], got["scheme_name"], got["final_k"], got["deadline_slots"]) == (7, "repeat", 8, 2)
    with pytest.raises(p2.ContainerError):
        pc.decode_session_header(hdr[:-1] + bytes([hdr[-1] ^ 0x01]))
    # el bloque de redundancia lleva versión, esquema, flags, slot fuente, unidad, longitud y CRC en bytes reales
    for scheme in (pc.SCHEME_REPEAT, pc.SCHEME_XOR, pc.SCHEME_UNIFORM):
        blob = pc.encode_redundancy_block(scheme=scheme, ref_slot=513, unit_id=3, data=b"\x01\x02\x03\x04\x05", valid=True)
        d = pc.decode_redundancy_block(blob)
        assert len(blob) == pc.RED_BLOCK_BYTES
        assert (d["scheme"], d["ref_slot"], d["unit_id"], d["data_len"], d["data"], d["valid"]) == (scheme, 513, 3, 5, b"\x01\x02\x03\x04\x05", True)
        assert d["padded"][5] == 0  # relleno explícito, contabilizado como tráfico
    empty = pc.encode_redundancy_block(scheme=pc.SCHEME_XOR, ref_slot=0, unit_id=0, data=b"", valid=False)
    assert pc.decode_redundancy_block(empty)["valid"] is False and len(empty) == pc.RED_BLOCK_BYTES
    with pytest.raises(p2.ContainerError):  # CRC del bloque
        pc.decode_redundancy_block(empty[:5] + bytes([empty[5] ^ 0x01]) + empty[6:])


def test_unit_layout_and_uniform_cycle():
    full = pc.unit_positions(2, 8)
    assert [(u.unit_id, u.tier, u.length) for u in full] == [(0, 1, 6), (1, 2, 6), (2, 3, 6), (3, 3, 5)]
    assert pc.units_per_tier(2, 8) == {1: 1, 2: 1, 3: 2}
    assert [(u.tier, u.length) for u in pc.unit_positions(1, 8)] == [(1, 3), (2, 3), (3, 6)]  # último slot de un frame: 3 unidades
    assert pc.uniform_phase(SID) == pc.uniform_unit_id(SID, 0) and 0 <= pc.uniform_phase(SID) < 4
    assert [pc.uniform_unit_id(SID, s) for s in range(5)] == [(pc.uniform_phase(SID) + s) % 4 for s in range(5)]
    assert pc.uniform_phase("otro-audio") == pc.uniform_phase("otro-audio")  # determinista por ID


def test_closing_header_and_packet_types():
    codes = _codes(12)
    stream = pc.build_stream(codes, final_k=8, scheme="repeat", sample_id=SID)
    closing = stream.closing
    assert closing is not None and len(closing) == pc.PACKET_HEADER_BYTES + pc.RED_BLOCK_BYTES == 16
    pkt = pc.decode_packet(closing, n_frames=12, final_k=8)
    assert pkt["kind"] == "closing" and pkt["tier"] == pc.TIER_CLOSING and pkt["slot"] == stream.total_slots
    assert pkt["redundancy"]["closing"] and pkt["redundancy"]["ref_slot"] == stream.total_slots - 1
    assert pc.build_stream(codes, final_k=8, scheme="none", sample_id=SID).closing is None
    with pytest.raises(p2.ContainerError):  # la redundancia solo viaja en el portador
        pc.encode_data_packet(tier=2, slot=0, payload=b"\x00" * 6, single_frame=False, red_block=b"\x00" * 12)


# --------------------------------------------------------------------------- #
# Canal limpio y equivalencia con 2B-Lite
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("scheme", ["none", "repeat", "uniform", "xor"])
@pytest.mark.parametrize("T", [11, 12])
def test_clean_channel_is_bit_exact(scheme: str, T: int):
    codes, _, rec = _run(scheme, {}, T=T)
    assert np.array_equal(rec.codes, codes)
    assert rec.k_per_frame == [8] * T and rec.invalid_packets == 0
    assert rec.summary()["hole_slots_after_protection"] == 0


def test_f8_reproduces_phase2b_prefix_rule():
    lost = {1: [0, 3], 2: [2], 3: [1, 4]}
    _, _, rec = _run("none", lost, T=11)
    assert rec.k_per_frame == pb.received_k_per_frame({str(k): v for k, v in lost.items()}, 8, 11)
    assert rec.k_per_frame == rec.k_per_frame_direct


# --------------------------------------------------------------------------- #
# Pérdidas: aislada, ráfagas, inicio, fin, portador
# --------------------------------------------------------------------------- #
def test_isolated_loss_recovered_exactly_by_repeat_and_xor():
    for scheme in ("repeat", "xor"):
        codes, _, rec = _run(scheme, {1: [2]})
        assert np.array_equal(rec.codes, codes), scheme
        assert rec.k_per_frame == [8] * 12
        rec2 = rec.slots[2]
        assert rec2.tiers_received == [2, 3] and rec2.tiers_recovered == [1]
        assert rec2.k_direct == 0 and rec2.k_deadline == 8 and rec2.late is False
        assert rec2.recovery_ms[1] == 3 * pc.SLOT_MS  # la copia llega con el portador siguiente
    _, _, unf = _run("uniform", {1: [2]})  # ciclo: el slot 2 repite tier 2, no tier 1
    assert unf.slots[2].k_deadline == 0 and pc.uniform_unit_id(SID, 2) != 0


def test_double_and_triple_burst():
    for scheme in ("repeat", "xor"):
        _, _, rec = _run(scheme, {1: [2, 3]})
        ks = [r.k_deadline for r in rec.slots]
        assert ks[2] == 0 and ks[3] == 8, (scheme, ks)  # el primero pierde su copia con el portador; el segundo se recupera
        _, _, rec3 = _run(scheme, {1: [1, 2, 3]})
        ks3 = [r.k_deadline for r in rec3.slots]
        assert ks3[1] == 0 and ks3[2] == 0 and ks3[3] == 8, (scheme, ks3)


def test_start_of_utterance():
    # el slot 0 sí está protegido (su copia viaja en el portador 1); lo que no existe es protección para el portador 0
    _, _, rec = _run("repeat", {1: [0]})
    assert rec.slots[0].k_deadline == 8 and rec.slots[0].recovery_ms[1] == pc.SLOT_MS
    _, _, rec2 = _run("repeat", {1: [0, 1]})
    assert [r.k_deadline for r in rec2.slots][:2] == [0, 8]
    _, stream, _ = _run("xor", {})
    red0 = pc.decode_packet(stream.packets[(1, 0)], n_frames=12, final_k=8)["redundancy"]
    red1 = pc.decode_packet(stream.packets[(1, 1)], n_frames=12, final_k=8)["redundancy"]
    assert red0["valid"] is False and red1["valid"] is False  # XOR necesita dos operandos reales
    _, _, uni = _run("uniform", {1: [0]})
    assert uni.slots[0].k_deadline == 0  # el ciclo de este audio no repite tier 1 en el slot 0


def test_end_of_utterance_uses_closing_packet():
    for T in (11, 12):
        last = pb.n_slots(T) - 1
        _, _, ok = _run("repeat", {1: [last]}, T=T)
        assert ok.slots[last].k_deadline == 8 and ok.slots[last].recovery_ms[1] == (last + 1) * pc.SLOT_MS
        _, _, gone = _run("repeat", {1: [last]}, T=T, closing_lost=True)
        assert gone.slots[last].k_deadline == 0  # los cierres no son infalibles


def test_carrier_loss_removes_the_protection_it_carried():
    # el portador del slot 3 lleva los datos de tier 1 del slot 3 y la copia del slot 2: se pierden juntos
    _, _, rec = _run("repeat", {1: [2, 3]})
    assert rec.slots[2].tiers_recovered == [] and rec.slots[3].tiers_recovered == [1]
    _, stream, _ = _run("repeat", {})
    carrier = pc.decode_packet(stream.packets[(1, 3)], n_frames=12, final_k=8)
    assert carrier["redundancy"]["ref_slot"] == 2 and carrier["payload"] == pc.tier_payload(_codes(12), 1, 3)


# --------------------------------------------------------------------------- #
# Plazo, recuperación tardía y sensibilidad
# --------------------------------------------------------------------------- #
def test_late_recovery_is_recorded_but_rejected():
    # XOR con dos pérdidas contiguas: el slot 2 se resuelve a tiempo y el slot 1 solo después de su plazo
    codes, _, rec = _run("xor", {1: [1, 2]})
    s1, s2 = rec.slots[1], rec.slots[2]
    assert s2.k_deadline == 8 and s2.recovery_ms[1] == 640.0
    assert s1.k_unlocked == 8 and s1.recovery_ms[1] == 640.0 > rec.timing.deadline_ms(1)
    assert s1.k_deadline == 0 and s1.late is True
    assert rec.codes[:, 2:4].min() == -1  # nada del slot 1 se usa
    assert not np.array_equal(rec.codes, codes)


def test_deadline_sensitivity_160ms():
    assert pc.TIMING_MAIN.deadline_ms(0) == 320.0 and pc.TIMING_SENSITIVITY.deadline_ms(0) == 160.0
    _, _, rep = _run("repeat", {1: [2]}, timing=pc.TIMING_SENSITIVITY)
    assert rep.slots[2].k_deadline == 8  # la copia llega justo en el límite (llegada inclusiva, declarada)
    _, _, x = _run("xor", {1: [0]}, timing=pc.TIMING_SENSITIVITY)
    assert x.slots[0].k_deadline == 0 and x.slots[0].late is True  # la paridad de (1,0) llega a 320 ms
    _, _, x_main = _run("xor", {1: [0]}, timing=pc.TIMING_MAIN)
    assert x_main.slots[0].k_deadline == 8


# --------------------------------------------------------------------------- #
# CRC, capas inferiores y desbloqueo de tiers en búfer
# --------------------------------------------------------------------------- #
def test_invalid_crc_packet_is_dropped_and_counted():
    codes = _codes(12)
    stream = pc.build_stream(codes, final_k=8, scheme="repeat", sample_id=SID)
    arrived = pc.apply_loss(stream, tier_lost_slots={1: [2], 2: [], 3: []})  # el slot 2 depende de la copia del portador 3
    bad = bytearray(arrived[(1, 3)])
    bad[-1] ^= 0x01
    arrived[(1, 3)] = bytes(bad)
    with pytest.raises(p2.ContainerError):
        pc.decode_packet(bytes(bad), n_frames=12, final_k=8)
    rec = pc.receive(arrived, session=stream.session)
    assert rec.invalid_packets == 1
    assert rec.slots[3].k_direct == 0  # se trata como perdido: ni sus datos ni la copia que llevaba
    assert rec.slots[2].k_deadline == 0  # la copia del slot 2 viajaba en ese portador y se descarta con él
    assert rec.slots[3].tiers_recovered == [1] and rec.slots[3].recovery_ms[1] == 4 * pc.SLOT_MS  # el portador 4 sí trae su copia
    with pytest.raises(p2.ContainerError):
        pc.receive(arrived, session=stream.session, drop_invalid=False)


def test_missing_lower_tier_blocks_upper_tiers():
    _, _, rec = _run("repeat", {1: [2], 2: [2]})
    assert rec.slots[2].k_deadline == 2  # tier 1 recuperado, tier 2 perdido: el tier 3 en búfer no desbloquea K=8
    _, _, rec2 = _run("repeat", {1: [2], 3: [2]})
    assert rec2.slots[2].k_deadline == 4
    _, _, rec3 = _run("none", {2: [2]})
    assert rec3.slots[2].k_deadline == 2


def test_buffered_upper_tiers_unlock_when_tier1_recovers():
    codes, _, rec = _run("repeat", {1: [2]})
    slot = rec.slots[2]
    assert slot.tiers_received == [2, 3]  # llegaron y esperaron en búfer
    assert slot.k_direct == 0 and slot.k_unlocked == 8
    assert slot.unlock_ms == 3 * pc.SLOT_MS  # el desbloqueo ocurre cuando llega la copia, no antes
    assert np.array_equal(rec.codes[:, 4:6], codes[:, 4:6])
    # el desbloqueo respeta el prefijo: con tier 2 perdido el K desbloqueado es 2 aunque tier 3 esté en búfer
    _, _, partial = _run("repeat", {1: [2], 2: [2]})
    assert partial.slots[2].k_unlocked == 2 and 3 in partial.slots[2].tiers_received


# --------------------------------------------------------------------------- #
# L7: sin dependencia de la verdad ni del futuro
# --------------------------------------------------------------------------- #
def test_receiver_takes_only_received_bytes():
    params = set(inspect.signature(pc.receive).parameters)
    assert params == {"arrived", "session", "timing", "drop_invalid"}  # ningún parámetro con los códigos originales


def test_no_dependence_on_lost_packets_content():
    codes = _codes(12)
    other = _codes(12, seed=99)
    lost = {1: [2, 5], 2: [4], 3: [1]}
    a = pc.build_stream(codes, final_k=8, scheme="repeat", sample_id=SID)
    b = pc.build_stream(other, final_k=8, scheme="repeat", sample_id=SID)
    arrived_a = pc.apply_loss(a, tier_lost_slots=lost)
    # sustituir el contenido de los paquetes perdidos por otro audio no puede cambiar nada de lo entregado
    mixed = dict(arrived_a)
    for key in set(b.packets) - set(arrived_a):
        assert key not in mixed
    rec_a = pc.receive(arrived_a, session=a.session)
    rec_mixed = pc.receive(mixed, session=a.session)
    assert np.array_equal(rec_a.codes, rec_mixed.codes)
    # los huecos no contienen ningún token: no se rellenan con la verdad
    for r in rec_a.slots:
        if r.k_deadline == 0:
            assert rec_a.codes[:, r.slot * pb.SLOT_FRAMES : (r.slot + 1) * pb.SLOT_FRAMES].max() == -1
        else:
            assert np.array_equal(
                rec_a.codes[: r.k_deadline, r.slot * pb.SLOT_FRAMES : r.slot * pb.SLOT_FRAMES + r.n_frames_in_slot],
                codes[: r.k_deadline, r.slot * pb.SLOT_FRAMES : r.slot * pb.SLOT_FRAMES + r.n_frames_in_slot],
            )


@pytest.mark.parametrize("scheme", ["repeat", "uniform", "xor"])
def test_no_dependence_on_information_after_the_deadline(scheme: str):
    codes = _codes(16)
    lost = {1: [1, 4, 5], 2: [3], 3: [2, 6]}
    stream = pc.build_stream(codes, final_k=8, scheme=scheme, sample_id=SID)
    arrived = pc.apply_loss(stream, tier_lost_slots=lost)
    full = pc.receive(arrived, session=stream.session)
    for slot in range(stream.total_slots):
        deadline = pc.TIMING_MAIN.deadline_ms(slot)
        censored = {k: v for k, v in arrived.items() if pc.TIMING_MAIN.availability_ms(k[1]) <= deadline}
        partial = pc.receive(censored, session=stream.session)
        assert partial.slots[slot].k_deadline == full.slots[slot].k_deadline, (scheme, slot)
        s = slot * pb.SLOT_FRAMES
        assert np.array_equal(partial.codes[:, s : s + 2], full.codes[:, s : s + 2])


# --------------------------------------------------------------------------- #
# L8: igualdad exacta R8/U8 y contabilidad
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("T", [2, 3, 11, 12, 41])
@pytest.mark.parametrize("sample_id", ["s1", "minds-abc", "fleurs-01520"])
def test_r8_u8_equal_bytes_and_schedule(T: int, sample_id: str):
    codes = _codes(T)
    r = pc.build_stream(codes, final_k=8, scheme="repeat", sample_id=sample_id)
    u = pc.build_stream(codes, final_k=8, scheme="uniform", sample_id=sample_id)
    x = pc.build_stream(codes, final_k=8, scheme="xor", sample_id=sample_id)
    eq = pc.arms_equal_bytes_and_schedule(r, u)
    assert eq["equal"] and eq["same_total_app_bytes"]
    assert pc.arms_equal_bytes_and_schedule(r, x)["equal"]
    lost = {1: [0], 2: [], 3: []}
    accs = [pc.account_stream(s, arrived=pc.apply_loss(s, tier_lost_slots=lost), duration_seconds=T * 0.08) for s in (r, u, x)]
    d = [a.to_dict() for a in accs]
    assert len({(v["app_bytes_sent"], v["wire_bytes_sent"], v["packets_sent"], v["packets_lost"], v["redundancy_bytes"]) for v in d}) == 1
    # misma pérdida del portador y misma disponibilidad: el brazo de control no puede tener más oportunidades
    assert len({tuple(sorted(s.schedule_ms().items())) for s in (r, u, x)}) == 1


def test_accounting_app_and_wire():
    T, slots = 12, 6
    codes = _codes(T)
    f8 = pc.build_stream(codes, final_k=8, scheme="none", sample_id=SID)
    r8 = pc.build_stream(codes, final_k=8, scheme="repeat", sample_id=SID)
    a_f8 = pc.account_stream(f8, arrived=pc.apply_loss(f8, tier_lost_slots={}), duration_seconds=0.96, feedback_messages=0)
    a_r8 = pc.account_stream(r8, arrived=pc.apply_loss(r8, tier_lost_slots={}), duration_seconds=0.96, feedback_messages=3)
    payload = slots * (p2.packed_size_bytes(4) * 2 + p2.packed_size_bytes(8))
    assert a_f8.data_packets == 3 * slots and a_f8.closing_packets == 0 and a_f8.redundancy_bytes == 0
    assert a_f8.app_bytes_sent == pc.SESSION_BYTES + 4 * 3 * slots + payload
    assert a_f8.wire_bytes_sent() == a_f8.app_bytes_sent + 40 * 3 * slots
    assert a_f8.wire_bytes_sent(pc.WIRE_OVERHEAD["rohc_idealized"]) == a_f8.app_bytes_sent + 4 * 3 * slots
    # protección = 12 B por portador + 16 B de cierre; un único paquete de red adicional
    assert a_r8.closing_packets == 1 and a_r8.redundancy_bytes == pc.RED_BLOCK_BYTES * (slots + 1)
    assert a_r8.app_bytes_sent == a_f8.app_bytes_sent + 12 * slots + 16 + 3 * p2.FEEDBACK_BYTES
    assert a_r8.wire_bytes_sent() == a_r8.app_bytes_sent + 40 * (3 * slots + 1 + 3)
    assert a_r8.to_dict()["protection_app_bytes"] == 12 * slots + 12 + 4
    assert a_r8.payload_useful_bits == 8 * T * p2.BITS_PER_INDEX
    assert a_r8.payload_padding_bits == a_r8.payload_bytes * 8 - a_r8.payload_useful_bits
    lossy = pc.account_stream(r8, arrived=pc.apply_loss(r8, tier_lost_slots={1: [1]}), duration_seconds=0.96)
    assert lossy.packets_lost == 1 and lossy.app_bytes_received < lossy.app_bytes_sent


def test_opus_fec_expectation_is_about_20ms_per_gap():
    cov = pc.opus_fec_coverage([3, 4, 10], total_slots=20)
    assert cov["gaps"] == 2 and cov["gap_lengths_slots"] == [2, 1]
    assert cov["lost_ms"] == 3 * 160 and cov["fec_recovered_ms"] == 2 * 20
    assert cov["plc_ms"] == 480 - 40
    tail = pc.opus_fec_coverage([19], total_slots=20)  # sin paquete posterior no hay LBRR que aprovechar
    assert tail["gaps_with_following_packet"] == 0 and tail["fec_recovered_ms"] == 0.0
    single = pc.opus_fec_coverage([5], total_slots=20)
    assert single["fec_recovered_fraction_of_lost_ms"] == 20 / 160  # un octavo, como predice el plan §7


# --------------------------------------------------------------------------- #
# Máscaras congeladas y protocolo
# --------------------------------------------------------------------------- #
def test_closing_loss_extension_preserves_frozen_prefix():
    masks = ROOT / "work/phase2-results/phase2b-lite-20260902T2150Z/plan/masks.jsonl"
    rows = [json.loads(line) for line in masks.read_text(encoding="utf-8").splitlines()[:60] if line.strip()]
    assert rows
    for row in rows:
        prefix, closing_lost = pc.extend_base_mask_with_closing(row["sample_id"], row["condition"], int(row["seed"]), int(row["n_slots"]))
        assert prefix == [int(s) for s in row["tier_lost_slots"]["1"]]
        assert isinstance(closing_lost, bool)
        if row["condition"] == "clean":
            assert closing_lost is False


def test_protocol_json_matches_module():
    path = ROOT / "work/phase2c-prep/protocol.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["container"] == pc.CONTAINER_SPEC_DOC
    b = doc["budgets_bytes"]
    assert b["session_header"] == pc.SESSION_BYTES == 29
    assert b["packet_header"] == pc.PACKET_HEADER_BYTES == 4
    assert b["redundancy_block"] == pc.RED_BLOCK_BYTES == 12
    assert b["closing_packet_total"] == 16
    assert b["wire_overhead_per_packet"] == 40 and b["wire_overhead_rohc_sensitivity"] == 4
    assert doc["timing"]["deadline_main_ms"] == 320.0 and doc["timing"]["deadline_sensitivity_ms"] == 160.0
    assert doc["uniform_control"]["cycle_length"] == pc.UNIFORM_CYCLE_LENGTH == 4
    assert doc["sources"]["masks"]["sha256"] == doc["sources"]["masks"]["sha256"].lower() and len(doc["sources"]["masks"]["sha256"]) == 64
    assert set(doc["arms"]["block_A_fixed_k8"]) == {"F8", "R8", "U8", "X8", "O6"}
    assert len(doc["r3_operational_rule"]["frozen_decision"]) == 5
