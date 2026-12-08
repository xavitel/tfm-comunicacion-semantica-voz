"""Fase 2B-Lite · utilidades puras (sin torch): contenedor ``MIMI-LAYERED-v2`` por paquetes de 160 ms y franja de capas,
modelos de pérdida reproducibles (IID y Gilbert simple), recepción por franjas (K por frame), contabilidad
``application_bytes`` / ``wire_bytes`` y modelo de paquetización Opus bajo la misma máscara temporal.

Convenciones (fijadas antes de mirar resultados):
- Franja temporal (slot) = 2 frames MIMI = 160 ms. Cada franja de capas (tier) viaja en su propio paquete por slot:
  tier 1 = capas 1-2 (etapa K=2), tier 2 = capas 3-4 (K=4), tier 3 = capas 5-8 (K=8).
- Cabecera de sesión de 26 bytes una vez por enunciado (viaja dentro del primer paquete de la etapa K=2, sin paquete de
  transporte adicional). Cabecera de paquete de 4 bytes: versión/tier/flags, índice de slot (uint16), CRC-8.
- Índices a 11 bits MSB-first, orden frame-mayor, relleno a byte por paquete.
- Feedback: mensajes de 16 bytes de ``MIMI-LAYERED-v1`` (accept/request), uno por etapa; en 2B-Lite el feedback es
  perfecto (nunca se pierde).
- ``application_bytes`` = cabecera de sesión + cabeceras de paquete + payload + feedback. ``wire_bytes`` =
  application + 40 bytes (IPv4 20 + UDP 8 + RTP 12, sin extensiones, sin seguridad ni capa de enlace) por paquete y
  por mensaje de feedback. ROHC (4 bytes) solo como sensibilidad idealizada.
- Regla de recepción por prefijo: en un slot, la franja t solo es utilizable si todas las franjas inferiores del mismo
  slot llegaron; K del frame = mayor etapa cuyo prefijo completo llegó; 0 = ninguna capa (hueco).
- Opus: la máscara del tier 1 (stream ``base``) se aplica a Opus sobre los mismos 160 ms (8 frames de 20 ms). Como un
  paquete Opus admite como máximo 120 ms, un slot de 160 ms son dos paquetes de 80 ms que se pierden juntos.
"""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

from .phase2 import (
    BITS_PER_INDEX,
    FEEDBACK_ACCEPT,
    FEEDBACK_BYTES,
    FEEDBACK_REQUEST,
    MIMI_FRAME_SIZE,
    MIMI_SAMPLE_RATE,
    MIMI_TOTAL_CODEBOOKS,
    STAGE_LAYERS,
    STAGE_ORDER,
    ContainerError,
    encode_feedback,
    pack_indices,
    unpack_indices,
)

CONTAINER_SPEC = "MIMI-LAYERED-v2"
SESSION_MAGIC = b"MLV2"
CONTAINER_VERSION = 2
SLOT_FRAMES = 2
SLOT_MS = SLOT_FRAMES * MIMI_FRAME_SIZE * 1000 / MIMI_SAMPLE_RATE  # 160 ms
TIER_LAYERS = {1: (1, 2), 2: (3, 4), 3: (5, 8)}
TIER_FOR_STAGE = {2: 1, 4: 2, 8: 3}
STAGE_FOR_TIER = {1: 2, 2: 4, 3: 8}
SESSION_STRUCT = struct.Struct(">4sBBIHBBIII")  # magic, version, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, crc32
SESSION_BYTES = SESSION_STRUCT.size
PACKET_HEADER_BYTES = 4  # b0 = version<<4 | tier<<2 | flags ; slot uint16 ; crc8
FLAG_SINGLE_FRAME = 0x1
WIRE_OVERHEAD = {"ipv4_udp_rtp": 40, "rohc_idealized": 4}
OPUS_FRAME_MS = 20
OPUS_FRAMES_PER_SLOT = int(SLOT_MS // OPUS_FRAME_MS)  # 8
OPUS_MAX_PACKET_MS = 120
OPUS_PACKETS_PER_SLOT = 2  # 160 ms > 120 ms máximo → dos paquetes de 80 ms por slot
LOSS_CONDITIONS: dict[str, dict[str, Any]] = {
    "clean": {"model": "none", "loss": 0.0},
    "iid05": {"model": "iid", "loss": 0.05},
    "iid10": {"model": "iid", "loss": 0.10},
    "ge05": {"model": "gilbert", "loss": 0.05, "mean_burst_slots": 2.0},
    "ge10": {"model": "gilbert", "loss": 0.10, "mean_burst_slots": 2.0},
}
MASK_STREAMS = {1: "base", 2: "tier2", 3: "tier3"}

CONTAINER_SPEC_DOC = {
    "name": CONTAINER_SPEC,
    "version": CONTAINER_VERSION,
    "slot": f"{SLOT_FRAMES} frames MIMI = {SLOT_MS:.0f} ms; un paquete por slot y franja de capas",
    "tiers": {str(t): f"capas {a}-{b} (etapa K={STAGE_FOR_TIER[t]})" for t, (a, b) in TIER_LAYERS.items()},
    "session_header": f"{SESSION_BYTES} bytes big-endian: magic MLV2, version, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, crc32; viaja en el primer paquete de la etapa K=2",
    "packet_header": f"{PACKET_HEADER_BYTES} bytes: (version<<4 | tier<<2 | flags), slot uint16, CRC-8 (poly 0x07) de cabecera+payload; flag 0x1 = paquete de un solo frame (último slot impar)",
    "payload": "índices a 11 bits MSB-first, orden frame-mayor (frame t: capas first..last), relleno a byte por paquete",
    "feedback": f"mensajes MLF1 de {FEEDBACK_BYTES} bytes (accept/request), uno por etapa; perfecto en 2B-Lite",
    "application_bytes": "cabecera de sesión + cabeceras de paquete + payload + feedback",
    "wire_bytes": "application_bytes + 40 bytes (IPv4+UDP+RTP sin extensiones) por paquete y por feedback; ROHC 4 bytes solo como sensibilidad idealizada",
    "reception_rule": "prefijo por slot: la franja t solo es utilizable si llegaron todas las inferiores del mismo slot; K del frame = mayor etapa con prefijo completo; 0 = hueco",
    "concealment": "frames con K=0: repetir el último latente mixto recibido; si no existe (pérdida al inicio), latente de silencio codificado (decisión de 2B-0)",
    "opus_packetization": f"misma máscara temporal (stream base) sobre {OPUS_FRAMES_PER_SLOT} frames de {OPUS_FRAME_MS} ms; {OPUS_PACKETS_PER_SLOT} paquetes de 80 ms por slot que se pierden juntos; PLC nativo de libopus; sin FEC en banda",
    "not_included": ["FEC", "retransmisión", "pérdida/retraso del feedback", "cifrado", "jitter", "capa de enlace"],
}


# --------------------------------------------------------------------------- #
# 1. Contenedor v2
# --------------------------------------------------------------------------- #
def crc8(data: bytes, poly: int = 0x07, init: int = 0) -> int:
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def n_slots(n_frames: int, slot_frames: int = SLOT_FRAMES) -> int:
    return int(math.ceil(n_frames / slot_frames))


def encode_session_header(*, n_frames: int, segment_id: int, sample_rate: int = MIMI_SAMPLE_RATE, frame_size: int = MIMI_FRAME_SIZE, total_codebooks: int = MIMI_TOTAL_CODEBOOKS, flags: int = 0) -> bytes:
    body = SESSION_STRUCT.pack(SESSION_MAGIC, CONTAINER_VERSION, flags, sample_rate, frame_size, BITS_PER_INDEX, total_codebooks, n_frames, segment_id, 0)[:-4]
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def decode_session_header(blob: bytes) -> dict[str, Any]:
    if len(blob) < SESSION_BYTES:
        raise ContainerError("cabecera de sesión truncada")
    magic, version, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, crc = SESSION_STRUCT.unpack(blob[:SESSION_BYTES])
    if magic != SESSION_MAGIC or version != CONTAINER_VERSION:
        raise ContainerError("magic/version de sesión inválidos")
    if zlib.crc32(blob[: SESSION_BYTES - 4]) & 0xFFFFFFFF != crc:
        raise ContainerError("CRC32 de la cabecera de sesión inválido")
    return {"flags": flags, "sample_rate": sample_rate, "frame_size": frame_size, "bits": bits, "total_codebooks": total_codebooks, "n_frames": n_frames, "segment_id": segment_id}


def encode_packet(codes_layers: np.ndarray, *, tier: int, slot: int) -> bytes:
    codes = np.asarray(codes_layers)
    if tier not in TIER_LAYERS:
        raise ContainerError(f"tier inválido {tier}")
    first, last = TIER_LAYERS[tier]
    if codes.ndim != 2 or codes.shape[0] != last - first + 1:
        raise ContainerError(f"el tier {tier} requiere {last - first + 1} capas")
    n_frames = int(codes.shape[1])
    if n_frames not in (1, SLOT_FRAMES):
        raise ContainerError("un paquete lleva 1 o 2 frames")
    if not 0 <= slot <= 0xFFFF:
        raise ContainerError("slot fuera de rango uint16")
    if codes.min() < 0 or codes.max() >= (1 << BITS_PER_INDEX):
        raise ContainerError("índice fuera de la cardinalidad")
    flags = FLAG_SINGLE_FRAME if n_frames == 1 else 0
    payload = pack_indices(codes.T.reshape(-1).tolist())
    head = struct.pack(">BH", (CONTAINER_VERSION << 4) | (tier << 2) | flags, slot)
    return head + bytes([crc8(head + payload)]) + payload


def decode_packet(blob: bytes) -> dict[str, Any]:
    if len(blob) < PACKET_HEADER_BYTES:
        raise ContainerError("paquete truncado")
    b0, slot = struct.unpack(">BH", blob[:3])
    if blob[3] != crc8(blob[:3] + blob[4:]):
        raise ContainerError("CRC-8 inválido")
    version, tier, flags = b0 >> 4, (b0 >> 2) & 0x3, b0 & 0x3
    if version != CONTAINER_VERSION or tier not in TIER_LAYERS:
        raise ContainerError("versión o tier inválidos")
    first, last = TIER_LAYERS[tier]
    layers = last - first + 1
    n_frames = 1 if flags & FLAG_SINGLE_FRAME else SLOT_FRAMES
    values = unpack_indices(blob[4:], layers * n_frames)
    codes = np.asarray(values, dtype=np.int64).reshape(n_frames, layers).T
    return {"tier": tier, "slot": slot, "flags": flags, "n_frames": n_frames, "layer_first": first, "layer_last": last, "codes": codes}


def packetize_tier(codes8: np.ndarray, tier: int) -> list[bytes]:
    codes = np.asarray(codes8)
    if codes.ndim != 2 or codes.shape[0] != MIMI_TOTAL_CODEBOOKS:
        raise ContainerError("codes8 debe ser [8, T]")
    first, last = TIER_LAYERS[tier]
    total = n_slots(codes.shape[1])
    return [encode_packet(codes[first - 1 : last, s * SLOT_FRAMES : (s + 1) * SLOT_FRAMES], tier=tier, slot=s) for s in range(total)]


def reassemble_tier(packets: Sequence[bytes], n_frames: int, tier: int) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (códigos [L, n_frames] con −1 donde falta, máscara de frames recibidos)."""
    first, last = TIER_LAYERS[tier]
    out = -np.ones((last - first + 1, n_frames), dtype=np.int64)
    received = np.zeros(n_frames, dtype=bool)
    for blob in packets:
        pkt = decode_packet(blob)
        if pkt["tier"] != tier:
            raise ContainerError("paquete de otro tier")
        start = pkt["slot"] * SLOT_FRAMES
        stop = min(n_frames, start + pkt["n_frames"])
        out[:, start:stop] = pkt["codes"][:, : stop - start]
        received[start:stop] = True
    return out, received


# --------------------------------------------------------------------------- #
# 2. Modelos de pérdida
# --------------------------------------------------------------------------- #
def stream_seed(seed: int, sample_id: str, stream: str) -> int:
    digest = hashlib.sha256(f"{seed}|{sample_id}|{stream}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def iid_mask(n: int, loss: float, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=bool)
    if loss <= 0:
        return np.zeros(n, dtype=bool)
    return rng.random(n) < loss


def gilbert_params(mean_loss: float, mean_burst_slots: float) -> tuple[float, float]:
    """Gilbert simple (pérdida 1 en Bad, 0 en Good): r = P(B→G) = 1/ráfaga media; p = P(G→B) tal que p/(p+r) = pérdida media."""
    if not 0 < mean_loss < 1 or mean_burst_slots < 1:
        raise ValueError("parámetros de Gilbert inválidos")
    r = 1.0 / mean_burst_slots
    p = mean_loss * r / (1.0 - mean_loss)
    return p, r


def gilbert_mask(n: int, p_good_to_bad: float, p_bad_to_good: float, rng: np.random.Generator) -> np.ndarray:
    """Cadena de dos estados arrancada en su distribución estacionaria; True = slot perdido."""
    if n <= 0:
        return np.zeros(0, dtype=bool)
    pi_bad = p_good_to_bad / (p_good_to_bad + p_bad_to_good)
    bad = bool(rng.random() < pi_bad)
    mask = np.zeros(n, dtype=bool)
    for i in range(n):
        mask[i] = bad
        u = rng.random()
        bad = (u < p_good_to_bad) if not bad else not (u < p_bad_to_good)
    return mask


def condition_mask(condition: str, n: int, rng: np.random.Generator) -> np.ndarray:
    spec = LOSS_CONDITIONS[condition]
    if spec["model"] == "none":
        return np.zeros(n, dtype=bool)
    if spec["model"] == "iid":
        return iid_mask(n, spec["loss"], rng)
    if spec["model"] == "gilbert":
        p, r = gilbert_params(spec["loss"], spec["mean_burst_slots"])
        return gilbert_mask(n, p, r, rng)
    raise ValueError(condition)


def plan_masks(sample_id: str, n_frames: int, condition: str, seed: int) -> dict[str, Any]:
    """Máscaras por franja: tier 1 (stream ``base``, compartido con Opus) y tiers 2-3 con sorteos independientes."""
    total = n_slots(n_frames)
    lost: dict[str, list[int]] = {}
    realized: dict[str, float] = {}
    for tier, stream in MASK_STREAMS.items():
        rng = np.random.default_rng(stream_seed(seed, sample_id, stream))
        mask = condition_mask(condition, total, rng)
        lost[str(tier)] = [int(i) for i in np.flatnonzero(mask)]
        realized[str(tier)] = float(mask.mean()) if total else 0.0
    return {"sample_id": sample_id, "condition": condition, "seed": seed, "n_frames": n_frames, "n_slots": total, "tier_lost_slots": lost, "realized_loss": realized}


def burst_lengths(lost_slots: Sequence[int]) -> list[int]:
    out: list[int] = []
    prev = None
    for s in sorted(lost_slots):
        if prev is not None and s == prev + 1:
            out[-1] += 1
        else:
            out.append(1)
        prev = s
    return out


# --------------------------------------------------------------------------- #
# 3. Recepción
# --------------------------------------------------------------------------- #
def received_k_per_frame(tier_lost_slots: dict[str, Sequence[int]] | dict[int, Sequence[int]], final_k: int, n_frames: int) -> list[int]:
    """K disponible por frame con la regla de prefijo por slot; 0 = hueco."""
    if final_k not in STAGE_ORDER:
        raise ValueError("final_k debe estar en (2, 4, 8)")
    lost = {int(t): set(int(s) for s in slots) for t, slots in tier_lost_slots.items()}
    tiers_sent = [t for t in (1, 2, 3) if STAGE_FOR_TIER[t] <= final_k]
    out = [0] * n_frames
    for slot in range(n_slots(n_frames)):
        k = 0
        for tier in tiers_sent:
            if slot in lost.get(tier, set()):
                break
            k = STAGE_FOR_TIER[tier]
        for t in range(slot * SLOT_FRAMES, min(n_frames, (slot + 1) * SLOT_FRAMES)):
            out[t] = k
    return out


def hole_runs(k_per_frame: Sequence[int]) -> list[tuple[int, int]]:
    """Tramos [inicio, fin) con K=0."""
    runs: list[tuple[int, int]] = []
    start = None
    for t, k in enumerate(list(k_per_frame) + [1]):
        if k == 0 and start is None:
            start = t
        elif k != 0 and start is not None:
            runs.append((start, t))
            start = None
    return runs


def opus_lost_frames(base_lost_slots: Sequence[int], n_opus_frames: int, frames_per_slot: int = OPUS_FRAMES_PER_SLOT) -> np.ndarray:
    mask = np.zeros(n_opus_frames, dtype=bool)
    for s in base_lost_slots:
        mask[int(s) * frames_per_slot : (int(s) + 1) * frames_per_slot] = True
    return mask


# --------------------------------------------------------------------------- #
# 4. Contabilidad
# --------------------------------------------------------------------------- #
@dataclass
class LossyAccounting:
    final_k: int
    n_frames: int
    n_slots: int
    duration_seconds: float
    stages: list[dict[str, Any]] = field(default_factory=list)
    session_header_bytes: int = SESSION_BYTES
    feedback_messages: int = 0
    feedback_bytes: int = 0

    @property
    def packets_sent(self) -> int:
        return sum(s["packets_sent"] for s in self.stages)

    @property
    def packets_lost(self) -> int:
        return sum(s["packets_lost"] for s in self.stages)

    @property
    def raw_token_bits_sent(self) -> int:
        return sum(s["raw_token_bits"] for s in self.stages)

    @property
    def app_bytes_sent(self) -> int:
        return self.session_header_bytes + sum(s["payload_bytes"] + s["header_bytes"] for s in self.stages) + self.feedback_bytes

    @property
    def app_bytes_received(self) -> int:
        return self.session_header_bytes + sum(s["payload_bytes_received"] + s["header_bytes_received"] for s in self.stages) + self.feedback_bytes

    def wire_bytes_sent(self, overhead: int = WIRE_OVERHEAD["ipv4_udp_rtp"]) -> int:
        return self.app_bytes_sent + overhead * (self.packets_sent + self.feedback_messages)

    def wire_bytes_received(self, overhead: int = WIRE_OVERHEAD["ipv4_udp_rtp"]) -> int:
        return self.app_bytes_received + overhead * (self.packets_sent - self.packets_lost + self.feedback_messages)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        dur = max(self.duration_seconds, 1e-9)
        d.update(
            {
                "messages": len(self.stages),
                "packets_sent": self.packets_sent,
                "packets_lost": self.packets_lost,
                "raw_token_bits_sent": self.raw_token_bits_sent,
                "app_bytes_sent": self.app_bytes_sent,
                "app_bytes_received": self.app_bytes_received,
                "wire_bytes_sent": self.wire_bytes_sent(),
                "wire_bytes_received": self.wire_bytes_received(),
                "wire_bytes_sent_rohc": self.wire_bytes_sent(WIRE_OVERHEAD["rohc_idealized"]),
                "app_bps_sent": self.app_bytes_sent * 8 / dur,
                "wire_bps_sent": self.wire_bytes_sent() * 8 / dur,
                "wire_bps_sent_rohc": self.wire_bytes_sent(WIRE_OVERHEAD["rohc_idealized"]) * 8 / dur,
                "raw_token_bps": self.raw_token_bits_sent / dur,
            }
        )
        return d


def account_transmission(codes8: np.ndarray, final_k: int, tier_lost_slots: dict[str, Sequence[int]] | dict[int, Sequence[int]], *, duration_seconds: float, segment_id: int, explicit_accept: bool = True, verify: bool = True) -> tuple[LossyAccounting, list[int]]:
    """Etapas K=2 → … → final_k con paquetes reales por slot y franja; sin retransmisión; feedback perfecto."""
    codes = np.asarray(codes8)
    T = int(codes.shape[1])
    lost = {int(t): set(int(s) for s in slots) for t, slots in tier_lost_slots.items()}
    acc = LossyAccounting(final_k=final_k, n_frames=T, n_slots=n_slots(T), duration_seconds=float(duration_seconds))
    for stage in STAGE_ORDER:
        tier = TIER_FOR_STAGE[stage]
        first, last = STAGE_LAYERS[stage]
        packets = packetize_tier(codes, tier)
        lost_here = [i for i in range(len(packets)) if i in lost.get(tier, set())]
        received_blobs = [p for i, p in enumerate(packets) if i not in lost.get(tier, set())]
        if verify:
            got, mask = reassemble_tier(received_blobs, T, tier)
            if not np.array_equal(got[:, mask], codes[first - 1 : last, mask]):
                raise ContainerError("round-trip fallido en paquetes recibidos")
        acc.stages.append(
            {
                "stage_k": stage,
                "tier": tier,
                "packets_sent": len(packets),
                "packets_lost": len(lost_here),
                "payload_bytes": sum(len(p) - PACKET_HEADER_BYTES for p in packets),
                "header_bytes": PACKET_HEADER_BYTES * len(packets),
                "payload_bytes_received": sum(len(p) - PACKET_HEADER_BYTES for p in received_blobs),
                "header_bytes_received": PACKET_HEADER_BYTES * len(received_blobs),
                "raw_token_bits": (last - first + 1) * T * BITS_PER_INDEX,
            }
        )
        if stage == final_k:
            if explicit_accept:
                acc.feedback_messages += 1
                acc.feedback_bytes += len(encode_feedback(FEEDBACK_ACCEPT, segment_id, first, last))
            break
        nxt = STAGE_ORDER[STAGE_ORDER.index(stage) + 1]
        nf, nl = STAGE_LAYERS[nxt]
        acc.feedback_messages += 1
        acc.feedback_bytes += len(encode_feedback(FEEDBACK_REQUEST, segment_id, nf, nl))
    return acc, received_k_per_frame(tier_lost_slots, final_k, T)


def account_fixed(codes8: np.ndarray, k: int, tier_lost_slots: dict[str, Sequence[int]] | dict[int, Sequence[int]], *, duration_seconds: float, segment_id: int) -> tuple[LossyAccounting, list[int]]:
    """Política fija: mismas franjas y paquetes que la adaptativa con final_k=k, pero sin feedback."""
    acc, kpf = account_transmission(codes8, k, tier_lost_slots, duration_seconds=duration_seconds, segment_id=segment_id, explicit_accept=False, verify=True)
    acc.feedback_messages = 0
    acc.feedback_bytes = 0
    return acc, kpf


def account_opus(packet_sizes: Sequence[int], base_lost_slots: Sequence[int], *, duration_seconds: float, frames_per_slot: int = OPUS_FRAMES_PER_SLOT, packets_per_slot: int = OPUS_PACKETS_PER_SLOT, overhead: int = WIRE_OVERHEAD["ipv4_udp_rtp"]) -> dict[str, Any]:
    """Contabilidad Opus bajo la máscara base: frames de 20 ms agrupados en slots de 160 ms (dos paquetes de 80 ms)."""
    sizes = [int(v) for v in packet_sizes]
    n_frames = len(sizes)
    total_slots = int(math.ceil(n_frames / frames_per_slot))
    lost = set(int(s) for s in base_lost_slots)
    frames_per_packet = frames_per_slot // packets_per_slot
    n_packets = int(math.ceil(n_frames / frames_per_packet))
    lost_frames = opus_lost_frames(sorted(lost), n_frames, frames_per_slot)
    packets_lost = sum(1 for p in range(n_packets) if lost_frames[p * frames_per_packet])
    app_sent = sum(sizes)
    app_received = sum(size for size, lost_flag in zip(sizes, lost_frames) if not lost_flag)
    dur = max(duration_seconds, 1e-9)
    return {
        "n_frames_20ms": n_frames,
        "n_slots": total_slots,
        "packets_sent": n_packets,
        "packets_lost": packets_lost,
        "frames_lost": int(lost_frames.sum()),
        "app_bytes_sent": app_sent,
        "app_bytes_received": app_received,
        "wire_bytes_sent": app_sent + overhead * n_packets,
        "wire_bytes_received": app_received + overhead * (n_packets - packets_lost),
        "wire_bytes_sent_rohc": app_sent + WIRE_OVERHEAD["rohc_idealized"] * n_packets,
        "app_bps_sent": app_sent * 8 / dur,
        "wire_bps_sent": (app_sent + overhead * n_packets) * 8 / dur,
        "wire_bps_sent_rohc": (app_sent + WIRE_OVERHEAD["rohc_idealized"] * n_packets) * 8 / dur,
        "note": "payload = bytes de cada frame Opus de 20 ms tal como los produce el codificador CBR (incluye su TOC); no se añade la cabecera de multi-frame RTP (1-2 bytes por paquete)",
    }
