"""Fase 2C · contenedor ``MIMI-LAYERED-v3`` con protección desigual del tier 1 (sin torch).

Extiende el contenedor ``MIMI-LAYERED-v2`` de 2B-Lite (slot de 160 ms = 2 frames MIMI; un paquete por slot y
franja de capas; tier 1 = capas 1-2, tier 2 = 3-4, tier 3 = 5-8; regla de prefijo por slot) añadiendo un
**bloque de redundancia diferida** dentro del paquete portador (el paquete del tier 1) y un **paquete de cierre**
explícito para la última copia/paridad.

Esquemas (§5 y §6 del plan 2C v1.2):
- ``none`` (brazo F8): sin bloque de redundancia; reproduce exactamente la recepción de 2B-Lite.
- ``repeat`` (R8/AR): el portador del slot t lleva copia de la unidad de 6 bytes del tier 1 del slot t−1.
- ``xor`` (X8/AX, secundario): el portador del slot t lleva la paridad de los bloques de tier 1 de t−1 y t−2.
- ``uniform`` (U8, control): el portador del slot t lleva **una** unidad de 6 bytes del slot t−1 elegida por un ciclo
  determinista entre las cuatro posiciones de unidad de un slot K=8 (tier 1 ×1, tier 2 ×1, tier 3 ×2), con fase
  inicial = hash del ``sample_id``.

Invariantes de diseño (fijados antes de generar audio evaluado):
- El bloque de redundancia mide siempre ``RED_BLOCK_BYTES`` (6 de cabecera + 6 de datos) en los tres esquemas
  protegidos, incluidos los casos sin dato previo (bloque marcado inválido con relleno a cero). Así R8, U8 y X8
  tienen bytes y calendario de portadores idénticos por audio.
- El campo ``unit_id`` existe en los tres esquemas (en ``repeat``/``xor`` vale siempre 0 = unidad del tier 1); es el
  «campo reservado común» exigido por §6 para igualar tamaños.
- El emisor solo usa datos ya disponibles (slots ≤ t−1). El receptor solo usa paquetes efectivamente recibidos y
  válidos (CRC), con su instante de llegada; nunca la verdad original ni información posterior al plazo.
- Plazo: espera adicional máxima de ``deadline_slots`` slots (2 = 320 ms principal; 1 = 160 ms sensibilidad).
  Llegada exactamente en el plazo se admite (lectura declarada en ``protocol.md``).
- El bloque de redundancia viaja en el mismo paquete que los datos del tier 1: perder el portador pierde ambos.

Nada de este módulo decodifica MIMI ni toca audio: opera sobre tokens (índices de 11 bits) y bytes.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from .phase2 import (
    BITS_PER_INDEX,
    FEEDBACK_BYTES,
    MIMI_FRAME_SIZE,
    MIMI_SAMPLE_RATE,
    MIMI_TOTAL_CODEBOOKS,
    STAGE_ORDER,
    ContainerError,
    pack_indices,
    packed_size_bytes,
    unpack_indices,
)
from .phase2b import (
    SLOT_FRAMES,
    SLOT_MS,
    STAGE_FOR_TIER,
    TIER_FOR_STAGE,
    TIER_LAYERS,
    burst_lengths,
    condition_mask,
    crc8,
    hole_runs,
    n_slots,
    stream_seed,
)

CONTAINER_SPEC = "MIMI-LAYERED-v3"
CONTAINER_VERSION = 3
SESSION_MAGIC = b"MLV3"

# --- unidades de redundancia ---------------------------------------------------------------------------------- #
RED_UNIT_BYTES = 6  # dos frames de tier 1 = 4 índices × 11 bits = 44 bits → 6 bytes con relleno
RED_HEADER_BYTES = 6
RED_BLOCK_BYTES = RED_HEADER_BYTES + RED_UNIT_BYTES  # 12 bytes por portador, iguales en R/U/X
RED_HEADER_STRUCT = struct.Struct(">BHBBB")  # b0, ref_slot, unit_id, data_len, crc8

SCHEME_NONE = 0
SCHEME_REPEAT = 1
SCHEME_XOR = 2
SCHEME_UNIFORM = 3
SCHEMES = {"none": SCHEME_NONE, "repeat": SCHEME_REPEAT, "xor": SCHEME_XOR, "uniform": SCHEME_UNIFORM}
SCHEME_NAMES = {v: k for k, v in SCHEMES.items()}
PROTECTED_SCHEMES = ("repeat", "uniform", "xor")

RED_FLAG_VALID = 0x1  # el bloque lleva dato utilizable
RED_FLAG_CLOSING = 0x2  # el bloque viaja en el paquete de cierre

# --- paquetes ------------------------------------------------------------------------------------------------- #
PACKET_HEADER_BYTES = 4  # b0 = version<<4 | tier<<2 | flags ; slot uint16 ; crc8(cabecera+cuerpo)
TIER_CLOSING = 0  # valor de tier reservado para el paquete de cierre
FLAG_SINGLE_FRAME = 0x1
SESSION_STRUCT = struct.Struct(">4sBBIHBBIIBBBI")
SESSION_BYTES = SESSION_STRUCT.size  # 29

# --- modelo temporal ------------------------------------------------------------------------------------------ #
DEADLINE_SLOTS_MAIN = 2  # 320 ms
DEADLINE_SLOTS_SENSITIVITY = 1  # 160 ms

WIRE_OVERHEAD = {"ipv4_udp_rtp": 40, "rohc_idealized": 4}
OPUS_FRAME_MS = 20
OPUS_FRAMES_PER_SLOT = int(SLOT_MS // OPUS_FRAME_MS)  # 8
OPUS_LBRR_MS = OPUS_FRAME_MS  # LBRR cubre el frame inmediatamente anterior


# ============================================================================================================== #
# 1. Unidades de 6 bytes y ciclo uniforme
# ============================================================================================================== #
@dataclass(frozen=True)
class UnitPos:
    """Posición de una unidad de redundancia dentro de un slot: ``unit_id`` global, tier, desplazamiento y longitud."""

    unit_id: int
    tier: int
    index_in_tier: int
    offset: int
    length: int


@lru_cache(maxsize=None)
def tier_payload_bytes(tier: int, n_frames_in_slot: int) -> int:
    first, last = TIER_LAYERS[tier]
    return packed_size_bytes((last - first + 1) * n_frames_in_slot)


@lru_cache(maxsize=None)
def unit_positions(n_frames_in_slot: int, final_k: int = 8) -> tuple[UnitPos, ...]:
    """Fragmentación en unidades de 6 bytes de todas las franjas enviadas de un slot.

    Para K=8 y un slot de 2 frames salen cuatro unidades: tier 1 (6 B), tier 2 (6 B) y tier 3 (6 + 5 B). El
    ``unit_id`` es la posición en esta lista y se mantiene estable para el ciclo uniforme.
    """
    out: list[UnitPos] = []
    uid = 0
    for tier in (1, 2, 3):
        if STAGE_FOR_TIER[tier] > final_k:
            continue
        total = tier_payload_bytes(tier, n_frames_in_slot)
        idx, offset = 0, 0
        while offset < total:
            length = min(RED_UNIT_BYTES, total - offset)
            out.append(UnitPos(uid, tier, idx, offset, length))
            uid += 1
            idx += 1
            offset += length
    return tuple(out)


def units_per_tier(n_frames_in_slot: int, final_k: int = 8) -> dict[int, int]:
    counts: dict[int, int] = {}
    for pos in unit_positions(n_frames_in_slot, final_k):
        counts[pos.tier] = counts.get(pos.tier, 0) + 1
    return counts


UNIFORM_CYCLE_LENGTH = 4  # posiciones de unidad de un slot completo K=8 (§6)


def uniform_phase(sample_id: str) -> int:
    """Fase inicial del ciclo uniforme, fijada por hash del ID del audio (determinista, sin mirar resultados)."""
    digest = hashlib.sha256(f"phase2c-uniform|{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % UNIFORM_CYCLE_LENGTH


def uniform_unit_id(sample_id: str, source_slot: int) -> int:
    """Unidad repetida para el slot fuente ``source_slot`` (ciclo determinista de longitud 4)."""
    return (uniform_phase(sample_id) + int(source_slot)) % UNIFORM_CYCLE_LENGTH


# ============================================================================================================== #
# 2. Bloque de redundancia (señalización en bytes reales)
# ============================================================================================================== #
def encode_redundancy_block(*, scheme: int, ref_slot: int, unit_id: int, data: bytes, valid: bool, closing: bool = False) -> bytes:
    """6 bytes de cabecera (versión, esquema, flags, slot fuente, unidad, longitud útil, CRC-8) + 6 bytes de datos."""
    if scheme not in SCHEME_NAMES or scheme == SCHEME_NONE:
        raise ContainerError(f"esquema de redundancia inválido {scheme}")
    if not 0 <= unit_id <= 0xFF:
        raise ContainerError("unit_id fuera de rango")
    if len(data) > RED_UNIT_BYTES:
        raise ContainerError("la unidad de redundancia excede 6 bytes")
    if not valid and data:
        raise ContainerError("un bloque inválido no transporta datos")
    if not 0 <= ref_slot <= 0xFFFF:
        raise ContainerError("ref_slot fuera de rango uint16")
    flags = (RED_FLAG_VALID if valid else 0) | (RED_FLAG_CLOSING if closing else 0)
    body = data + bytes(RED_UNIT_BYTES - len(data))  # relleno a cero, contabilizado como tráfico
    head = struct.pack(">BHBB", (CONTAINER_VERSION << 4) | (scheme << 2) | flags, ref_slot, unit_id, len(data))
    return head + bytes([crc8(head + body)]) + body


def decode_redundancy_block(blob: bytes) -> dict[str, Any]:
    if len(blob) != RED_BLOCK_BYTES:
        raise ContainerError("bloque de redundancia con longitud inesperada")
    b0, ref_slot, unit_id, data_len = struct.unpack(">BHBB", blob[:5])
    body = blob[RED_HEADER_BYTES:]
    if blob[5] != crc8(blob[:5] + body):
        raise ContainerError("CRC-8 del bloque de redundancia inválido")
    version, scheme, flags = b0 >> 4, (b0 >> 2) & 0x3, b0 & 0x3
    if version != CONTAINER_VERSION or scheme == SCHEME_NONE or scheme not in SCHEME_NAMES:
        raise ContainerError("versión o esquema de redundancia inválidos")
    if data_len > RED_UNIT_BYTES:
        raise ContainerError("data_len fuera de rango")
    valid = bool(flags & RED_FLAG_VALID)
    if not valid and data_len:
        raise ContainerError("bloque inválido con data_len no nulo")
    return {
        "scheme": scheme,
        "scheme_name": SCHEME_NAMES[scheme],
        "ref_slot": ref_slot,
        "unit_id": unit_id,
        "data_len": data_len,
        "valid": valid,
        "closing": bool(flags & RED_FLAG_CLOSING),
        "data": body[:data_len],
        "padded": body,
    }


# ============================================================================================================== #
# 3. Cabeceras de sesión y de paquete
# ============================================================================================================== #
def encode_session_header(*, n_frames: int, segment_id: int, scheme: int, final_k: int, deadline_slots: int, sample_rate: int = MIMI_SAMPLE_RATE, frame_size: int = MIMI_FRAME_SIZE, total_codebooks: int = MIMI_TOTAL_CODEBOOKS, flags: int = 0) -> bytes:
    if final_k not in STAGE_ORDER:
        raise ContainerError("final_k debe estar en (2, 4, 8)")
    if scheme not in SCHEME_NAMES:
        raise ContainerError("esquema inválido")
    body = SESSION_STRUCT.pack(SESSION_MAGIC, CONTAINER_VERSION, flags, sample_rate, frame_size, BITS_PER_INDEX, total_codebooks, n_frames, segment_id, scheme, final_k, deadline_slots, 0)[:-4]
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def decode_session_header(blob: bytes) -> dict[str, Any]:
    if len(blob) < SESSION_BYTES:
        raise ContainerError("cabecera de sesión truncada")
    magic, version, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, scheme, final_k, deadline_slots, crc = SESSION_STRUCT.unpack(blob[:SESSION_BYTES])
    if magic != SESSION_MAGIC or version != CONTAINER_VERSION:
        raise ContainerError("magic/version de sesión inválidos")
    if zlib.crc32(blob[: SESSION_BYTES - 4]) & 0xFFFFFFFF != crc:
        raise ContainerError("CRC32 de la cabecera de sesión inválido")
    if final_k not in STAGE_ORDER or scheme not in SCHEME_NAMES:
        raise ContainerError("final_k o esquema inválidos en la cabecera de sesión")
    return {
        "flags": flags,
        "sample_rate": sample_rate,
        "frame_size": frame_size,
        "bits": bits,
        "total_codebooks": total_codebooks,
        "n_frames": n_frames,
        "segment_id": segment_id,
        "scheme": scheme,
        "scheme_name": SCHEME_NAMES[scheme],
        "final_k": final_k,
        "deadline_slots": deadline_slots,
    }


def slot_frames(n_frames: int, slot: int) -> int:
    """Frames reales del slot (el último puede llevar uno solo)."""
    start = slot * SLOT_FRAMES
    if start >= n_frames:
        raise ContainerError("slot fuera del enunciado")
    return min(SLOT_FRAMES, n_frames - start)


def tier_payload(codes8: np.ndarray, tier: int, slot: int) -> bytes:
    """Payload del tier en el slot: índices a 11 bits MSB-first, orden frame-mayor, relleno a byte (igual que v2)."""
    codes = np.asarray(codes8)
    first, last = TIER_LAYERS[tier]
    start = slot * SLOT_FRAMES
    stop = min(int(codes.shape[1]), start + SLOT_FRAMES)
    block = codes[first - 1 : last, start:stop]
    if block.size == 0:
        raise ContainerError("slot vacío")
    if int(block.min()) < 0 or int(block.max()) >= (1 << BITS_PER_INDEX):
        raise ContainerError("índice fuera de la cardinalidad")
    return pack_indices(block.T.reshape(-1).tolist())


def encode_data_packet(*, tier: int, slot: int, payload: bytes, single_frame: bool, red_block: bytes = b"") -> bytes:
    if tier not in TIER_LAYERS:
        raise ContainerError(f"tier inválido {tier}")
    if red_block and tier != 1:
        raise ContainerError("la redundancia viaja solo en el paquete portador (tier 1)")
    if red_block and len(red_block) != RED_BLOCK_BYTES:
        raise ContainerError("bloque de redundancia con longitud inesperada")
    if not 0 <= slot <= 0xFFFF:
        raise ContainerError("slot fuera de rango uint16")
    flags = FLAG_SINGLE_FRAME if single_frame else 0
    head = struct.pack(">BH", (CONTAINER_VERSION << 4) | (tier << 2) | flags, slot)
    body = payload + red_block
    return head + bytes([crc8(head + body)]) + body


def encode_closing_packet(*, slot: int, red_block: bytes) -> bytes:
    """Paquete de cierre: cabecera de cierre (tier reservado 0) + un bloque de redundancia. Se contabiliza."""
    if len(red_block) != RED_BLOCK_BYTES:
        raise ContainerError("bloque de redundancia con longitud inesperada")
    head = struct.pack(">BH", (CONTAINER_VERSION << 4) | (TIER_CLOSING << 2), slot)
    return head + bytes([crc8(head + red_block)]) + red_block


def decode_packet(blob: bytes, *, n_frames: int, final_k: int) -> dict[str, Any]:
    """Descodifica un paquete v3 (datos o cierre) usando solo la cabecera y los parámetros de sesión."""
    if len(blob) < PACKET_HEADER_BYTES:
        raise ContainerError("paquete truncado")
    b0, slot = struct.unpack(">BH", blob[:3])
    body = blob[PACKET_HEADER_BYTES:]
    if blob[3] != crc8(blob[:3] + body):
        raise ContainerError("CRC-8 inválido")
    version, tier, flags = b0 >> 4, (b0 >> 2) & 0x3, b0 & 0x3
    if version != CONTAINER_VERSION:
        raise ContainerError("versión de paquete inválida")
    if tier == TIER_CLOSING:
        return {"kind": "closing", "tier": TIER_CLOSING, "slot": slot, "flags": flags, "payload": b"", "redundancy": decode_redundancy_block(body)}
    if tier not in TIER_LAYERS or STAGE_FOR_TIER[tier] > final_k:
        raise ContainerError("tier inválido o no enviado en esta etapa")
    n_in_slot = 1 if flags & FLAG_SINGLE_FRAME else SLOT_FRAMES
    if n_in_slot != slot_frames(n_frames, slot):
        raise ContainerError("flag de frames incoherente con la cabecera de sesión")
    expected = tier_payload_bytes(tier, n_in_slot)
    payload, rest = body[:expected], body[expected:]
    if len(payload) != expected or len(rest) not in (0, RED_BLOCK_BYTES):
        raise ContainerError("longitud de cuerpo incoherente")
    red = decode_redundancy_block(rest) if rest else None
    if red is not None and tier != 1:
        raise ContainerError("redundancia fuera del portador")
    return {"kind": "data", "tier": tier, "slot": slot, "flags": flags, "n_frames_in_slot": n_in_slot, "payload": payload, "redundancy": red}


def packet_codes(payload: bytes, tier: int, n_frames_in_slot: int) -> np.ndarray:
    first, last = TIER_LAYERS[tier]
    layers = last - first + 1
    values = unpack_indices(payload, layers * n_frames_in_slot)
    return np.asarray(values, dtype=np.int64).reshape(n_frames_in_slot, layers).T


# ============================================================================================================== #
# 4. Emisor
# ============================================================================================================== #
def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def _pad(data: bytes) -> bytes:
    return data + bytes(RED_UNIT_BYTES - len(data))


def redundancy_for_carrier(codes8: np.ndarray, *, carrier_slot: int, scheme: str, sample_id: str, final_k: int, total_slots: int, n_frames: int, closing: bool = False) -> bytes:
    """Bloque de redundancia que emite el portador del slot ``carrier_slot`` (o el cierre si ``closing``).

    Solo usa slots ≤ ``carrier_slot``−1: causalidad estricta. Cuando no hay dato previo utilizable (inicio, o
    unidad inexistente en un último slot de un frame) se emite un bloque inválido del mismo tamaño.
    """
    code = SCHEMES[scheme]
    if scheme == "none":
        raise ContainerError("el esquema none no emite redundancia")
    ref = carrier_slot - 1
    invalid = encode_redundancy_block(scheme=code, ref_slot=max(ref, 0), unit_id=0, data=b"", valid=False, closing=closing)
    if ref < 0:
        return invalid
    positions = {p.unit_id: p for p in unit_positions(slot_frames(n_frames, ref), final_k)}
    if scheme == "repeat":
        pos = positions.get(0)
        if pos is None or pos.tier != 1:
            return invalid
        data = tier_payload(codes8, 1, ref)[pos.offset : pos.offset + pos.length]
        return encode_redundancy_block(scheme=code, ref_slot=ref, unit_id=0, data=data, valid=True, closing=closing)
    if scheme == "uniform":
        uid = uniform_unit_id(sample_id, ref)
        pos = positions.get(uid)
        if pos is None:  # el último slot de un frame tiene menos unidades: bloque inválido, mismos bytes
            return encode_redundancy_block(scheme=code, ref_slot=ref, unit_id=uid, data=b"", valid=False, closing=closing)
        data = tier_payload(codes8, pos.tier, ref)[pos.offset : pos.offset + pos.length]
        return encode_redundancy_block(scheme=code, ref_slot=ref, unit_id=uid, data=data, valid=True, closing=closing)
    if scheme == "xor":
        if ref - 1 < 0:  # sin dos operandos no se emite paridad (lectura conservadora del inicio)
            return encode_redundancy_block(scheme=code, ref_slot=ref, unit_id=0, data=b"", valid=False, closing=closing)
        newer = tier_payload(codes8, 1, ref)
        older = tier_payload(codes8, 1, ref - 1)
        parity = _xor_bytes(_pad(newer), _pad(older))
        return encode_redundancy_block(scheme=code, ref_slot=ref, unit_id=0, data=parity[: max(len(newer), len(older))], valid=True, closing=closing)
    raise ContainerError(f"esquema desconocido {scheme}")


@dataclass
class SentStream:
    """Todo lo que el emisor pone en el canal para un audio y un brazo."""

    session: bytes
    packets: dict[tuple[int, int], bytes]  # (tier, slot) -> blob; tier 0 = paquete de cierre
    scheme: str
    final_k: int
    n_frames: int
    total_slots: int
    deadline_slots: int

    @property
    def closing(self) -> bytes | None:
        return self.packets.get((TIER_CLOSING, self.total_slots))

    def carrier_sizes(self) -> list[int]:
        return [len(self.packets[(1, s)]) for s in range(self.total_slots)]

    def schedule_ms(self) -> dict[tuple[int, int], float]:
        return {key: float(slot * SLOT_MS) for key, slot in ((k, k[1]) for k in self.packets)}


def build_stream(codes8: np.ndarray, *, final_k: int, scheme: str, sample_id: str, segment_id: int = 0, deadline_slots: int = DEADLINE_SLOTS_MAIN) -> SentStream:
    """Construye la sesión, los paquetes de datos por slot/tier y (si hay protección) el paquete de cierre."""
    codes = np.asarray(codes8)
    if codes.ndim != 2 or codes.shape[0] != MIMI_TOTAL_CODEBOOKS:
        raise ContainerError("codes8 debe ser [8, T]")
    if scheme not in SCHEMES:
        raise ContainerError(f"esquema desconocido {scheme}")
    n_frames = int(codes.shape[1])
    total = n_slots(n_frames)
    tiers = [t for t in (1, 2, 3) if STAGE_FOR_TIER[t] <= final_k]
    packets: dict[tuple[int, int], bytes] = {}
    for slot in range(total):
        n_in = slot_frames(n_frames, slot)
        for tier in tiers:
            red = b""
            if tier == 1 and scheme != "none":
                red = redundancy_for_carrier(codes, carrier_slot=slot, scheme=scheme, sample_id=sample_id, final_k=final_k, total_slots=total, n_frames=n_frames)
            packets[(tier, slot)] = encode_data_packet(tier=tier, slot=slot, payload=tier_payload(codes, tier, slot), single_frame=n_in == 1, red_block=red)
    if scheme != "none":
        red = redundancy_for_carrier(codes, carrier_slot=total, scheme=scheme, sample_id=sample_id, final_k=final_k, total_slots=total, n_frames=n_frames, closing=True)
        packets[(TIER_CLOSING, total)] = encode_closing_packet(slot=total, red_block=red)
    session = encode_session_header(n_frames=n_frames, segment_id=segment_id, scheme=SCHEMES[scheme], final_k=final_k, deadline_slots=deadline_slots)
    return SentStream(session=session, packets=packets, scheme=scheme, final_k=final_k, n_frames=n_frames, total_slots=total, deadline_slots=deadline_slots)


# ============================================================================================================== #
# 5. Canal
# ============================================================================================================== #
def extend_base_mask_with_closing(sample_id: str, condition: str, seed: int, total_slots: int) -> tuple[list[int], bool]:
    """Continuación determinista del generador de 2B-Lite a ``total_slots``+1 franjas.

    Devuelve (slots perdidos del stream base en el enunciado, ¿se pierde el paquete de cierre?). Los primeros
    ``total_slots`` bits coinciden bit a bit con las máscaras congeladas: ambos modelos de 2B-Lite consumen los
    uniformes en el mismo orden slot a slot, así que alargar el sorteo conserva el prefijo (comprobado en tests y
    en el análisis de máscaras contra ``plan/masks.jsonl``).
    """
    rng = np.random.default_rng(stream_seed(seed, sample_id, "base"))
    mask = condition_mask(condition, total_slots + 1, rng)
    return [int(i) for i in np.flatnonzero(mask[:total_slots])], bool(mask[total_slots])


def apply_loss(stream: SentStream, *, tier_lost_slots: dict[Any, Sequence[int]], closing_lost: bool = False) -> dict[tuple[int, int], bytes]:
    """Paquetes que llegan al receptor. El portador lleva datos del tier 1 y la redundancia: se pierden juntos."""
    lost = {int(t): {int(s) for s in slots} for t, slots in tier_lost_slots.items()}
    arrived: dict[tuple[int, int], bytes] = {}
    for (tier, slot), blob in stream.packets.items():
        if tier == TIER_CLOSING:
            if not closing_lost:
                arrived[(tier, slot)] = blob
        elif slot not in lost.get(tier, set()):
            arrived[(tier, slot)] = blob
    return arrived


# ============================================================================================================== #
# 6. Receptor: búfer, recuperación y desbloqueo de tiers
# ============================================================================================================== #
@dataclass(frozen=True)
class TimingModel:
    """Modelo temporal simulado: disponibilidad = índice de slot × 160 ms; plazo = + ``deadline_slots`` slots."""

    slot_ms: float = SLOT_MS
    deadline_slots: int = DEADLINE_SLOTS_MAIN

    def availability_ms(self, slot: int) -> float:
        return float(slot) * self.slot_ms

    def deadline_ms(self, slot: int) -> float:
        return float(slot + self.deadline_slots) * self.slot_ms

    def to_dict(self) -> dict[str, Any]:
        return {"slot_ms": self.slot_ms, "deadline_slots": self.deadline_slots, "deadline_ms": self.deadline_slots * self.slot_ms}


TIMING_MAIN = TimingModel(deadline_slots=DEADLINE_SLOTS_MAIN)
TIMING_SENSITIVITY = TimingModel(deadline_slots=DEADLINE_SLOTS_SENSITIVITY)


@dataclass
class SlotRecord:
    slot: int
    n_frames_in_slot: int
    tiers_received: list[int] = field(default_factory=list)
    tiers_recovered: list[int] = field(default_factory=list)
    recovery_ms: dict[int, float] = field(default_factory=dict)  # tier -> instante de disponibilidad de la copia
    k_direct: int = 0  # regla de prefijo solo con paquetes directos (equivale a 2B-Lite)
    k_deadline: int = 0  # K usado al vencer el plazo
    k_unlocked: int = 0  # K desbloqueado alguna vez (puede ser tardío)
    unlock_ms: float | None = None  # instante en que se alcanzó k_unlocked
    late: bool = False  # se recuperó, pero después del plazo: no se usa

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "n_frames_in_slot": self.n_frames_in_slot,
            "tiers_received": sorted(self.tiers_received),
            "tiers_recovered": sorted(self.tiers_recovered),
            "recovery_ms": {str(k): v for k, v in sorted(self.recovery_ms.items())},
            "k_direct": self.k_direct,
            "k_deadline": self.k_deadline,
            "k_unlocked": self.k_unlocked,
            "unlock_ms": self.unlock_ms,
            "late": self.late,
        }


@dataclass
class Reception:
    codes: np.ndarray  # [8, n_frames] con −1 donde no hay capa utilizable al vencer el plazo
    k_per_frame: list[int]
    k_per_frame_direct: list[int]
    slots: list[SlotRecord]
    invalid_packets: int
    scheme: str
    final_k: int
    timing: TimingModel

    @property
    def holes(self) -> list[tuple[int, int]]:
        return hole_runs(self.k_per_frame)

    def summary(self) -> dict[str, Any]:
        base_lost = [r.slot for r in self.slots if 1 not in r.tiers_received]
        recovered = [r for r in self.slots if 1 in r.tiers_recovered]
        in_time = [r for r in recovered if not r.late]
        holes = self.holes
        return {
            "n_slots": len(self.slots),
            "base_slots_lost": len(base_lost),
            "base_slots_recovered_in_time": len(in_time),
            "base_slots_recovered_late": len(recovered) - len(in_time),
            "base_slots_unrecovered": len(base_lost) - len(recovered),
            "hole_slots_after_protection": sum(1 for r in self.slots if r.k_deadline == 0),
            "hole_runs_frames": [list(h) for h in holes],
            "hole_run_lengths": [b - a for a, b in holes],
            "frames_in_hole": sum(b - a for a, b in holes),
            "k_unlocked_hist": {str(k): sum(1 for r in self.slots if r.k_deadline == k) for k in (0, 2, 4, 8)},
            "invalid_packets": self.invalid_packets,
        }


def _tier_prefix_k(usable: dict[int, bool], tiers: Sequence[int]) -> int:
    k = 0
    for tier in tiers:
        if not usable.get(tier, False):
            break
        k = STAGE_FOR_TIER[tier]
    return k


def receive(arrived: dict[tuple[int, int], bytes], *, session: bytes, timing: TimingModel = TIMING_MAIN, drop_invalid: bool = True) -> Reception:
    """Receptor causal: solo bytes recibidos y válidos, con su instante de llegada.

    Mantiene en búfer los tiers superiores de un slot aunque falte tier 1 y reaplica la regla de prefijo cuando la
    copia o la paridad llegan antes del plazo. La verdad original no interviene en ningún punto.
    """
    hdr = decode_session_header(session)
    n_frames, final_k = int(hdr["n_frames"]), int(hdr["final_k"])
    scheme = hdr["scheme_name"]
    total = n_slots(n_frames)
    tiers = [t for t in (1, 2, 3) if STAGE_FOR_TIER[t] <= final_k]

    invalid = 0
    # fragmentos conocidos: (tier, slot) -> {unit_id: (bytes, instante)}
    fragments: dict[tuple[int, int], dict[int, tuple[bytes, float]]] = {}
    reds: list[tuple[float, dict[str, Any]]] = []
    direct: set[tuple[int, int]] = set()

    def store_unit(tier: int, slot: int, uid_in_tier: int, data: bytes, when: float) -> None:
        slot_units = fragments.setdefault((tier, slot), {})
        prev = slot_units.get(uid_in_tier)
        if prev is None or when < prev[1]:
            slot_units[uid_in_tier] = (data, when)

    for (tier, slot), blob in sorted(arrived.items()):
        try:
            pkt = decode_packet(blob, n_frames=n_frames, final_k=final_k)
        except ContainerError:
            invalid += 1
            if drop_invalid:
                continue
            raise
        when = timing.availability_ms(pkt["slot"])
        if pkt["kind"] == "data":
            direct.add((pkt["tier"], pkt["slot"]))
            for pos in unit_positions(pkt["n_frames_in_slot"], final_k):
                if pos.tier == pkt["tier"]:
                    store_unit(pos.tier, pkt["slot"], pos.index_in_tier, pkt["payload"][pos.offset : pos.offset + pos.length], when)
        if pkt["redundancy"] is not None:
            reds.append((when, pkt["redundancy"]))

    def tier_known(tier: int, slot: int) -> tuple[bytes, float] | None:
        """Payload completo del tier en el slot y el instante en que quedó completo, o None si faltan fragmentos."""
        if slot >= total:
            return None
        n_in = slot_frames(n_frames, slot)
        positions = [p for p in unit_positions(n_in, final_k) if p.tier == tier]
        got = fragments.get((tier, slot), {})
        if len(got) < len(positions):
            return None
        data = b"".join(got[p.index_in_tier][0] for p in positions)
        return data, max(got[p.index_in_tier][1] for p in positions)

    # --- redundancia de repetición / uniforme: una pasada; XOR: relajación con encadenamiento causal --- #
    for when, red in reds:
        if not red["valid"] or red["scheme_name"] not in ("repeat", "uniform"):
            continue
        ref = int(red["ref_slot"])
        if ref >= total:
            continue
        positions = {p.unit_id: p for p in unit_positions(slot_frames(n_frames, ref), final_k)}
        pos = positions.get(int(red["unit_id"]))
        if pos is None or pos.length != len(red["data"]):
            invalid += 1
            continue
        if (pos.tier, ref) in direct:
            continue
        store_unit(pos.tier, ref, pos.index_in_tier, red["data"], when)

    xor_eqs = [(when, int(red["ref_slot"]), red["padded"]) for when, red in reds if red["valid"] and red["scheme_name"] == "xor"]
    if xor_eqs:
        for _ in range(len(xor_eqs) + 1):  # relajación: cada pasada solo usa lo ya conocido (nunca el futuro)
            changed = False
            for when, ref, parity in xor_eqs:
                if ref >= total or ref - 1 < 0:
                    continue
                a, b = tier_known(1, ref - 1), tier_known(1, ref)
                if (a is None) == (b is None):
                    continue  # dos incógnitas o ninguna: la paridad no aporta
                if b is None:
                    target, other = ref, a
                else:
                    target, other = ref - 1, b
                assert other is not None
                length = tier_payload_bytes(1, slot_frames(n_frames, target))
                data = _xor_bytes(parity, _pad(other[0]))[:length]
                available = max(when, other[1])
                got = fragments.get((1, target), {}).get(0)
                if got is None or available < got[1]:
                    store_unit(1, target, 0, data, available)
                    changed = True
            if not changed:
                break

    # --- regla de prefijo por slot con plazo --- #
    codes = -np.ones((MIMI_TOTAL_CODEBOOKS, n_frames), dtype=np.int64)
    records: list[SlotRecord] = []
    for slot in range(total):
        n_in = slot_frames(n_frames, slot)
        rec = SlotRecord(slot=slot, n_frames_in_slot=n_in)
        deadline = timing.deadline_ms(slot)
        usable_deadline: dict[int, bool] = {}
        usable_ever: dict[int, bool] = {}
        times: dict[int, float] = {}
        for tier in tiers:
            if (tier, slot) in direct:
                rec.tiers_received.append(tier)
            known = tier_known(tier, slot)
            if known is None:
                usable_deadline[tier] = usable_ever[tier] = False
                continue
            data, when = known
            times[tier] = when
            usable_ever[tier] = True
            usable_deadline[tier] = when <= deadline
            if (tier, slot) not in direct:
                rec.tiers_recovered.append(tier)
                rec.recovery_ms[tier] = when
        rec.k_direct = _tier_prefix_k({t: (t, slot) in direct for t in tiers}, tiers)
        rec.k_deadline = _tier_prefix_k(usable_deadline, tiers)
        rec.k_unlocked = _tier_prefix_k(usable_ever, tiers)
        if rec.k_unlocked:
            prefix = [t for t in tiers if STAGE_FOR_TIER[t] <= rec.k_unlocked]
            rec.unlock_ms = max(times[t] for t in prefix)
        rec.late = rec.k_unlocked > rec.k_deadline
        for tier in tiers:
            if STAGE_FOR_TIER[tier] > rec.k_deadline:
                break
            data, _ = tier_known(tier, slot)  # type: ignore[misc]
            first, last = TIER_LAYERS[tier]
            start = slot * SLOT_FRAMES
            codes[first - 1 : last, start : start + n_in] = packet_codes(data, tier, n_in)
        records.append(rec)

    k_per_frame = [0] * n_frames
    k_direct_per_frame = [0] * n_frames
    for rec in records:
        for t in range(rec.slot * SLOT_FRAMES, rec.slot * SLOT_FRAMES + rec.n_frames_in_slot):
            k_per_frame[t] = rec.k_deadline
            k_direct_per_frame[t] = rec.k_direct
    return Reception(codes=codes, k_per_frame=k_per_frame, k_per_frame_direct=k_direct_per_frame, slots=records, invalid_packets=invalid, scheme=scheme, final_k=final_k, timing=timing)


# ============================================================================================================== #
# 7. Contabilidad app / wire por brazo
# ============================================================================================================== #
@dataclass
class ProtectedAccounting:
    scheme: str
    final_k: int
    n_frames: int
    n_slots: int
    duration_seconds: float
    session_header_bytes: int
    data_packets: int
    closing_packets: int
    header_bytes: int
    payload_bytes: int
    payload_useful_bits: int
    payload_padding_bits: int
    redundancy_bytes: int
    redundancy_header_bytes: int
    redundancy_data_useful_bytes: int
    redundancy_padding_bytes: int
    feedback_messages: int
    feedback_bytes: int
    packets_lost: int
    app_bytes_received: int

    @property
    def packets_sent(self) -> int:
        return self.data_packets + self.closing_packets

    @property
    def app_bytes_sent(self) -> int:
        return self.session_header_bytes + self.header_bytes + self.payload_bytes + self.redundancy_bytes + self.feedback_bytes

    def wire_bytes_sent(self, overhead: int = WIRE_OVERHEAD["ipv4_udp_rtp"]) -> int:
        return self.app_bytes_sent + overhead * (self.packets_sent + self.feedback_messages)

    def wire_bytes_received(self, overhead: int = WIRE_OVERHEAD["ipv4_udp_rtp"]) -> int:
        return self.app_bytes_received + overhead * (self.packets_sent - self.packets_lost + self.feedback_messages)

    def to_dict(self) -> dict[str, Any]:
        dur = max(self.duration_seconds, 1e-9)
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        out.update(
            {
                "packets_sent": self.packets_sent,
                "app_bytes_sent": self.app_bytes_sent,
                "wire_bytes_sent": self.wire_bytes_sent(),
                "wire_bytes_received": self.wire_bytes_received(),
                "wire_bytes_sent_rohc": self.wire_bytes_sent(WIRE_OVERHEAD["rohc_idealized"]),
                "app_bps_sent": self.app_bytes_sent * 8 / dur,
                "wire_bps_sent": self.wire_bytes_sent() * 8 / dur,
                "wire_bps_sent_rohc": self.wire_bytes_sent(WIRE_OVERHEAD["rohc_idealized"]) * 8 / dur,
                "protection_app_bytes": self.redundancy_bytes + self.closing_packets * PACKET_HEADER_BYTES,
            }
        )
        return out


def account_stream(stream: SentStream, *, arrived: dict[tuple[int, int], bytes], duration_seconds: float, feedback_messages: int = 0) -> ProtectedAccounting:
    """Bytes enviados y recibidos del brazo: bits útiles, relleno, redundancia, cierres y cabeceras."""
    header_bytes = PACKET_HEADER_BYTES * len(stream.packets)
    payload_bytes = 0
    useful_bits = 0
    red_bytes = 0
    red_useful = 0
    closing = 0
    for (tier, slot), blob in stream.packets.items():
        if tier == TIER_CLOSING:
            closing += 1
            red_bytes += RED_BLOCK_BYTES
            red_useful += decode_redundancy_block(blob[PACKET_HEADER_BYTES:])["data_len"]
            continue
        n_in = slot_frames(stream.n_frames, slot)
        size = tier_payload_bytes(tier, n_in)
        payload_bytes += size
        first, last = TIER_LAYERS[tier]
        useful_bits += (last - first + 1) * n_in * BITS_PER_INDEX
        if len(blob) - PACKET_HEADER_BYTES - size == RED_BLOCK_BYTES:
            red_bytes += RED_BLOCK_BYTES
            red_useful += decode_redundancy_block(blob[PACKET_HEADER_BYTES + size :])["data_len"]
    app_received = len(stream.session) + sum(len(b) for b in arrived.values()) + FEEDBACK_BYTES * feedback_messages
    return ProtectedAccounting(
        scheme=stream.scheme,
        final_k=stream.final_k,
        n_frames=stream.n_frames,
        n_slots=stream.total_slots,
        duration_seconds=float(duration_seconds),
        session_header_bytes=len(stream.session),
        data_packets=len(stream.packets) - closing,
        closing_packets=closing,
        header_bytes=header_bytes,
        payload_bytes=payload_bytes,
        payload_useful_bits=useful_bits,
        payload_padding_bits=payload_bytes * 8 - useful_bits,
        redundancy_bytes=red_bytes,
        redundancy_header_bytes=RED_HEADER_BYTES * (red_bytes // RED_BLOCK_BYTES if RED_BLOCK_BYTES else 0),
        redundancy_data_useful_bytes=red_useful,
        redundancy_padding_bytes=red_bytes - RED_HEADER_BYTES * (red_bytes // RED_BLOCK_BYTES) - red_useful,
        feedback_messages=feedback_messages,
        feedback_bytes=FEEDBACK_BYTES * feedback_messages,
        packets_lost=len(stream.packets) - len(arrived),
        app_bytes_received=app_received,
    )


def arms_equal_bytes_and_schedule(a: SentStream, b: SentStream) -> dict[str, Any]:
    """Comprueba la igualdad exigida por §7 entre R8 y U8: bytes, tamaños por paquete y calendario de portadores."""
    same_keys = sorted(a.packets) == sorted(b.packets)
    sizes_a = {k: len(v) for k, v in a.packets.items()}
    sizes_b = {k: len(v) for k, v in b.packets.items()}
    return {
        "same_packet_set": same_keys,
        "same_packet_sizes": sizes_a == sizes_b,
        "same_carrier_sizes": a.carrier_sizes() == b.carrier_sizes(),
        "same_schedule_ms": a.schedule_ms() == b.schedule_ms(),
        "same_session_bytes": len(a.session) == len(b.session),
        "same_total_app_bytes": len(a.session) + sum(sizes_a.values()) == len(b.session) + sum(sizes_b.values()),
        "equal": same_keys and sizes_a == sizes_b and a.carrier_sizes() == b.carrier_sizes() and a.schedule_ms() == b.schedule_ms() and len(a.session) == len(b.session),
    }


# ============================================================================================================== #
# 8. Expectativa Opus-FEC sobre las mismas máscaras (§7)
# ============================================================================================================== #
def opus_fec_coverage(base_lost_slots: Sequence[int], total_slots: int, *, frames_per_slot: int = OPUS_FRAMES_PER_SLOT, lbrr_ms: float = OPUS_LBRR_MS) -> dict[str, Any]:
    """Cobertura *esperada* de LBRR: el primer paquete recibido tras un hueco recupera el frame de 20 ms anterior.

    Predicción condicional del plan §7 (pendiente del smoke R5): si el hueco termina en el último slot del
    enunciado no hay paquete posterior y no hay recuperación. No modela el estado del decodificador.
    """
    lost = sorted({int(s) for s in base_lost_slots})
    runs: list[tuple[int, int]] = []
    for s in lost:
        if runs and s == runs[-1][1]:
            runs[-1] = (runs[-1][0], s + 1)
        else:
            runs.append((s, s + 1))
    lost_ms = len(lost) * frames_per_slot * OPUS_FRAME_MS
    recovered_ms = 0.0
    covered_runs = 0
    for start, stop in runs:
        if stop < total_slots:  # existe paquete posterior que puede llevar LBRR
            recovered_ms += lbrr_ms
            covered_runs += 1
    return {
        "lost_slots": len(lost),
        "lost_ms": float(lost_ms),
        "gaps": len(runs),
        "gaps_with_following_packet": covered_runs,
        "gap_lengths_slots": [stop - start for start, stop in runs],
        "fec_recovered_ms": float(recovered_ms),
        "fec_recovered_fraction_of_lost_ms": float(recovered_ms / lost_ms) if lost_ms else 0.0,
        "plc_ms": float(lost_ms - recovered_ms),
    }


# ============================================================================================================== #
# 9. Diccionario del contenedor (se congela en protocol.json)
# ============================================================================================================== #
CONTAINER_SPEC_DOC: dict[str, Any] = {
    "name": CONTAINER_SPEC,
    "version": CONTAINER_VERSION,
    "base": "MIMI-LAYERED-v2 (Fase 2B-Lite): slot de 2 frames = 160 ms, un paquete por slot y franja, índices de 11 bits MSB-first en orden frame-mayor, relleno a byte",
    "tiers": {str(t): f"capas {a}-{b} (etapa K={STAGE_FOR_TIER[t]})" for t, (a, b) in TIER_LAYERS.items()},
    "session_header": f"{SESSION_BYTES} bytes big-endian: magic MLV3, version, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, scheme, final_k, deadline_slots, crc32; viaja dentro del primer paquete portador (sin paquete de transporte adicional)",
    "packet_header": f"{PACKET_HEADER_BYTES} bytes: (version<<4 | tier<<2 | flags), slot uint16, CRC-8 (poly 0x07) de cabecera+cuerpo; flag 0x1 = paquete de un frame; tier 0 = cabecera de cierre",
    "carrier": "el paquete del tier 1 del slot t es el portador: lleva su payload y, en los esquemas protegidos, un bloque de redundancia de 12 bytes; perder el portador pierde ambos",
    "redundancy_block": f"{RED_BLOCK_BYTES} bytes = cabecera de {RED_HEADER_BYTES} B [(version<<4|scheme<<2|flags), ref_slot uint16, unit_id, data_len, CRC-8] + {RED_UNIT_BYTES} B de datos con relleno a cero; flags bit0 = válido, bit1 = cierre",
    "reserved_field": "unit_id existe en repeat/xor/uniform (0 en repeat/xor) para igualar tamaños entre brazos (§6)",
    "unit": f"unidad de {RED_UNIT_BYTES} bytes; un slot K=8 de 2 frames tiene 4 unidades (tier 1 ×1 de 6 B, tier 2 ×1 de 6 B, tier 3 ×2 de 6+5 B); data_len registra la longitud real",
    "schemes": {
        "none": "F8: sin bloque de redundancia; recepción idéntica a 2B-Lite",
        "repeat": "R8/AR: copia de la unidad de tier 1 del slot t−1 en el portador de t",
        "xor": "X8/AX (secundario): paridad de los bloques de tier 1 de t−1 y t−2; recupera solo si el otro operando es conocido",
        "uniform": "U8: una unidad del slot t−1 elegida por ciclo determinista entre las 4 posiciones, fase inicial = sha256(sample_id) mod 4",
    },
    "closing_packet": "un paquete de cierre por audio protegido, en el índice de slot n_slots, con la última copia/paridad; disponible en n_slots×160 ms; su pérdida se sortea con la continuación determinista del generador base",
    "start_rule": "sin dato previo (portador 0, y portador 1 en xor) se emite un bloque válido=0 del mismo tamaño; no hay recuperación posible en esos slots",
    "reception_rule": "prefijo por slot sobre franjas utilizables antes del plazo: la franja t solo cuenta si todas las inferiores del mismo slot son utilizables; los tiers superiores se guardan en búfer aunque falte tier 1 y se reaplica el prefijo si tier 1 se recupera a tiempo; K ∈ {0, 2, 4, 8}",
    "partial_units": "si faltan fragmentos para completar el payload de una franja, no se cuenta como recuperada",
    "timing": f"disponibilidad del paquete del slot s = s×{SLOT_MS:.0f} ms; plazo = (s + deadline_slots)×{SLOT_MS:.0f} ms; principal deadline_slots={DEADLINE_SLOTS_MAIN} (320 ms), sensibilidad {DEADLINE_SLOTS_SENSITIVITY} (160 ms); llegada exactamente en el plazo se admite",
    "late_recovery": "una franja recuperada después de su plazo se registra (k_unlocked, unlock_ms) pero no se usa para decodificar",
    "application_bytes": "cabecera de sesión + cabeceras de paquete + payloads + bloques de redundancia + paquetes de cierre + feedback",
    "wire_bytes": f"application_bytes + {WIRE_OVERHEAD['ipv4_udp_rtp']} B (IPv4+UDP+RTP) por paquete (incluido el cierre) y por feedback; sensibilidad separada a {WIRE_OVERHEAD['rohc_idealized']} B",
    "not_included": ["retransmisión", "pérdida/retraso del feedback", "cifrado", "jitter", "capa de enlace", "conformidad RFC 2198/5109 (solo precedente de diseño)"],
}
