"""Fase 2A · Transmisión adaptativa guiada por éxito semántico (utilidades puras).

Contenido:

1. **Estadística**: intervalos Wilson y Clopper-Pearson para proporciones, bootstrap estratificado
   por intención, McNemar exacto, test de signos, monotonicidad individual.
2. **Contenedor ``MIMI-LAYERED-v1``**: serialización real de índices de 11 bits por capas
   (codebooks) con cabecera versionada, CRC32 y mensajes de feedback; contabilidad separada de
   bits brutos de tokens, bytes de payload, cabeceras y feedback.
3. **Política incremental K=2 → 4 → 8** guiada por confianza del receptor (probabilidades del
   clasificador y señales internas de Whisper). La decisión solo ve lo que el receptor tiene en
   cada etapa; nunca la etiqueta, la referencia, el WER ni resultados de capas futuras.
4. **Baselines**: fijos, oracle diagnóstico y baseline no semántico ajustado a presupuesto
   (permutaciones deterministas del multiconjunto de K finales).
5. **Elementos críticos**: recall estricto (principal) y flexible (secundario, documentado).

Qué procede de MIMI y qué es convención experimental (contenedor): de MIMI proceden la tasa de
12,5 frames/s (frame_size 1920 a 24 kHz), la cardinalidad 2048 (11 bits) y la jerarquía residual
de 8 codebooks que permite truncar por prefijo. Todo lo demás (cabecera, orden de bits, CRC,
mensajes de solicitud/aceptación) es una convención de este experimento.

Sin torch, sin sklearn, sin red.
"""

from __future__ import annotations

import math
import struct
import unicodedata
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Hashable, Iterable, Sequence

import numpy as np

from .phase0 import edit_distance, sha256_bytes  # noqa: F401
from .phase1 import MINDS14_INTENTS, normalize_text

PHASE_TITLE = "Fase 2A · Prueba de transmisión adaptativa guiada por éxito semántico (canal limpio)"
PHASE_SCOPE_NOTE = (
    "Prueba task-oriented: un transmisor MIMI que decide cuántas capas enviar según la confianza del "
    "receptor ASR+clasificador en canal limpio. No es un sistema completo de comunicación semántica ni "
    "una comparación a igual bitrate de transporte con Opus."
)

# --------------------------------------------------------------------------- #
# 1. Estadística
# --------------------------------------------------------------------------- #
Z_95 = 1.959963984540054


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> dict[str, Any]:
    """Intervalo de Wilson para una proporción; no degenera en [1, 1] con 85/85."""
    if trials <= 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "k": successes, "n": trials, "method": "wilson"}
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return {"estimate": p, "ci_low": max(0.0, centre - half), "ci_high": min(1.0, centre + half), "k": int(successes), "n": int(trials), "method": "wilson"}


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


def _root(func: Callable[[float], float], low: float, high: float, iterations: int = 80) -> float:
    """Raíz de una función monótona en [low, high] por bisección (signo en ``low`` como referencia)."""
    sign_low = func(low) > 0
    for _ in range(iterations):
        mid = (low + high) / 2
        if (func(mid) > 0) == sign_low:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> dict[str, Any]:
    """Intervalo binomial exacto (Clopper-Pearson): límites p tales que P(X ≥ k | p_low) = α/2 y P(X ≤ k | p_high) = α/2."""
    if trials <= 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "k": successes, "n": trials, "method": "clopper_pearson"}
    k, n = int(successes), int(trials)
    low = 0.0 if k == 0 else _root(lambda p: (1 - _binom_cdf(k - 1, n, p)) - alpha / 2, 1e-12, 1 - 1e-12)
    high = 1.0 if k == n else _root(lambda p: _binom_cdf(k, n, p) - alpha / 2, 1e-12, 1 - 1e-12)
    return {"estimate": k / n, "ci_low": low, "ci_high": high, "k": k, "n": n, "method": "clopper_pearson"}


def stratified_bootstrap_indices(strata: Sequence[Hashable], n_boot: int, seed: int) -> np.ndarray:
    """Índices remuestreados con reemplazo **dentro de cada estrato** (p. ej. intención)."""
    rng = np.random.default_rng(seed)
    groups: dict[Hashable, list[int]] = {}
    for index, stratum in enumerate(strata):
        groups.setdefault(stratum, []).append(index)
    out = np.empty((n_boot, len(strata)), dtype=np.int64)
    for b in range(n_boot):
        position = 0
        for members in groups.values():
            members_arr = np.asarray(members)
            out[b, position : position + len(members)] = rng.choice(members_arr, size=len(members), replace=True)
            position += len(members)
    return out


def stratified_bootstrap_ci(values: Sequence[float], strata: Sequence[Hashable], *, statistic: Callable[[np.ndarray], float] = np.mean, n_boot: int = 2000, seed: int = 20260902, alpha: float = 0.05, indices: np.ndarray | None = None) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n": 0}
    idx = indices if indices is not None else stratified_bootstrap_indices(strata, n_boot, seed)
    estimates = np.array([statistic(x[row]) for row in idx])
    return {"estimate": float(statistic(x)), "ci_low": float(np.percentile(estimates, 100 * alpha / 2)), "ci_high": float(np.percentile(estimates, 100 * (1 - alpha / 2))), "n": int(x.size), "n_boot": int(idx.shape[0]), "method": "bootstrap estratificado"}


def stratified_bootstrap_macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], *, n_boot: int = 2000, seed: int = 20260902, alpha: float = 0.05) -> dict[str, Any]:
    from .phase1 import macro_f1

    n = len(y_true)
    if n == 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n": 0}
    idx = stratified_bootstrap_indices(list(y_true), n_boot, seed)
    yt, yp = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    estimates = np.array([macro_f1(yt[row], yp[row], labels) for row in idx])
    return {"estimate": macro_f1(y_true, y_pred, labels), "ci_low": float(np.percentile(estimates, 100 * alpha / 2)), "ci_high": float(np.percentile(estimates, 100 * (1 - alpha / 2))), "n": n, "n_boot": n_boot, "method": "bootstrap estratificado por intención"}


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """McNemar exacto (binomial bilateral) sobre los pares discordantes b (solo A acierta) y c (solo B)."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "discordant": 0, "p_value": 1.0, "method": "mcnemar exacto"}
    k = min(b, c)
    p = min(1.0, 2 * _binom_cdf(k, n, 0.5))
    return {"b": int(b), "c": int(c), "discordant": int(n), "p_value": float(p), "method": "mcnemar exacto (binomial bilateral)"}


def sign_test(wins: int, losses: int) -> dict[str, Any]:
    n = wins + losses
    p = 1.0 if n == 0 else min(1.0, 2 * _binom_cdf(min(wins, losses), n, 0.5))
    return {"wins": int(wins), "losses": int(losses), "ties_excluded": True, "p_value": float(p), "method": "test de signos exacto (empates excluidos)"}


def paired_comparison(a: Sequence[float], b: Sequence[float], *, strata: Sequence[Hashable] | None = None, n_boot: int = 2000, seed: int = 20260902, higher_is_better: bool = False) -> dict[str, Any]:
    """Comparación emparejada A frente a B: media de la diferencia con IC bootstrap (estratificado si se dan
    estratos), recuento de victorias/derrotas/empates y test de signos."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("Series emparejadas de distinta longitud")
    diff = x - y
    ci = stratified_bootstrap_ci(diff, strata, n_boot=n_boot, seed=seed) if strata is not None else _plain_bootstrap_ci(diff, n_boot, seed)
    better = diff > 0 if higher_is_better else diff < 0
    worse = diff < 0 if higher_is_better else diff > 0
    return {"mean_difference_a_minus_b": float(diff.mean()) if diff.size else None, "ci95": ci, "a_better": int(better.sum()), "b_better": int(worse.sum()), "ties": int((diff == 0).sum()), "sign_test": sign_test(int(better.sum()), int(worse.sum())), "n": int(diff.size)}


def _plain_bootstrap_ci(values: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    if values.size == 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n": 0}
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    estimates = values[idx].mean(axis=1)
    return {"estimate": float(values.mean()), "ci_low": float(np.percentile(estimates, 100 * alpha / 2)), "ci_high": float(np.percentile(estimates, 100 * (1 - alpha / 2))), "n": int(values.size), "n_boot": n_boot, "method": "bootstrap"}


def is_monotone_non_increasing(values: Sequence[float], tolerance: float = 0.0) -> bool:
    return all(values[i + 1] <= values[i] + tolerance for i in range(len(values) - 1))


def is_monotone_non_decreasing(values: Sequence[float], tolerance: float = 0.0) -> bool:
    return all(values[i + 1] + tolerance >= values[i] for i in range(len(values) - 1))


# --------------------------------------------------------------------------- #
# 2. Contenedor MIMI-LAYERED-v1
# --------------------------------------------------------------------------- #
CONTAINER_SPEC = "MIMI-LAYERED-v1"
CONTAINER_MAGIC = b"MLV1"
FEEDBACK_MAGIC = b"MLF1"
CONTAINER_VERSION = 1
BITS_PER_INDEX = 11
CARDINALITY = 1 << BITS_PER_INDEX
MIMI_SAMPLE_RATE = 24_000
MIMI_FRAME_SIZE = 1920
MIMI_TOTAL_CODEBOOKS = 8
#: Cabecera: magic(4) version(1) flags(1) sample_rate(4) frame_size(2) bits(1) total_codebooks(1)
#: n_frames(4) segment_id(4) layer_first(1) layer_last(1) payload_len(4) crc32(4) = 32 bytes.
HEADER_STRUCT = struct.Struct(">4sBBIHBBIIBBII")
HEADER_BYTES = HEADER_STRUCT.size
#: Feedback: magic(4) version(1) type(1: 0=accept, 1=request) segment_id(4) layer_first(1) layer_last(1) crc32(4) = 16 bytes.
FEEDBACK_STRUCT = struct.Struct(">4sBBIBBI")
FEEDBACK_BYTES = FEEDBACK_STRUCT.size
FEEDBACK_ACCEPT = 0
FEEDBACK_REQUEST = 1
#: Etapas de la política: rangos de capas (1-indexadas, inclusivas) que se transmiten en cada mensaje.
STAGE_LAYERS: dict[int, tuple[int, int]] = {2: (1, 2), 4: (3, 4), 8: (5, 8)}
STAGE_ORDER: tuple[int, ...] = (2, 4, 8)

CONTAINER_SPEC_DOC = {
    "name": CONTAINER_SPEC,
    "version": CONTAINER_VERSION,
    "from_mimi": ["frame_rate 12.5 Hz (frame_size 1920 @ 24 kHz)", "cardinalidad 2048 → 11 bits por índice", "8 codebooks residuales; el prefijo de K capas es decodificable"],
    "experimental_convention": ["cabecera de 32 bytes big-endian", "índices empaquetados a 11 bits MSB-first, orden frame-mayor (frame t: capas first..last), relleno a byte", "CRC32 (zlib) del payload", "mensajes de feedback de 16 bytes (accept/request) con CRC32", "etapas K=2 (capas 1-2), K=4 (capas 3-4), K=8 (capas 5-8): nunca se retransmiten capas anteriores"],
    "not_included": ["FEC", "pérdidas", "cifrado", "cabeceras de transporte RTP/UDP/IP"],
    "header_layout": ">4sBBIHBBIIBBII = magic, version, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, layer_first, layer_last, payload_len, crc32",
}


class ContainerError(ValueError):
    """Error de formato del contenedor."""


def packed_size_bytes(count: int, bits: int = BITS_PER_INDEX) -> int:
    return (count * bits + 7) // 8


def pack_indices(values: Iterable[int], bits: int = BITS_PER_INDEX) -> bytes:
    """Empaqueta enteros en ``bits`` bits cada uno, MSB-first, rellenando con ceros hasta byte."""
    values = [int(v) for v in values]
    limit = 1 << bits
    for value in values:
        if not 0 <= value < limit:
            raise ContainerError(f"Índice fuera de rango [0, {limit}): {value}")
    accumulator, n_bits = 0, 0
    out = bytearray()
    for value in values:
        accumulator = (accumulator << bits) | value
        n_bits += bits
        while n_bits >= 8:
            n_bits -= 8
            out.append((accumulator >> n_bits) & 0xFF)
        accumulator &= (1 << n_bits) - 1 if n_bits else 0
    if n_bits:
        out.append((accumulator << (8 - n_bits)) & 0xFF)
    return bytes(out)


def unpack_indices(data: bytes, count: int, bits: int = BITS_PER_INDEX) -> list[int]:
    expected = packed_size_bytes(count, bits)
    if len(data) != expected:
        raise ContainerError(f"Payload de {len(data)} bytes; se esperaban {expected} para {count} índices de {bits} bits")
    values: list[int] = []
    accumulator, n_bits = 0, 0
    for byte in data:
        accumulator = (accumulator << 8) | byte
        n_bits += 8
        while n_bits >= bits and len(values) < count:
            n_bits -= bits
            values.append((accumulator >> n_bits) & ((1 << bits) - 1))
            accumulator &= (1 << n_bits) - 1 if n_bits else 0
    if len(values) != count:
        raise ContainerError("Payload insuficiente")
    if n_bits and accumulator != 0:
        raise ContainerError("Bits de relleno no nulos")
    return values


def encode_segment(codes_layers: np.ndarray, *, segment_id: int, layer_first: int, sample_rate: int = MIMI_SAMPLE_RATE, frame_size: int = MIMI_FRAME_SIZE, total_codebooks: int = MIMI_TOTAL_CODEBOOKS, flags: int = 0) -> bytes:
    """Serializa las capas ``[layer_first, layer_first+L-1]`` de un enunciado: ``codes_layers`` es ``[L, T]``."""
    codes = np.asarray(codes_layers)
    if codes.ndim != 2:
        raise ContainerError("Se esperaba un array [capas, frames]")
    layers, n_frames = int(codes.shape[0]), int(codes.shape[1])
    layer_last = layer_first + layers - 1
    if not 1 <= layer_first <= layer_last <= total_codebooks:
        raise ContainerError(f"Rango de capas inválido {layer_first}..{layer_last} (total {total_codebooks})")
    payload = pack_indices(codes.T.reshape(-1).tolist())  # frame-mayor
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = HEADER_STRUCT.pack(CONTAINER_MAGIC, CONTAINER_VERSION, flags, sample_rate, frame_size, BITS_PER_INDEX, total_codebooks, n_frames, segment_id, layer_first, layer_last, len(payload), crc)
    return header + payload


def decode_segment(blob: bytes) -> dict[str, Any]:
    if len(blob) < HEADER_BYTES:
        raise ContainerError("Mensaje más corto que la cabecera")
    magic, version, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, layer_first, layer_last, payload_len, crc = HEADER_STRUCT.unpack(blob[:HEADER_BYTES])
    if magic != CONTAINER_MAGIC:
        raise ContainerError(f"Magic inesperado {magic!r}")
    if version != CONTAINER_VERSION:
        raise ContainerError(f"Versión de contenedor no soportada: {version}")
    if bits != BITS_PER_INDEX:
        raise ContainerError(f"Bits por índice no soportados: {bits}")
    payload = blob[HEADER_BYTES : HEADER_BYTES + payload_len]
    if len(payload) != payload_len:
        raise ContainerError("Payload truncado")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ContainerError("CRC32 del payload no coincide")
    layers = layer_last - layer_first + 1
    values = unpack_indices(payload, layers * n_frames)
    codes = np.asarray(values, dtype=np.int64).reshape(n_frames, layers).T.copy()
    return {"version": version, "flags": flags, "sample_rate": sample_rate, "frame_size": frame_size, "bits": bits, "total_codebooks": total_codebooks, "n_frames": n_frames, "segment_id": segment_id, "layer_first": layer_first, "layer_last": layer_last, "payload_len": payload_len, "crc32": crc, "codes": codes, "header_bytes": HEADER_BYTES, "total_bytes": HEADER_BYTES + payload_len}


def encode_feedback(message_type: int, segment_id: int, layer_first: int, layer_last: int) -> bytes:
    if message_type not in (FEEDBACK_ACCEPT, FEEDBACK_REQUEST):
        raise ContainerError("Tipo de feedback inválido")
    body = FEEDBACK_STRUCT.pack(FEEDBACK_MAGIC, CONTAINER_VERSION, message_type, segment_id, layer_first, layer_last, 0)
    crc = zlib.crc32(body[:-4]) & 0xFFFFFFFF
    return body[:-4] + struct.pack(">I", crc)


def decode_feedback(blob: bytes) -> dict[str, Any]:
    if len(blob) != FEEDBACK_BYTES:
        raise ContainerError("Longitud de feedback inválida")
    magic, version, message_type, segment_id, layer_first, layer_last, crc = FEEDBACK_STRUCT.unpack(blob)
    if magic != FEEDBACK_MAGIC or version != CONTAINER_VERSION:
        raise ContainerError("Feedback con magic o versión inesperados")
    if (zlib.crc32(blob[:-4]) & 0xFFFFFFFF) != crc:
        raise ContainerError("CRC32 del feedback no coincide")
    return {"type": message_type, "segment_id": segment_id, "layer_first": layer_first, "layer_last": layer_last}


def assemble_layers(segments: Sequence[dict[str, Any]]) -> np.ndarray:
    """Reúne mensajes decodificados (capas disjuntas y contiguas desde 1) en ``[K, T]``."""
    ordered = sorted(segments, key=lambda s: s["layer_first"])
    expected_first = 1
    parts = []
    n_frames = None
    for segment in ordered:
        if segment["layer_first"] != expected_first:
            raise ContainerError(f"Capas no contiguas: se esperaba {expected_first}, llegó {segment['layer_first']}")
        if n_frames is None:
            n_frames = segment["n_frames"]
        elif segment["n_frames"] != n_frames:
            raise ContainerError("Mensajes con distinto número de frames")
        parts.append(segment["codes"])
        expected_first = segment["layer_last"] + 1
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), dtype=np.int64)


@dataclass
class TransmissionAccounting:
    """Contabilidad de una transmisión (bits y bytes realmente producidos)."""

    final_k: int
    n_frames: int
    messages: int
    feedback_messages: int
    raw_token_bits: int
    payload_bytes: int
    header_bytes: int
    feedback_bytes: int
    duration_seconds: float

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.header_bytes + self.feedback_bytes

    @property
    def effective_bps(self) -> float:
        return self.total_bytes * 8 / max(self.duration_seconds, 1e-9)

    @property
    def raw_token_bps(self) -> float:
        return self.raw_token_bits / max(self.duration_seconds, 1e-9)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update({"total_bytes": self.total_bytes, "total_bits": self.total_bytes * 8, "effective_bps": self.effective_bps, "raw_token_bps": self.raw_token_bps, "overhead_bytes": self.header_bytes + self.feedback_bytes, "overhead_fraction": (self.header_bytes + self.feedback_bytes) / max(self.total_bytes, 1)})
        return data


def transmit_incremental(codes8: np.ndarray, final_k: int, *, segment_id: int, duration_seconds: float, explicit_accept: bool = True, verify: bool = True) -> tuple[list[bytes], list[bytes], TransmissionAccounting]:
    """Simula la secuencia K=2 → … → ``final_k`` sin retransmitir capas.

    Tras cada mensaje el receptor emite un feedback: ``request`` de la siguiente franja si continúa, o
    ``accept`` si se detiene (también al llegar a K=8, para cerrar la sesión; convención contabilizada).
    Devuelve (mensajes, feedbacks, contabilidad). Con ``verify`` se decodifica y se comprueba que los
    índices recuperados son exactamente ``codes8[:final_k]``.
    """
    codes = np.asarray(codes8)
    if codes.ndim != 2 or codes.shape[0] != MIMI_TOTAL_CODEBOOKS:
        raise ContainerError("codes8 debe ser [8, T]")
    if final_k not in STAGE_ORDER:
        raise ContainerError(f"final_k debe estar en {STAGE_ORDER}")
    messages: list[bytes] = []
    feedbacks: list[bytes] = []
    decoded: list[dict[str, Any]] = []
    raw_bits = 0
    for stage in STAGE_ORDER:
        first, last = STAGE_LAYERS[stage]
        blob = encode_segment(codes[first - 1 : last], segment_id=segment_id, layer_first=first)
        messages.append(blob)
        raw_bits += (last - first + 1) * codes.shape[1] * BITS_PER_INDEX
        if verify:
            decoded.append(decode_segment(blob))
        if stage == final_k:
            if explicit_accept:
                feedbacks.append(encode_feedback(FEEDBACK_ACCEPT, segment_id, first, last))
            break
        next_first, next_last = STAGE_LAYERS[STAGE_ORDER[STAGE_ORDER.index(stage) + 1]]
        feedbacks.append(encode_feedback(FEEDBACK_REQUEST, segment_id, next_first, next_last))
    if verify:
        assembled = assemble_layers(decoded)
        if not np.array_equal(assembled, codes[:final_k]):
            raise ContainerError("Round-trip fallido: los índices recuperados no coinciden")
    accounting = TransmissionAccounting(final_k=final_k, n_frames=int(codes.shape[1]), messages=len(messages), feedback_messages=len(feedbacks), raw_token_bits=raw_bits, payload_bytes=sum(len(m) - HEADER_BYTES for m in messages), header_bytes=HEADER_BYTES * len(messages), feedback_bytes=FEEDBACK_BYTES * len(feedbacks), duration_seconds=float(duration_seconds))
    return messages, feedbacks, accounting


def transmit_fixed(codes8: np.ndarray, k: int, *, segment_id: int, duration_seconds: float) -> TransmissionAccounting:
    """Política fija: un único mensaje con las capas 1..k y sin feedback."""
    codes = np.asarray(codes8)
    blob = encode_segment(codes[:k], segment_id=segment_id, layer_first=1)
    decoded = decode_segment(blob)
    if not np.array_equal(decoded["codes"], codes[:k]):
        raise ContainerError("Round-trip fallido en política fija")
    return TransmissionAccounting(final_k=k, n_frames=int(codes.shape[1]), messages=1, feedback_messages=0, raw_token_bits=k * codes.shape[1] * BITS_PER_INDEX, payload_bytes=len(blob) - HEADER_BYTES, header_bytes=HEADER_BYTES, feedback_bytes=0, duration_seconds=float(duration_seconds))


# --------------------------------------------------------------------------- #
# 3. Receptor y política
# --------------------------------------------------------------------------- #
FORBIDDEN_DECISION_KEYS = frozenset({"truth", "intent_truth", "reference", "reference_text", "wer", "cer", "correct", "intent_correct", "sample_id", "future", "label"})
ALLOWED_FEATURES = ("p_max", "margin", "entropy_norm", "hyp_words", "empty", "avg_logprob", "no_speech_prob", "compression_ratio", "repetition_ratio", "stage_k")


def receiver_features(probabilities: Sequence[float], hypothesis_normalized: str, asr_signals: dict[str, Any] | None = None, *, stage_k: int) -> dict[str, Any]:
    """Señales disponibles en el receptor en una etapa (sin referencia ni etiqueta)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    probs = probs / probs.sum() if probs.sum() > 0 else probs
    sorted_probs = np.sort(probs)[::-1]
    entropy = float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum()) if probs.size else 0.0
    words = hypothesis_normalized.split()
    signals = asr_signals or {}
    return {
        "stage_k": int(stage_k),
        "p_max": float(sorted_probs[0]) if probs.size else 0.0,
        "margin": float(sorted_probs[0] - sorted_probs[1]) if probs.size > 1 else float(sorted_probs[0]) if probs.size else 0.0,
        "entropy_norm": entropy / math.log(probs.size) if probs.size > 1 else 0.0,
        "hyp_words": len(words),
        "empty": not words,
        "repetition_ratio": (1 - len(set(words)) / len(words)) if words else 1.0,
        "avg_logprob": _float_or_none(signals.get("avg_logprob_mean")),
        "no_speech_prob": _float_or_none(signals.get("no_speech_prob_mean")),
        "compression_ratio": _float_or_none(signals.get("compression_ratio_mean")),
    }


def _float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class PolicyRule:
    """Regla interpretable: aceptar en la etapa K si ``feature ≥ umbral_K`` y pasa la guarda anti-alucinación.

    - ``feature``: ``p_max`` o ``margin`` (o ``neg_entropy`` = 1 − entropía normalizada).
    - ``thresholds``: por etapa intermedia (2 y 4). En K=8 siempre se acepta.
    - ``guard``: opcional; exige ``avg_logprob ≥ guard_min`` y hipótesis no vacía; si la guarda falla se escala.
    """

    name: str
    feature: str = "p_max"
    thresholds: tuple[tuple[int, float], ...] = ((2, 0.9), (4, 0.9))
    guard: str | None = None
    guard_min: float | None = None
    require_non_empty: bool = True
    version: str = "policy-v1"

    def threshold_for(self, stage_k: int) -> float | None:
        return dict(self.thresholds).get(stage_k)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "feature": self.feature, "thresholds": {str(k): v for k, v in self.thresholds}, "guard": self.guard, "guard_min": self.guard_min, "require_non_empty": self.require_non_empty, "version": self.version, "stages": list(STAGE_ORDER), "final_stage_always_accepts": True}

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "PolicyRule":
        return PolicyRule(name=data["name"], feature=data.get("feature", "p_max"), thresholds=tuple((int(k), float(v)) for k, v in sorted(data["thresholds"].items(), key=lambda kv: int(kv[0]))), guard=data.get("guard"), guard_min=data.get("guard_min"), require_non_empty=bool(data.get("require_non_empty", True)), version=data.get("version", "policy-v1"))


def feature_value(rule: PolicyRule, features: dict[str, Any]) -> float:
    if rule.feature == "neg_entropy":
        return 1.0 - float(features["entropy_norm"])
    return float(features[rule.feature])


def decide(rule: PolicyRule, features: dict[str, Any]) -> tuple[bool, str]:
    """Decisión de aceptar (True) o solicitar más capas (False). Rechaza claves prohibidas."""
    leaked = FORBIDDEN_DECISION_KEYS.intersection(features.keys())
    if leaked:
        raise ValueError(f"La política no puede ver estas claves: {sorted(leaked)}")
    stage_k = int(features["stage_k"])
    if stage_k >= STAGE_ORDER[-1]:
        return True, "final_stage"
    if rule.require_non_empty and features.get("empty"):
        return False, "empty_hypothesis"
    if rule.guard:
        value = features.get(rule.guard)
        if value is None or rule.guard_min is None or float(value) < float(rule.guard_min):
            return False, f"guard_{rule.guard}"
    threshold = rule.threshold_for(stage_k)
    if threshold is None:
        return False, "no_threshold"
    if feature_value(rule, features) >= threshold:
        return True, f"{rule.feature}>={threshold:g}"
    return False, f"{rule.feature}<{threshold:g}"


def simulate_policy(rule: PolicyRule, stage_features: dict[int, dict[str, Any]], stage_predictions: dict[int, str]) -> dict[str, Any]:
    """Recorre las etapas con lo que el receptor tiene en cada una; devuelve K final, camino y razón."""
    path: list[dict[str, Any]] = []
    for stage in STAGE_ORDER:
        features = stage_features[stage]
        accept, reason = decide(rule, features)
        path.append({"k": stage, "accept": accept, "reason": reason, "prediction": stage_predictions[stage], "confidence": feature_value(rule, features) if rule.feature in features or rule.feature == "neg_entropy" else None})
        if accept:
            return {"final_k": stage, "prediction": stage_predictions[stage], "stop_reason": reason, "path": path}
    last = STAGE_ORDER[-1]
    return {"final_k": last, "prediction": stage_predictions[last], "stop_reason": "final_stage", "path": path}


def candidate_grid(thresholds: Sequence[float], features: Sequence[str] = ("p_max", "margin"), guards: Sequence[tuple[str | None, float | None]] = ((None, None),)) -> list[PolicyRule]:
    """Rejilla determinista de reglas: umbral por etapa (2 y 4) × característica × guarda."""
    rules: list[PolicyRule] = []
    for feature in features:
        for guard, guard_min in guards:
            for t2 in thresholds:
                for t4 in thresholds:
                    name = f"{feature}_t2={t2:g}_t4={t4:g}" + (f"_{guard}>={guard_min:g}" if guard else "")
                    rules.append(PolicyRule(name=name, feature=feature, thresholds=((2, float(t2)), (4, float(t4))), guard=guard, guard_min=guard_min))
    return rules


def rule_complexity(rule: PolicyRule) -> int:
    """Menor es más sencilla: un umbral común sin guarda = 1; dos umbrales = 2; guarda suma 1; margin/entropía suma 1."""
    thresholds = {v for _, v in rule.thresholds}
    score = 1 if len(thresholds) == 1 else 2
    score += 1 if rule.guard else 0
    score += 0 if rule.feature == "p_max" else 1
    return score


def select_rule(results: Sequence[dict[str, Any]], *, reference_accuracy: float, tolerance: float, max_mean_k: float | None = None) -> dict[str, Any]:
    """Criterio fijado a priori sobre validación: entre las reglas con accuracy ≥ referencia − tolerancia
    (y K medio ≤ ``max_mean_k`` si se indica), elegir la de menor bitrate efectivo medio; empate → más sencilla
    → mayor accuracy → nombre. Devuelve la fila elegida y la justificación."""
    eligible = [r for r in results if r["accuracy"] >= reference_accuracy - tolerance and (max_mean_k is None or r["mean_k"] <= max_mean_k)]
    criterion = {"reference_accuracy": reference_accuracy, "tolerance": tolerance, "max_mean_k": max_mean_k, "objective": "minimizar bitrate efectivo medio sujeto a accuracy ≥ referencia − tolerancia; empates: regla más sencilla, luego mayor accuracy, luego nombre", "eligible": len(eligible), "total": len(results)}
    if not eligible:
        return {"chosen": None, "criterion": criterion, "note": "ninguna regla cumple la restricción de accuracy"}
    chosen = sorted(eligible, key=lambda r: (r["mean_effective_bps"], r["complexity"], -r["accuracy"], r["name"]))[0]
    return {"chosen": chosen, "criterion": criterion}


# --------------------------------------------------------------------------- #
# 3b. Calibración y confiabilidad
# --------------------------------------------------------------------------- #
def reliability_table(confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> list[dict[str, Any]]:
    conf = np.asarray(confidences, dtype=np.float64)
    ok = np.asarray(correct, dtype=bool)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        mask = (conf >= low) & ((conf < high) if i < n_bins - 1 else (conf <= high))
        n = int(mask.sum())
        rows.append({"bin_low": float(low), "bin_high": float(high), "n": n, "mean_confidence": float(conf[mask].mean()) if n else None, "accuracy": float(ok[mask].mean()) if n else None})
    return rows


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    rows = reliability_table(confidences, correct, n_bins)
    total = sum(r["n"] for r in rows) or 1
    return float(sum(r["n"] / total * abs(r["accuracy"] - r["mean_confidence"]) for r in rows if r["n"]))


def brier_score(prob_matrix: np.ndarray, truth_index: Sequence[int]) -> float:
    """Brier multiclase: media de Σ_c (p_c − 1[c = y])²."""
    probs = np.asarray(prob_matrix, dtype=np.float64)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(truth_index)), np.asarray(truth_index)] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean()) if probs.size else float("nan")


def accuracy_coverage_curve(confidences: Sequence[float], correct: Sequence[bool]) -> list[dict[str, Any]]:
    """Accuracy sobre los aceptados frente a cobertura al aceptar por umbral decreciente de confianza."""
    conf = np.asarray(confidences, dtype=np.float64)
    ok = np.asarray(correct, dtype=bool)
    rows = []
    for threshold in sorted(set(np.round(conf, 6)), reverse=True):
        mask = conf >= threshold
        rows.append({"threshold": float(threshold), "coverage": float(mask.mean()), "accuracy_on_accepted": float(ok[mask].mean()) if mask.any() else None, "n_accepted": int(mask.sum())})
    return rows


# --------------------------------------------------------------------------- #
# 4. Baselines
# --------------------------------------------------------------------------- #
def oracle_min_k(correct_by_k: dict[int, bool], ks: Sequence[int] = STAGE_ORDER) -> int:
    """Menor K con intención correcta; si ninguno acierta, K máximo. Diagnóstico, no implementable."""
    for k in ks:
        if correct_by_k.get(k):
            return k
    return ks[-1]


def budget_matched_permutations(final_ks: Sequence[int], correct_by_sample_k: Sequence[dict[int, bool]], bits_by_sample_k: Sequence[dict[int, int]], *, n_perm: int = 2000, seed: int = 20260902, semantic_accuracy: float | None = None, semantic_bits: float | None = None) -> dict[str, Any]:
    """Baseline no semántico: permuta el multiconjunto de K finales entre audios (misma distribución de K),
    ignorando contenido y confianza. Devuelve la distribución de accuracy y de bits medios."""
    ks = list(final_ks)
    n = len(ks)
    rng = np.random.default_rng(seed)
    accuracies = np.empty(n_perm)
    bits = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(n)
        assigned = [ks[perm[i]] for i in range(n)]
        accuracies[p] = np.mean([1.0 if correct_by_sample_k[i][assigned[i]] else 0.0 for i in range(n)])
        bits[p] = np.mean([bits_by_sample_k[i][assigned[i]] for i in range(n)])
    out: dict[str, Any] = {
        "n_perm": n_perm,
        "seed": seed,
        "k_multiset": dict(sorted(Counter(ks).items())),
        "accuracy_mean": float(accuracies.mean()),
        "accuracy_ci95": [float(np.percentile(accuracies, 2.5)), float(np.percentile(accuracies, 97.5))],
        "accuracy_min": float(accuracies.min()),
        "accuracy_max": float(accuracies.max()),
        "mean_bits_mean": float(bits.mean()),
        "accuracy_distribution_percentiles": {str(q): float(np.percentile(accuracies, q)) for q in (5, 25, 50, 75, 95)},
    }
    if semantic_accuracy is not None:
        out["semantic_accuracy"] = semantic_accuracy
        out["fraction_permutations_at_or_above_semantic"] = float(np.mean(accuracies >= semantic_accuracy - 1e-12))
        out["semantic_percentile"] = float(100.0 * np.mean(accuracies < semantic_accuracy - 1e-12))
    if semantic_bits is not None:
        out["semantic_mean_bits"] = semantic_bits
    return out


# --------------------------------------------------------------------------- #
# 5. Elementos críticos
# --------------------------------------------------------------------------- #
STRICT_ONLY_TYPES = frozenset({"negation", "number", "quantity", "currency", "date", "time"})
_UNITS = {"cero": 0, "uno": 1, "una": 1, "un": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciséis": 16, "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20, "veintiuno": 21, "veintiún": 21, "veintidós": 22, "veintidos": 22, "veintitrés": 23, "veintitres": 23, "veinticuatro": 24, "veinticinco": 25, "veintiséis": 26, "veintiseis": 26, "veintisiete": 27, "veintiocho": 28, "veintinueve": 29, "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90, "cien": 100, "ciento": 100, "doscientos": 200, "trescientos": 300, "cuatrocientos": 400, "quinientos": 500, "seiscientos": 600, "setecientos": 700, "ochocientos": 800, "novecientos": 900}


def number_words_to_int(phrase: str) -> int | None:
    tokens = [t for t in normalize_text(phrase).split() if t != "y"]
    if not tokens:
        return None
    total, current = 0, 0
    for token in tokens:
        if token in _UNITS:
            current += _UNITS[token]
        elif token.isdigit():
            current += int(token)
        elif token == "mil":
            current = (current or 1) * 1000
            total += current
            current = 0
        elif token in ("millón", "millon", "millones"):
            total = ((total + current) or 1) * 1_000_000
            current = 0
        else:
            return None
    return total + current


def strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(ch for ch in decomposed if not unicodedata.combining(ch) or ch == "̃"))


def _contains_contiguous(hay: Sequence[str], needle: Sequence[str], token_equal: Callable[[str, str], bool]) -> bool:
    if not needle or len(needle) > len(hay):
        return False
    for start in range(len(hay) - len(needle) + 1):
        if all(token_equal(hay[start + i], needle[i]) for i in range(len(needle))):
            return True
    return False


def critical_recall_strict(item_text: str, hypothesis: str) -> bool:
    """Coincidencia exacta y contigua de los tokens normalizados del ítem en la hipótesis normalizada."""
    needle = normalize_text(item_text).split()
    hay = normalize_text(hypothesis).split()
    return _contains_contiguous(hay, needle, lambda a, b: a == b)


def _soft_token_equal(a: str, b: str, *, fuzzy: bool) -> bool:
    a2, b2 = strip_diacritics(a), strip_diacritics(b)
    if a2 == b2:
        return True
    if fuzzy and min(len(a2), len(b2)) >= 6 and edit_distance(a2, b2) <= 1:
        return True
    return False


def critical_recall_soft(item_text: str, item_type: str, hypothesis: str) -> bool:
    """Coincidencia tolerante, documentada:

    - Todos los tipos: sin distinguir diacríticos (``á`` = ``a``).
    - ``number``/``quantity``/``currency``: además, equivalencia de valor cifra ↔ palabras (25 = veinticinco);
      **no** se aceptan otros valores ni aproximaciones.
    - ``negation``/``date``/``time``: solo la tolerancia de diacríticos (nunca sinónimos ni omisiones).
    - ``person``/``place``/``entity``/``org``/``action``: además una edición de carácter (Levenshtein ≤ 1)
      por token de ≥ 6 caracteres. Sigue exigiendo contigüidad.
    """
    needle = normalize_text(item_text).split()
    hay = normalize_text(hypothesis).split()
    fuzzy = item_type not in STRICT_ONLY_TYPES
    if _contains_contiguous(hay, needle, lambda a, b: _soft_token_equal(a, b, fuzzy=fuzzy)):
        return True
    if item_type in ("number", "quantity", "currency"):
        value = number_words_to_int(item_text)
        digits = [t for t in needle if t.isdigit()]
        candidates: set[str] = set()
        if value is not None:
            candidates.add(str(value))
        candidates.update(digits)
        for token in hay:
            if token in candidates:
                return True
            as_value = number_words_to_int(token)
            if as_value is not None and value is not None and as_value == value:
                return True
        # secuencias de palabras numéricas en la hipótesis
        for start in range(len(hay)):
            for end in range(start + 1, min(len(hay), start + 6) + 1):
                phrase_value = number_words_to_int(" ".join(hay[start:end]))
                if phrase_value is not None and value is not None and phrase_value == value:
                    return True
    return False


# --------------------------------------------------------------------------- #
# 6. Addendum metodológico: baseline igualado en bytes, calibración, coste
# --------------------------------------------------------------------------- #
def duration_strata(durations: Sequence[float], n_strata: int = 4) -> list[int]:
    """Cuartiles (o n-tiles) de duración → índice de estrato por audio (solo duración, nada más)."""
    d = np.asarray(durations, dtype=np.float64)
    edges = np.quantile(d, np.linspace(0, 1, n_strata + 1)[1:-1]) if n_strata > 1 else []
    return [int(np.searchsorted(edges, x, side="right")) for x in d]


def bytes_matched_assignments(final_ks: Sequence[int], durations: Sequence[float], bits_by_sample_k: Sequence[dict[int, int]], *, target_bits_total: float, tolerance: float = 0.01, n_assign: int = 2000, seed: int = 20260902, n_strata: int = 4, max_swaps: int = 400, method: str = "stratified_permutation_then_swaps") -> dict[str, Any]:
    """Asignaciones aleatorias de K **igualadas en tráfico** (±tolerance del total de bits objetivo).

    La asignación solo usa duración y aleatoriedad: (1) permuta el multiconjunto de K dentro de cada estrato de
    duración; (2) si el total de bits queda fuera de la tolerancia, intercambia K entre dos audios del mismo
    estrato (o cambia el K de un audio hacia el objetivo) hasta entrar en tolerancia o agotar ``max_swaps``.
    Devuelve las asignaciones aceptadas (y cuántas se rechazaron) para evaluar después con las predicciones.
    No es un test de permutación exacto: es una muestra de asignaciones factibles bajo la restricción.
    """
    ks = list(final_ks)
    n = len(ks)
    rng = np.random.default_rng(seed)
    strata = duration_strata(durations, n_strata)
    members: dict[int, list[int]] = {}
    for i, s in enumerate(strata):
        members.setdefault(s, []).append(i)
    low, high = target_bits_total * (1 - tolerance), target_bits_total * (1 + tolerance)
    levels = sorted({k for b in bits_by_sample_k for k in b})
    accepted: list[list[int]] = []
    rejected = 0
    swaps_used: list[int] = []
    for _ in range(n_assign):
        assignment = list(ks)
        for idx in members.values():
            values = [assignment[i] for i in idx]
            perm = rng.permutation(len(idx))
            for j, i in enumerate(idx):
                assignment[i] = values[perm[j]]
        total = sum(bits_by_sample_k[i][assignment[i]] for i in range(n))
        swaps = 0
        while not (low <= total <= high) and swaps < max_swaps:
            swaps += 1
            i = int(rng.integers(0, n))
            current = levels.index(assignment[i])
            if total > high and current > 0:
                new_k = levels[current - 1]
            elif total < low and current < len(levels) - 1:
                new_k = levels[current + 1]
            else:
                continue
            total += bits_by_sample_k[i][new_k] - bits_by_sample_k[i][assignment[i]]
            assignment[i] = new_k
        if low <= total <= high:
            accepted.append(assignment)
            swaps_used.append(swaps)
        else:
            rejected += 1
    mean_ks = [float(np.mean(a)) for a in accepted]
    corr = []
    d = np.asarray(durations, dtype=np.float64)
    for a in accepted:
        arr = np.asarray(a, dtype=np.float64)
        corr.append(float(np.corrcoef(arr, d)[0, 1]) if arr.std() > 0 else 0.0)
    return {
        "method": method,
        "n_requested": n_assign,
        "n_accepted": len(accepted),
        "n_rejected": rejected,
        "rejection_rate": rejected / n_assign if n_assign else None,
        "tolerance": tolerance,
        "target_bits_total": target_bits_total,
        "strata": n_strata,
        "seed": seed,
        "swaps_used_mean": float(np.mean(swaps_used)) if swaps_used else None,
        "mean_k_distribution": {"mean": float(np.mean(mean_ks)) if mean_ks else None, "min": float(np.min(mean_ks)) if mean_ks else None, "max": float(np.max(mean_ks)) if mean_ks else None},
        "k_multiset_mean_counts": {str(k): float(np.mean([a.count(k) for a in accepted])) for k in levels} if accepted else {},
        "k_duration_correlation_mean": float(np.mean(corr)) if corr else None,
        "assignments": accepted,
    }


def evaluate_assignments(assignments: Sequence[Sequence[int]], correct_by_sample_k: Sequence[dict[int, bool]], bits_by_sample_k: Sequence[dict[int, int]], *, semantic_accuracy: float | None = None) -> dict[str, Any]:
    """Accuracy y bits de cada asignación (las etiquetas se usan solo aquí, después de asignar)."""
    if not assignments:
        return {"n": 0}
    acc = np.array([np.mean([1.0 if correct_by_sample_k[i][a[i]] else 0.0 for i in range(len(a))]) for a in assignments])
    bits = np.array([np.mean([bits_by_sample_k[i][a[i]] for i in range(len(a))]) for a in assignments])
    out = {"n": len(assignments), "accuracy_mean": float(acc.mean()), "accuracy_ci95": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))], "accuracy_min": float(acc.min()), "accuracy_max": float(acc.max()), "mean_bits_mean": float(bits.mean()), "mean_bits_min": float(bits.min()), "mean_bits_max": float(bits.max())}
    if semantic_accuracy is not None:
        out["semantic_accuracy"] = semantic_accuracy
        out["fraction_at_or_above_semantic"] = float(np.mean(acc >= semantic_accuracy - 1e-12))
        out["semantic_percentile"] = float(100.0 * np.mean(acc < semantic_accuracy - 1e-12))
    return out


def fit_temperature(probabilities: np.ndarray, truth_index: Sequence[int], grid: Sequence[float] | None = None) -> dict[str, Any]:
    """Escalado de temperatura sobre log-probabilidades: T que minimiza la NLL en los datos dados."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    logits = np.log(probs)
    truth = np.asarray(truth_index)
    grid = np.asarray(grid if grid is not None else np.geomspace(0.05, 20.0, 600))

    def nll(temperature: float) -> float:
        z = logits / temperature
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-logp[np.arange(len(truth)), truth].mean())

    values = np.array([nll(t) for t in grid])
    best = int(np.argmin(values))
    return {"temperature": float(grid[best]), "nll": float(values[best]), "nll_at_1": nll(1.0)}


def apply_temperature(probabilities: Sequence[float], temperature: float) -> np.ndarray:
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    z = np.log(probs) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def kfold_indices(n: int, n_folds: int, seed: int) -> list[np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    return [np.sort(fold) for fold in np.array_split(perm, n_folds)]


def evaluate_critical_items(items: Sequence[dict[str, Any]], hypothesis: str) -> dict[str, Any]:
    """Recall estricto (principal) y flexible (secundario) sobre los ítems aceptados/editados de un clip."""
    rows = []
    for item in items:
        strict = critical_recall_strict(item["text"], hypothesis)
        soft = strict or critical_recall_soft(item["text"], item["type"], hypothesis)
        rows.append({"type": item["type"], "strict": strict, "soft": soft})
    return {"n_items": len(rows), "strict_hits": sum(1 for r in rows if r["strict"]), "soft_hits": sum(1 for r in rows if r["soft"]), "utterance_success_strict": all(r["strict"] for r in rows) if rows else None, "utterance_success_soft": all(r["soft"] for r in rows) if rows else None, "items": rows}
