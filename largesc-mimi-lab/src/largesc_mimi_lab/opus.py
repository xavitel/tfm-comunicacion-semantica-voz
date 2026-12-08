from __future__ import annotations

import ctypes
import ctypes.util
import os
import time
from pathlib import Path

import numpy as np

from .network import Packet, effective_bitrate, loss_mask
from .types import ChannelConfig, CodecConfig, VariantMetrics


class OpusUnavailableError(RuntimeError):
    pass


def _library_candidates() -> list[str]:
    env = os.getenv("LARGESC_OPUS_LIBRARY")
    values = [env] if env else []
    values.extend([ctypes.util.find_library("opus"), "libopus.so.0", "libopus.so", r"C:\\Program Files\\darktable\\bin\\libopus-0.dll", r"C:\\Program Files\\Wireshark\\opus.dll"])
    return [value for value in values if value]


def _load_library() -> ctypes.CDLL:
    for candidate in _library_candidates():
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    raise OpusUnavailableError("No se encontró libopus. Instala libopus0/libopus-dev o define LARGESC_OPUS_LIBRARY.")


class OpusCodec:
    """Minimal ctypes adapter around the system libopus encoder/decoder."""
    application_voip = 2048

    def __init__(self, sample_rate: int = 24_000, channels: int = 1, bitrate_bps: int = 12_000, frame_duration_ms: int = 20):
        self.sample_rate = sample_rate
        self.channels = channels
        self.bitrate_bps = bitrate_bps
        self.frame_size = round(sample_rate * frame_duration_ms / 1000)
        self.frame_duration_ms = frame_duration_ms
        self.lib = _load_library()
        self.lib.opus_encoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.opus_encoder_create.restype = ctypes.c_void_p
        self.lib.opus_encoder_destroy.argtypes = [ctypes.c_void_p]
        self.lib.opus_encode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int32]
        self.lib.opus_encode.restype = ctypes.c_int
        self.lib.opus_encoder_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.opus_encoder_ctl.restype = ctypes.c_int
        self.lib.opus_decoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.opus_decoder_create.restype = ctypes.c_void_p
        self.lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
        self.lib.opus_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int32, ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_int]
        self.lib.opus_decode.restype = ctypes.c_int

    def _create_encoder(self):
        error = ctypes.c_int()
        handle = self.lib.opus_encoder_create(self.sample_rate, self.channels, self.application_voip, ctypes.byref(error))
        if not handle or error.value != 0:
            raise OpusUnavailableError(f"No se pudo crear el encoder Opus ({error.value}).")
        # OPUS_SET_BITRATE_REQUEST, OPUS_SET_VBR_REQUEST and OPUS_SET_COMPLEXITY_REQUEST.
        for request, value in ((4002, self.bitrate_bps), (4006, 0), (4010, 10)):
            if self.lib.opus_encoder_ctl(handle, request, value) < 0:
                self.lib.opus_encoder_destroy(handle)
                raise OpusUnavailableError("libopus rechazó la configuración solicitada.")
        return handle

    def encode(self, samples: np.ndarray) -> tuple[list[Packet], float]:
        signal = np.asarray(samples, dtype=np.float32)
        padded = np.pad(signal, (0, (-len(signal)) % self.frame_size))
        handle = self._create_encoder()
        packets: list[Packet] = []
        try:
            for index, start in enumerate(range(0, len(padded), self.frame_size)):
                frame = np.clip(padded[start:start + self.frame_size] * 32767.0, -32768, 32767).astype(np.int16)
                buffer = (ctypes.c_ubyte * 4000)()
                count = self.lib.opus_encode(handle, frame.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), self.frame_size, buffer, len(buffer))
                if count < 0:
                    raise OpusUnavailableError(f"Error codificando el frame Opus {index}: {count}.")
                packets.append(Packet(index, bytes(buffer[:count]), start // self.frame_size, 1))
        finally:
            self.lib.opus_encoder_destroy(handle)
        return packets, len(padded) / self.sample_rate

    def decode(self, packets: list[Packet], output_samples: int, concealment: str = "native") -> np.ndarray:
        error = ctypes.c_int()
        handle = self.lib.opus_decoder_create(self.sample_rate, self.channels, ctypes.byref(error))
        if not handle or error.value != 0:
            raise OpusUnavailableError(f"No se pudo crear el decoder Opus ({error.value}).")
        output: list[np.ndarray] = []
        last = np.zeros(self.frame_size, dtype=np.float32)
        try:
            for packet in packets:
                pcm = (ctypes.c_int16 * self.frame_size)()
                if packet.lost and concealment == "zero":
                    decoded = np.zeros(self.frame_size, dtype=np.float32)
                elif packet.lost and concealment == "repeat":
                    decoded = last.copy()
                else:
                    payload = b"" if packet.lost else (packet.payload if isinstance(packet.payload, bytes) else bytes(packet.payload))
                    payload_buffer = (ctypes.c_ubyte * len(payload)).from_buffer_copy(payload) if payload else None
                    pointer = ctypes.cast(payload_buffer, ctypes.POINTER(ctypes.c_ubyte)) if payload_buffer is not None else None
                    count = self.lib.opus_decode(handle, pointer, len(payload), pcm, self.frame_size, 0)
                    if count < 0:
                        raise OpusUnavailableError(f"Error decodificando el frame Opus {packet.index}: {count}.")
                    decoded = np.ctypeslib.as_array(pcm)[:count].astype(np.float32) / 32768.0
                    if len(decoded) < self.frame_size:
                        decoded = np.pad(decoded, (0, self.frame_size - len(decoded)))
                last = decoded
                output.append(decoded)
        finally:
            self.lib.opus_decoder_destroy(handle)
        return np.concatenate(output)[:output_samples] if output else np.zeros(output_samples, dtype=np.float32)


def run_opus_variant(samples: np.ndarray, config: ChannelConfig, bitrate_bps: int, sample_rate: int = 24_000) -> tuple[np.ndarray, VariantMetrics, list[Packet]]:
    codec = OpusCodec(sample_rate=sample_rate, bitrate_bps=bitrate_bps)
    encode_start = time.perf_counter()
    encoded, padded_duration = codec.encode(samples)
    encode_seconds = time.perf_counter() - encode_start
    frames_per_packet = max(1, round(config.packet_duration_ms / codec.frame_duration_ms))
    logical_count = (len(encoded) + frames_per_packet - 1) // frames_per_packet
    logical_mask = loss_mask(logical_count, config)
    packets = [Packet(packet.index, packet.payload, packet.start_frame, packet.frame_count, bool(logical_mask[packet.index // frames_per_packet])) for packet in encoded]
    decode_start = time.perf_counter()
    decoded = codec.decode(packets, len(samples), concealment="native" if config.concealment == "none" else config.concealment)
    decode_seconds = time.perf_counter() - decode_start
    payload = sum(len(packet.payload) for packet in encoded if isinstance(packet.payload, bytes))
    metric = VariantMetrics("opus", payload * 8 / max(padded_duration, 1e-9), effective_bitrate(payload, logical_count, len(samples) / sample_rate), logical_count, int(logical_mask.sum()), encode_seconds, decode_seconds, (encode_seconds + decode_seconds) / max(len(samples) / sample_rate, 1e-9))
    return decoded, metric, packets
