from __future__ import annotations

import io
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .types import AudioInfo


class AudioValidationError(ValueError):
    pass


def read_audio(data: bytes, filename: str, target_rate: int = 24_000) -> tuple[np.ndarray, AudioInfo]:
    """Decode a local upload and produce the canonical mono 24 kHz signal."""
    if not data:
        raise AudioValidationError("El archivo está vacío.")
    try:
        samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        channels = int(samples.shape[1])
        mono = np.asarray(samples.mean(axis=1), dtype=np.float32)
        # Some AAC/M4A containers are accepted by libsndfile but yield no frames.
        # In that case FFmpeg is the reliable decoder and must get a chance to run.
        if mono.size == 0 or rate <= 0:
            raise RuntimeError("El decodificador primario no devolvió muestras.")
    except Exception:
        temporary_path: str | None = None
        try:
            # MP4/M4A stores its index at the end of many recordings.  FFmpeg
            # needs a seekable input for those files; stdin pipes cause a
            # misleading "partial file" error even when the upload is valid.
            suffix = Path(filename).suffix or ".audio"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                temporary_file.write(data)
                temporary_path = temporary_file.name
            decoded = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", temporary_path, "-f", "f32le", "-ac", "1", "-ar", str(target_rate), "pipe:1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            mono = np.frombuffer(decoded.stdout, dtype=np.float32).copy()
            channels, rate = 1, target_rate
        except Exception as ffmpeg_exc:
            raise AudioValidationError(
                "No se pudo leer el audio. El servidor necesita FFmpeg para este formato."
            ) from ffmpeg_exc
        finally:
            if temporary_path:
                Path(temporary_path).unlink(missing_ok=True)
    if mono.size == 0 or rate <= 0:
        raise AudioValidationError("El archivo no contiene audio válido.")
    if rate != target_rate:
        try:
            import torch
            import torchaudio.functional as taf
        except ImportError as exc:
            raise AudioValidationError("Falta torchaudio para remuestrear el audio.") from exc
        mono = taf.resample(torch.from_numpy(mono), rate, target_rate).numpy()
    peak = float(np.max(np.abs(mono)))
    if peak > 1.0:
        mono = mono / peak
    return mono, AudioInfo(filename, len(mono) / target_rate, target_rate, channels)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 24_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate, subtype="PCM_16")


def rms_dbfs(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(np.asarray(samples, dtype=np.float64))))) if len(samples) else 0.0
    return 20.0 * math.log10(max(rms, 1e-12))


def energy_correlation(input_samples: np.ndarray, output_samples: np.ndarray, sample_rate: int = 24_000) -> float | None:
    window, hop = round(sample_rate * 0.2), round(sample_rate * 0.1)
    def envelope(signal: np.ndarray) -> np.ndarray:
        return np.asarray([rms_dbfs(signal[index:index + window]) for index in range(0, max(1, len(signal) - window + 1), hop)])
    first, second = envelope(input_samples), envelope(output_samples)
    count = min(len(first), len(second))
    if count < 2 or np.std(first[:count]) < 1e-12 or np.std(second[:count]) < 1e-12:
        return None
    return float(np.corrcoef(first[:count], second[:count])[0, 1])
