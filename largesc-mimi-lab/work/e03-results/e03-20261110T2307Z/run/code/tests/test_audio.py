from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from largesc_mimi_lab import audio
from largesc_mimi_lab.audio import AudioValidationError, energy_correlation, read_audio, rms_dbfs


def wav_bytes(samples: np.ndarray, rate: int = 24_000) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_read_audio_downmixes_and_normalizes_rate() -> None:
    samples = np.column_stack([np.ones(12_000, dtype=np.float32) * 0.1, np.ones(12_000, dtype=np.float32) * 0.3])
    output, info = read_audio(wav_bytes(samples, 12_000), "stereo.wav")
    assert info.sample_rate == 24_000
    assert info.channels == 2
    assert output.size == 24_000
    assert np.isclose(np.mean(output), 0.2, atol=0.01)


def test_empty_upload_is_rejected() -> None:
    try:
        read_audio(b"", "empty.wav")
    except AudioValidationError as exc:
        assert "vacío" in str(exc)
    else:
        raise AssertionError("Expected AudioValidationError")


def test_empty_primary_decoder_result_falls_back_to_ffmpeg(monkeypatch) -> None:
    """AAC/M4A can be recognised by libsndfile yet return zero frames."""
    monkeypatch.setattr(audio.sf, "read", lambda *args, **kwargs: (np.empty((0, 2), dtype=np.float32), 48_000))

    class Completed:
        stdout = np.ones(24, dtype=np.float32).tobytes()
        stderr = b""

    monkeypatch.setattr(audio.subprocess, "run", lambda *args, **kwargs: Completed())
    output, info = read_audio(b"valid-container", "recording.m4a")
    assert info.sample_rate == 24_000
    assert info.channels == 1
    assert output.size == 24


def test_energy_metrics_are_finite_for_related_signals() -> None:
    signal = np.sin(np.linspace(0, 50, 48_000, dtype=np.float32)) * 0.2
    assert rms_dbfs(signal) < 0
    assert energy_correlation(signal, signal * 0.7) is not None
