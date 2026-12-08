from __future__ import annotations

import numpy as np

from .types import VadAnalysis


def detect_voice(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold: float = 0.15,
    min_speech_seconds: float = 0.25,
    min_silence_seconds: float = 0.10,
    padding_seconds: float = 0.03,
) -> VadAnalysis:
    """Return reproducible speech regions without requiring a model download.

    The energy detector is deliberately conservative and is used as the local
    fallback.  A future Silero-backed implementation can replace this function
    while keeping the same output contract.
    """
    signal = np.asarray(samples, dtype=np.float32)
    if signal.size == 0 or sample_rate <= 0:
        return VadAnalysis("energy", warning="No hay muestras suficientes para detectar voz.")
    frame = max(1, round(sample_rate * 0.02))
    hop = frame
    rms = np.asarray([
        float(np.sqrt(np.mean(np.square(signal[i:i + frame]), dtype=np.float64)))
        for i in range(0, max(1, len(signal) - frame + 1), hop)
    ])
    if not rms.size:
        return VadAnalysis("energy", warning="No hay ventanas para detectar voz.")
    floor = float(np.percentile(rms, 20))
    ceiling = float(np.percentile(rms, 95))
    dynamic = max(ceiling - floor, 1e-8)
    normalized = np.clip((rms - floor) / dynamic, 0.0, 1.0)
    active = normalized >= threshold
    min_on = max(1, round(min_speech_seconds * sample_rate / hop))
    min_off = max(1, round(min_silence_seconds * sample_rate / hop))

    # Fill very short gaps and discard very short active runs.
    for i in range(1, len(active) - 1):
        if not active[i] and active[i - 1] and active[i + 1]:
            active[i] = True
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(np.r_[active, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= min_on:
                runs.append((start, index))
            start = None
    padding = round(padding_seconds * sample_rate)
    segments = [
        (max(0.0, (start * hop - padding) / sample_rate), min(len(signal) / sample_rate, (end * hop + padding) / sample_rate))
        for start, end in runs
    ]
    speech = sum(max(0.0, end - start) for start, end in segments)
    warning = None if segments else "No se ha detectado habla estable; WER y ECAPA se marcarán como no aplicables."
    return VadAnalysis("energy", segments, min(1.0, speech / max(len(signal) / sample_rate, 1e-9)), None, warning)


def metric_applicability(vad: VadAnalysis, *, min_speech_seconds: float = 3.0) -> dict[str, bool]:
    speech_seconds = sum(end - start for start, end in vad.speech_segments)
    # A low speaking duty-cycle is normal in a recording with pauses.  The
    # relevant guard is usable voiced duration, not the share of wall-clock
    # time occupied by it.
    return {"wer": speech_seconds >= min_speech_seconds, "ecapa": speech_seconds >= min_speech_seconds}
