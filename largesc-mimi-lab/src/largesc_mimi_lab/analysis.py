from __future__ import annotations

import re

import numpy as np

from .types import AcousticCentroid, TranscriptComparison


def _words(text: str) -> list[str]:
    return re.findall(r"[\wÀ-ÿ]+(?:['’][\wÀ-ÿ]+)?", text.lower())


def compare_transcripts(reference: str, hypothesis: str) -> TranscriptComparison:
    expected, observed = _words(reference), _words(hypothesis)
    operations: list[dict[str, str]] = []
    rows = [[0] * (len(observed) + 1) for _ in range(len(expected) + 1)]
    for i in range(len(expected) + 1): rows[i][0] = i
    for j in range(len(observed) + 1): rows[0][j] = j
    for i in range(1, len(expected) + 1):
        for j in range(1, len(observed) + 1):
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]))
    i, j = len(expected), len(observed)
    reversed_ops: list[dict[str, str]] = []
    while i or j:
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (expected[i - 1] != observed[j - 1]):
            reversed_ops.append({"kind": "equal" if expected[i - 1] == observed[j - 1] else "substitution", "reference": expected[i - 1], "hypothesis": observed[j - 1]}); i -= 1; j -= 1
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            reversed_ops.append({"kind": "deletion", "reference": expected[i - 1], "hypothesis": "∅"}); i -= 1
        else:
            reversed_ops.append({"kind": "insertion", "reference": "∅", "hypothesis": observed[j - 1]}); j -= 1
    operations = list(reversed(reversed_ops))
    substitutions = sum(op["kind"] == "substitution" for op in operations)
    deletions = sum(op["kind"] == "deletion" for op in operations)
    insertions = sum(op["kind"] == "insertion" for op in operations)
    errors = substitutions + deletions + insertions
    return TranscriptComparison(reference, hypothesis, operations, substitutions, deletions, insertions, errors / max(len(expected), 1))


def acoustic_centroid(input_samples: np.ndarray, output_samples: np.ndarray, sample_rate: int, window_seconds: float = 0.04, hop_seconds: float = 0.02) -> AcousticCentroid:
    window = max(16, int(sample_rate * window_seconds))
    hop = max(1, int(sample_rate * hop_seconds))
    limit = min(len(input_samples), len(output_samples))
    times: list[float] = []
    first: list[float] = []
    second: list[float] = []
    frequencies = np.fft.rfftfreq(window, 1.0 / sample_rate)

    def centroid(frame: np.ndarray) -> float:
        if len(frame) < window:
            frame = np.pad(frame, (0, window - len(frame)))
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(window)))
        power = spectrum * spectrum
        total = float(power.sum())
        return float((frequencies * power).sum() / total) if total > 1e-12 else 0.0

    for start in range(0, max(1, limit - window + 1), hop):
        times.append((start + window / 2) / sample_rate)
        first.append(centroid(input_samples[start:start + window]))
        second.append(centroid(output_samples[start:start + window]))
    input_median = float(np.median(first)) if first else None
    output_median = float(np.median(second)) if second else None
    return AcousticCentroid(window_seconds, hop_seconds, times, first, second, input_median, output_median, None if input_median is None or output_median is None else output_median - input_median)
