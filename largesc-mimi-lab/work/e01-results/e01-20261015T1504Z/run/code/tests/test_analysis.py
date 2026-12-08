import numpy as np

from largesc_mimi_lab.analysis import acoustic_centroid, compare_transcripts


def test_transcript_comparison_counts_word_errors() -> None:
    result = compare_transcripts("hola mundo", "hola nuevo mundo")
    assert result.insertions == 1
    assert result.substitutions == 0
    assert result.deletions == 0
    assert result.wer == 0.5


def test_acoustic_centroid_tracks_tone_frequency() -> None:
    rate = 24_000
    time = np.arange(rate, dtype=np.float32) / rate
    first = np.sin(2 * np.pi * 500 * time).astype(np.float32)
    second = np.sin(2 * np.pi * 1_000 * time).astype(np.float32)
    result = acoustic_centroid(first, second, rate)
    assert result.input_median_hz is not None
    assert result.output_median_hz is not None
    assert result.output_median_hz > result.input_median_hz
