from __future__ import annotations

from pathlib import Path

from largesc_mimi_lab.storage import save_with_consent
from largesc_mimi_lab.types import AudioInfo, MimiTestResult, TestMetrics


def test_save_with_consent_archives_complete_run(tmp_path: Path) -> None:
    source = tmp_path / "run"
    source.mkdir()
    (source / "input.wav").write_bytes(b"wav")
    result = MimiTestResult(
        "web-123", "upload", AudioInfo("a.wav", 1, 24_000, 1), AudioInfo("mimi.wav", 1, 24_000, 1),
        TestMetrics(1100, 10, 1, 1, 2, -20, -21, 0.9, None), str(source / "input.wav"), str(source / "mimi.wav")
    )
    destination = save_with_consent(result, tmp_path / "library")
    assert result.saved_with_consent
    assert (destination / "input.wav").exists()
    assert (destination / "result.json").exists()

