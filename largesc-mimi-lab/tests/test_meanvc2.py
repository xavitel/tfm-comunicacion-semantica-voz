from pathlib import Path

import numpy as np
import pytest

from largesc_mimi_lab.audio import write_wav
from largesc_mimi_lab.meanvc2 import (
    MEANVC2_EXTERNAL_BLOCKERS,
    MeanVC2Health,
    MeanVC2UnavailableError,
    check_meanvc2_health,
    MEANVC2_MAX_DURATION_SECONDS,
    meanvc2_feature_enabled,
    run_meanvc2_variant,
)


def ready_health() -> MeanVC2Health:
    return MeanVC2Health(True, True, "ok", {}, {"cuda": True, "ffmpeg": True}, ())


def test_meanvc2_feature_flag_is_off_by_default(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("LARGESC_ENABLE_MEANVC2", raising=False)
    assert not meanvc2_feature_enabled()
    health = check_meanvc2_health(tmp_path / "absent", "python-does-not-run")
    assert not health.enabled
    assert not health.ready
    assert "feature flag" in health.reason


def test_meanvc2_health_keeps_external_assets_as_hard_blocker(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LARGESC_ENABLE_MEANVC2", "1")
    health = check_meanvc2_health(tmp_path / "absent", "python-does-not-run")
    assert not health.ready
    assert health.blocked_assets == MEANVC2_EXTERNAL_BLOCKERS
    assert "external asset gate" in health.reason


def test_meanvc2_adapter_uses_only_file_mode_cuda_and_offline_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LARGESC_ENABLE_MEANVC2", "true")
    monkeypatch.setattr("largesc_mimi_lab.meanvc2.check_meanvc2_health", lambda *args, **kwargs: ready_health())
    source = np.sin(np.linspace(0, 2 * np.pi * 220, 36_000, dtype=np.float32)) * 0.1
    target = tmp_path / "target.wav"
    write_wav(target, source[:24_000], 16_000)
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        output = Path(command[command.index("--output-wav") + 1])
        write_wav(output, source, 24_000)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("largesc_mimi_lab.meanvc2.subprocess.run", fake_run)
    result = run_meanvc2_variant(
        source,
        tmp_path / "run",
        model_root=tmp_path / "meanvc2",
        target_reference=target,
        python_executable="meanvc2-python",
        seed=7,
    )
    assert Path(result.output_path).is_file()
    assert result.sample_rate == 24_000
    assert result.mode == "authorized_target"
    assert result.rtf >= 0
    assert captured["command"][1:3] == ["-m", "largesc_mimi_lab.meanvc2_subprocess"]
    assert captured["command"][captured["command"].index("--device") + 1] == "cuda:0"
    assert "run_rt.py" not in " ".join(captured["command"])
    assert captured["env"]["HF_HUB_OFFLINE"] == "1"
    assert captured["env"]["MODELSCOPE_OFFLINE"] == "1"
    assert captured["env"]["PYTHONHASHSEED"] == "7"


def test_meanvc2_rejects_cpu_and_missing_target(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LARGESC_ENABLE_MEANVC2", "1")
    source = np.zeros(24_000, dtype=np.float32)
    with pytest.raises(MeanVC2UnavailableError, match="fallback"):
        run_meanvc2_variant(source, tmp_path / "run", model_root=tmp_path, target_reference=None, python_executable="python", device="cpu")
    with pytest.raises(ValueError, match="referencia local"):
        run_meanvc2_variant(source, tmp_path / "run", model_root=tmp_path, target_reference=None, python_executable="python")


def test_meanvc2_reports_timeout_without_fallback(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LARGESC_ENABLE_MEANVC2", "1")
    monkeypatch.setattr("largesc_mimi_lab.meanvc2.check_meanvc2_health", lambda *args, **kwargs: ready_health())
    target = tmp_path / "target.wav"
    write_wav(target, np.zeros(24_000, dtype=np.float32), 16_000)

    def timeout(*args, **kwargs):
        raise __import__("subprocess").TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr("largesc_mimi_lab.meanvc2.subprocess.run", timeout)
    with pytest.raises(MeanVC2UnavailableError, match="timeout"):
        run_meanvc2_variant(
            np.zeros(24_000, dtype=np.float32),
            tmp_path / "run",
            model_root=tmp_path / "meanvc2",
            target_reference=target,
            python_executable="meanvc2-python",
            timeout_seconds=1,
        )


def test_meanvc2_rejects_only_sources_above_lab_duration_cap(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LARGESC_ENABLE_MEANVC2", "1")
    target = tmp_path / "target.wav"
    write_wav(target, np.zeros(24_000, dtype=np.float32), 16_000)
    source = np.zeros(int((MEANVC2_MAX_DURATION_SECONDS + 0.01) * 24_000), dtype=np.float32)
    with pytest.raises(ValueError, match=str(int(MEANVC2_MAX_DURATION_SECONDS))):
        run_meanvc2_variant(source, tmp_path / "run", model_root=tmp_path, target_reference=target, python_executable="python")
