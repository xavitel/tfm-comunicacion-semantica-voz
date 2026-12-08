from pathlib import Path

import numpy as np
import pytest

from largesc_mimi_lab.audio import write_wav
from largesc_mimi_lab.identity import (
    IdentityMode,
    IdentityUnavailableError,
    prepare_temporary_source_upload,
    run_seedvc_variant,
    seedvc_available,
)


def make_installation(tmp_path: Path) -> Path:
    model = tmp_path / "seed-vc"
    (model / "modules").mkdir(parents=True)
    (model / "inference_v2.py").write_text("test", encoding="utf-8")
    return model


def test_seedvc_available_requires_v2_entrypoint_and_modules(tmp_path: Path):
    model = make_installation(tmp_path)
    assert seedvc_available(model)
    (model / "modules").rmdir()
    assert not seedvc_available(model)


def test_seedvc_rejects_missing_authorized_reference(tmp_path: Path):
    model = make_installation(tmp_path)
    with pytest.raises(ValueError, match="referencia local"):
        run_seedvc_variant(
            np.zeros(2400, dtype=np.float32),
            tmp_path / "run",
            model_root=model,
            mode=IdentityMode.AUTHORIZED_TARGET,
        )


def test_uploaded_source_requires_consent_and_stays_in_memory():
    with pytest.raises(ValueError, match="autorización"):
        prepare_temporary_source_upload(b"audio", "contenido.ogg", authorized=False)

    source = prepare_temporary_source_upload(b"audio", "C:/origen/contenido.ogg", authorized=True)
    assert source.payload == b"audio"
    assert source.filename == "contenido.ogg"
    assert len(source.fingerprint) == 16


def test_uploaded_source_rejects_unsupported_format():
    with pytest.raises(ValueError, match="Formato de audio"):
        prepare_temporary_source_upload(b"audio", "contenido.txt", authorized=True)


def test_seedvc_rejects_target_for_anonymization(tmp_path: Path):
    model = make_installation(tmp_path)
    target = tmp_path / "target.wav"
    write_wav(target, np.zeros(2400, dtype=np.float32), 24_000)
    with pytest.raises(ValueError, match="anonimización"):
        run_seedvc_variant(
            np.zeros(2400, dtype=np.float32),
            tmp_path / "run",
            model_root=model,
            mode=IdentityMode.ANONYMIZE,
            target_reference=target,
        )


def test_seedvc_invokes_official_v2_cli_and_normalizes_output(monkeypatch, tmp_path: Path):
    model = make_installation(tmp_path)
    target = tmp_path / "target.wav"
    signal = np.linspace(-0.2, 0.2, 2400, dtype=np.float32)
    write_wav(target, signal, 24_000)
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        generated = Path(command[command.index("--output") + 1])
        write_wav(generated / "converted.wav", signal, 24_000)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("largesc_mimi_lab.identity.subprocess.run", fake_run)
    result = run_seedvc_variant(
        signal,
        tmp_path / "run",
        model_root=model,
        mode=IdentityMode.AUTHORIZED_TARGET,
        target_reference=target,
        python_executable="python-test",
    )
    assert Path(result.output_path).exists()
    assert len(result.samples) == len(signal)
    assert result.mode == "authorized_target"
    assert captured["command"][0] == "python-test"
    assert captured["command"][1] == str(model / "inference_v2.py")
    assert "--target" in captured["command"]
    assert captured["env"]["PYTHONHASHSEED"] == "42"


def test_seedvc_reports_cli_failure(monkeypatch, tmp_path: Path):
    model = make_installation(tmp_path)

    def fake_run(command, **kwargs):
        return type("Completed", (), {"returncode": 1, "stdout": "", "stderr": "boom"})()

    monkeypatch.setattr("largesc_mimi_lab.identity.subprocess.run", fake_run)
    with pytest.raises(IdentityUnavailableError, match="boom"):
        run_seedvc_variant(
            np.zeros(2400, dtype=np.float32),
            tmp_path / "run",
            model_root=model,
            mode=IdentityMode.ANONYMIZE,
        )
