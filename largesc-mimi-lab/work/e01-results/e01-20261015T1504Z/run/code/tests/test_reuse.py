from pathlib import Path

import numpy as np

from largesc_mimi_lab.audio import write_wav
from largesc_mimi_lab.reuse import reuse_available, run_reuse_variant


def make_installation(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "RE-USE"
    site = tmp_path / "site"
    model.mkdir()
    (site / "mamba_ssm").mkdir(parents=True)
    for filename in ("inference.py", "config.json", "model.safetensors"):
        (model / filename).write_text("test", encoding="utf-8")
    return model, site


def test_reuse_available_requires_complete_installation(tmp_path: Path):
    model, site = make_installation(tmp_path)
    assert reuse_available(model, site)
    (model / "config.json").unlink()
    assert not reuse_available(model, site)


def test_run_reuse_variant_invokes_official_cli(monkeypatch, tmp_path: Path):
    model, site = make_installation(tmp_path)
    signal = np.linspace(-0.2, 0.2, 2400, dtype=np.float32)
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        output_dir = Path(command[command.index("--output_folder") + 1])
        write_wav(output_dir / "benchmark-mimi-loss.flac", signal, 24_000)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("largesc_mimi_lab.reuse.subprocess.run", fake_run)
    result = run_reuse_variant(
        signal,
        tmp_path / "run",
        model_root=model,
        site_packages=site,
        python_executable="python-test",
    )
    assert Path(result.output_path).exists()
    assert len(result.samples) == len(signal)
    assert captured["command"][0] == "python-test"
    assert captured["command"][1] == str(model / "inference.py")
    assert str(site) in captured["env"]["PYTHONPATH"]
