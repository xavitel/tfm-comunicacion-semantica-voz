from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import read_audio, write_wav


class ReuseUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReuseResult:
    samples: np.ndarray
    output_path: str
    inference_seconds: float


def reuse_available(model_root: Path, site_packages: Path) -> bool:
    required = (
        model_root / "inference.py",
        model_root / "config.json",
        model_root / "model.safetensors",
        site_packages / "mamba_ssm",
    )
    return all(path.exists() for path in required)


def run_reuse_variant(
    samples: np.ndarray,
    output_dir: Path,
    *,
    model_root: Path,
    site_packages: Path,
    python_executable: Path | str = sys.executable,
    timeout_seconds: int = 300,
) -> ReuseResult:
    """Run the official RE-USE inference over one canonical 24 kHz signal."""
    if not reuse_available(model_root, site_packages):
        raise ReuseUnavailableError("RE-USE no está instalado por completo en esta instancia.")

    input_dir = output_dir / "input"
    restored_dir = output_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    restored_dir.mkdir(parents=True, exist_ok=True)
    for directory in (input_dir, restored_dir):
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()

    input_path = input_dir / "benchmark-mimi-loss.wav"
    write_wav(input_path, samples, 24_000)
    command = [
        str(python_executable),
        str(model_root / "inference.py"),
        "--input_folder",
        str(input_dir),
        "--output_folder",
        str(restored_dir),
        "--config",
        str(model_root / "config.json"),
        "--checkpoint_file",
        str(model_root / "model.safetensors"),
    ]
    env = os.environ.copy()
    # RE-USE has a deliberately isolated dependency target. Inheriting the
    # Streamlit PYTHONPATH can shadow its compatible Transformers/tokenizers
    # stack with unrelated web dependencies.
    env["PYTHONPATH"] = os.pathsep.join([str(site_packages), str(model_root)])
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=model_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "error desconocido").strip()
        raise ReuseUnavailableError(f"RE-USE falló: {detail[-1200:]}")

    outputs = sorted(restored_dir.glob("*.flac"))
    if len(outputs) != 1:
        raise ReuseUnavailableError(
            f"RE-USE debía producir un FLAC y produjo {len(outputs)}."
        )
    restored, _ = read_audio(outputs[0].read_bytes(), outputs[0].name, 24_000)
    return ReuseResult(restored, str(outputs[0]), elapsed)
