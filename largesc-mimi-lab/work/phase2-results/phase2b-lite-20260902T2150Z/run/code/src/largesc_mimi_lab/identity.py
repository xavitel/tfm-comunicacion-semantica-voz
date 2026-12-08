from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from .audio import read_audio, write_wav


class IdentityUnavailableError(RuntimeError):
    """Raised when the isolated Seed-VC installation cannot run."""


class IdentityMode(str, Enum):
    PRESERVE = "preserve"
    ANONYMIZE = "anonymize"
    AUTHORIZED_TARGET = "authorized_target"


@dataclass(frozen=True)
class IdentityResult:
    samples: np.ndarray
    output_path: str
    inference_seconds: float
    mode: str
    model: str
    source_path: str
    target_reference: str | None
    seed: int
    command: tuple[str, ...]


SUPPORTED_SOURCE_AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".ogg", ".m4a", ".mp3"})


@dataclass(frozen=True)
class TemporarySourceUpload:
    """An authorized source upload held only by the active local session."""

    payload: bytes
    filename: str
    fingerprint: str


def prepare_temporary_source_upload(payload: bytes, filename: str, *, authorized: bool) -> TemporarySourceUpload:
    """Validate an opted-in source upload without adding it to a corpus or library."""
    if not authorized:
        raise ValueError("Confirma que tienes autorización para procesar esta voz antes de continuar.")
    safe_name = Path(filename).name
    if not safe_name or Path(safe_name).suffix.casefold() not in SUPPORTED_SOURCE_AUDIO_SUFFIXES:
        allowed = ", ".join(sorted(suffix.removeprefix(".").upper() for suffix in SUPPORTED_SOURCE_AUDIO_SUFFIXES))
        raise ValueError(f"Formato de audio no admitido. Usa: {allowed}.")
    if not payload:
        raise ValueError("El audio fuente está vacío.")
    return TemporarySourceUpload(payload, safe_name, hashlib.sha256(payload).hexdigest()[:16])


def seedvc_available(model_root: Path) -> bool:
    """Return true only when the official V2 entry point is present."""
    return (model_root / "inference_v2.py").is_file() and (model_root / "modules").is_dir()


def _output_audio_files(directory: Path, before: set[Path]) -> list[Path]:
    candidates = [
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.casefold() in {".wav", ".flac", ".mp3", ".ogg"}
    ]
    fresh = [path for path in candidates if path not in before]
    return sorted(fresh or candidates, key=lambda path: path.stat().st_mtime, reverse=True)


def run_seedvc_variant(
    samples: np.ndarray,
    output_dir: Path,
    *,
    model_root: Path,
    mode: IdentityMode | str,
    target_reference: Path | None = None,
    python_executable: Path | str = sys.executable,
    site_packages: Path | None = None,
    sample_rate: int = 24_000,
    diffusion_steps: int = 10,
    seed: int = 42,
    timeout_seconds: int = 900,
) -> IdentityResult:
    """Run Seed-VC V2 in an isolated subprocess and normalize its output.

    ``anonymize`` deliberately does not accept a target reference. The
    authorized-target path requires an explicit local reference file so the UI
    cannot silently use an unconsented voice.
    """
    selected_mode = IdentityMode(mode)
    if selected_mode is IdentityMode.PRESERVE:
        raise ValueError("El modo preserve no ejecuta Seed-VC; conserva el audio de entrada.")
    if not seedvc_available(model_root):
        raise IdentityUnavailableError(
            "Seed-VC V2 no está instalado por completo en esta instancia."
        )
    if selected_mode is IdentityMode.AUTHORIZED_TARGET:
        if target_reference is None or not target_reference.is_file():
            raise ValueError("La conversión autorizada necesita una referencia local de voz.")
    elif target_reference is not None:
        raise ValueError("La anonimización no debe recibir una referencia de voz.")

    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = output_dir / "input"
    generated_dir = output_dir / "generated"
    input_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)
    for directory in (input_dir, generated_dir):
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()

    input_path = input_dir / "source.wav"
    write_wav(input_path, np.asarray(samples, dtype=np.float32), sample_rate)
    before = set(generated_dir.rglob("*"))
    # The V2 entrypoint currently requires a target argument even when its
    # anonymization flag ignores the reference. Reusing the source as a dummy
    # target keeps that path explicit without introducing another voice.
    cli_target = target_reference if target_reference is not None else input_path
    command = [
        str(python_executable),
        str(model_root / "inference_v2.py"),
        "--source",
        str(input_path),
        "--target",
        str(cli_target),
        "--output",
        str(generated_dir),
        "--diffusion-steps",
        str(max(4, int(diffusion_steps))),
        "--intelligibility-cfg-rate",
        "0.7",
        "--similarity-cfg-rate",
        "0.7",
        "--convert-style",
        "false",
    ]
    if selected_mode is IdentityMode.ANONYMIZE:
        command.extend(["--anonymization-only", "true"])
    else:
        command.extend(["--target", str(target_reference)])

    env = os.environ.copy()
    # Keep Seed-VC's torch/transformers stack isolated from Streamlit and RE-USE.
    python_paths = [str(model_root)]
    if site_packages is not None:
        python_paths.insert(0, str(site_packages))
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["PYTHONHASHSEED"] = str(seed)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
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
        raise IdentityUnavailableError(f"Seed-VC falló: {detail[-1600:]}")

    outputs = _output_audio_files(generated_dir, before)
    if not outputs:
        raise IdentityUnavailableError("Seed-VC terminó sin producir un archivo de audio.")
    generated = outputs[0]
    restored, _ = read_audio(generated.read_bytes(), generated.name, sample_rate)
    canonical = output_dir / f"identity-{selected_mode.value}.wav"
    write_wav(canonical, restored, sample_rate)
    return IdentityResult(
        samples=restored,
        output_path=str(canonical),
        inference_seconds=elapsed,
        mode=selected_mode.value,
        model="seed-vc-v2",
        source_path=str(input_path),
        target_reference=str(target_reference) if target_reference else None,
        seed=seed,
        command=tuple(command),
    )
