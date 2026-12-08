"""Network-free preflight checks and provenance helpers for the Fase 0 MIMI smoke.

Nothing here downloads weights, reads private audio, or touches MeanVC2,
Seed-VC, Moshi/LoRA, RE-USE or any streaming path. ``check_mimi_local_weights``
only inspects the filesystem and the local Hugging Face cache
(``local_files_only=True``); a cache miss is reported as ``not ready`` instead
of triggering a download.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

_SOURCE_FILES_FOR_FINGERPRINT = ("runner.py", "preflight.py", "types.py", "audio.py")


class MimiWeightsUnavailableError(RuntimeError):
    """Raised when local MIMI weights cannot be resolved without a network call."""


@dataclass(frozen=True)
class MimiWeightsPreflight:
    ready: bool
    reason: str
    source: str
    weight_path: str | None = None
    repo: str | None = None
    filename: str | None = None


def check_mimi_local_weights(
    checkpoint_path: str | Path | None = None,
    *,
    repo: str | None = None,
    filename: str | None = None,
    downloader: Callable[[str, str], str] | None = None,
) -> MimiWeightsPreflight:
    """Resolve local MIMI weights without ever attempting a network download.

    Two sources are accepted, in this order:

    1. ``checkpoint_path``: an explicit local file, e.g. a checkpoint already
       staged on an AWS instance.
    2. The local Hugging Face hub cache, probed with ``local_files_only=True``
       so a cache miss raises instead of downloading.
    """
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.is_file():
            return MimiWeightsPreflight(False, f"El checkpoint explícito no existe: {path}", "explicit_checkpoint")
        return MimiWeightsPreflight(True, f"Checkpoint local encontrado: {path}", "explicit_checkpoint", str(path))

    if repo is None or filename is None:
        try:
            from moshi.models import loaders
        except ImportError as exc:
            return MimiWeightsPreflight(False, f"Falta el paquete moshi para resolver los pesos locales: {exc}", "unavailable")
        repo = repo or loaders.DEFAULT_REPO
        filename = filename or loaders.MIMI_NAME

    if downloader is None:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            return MimiWeightsPreflight(False, f"Falta huggingface_hub para resolver los pesos locales: {exc}", "unavailable", None, repo, filename)
        downloader = lambda r, f: hf_hub_download(r, f, local_files_only=True)

    try:
        weight_path = downloader(repo, filename)
    except Exception as exc:
        return MimiWeightsPreflight(
            False,
            f"No hay pesos MIMI en la caché local de Hugging Face ({repo}/{filename}). No se intentará descargar: {exc}",
            "local_hf_cache",
            None,
            repo,
            filename,
        )
    return MimiWeightsPreflight(True, f"Pesos MIMI encontrados en caché local: {weight_path}", "local_hf_cache", weight_path, repo, filename)


def require_mimi_local_weights(checkpoint_path: str | Path | None = None) -> MimiWeightsPreflight:
    """Same as ``check_mimi_local_weights`` but raises instead of returning a not-ready result."""
    result = check_mimi_local_weights(checkpoint_path)
    if not result.ready:
        raise MimiWeightsUnavailableError(result.reason)
    return result


def synthetic_clean_audio(duration_seconds: float = 1.5, sample_rate: int = 24_000, seed: int = 0) -> np.ndarray:
    """Deterministic, locally generated speech-like proxy signal; never reads real audio."""
    if not 1.0 <= duration_seconds <= 2.0:
        raise ValueError("duration_seconds debe estar entre 1.0 y 2.0 s para el smoke acotado de Fase 0.")
    frame_count = round(duration_seconds * sample_rate)
    t = np.arange(frame_count, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed)
    tone = sum(0.05 * np.sin(2 * np.pi * frequency * t + rng.uniform(0, 2 * np.pi)) for frequency in (110.0, 220.0, 440.0))
    noise = rng.normal(scale=0.01, size=frame_count)
    signal = (tone + noise).astype(np.float32)
    peak = float(np.max(np.abs(signal))) or 1.0
    return (signal / peak * 0.2).astype(np.float32)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_file_provenance(path: str | Path) -> dict[str, Any]:
    """Hash and size of a local model file, recorded only when that file is actually used."""
    resolved = Path(path)
    return {"path": str(resolved), "size_bytes": resolved.stat().st_size, "sha256": _sha256_file(resolved)}


def code_fingerprint(package_dir: Path | None = None) -> dict[str, Any]:
    """Reproducible code identity, with a hash-based fallback when there is no git checkout."""
    package_dir = package_dir or Path(__file__).resolve().parent
    commit, dirty = None, None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=package_dir, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=package_dir, capture_output=True, text=True, timeout=5, check=True).stdout
        dirty = bool(status.strip())
    except Exception:
        commit, dirty = None, None
    digest = hashlib.sha256()
    for name in sorted(_SOURCE_FILES_FOR_FINGERPRINT):
        candidate = package_dir / name
        if candidate.is_file():
            digest.update(name.encode("utf-8"))
            digest.update(candidate.read_bytes())
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "source_sha256": digest.hexdigest(),
        "fingerprinted_files": sorted(_SOURCE_FILES_FOR_FINGERPRINT),
    }


def runtime_versions() -> dict[str, Any]:
    """Best-effort, import-safe capture of Python/Torch/CUDA versions."""
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if info["cuda_available"]:
            info["cuda_device_name"] = torch.cuda.get_device_properties(0).name
    except ImportError:
        info["torch"] = None
        info["cuda_available"] = False
        info["cuda_version"] = None
    try:
        import moshi
        info["moshi"] = getattr(moshi, "__version__", "unknown")
    except ImportError:
        info["moshi"] = None
    return info
