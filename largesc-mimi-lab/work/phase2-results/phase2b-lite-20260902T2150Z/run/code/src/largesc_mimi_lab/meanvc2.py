from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .audio import read_audio, write_wav


class MeanVC2UnavailableError(RuntimeError):
    """Raised when the isolated MeanVC2 installation cannot run safely."""


MEANVC2_GITHUB_REVISION = "0d39c8ae416a37edb9884db67334e4b9d0c3e308"
MEANVC2_MODEL_REVISION = "39cdd19522fe896c227da691314d9a0e3b995486"
MEANVC2_GITHUB_URL = "https://github.com/ASLP-lab/MeanVC2"
MEANVC2_MODEL_URL = "https://huggingface.co/ASLP-lab/MeanVC2"
MEANVC2_LICENSE = "Apache-2.0 (declared by upstream README/model card)"
MEANVC2_FEATURE_FLAG = "LARGESC_ENABLE_MEANVC2"
MEANVC2_LAB_ECAPA_FLAG = "LARGESC_ENABLE_MEANVC2_LAB_ECAPA"
MEANVC2_SAMPLE_RATE = 24_000
MEANVC2_NATIVE_OUTPUT_RATE = 16_000
MEANVC2_MIN_VRAM_BYTES = 4 * 1024**3
# This remains intentionally bounded: it is an offline lab integration, not a
# streaming service.  The value is raised only in the versioned VM lab copy.
MEANVC2_MAX_DURATION_SECONDS = 90.0


# The LFS OIDs below are SHA-256 values returned by the official HF API for
# MEANVC2_MODEL_REVISION. They are intentionally duplicated in code so health
# checks still work after deployment, where the repository manifest is not
# shipped beside the app source.
MEANVC2_ARTIFACTS: tuple[dict[str, Any], ...] = (
    {
        "name": "meanvc2_120ms_40ms.safetensors",
        "relative_path": "ckpts/pretrained_models/meanvc2_120ms_40ms.safetensors",
        "source_path": "meanvc2_120ms_40ms.safetensors",
        "format": "safetensors",
        "size_bytes": 70_839_448,
        "sha256": "04ea21a4fb55400469e6004ae842c3e7f059f759e92946fb95123418cad5d818",
    },
    {
        "name": "meanvc2_40ms_40ms.safetensors",
        "relative_path": "ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors",
        "source_path": "meanvc2_40ms_40ms.safetensors",
        "format": "safetensors",
        "size_bytes": 70_839_448,
        "sha256": "01caafec9a3991a5514df9412952d24ae3370406358a01e20e03df41f2f5d515",
    },
    {
        "name": "fastu2pp_80ms.pt",
        "relative_path": "preprocess/ckpts/fastu2pp_80ms.pt",
        "source_path": "fastu2pp_80ms.pt",
        "format": "torchscript-zip (must pass torch.jit.load; not pickle)",
        "size_bytes": 246_292_087,
        "sha256": "4338739bd13e0f7718276373e9547ce1f9aa02ec0867452860df9e837f90e4d2",
    },
    {
        "name": "fastu2pp_160ms.pt",
        "relative_path": "preprocess/ckpts/fastu2pp_160ms.pt",
        "source_path": "fastu2pp_160ms.pt",
        "format": "torchscript-zip (must pass torch.jit.load; not pickle)",
        "size_bytes": 246_275_643,
        "sha256": "9a372c1b7178f564a15da1cd36901d7d0c9081a2fabf53cb6cc0d971deca4928",
    },
    {
        "name": "vocos.pt",
        "relative_path": "ckpts/vocos/vocos.pt",
        "source_path": "vocos.pt",
        "format": "torchscript-zip (must pass torch.jit.load; not pickle)",
        "size_bytes": 33_223_674,
        "sha256": "df1f2ba9f7ac35c96832579421ee1ed913a68c3a1d2f8a6536739f902f194a93",
    },
    {
        "name": "config_120ms_40ms.json",
        "relative_path": "src/config/config_120ms_40ms.json",
        "source_path": "config_120ms_40ms.json",
        "format": "JSON",
        "size_bytes": 285,
        "sha256": "7c5a07dea3ec1180f79a9f01fe55f5c3bd09d219ed0936d4ea178c116b295d49",
    },
    {
        "name": "config_40ms_40ms.json",
        "relative_path": "src/config/config_40ms_40ms.json",
        "source_path": "config_40ms_40ms.json",
        "format": "JSON",
        "size_bytes": 284,
        "sha256": "1207e631961b8b0a983f248b77dee0d9b8441c521c8955ffbec89d251064ba43",
    },
)

# These are deliberately not downloaded by this integration. The official
# e2e script requires them, but they are outside ASLP-lab/MeanVC2 and include
# pickle-based .pt/.pth loading. Until a separately approved, non-pickle
# provenance is available, this is a hard safety stop.
MEANVC2_EXTERNAL_BLOCKERS: tuple[str, ...] = (
    "Microsoft WavLM-Large checkpoint (external to ASLP-lab/MeanVC2)",
    "Google Drive ECAPA fine-tuned checkpoint wavlm_large_finetune.pth (pickle-based)",
    "Any FunASR/ModelScope auto-download used by upstream runtime",
)
MEANVC2_DISALLOWED_WEIGHT_NAMES = frozenset(
    {"wavlm_large.pt", "wavlm_large_cfg.pt", "wavlm_large_finetune.pth"}
)
MEANVC2_LAB_ECAPA_ARTIFACTS: tuple[dict[str, Any], ...] = (
    {
        "name": "wavlm_large_finetune.pth",
        "relative_path": "external/aslp-ecapa/wavlm_large_finetune.pth",
        "size_bytes": 1_301_926_579,
        "sha256": "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
    },
    {
        "name": "wavlm_large_cfg.json",
        "relative_path": "external/microsoft-wavlm-large/wavlm_large_cfg.json",
        "size_bytes": 0,
        "sha256": "91cb8d9128179e3718c5373ce183d988f0ce84448e8e8861e204824c321f4a2b",
    },
)


@dataclass(frozen=True)
class MeanVC2Health:
    enabled: bool
    ready: bool
    reason: str
    artifact_status: dict[str, str]
    runtime: dict[str, Any]
    blocked_assets: tuple[str, ...]
    github_revision: str = MEANVC2_GITHUB_REVISION
    model_revision: str = MEANVC2_MODEL_REVISION


@dataclass(frozen=True)
class MeanVC2Result:
    samples: np.ndarray
    output_path: str
    inference_seconds: float
    duration_seconds: float
    rtf: float
    mode: str
    model: str
    model_revision: str
    source_path: str
    target_reference: str
    seed: int
    sample_rate: int
    native_output_sample_rate: int
    command: tuple[str, ...]


def meanvc2_feature_enabled(value: str | None = None) -> bool:
    raw = os.getenv(MEANVC2_FEATURE_FLAG, "0") if value is None else value
    return raw.strip().casefold() in {"1", "true", "yes", "on"}


def meanvc2_lab_ecapa_enabled(value: str | None = None) -> bool:
    raw = os.getenv(MEANVC2_LAB_ECAPA_FLAG, "0") if value is None else value
    return raw.strip().casefold() in {"1", "true", "yes", "on"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_status(model_root: Path) -> dict[str, str]:
    status: dict[str, str] = {}
    for artifact in MEANVC2_ARTIFACTS:
        path = model_root / artifact["relative_path"]
        key = artifact["name"]
        if not path.is_file():
            status[key] = "missing"
            continue
        size = path.stat().st_size
        if size != artifact["size_bytes"]:
            status[key] = f"size mismatch: {size} != {artifact['size_bytes']}"
            continue
        actual = _sha256_file(path)
        status[key] = "ok" if actual == artifact["sha256"] else f"sha256 mismatch: {actual}"
    return status


def _required_artifact_names(model: str) -> frozenset[str]:
    if model == "40ms":
        return frozenset({
            "meanvc2_40ms_40ms.safetensors",
            "fastu2pp_80ms.pt",
            "vocos.pt",
            "config_40ms_40ms.json",
        })
    return frozenset({
        "meanvc2_120ms_40ms.safetensors",
        "fastu2pp_160ms.pt",
        "vocos.pt",
        "config_120ms_40ms.json",
    })


def _probe_runtime(python_executable: Path | str) -> dict[str, Any]:
    probe = (
        "import json, shutil, sys\n"
        "result = {'python': sys.version.split()[0], 'executable': sys.executable}\n"
        "try:\n"
        " import torch, torchaudio\n"
        " result.update({'torch': torch.__version__, 'torchaudio': torchaudio.__version__, 'cuda': bool(torch.cuda.is_available()), 'cudnn': bool(torch.backends.cudnn.is_available()), 'cudnn_version': torch.backends.cudnn.version(), 'cuda_version': torch.version.cuda})\n"
        " if torch.cuda.is_available():\n"
        "  props = torch.cuda.get_device_properties(0)\n"
        "  result.update({'device': props.name, 'vram_bytes': int(props.total_memory)})\n"
        "except Exception as exc:\n"
        " result.update({'error': f'{type(exc).__name__}: {exc}'})\n"
        "result['ffmpeg'] = shutil.which('ffmpeg') is not None\n"
        "print(json.dumps(result))\n"
    )
    try:
        probe_env = os.environ.copy()
        # The web process adds its own site-packages. Do not leak that path
        # into MeanVC2's isolated interpreter, or it can mask its Torch build.
        probe_env.pop("PYTHONPATH", None)
        probe_env.pop("PYTHONHOME", None)
        completed = subprocess.run(
            [str(python_executable), "-c", probe],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=probe_env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"runtime probe failed: {type(exc).__name__}: {exc}"}
    if completed.returncode != 0:
        return {"error": f"runtime probe exit {completed.returncode}: {(completed.stderr or completed.stdout).strip()[-800:]}"}
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"error": f"runtime probe returned invalid JSON: {completed.stdout[-800:]}"}


def check_meanvc2_health(
    model_root: Path,
    python_executable: Path | str,
    *,
    enabled: bool | None = None,
    model: str = "120ms",
    min_vram_bytes: int = MEANVC2_MIN_VRAM_BYTES,
) -> MeanVC2Health:
    """Perform a safe, no-inference health check for the isolated MeanVC2 path."""
    flag = meanvc2_feature_enabled() if enabled is None else bool(enabled)
    if not flag:
        return MeanVC2Health(
            enabled=False,
            ready=False,
            reason=f"MeanVC2 está deshabilitado por feature flag ({MEANVC2_FEATURE_FLAG}=0).",
            artifact_status={},
            runtime={},
            blocked_assets=MEANVC2_EXTERNAL_BLOCKERS,
        )
    if model not in {"120ms", "40ms"}:
        return MeanVC2Health(
            enabled=True,
            ready=False,
            reason=f"Modelo MeanVC2 no admitido: {model}",
            artifact_status={},
            runtime={},
            blocked_assets=MEANVC2_EXTERNAL_BLOCKERS,
        )

    model_root = Path(model_root)
    artifacts = _artifact_status(model_root) if model_root.is_dir() else {a["name"]: "model directory missing" for a in MEANVC2_ARTIFACTS}
    required = _required_artifact_names(model)
    problems = [f"{name}: {artifacts[name]}" for name in required if artifacts.get(name) != "ok"]
    entrypoint = model_root / "src" / "infer" / "infer_e2e.py"
    if not entrypoint.is_file():
        problems.append("official src/infer/infer_e2e.py is missing")

    provenance_path = model_root / "meanvc2-provenance.json"
    provenance: dict[str, Any] = {}
    if not provenance_path.is_file():
        problems.append("meanvc2-provenance.json is missing")
    else:
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"invalid provenance file: {exc}")
    if provenance.get("github_revision") != MEANVC2_GITHUB_REVISION:
        problems.append("GitHub source revision is not the pinned official revision")
    if provenance.get("model_revision") != MEANVC2_MODEL_REVISION:
        problems.append("Hugging Face model revision is not the pinned official revision")
    if provenance.get("license") != MEANVC2_LICENSE:
        problems.append("license provenance is missing or changed")

    lab_ecapa = meanvc2_lab_ecapa_enabled()
    blocked = tuple(
        str(path.relative_to(model_root))
        for path in model_root.rglob("*")
        if path.is_file() and path.name in MEANVC2_DISALLOWED_WEIGHT_NAMES
    )
    if blocked and not lab_ecapa:
        problems.append("disallowed external/pickle weight present: " + ", ".join(blocked))
    if lab_ecapa:
        for artifact in MEANVC2_LAB_ECAPA_ARTIFACTS:
            path = model_root / artifact["relative_path"]
            if not path.is_file():
                problems.append(f"lab ECAPA asset missing: {artifact['name']}")
                continue
            if artifact["size_bytes"] and path.stat().st_size != artifact["size_bytes"]:
                problems.append(f"lab ECAPA asset size mismatch: {artifact['name']}")
                continue
            if _sha256_file(path) != artifact["sha256"]:
                problems.append(f"lab ECAPA asset sha256 mismatch: {artifact['name']}")
    structural_problem_count = len(problems)
    # The official e2e path cannot work with only ASLP-lab/MeanVC2 artifacts:
    # it explicitly needs the external speaker encoder assets above. Keep this
    # as a visible blocker instead of silently substituting another speaker model.
    if not lab_ecapa:
        problems.extend(MEANVC2_EXTERNAL_BLOCKERS)

    # External provenance remains a hard activation gate, but it must not hide
    # the independent Python/Torch/CUDA evidence required by the preflight.
    runtime = _probe_runtime(python_executable) if structural_problem_count == 0 else {}
    accepted_python = ("3.10", "3.11") if lab_ecapa else ("3.11",)
    if not runtime.get("python", "").startswith(accepted_python):
        problems.append(f"MeanVC2 requires Python {' or '.join(accepted_python)}; found {runtime.get('python', 'unknown')}")
    if not str(runtime.get("torch", "")).startswith("2.5.1"):
        problems.append(f"MeanVC2 requires PyTorch 2.5.1; found {runtime.get('torch', 'missing')}")
    if not str(runtime.get("torchaudio", "")).startswith("2.5.1"):
        problems.append(f"MeanVC2 requires torchaudio 2.5.1; found {runtime.get('torchaudio', 'missing')}")
    if not runtime.get("cuda"):
        problems.append("CUDA is unavailable; CPU fallback is forbidden")
    if not runtime.get("cudnn"):
        problems.append("cuDNN is unavailable")
    if int(runtime.get("vram_bytes", 0) or 0) < min_vram_bytes:
        problems.append(f"VRAM is below {min_vram_bytes / 1024**3:.1f} GiB")
    if not runtime.get("ffmpeg"):
        problems.append("FFmpeg is unavailable")

    summary = []
    if MEANVC2_EXTERNAL_BLOCKERS and not lab_ecapa:
        summary.append("external asset gate: " + MEANVC2_EXTERNAL_BLOCKERS[0])
    summary.extend(problems[:7])
    return MeanVC2Health(
        enabled=True,
        ready=not problems,
        reason="ok" if not problems else "; ".join(summary),
        artifact_status=artifacts,
        runtime=runtime,
        blocked_assets=() if lab_ecapa else (blocked or MEANVC2_EXTERNAL_BLOCKERS),
    )


def meanvc2_available(model_root: Path, python_executable: Path | str, *, enabled: bool | None = None, model: str = "120ms") -> bool:
    return check_meanvc2_health(model_root, python_executable, enabled=enabled, model=model).ready


def _clean_run_dirs(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = output_dir / "input"
    generated_dir = output_dir / "generated"
    for directory in (input_dir, generated_dir):
        directory.mkdir(parents=True, exist_ok=True)
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()
    return input_dir, generated_dir


def run_meanvc2_variant(
    samples: np.ndarray,
    output_dir: Path,
    *,
    model_root: Path,
    target_reference: Path | None,
    python_executable: Path | str,
    site_packages: Path | None = None,
    sample_rate: int = MEANVC2_SAMPLE_RATE,
    model: str = "120ms",
    steps: int = 3,
    seed: int = 42,
    timeout_seconds: int = 900,
    device: str = "cuda:0",
) -> MeanVC2Result:
    """Run MeanVC2's official file-based e2e entrypoint in its own process.

    MeanVC2 is intentionally limited to authorized-target/offline-file mode.
    The adapter always asks for CUDA and sets offline model-cache variables so
    a missing dependency cannot trigger a network fetch or CPU fallback.
    """
    if not meanvc2_feature_enabled():
        raise MeanVC2UnavailableError(f"MeanVC2 está deshabilitado ({MEANVC2_FEATURE_FLAG}=0).")
    if device != "cuda:0":
        raise MeanVC2UnavailableError("MeanVC2 sólo se permite con device=cuda:0; no se admite fallback a CPU.")
    if model not in {"120ms", "40ms"}:
        raise ValueError("Modelo MeanVC2 no admitido; usa 120ms o 40ms.")
    if target_reference is None or not Path(target_reference).is_file():
        raise ValueError("MeanVC2 necesita una referencia local autorizada de voz.")
    source = np.asarray(samples, dtype=np.float32)
    if source.ndim != 1 or source.size == 0:
        raise ValueError("MeanVC2 necesita audio fuente mono no vacío.")
    if not np.isfinite(source).all():
        raise ValueError("El audio fuente contiene valores no finitos.")
    if sample_rate != MEANVC2_SAMPLE_RATE:
        raise ValueError("MeanVC2 recibe la señal canónica mono a 24 kHz.")
    if source.size / sample_rate > MEANVC2_MAX_DURATION_SECONDS:
        raise ValueError(
            f"MeanVC2 limita esta integración offline a {MEANVC2_MAX_DURATION_SECONDS:g} s por ejecución."
        )
    health = check_meanvc2_health(Path(model_root), python_executable, model=model)
    if not health.ready:
        raise MeanVC2UnavailableError(f"MeanVC2 no está listo: {health.reason}")

    input_dir, generated_dir = _clean_run_dirs(Path(output_dir))
    input_path = input_dir / "source.wav"
    target_path = input_dir / "target.wav"
    output_path = generated_dir / "converted-16khz.wav"
    canonical = Path(output_dir) / "identity-authorized_target-meanvc2.wav"
    write_wav(input_path, source, sample_rate)
    try:
        target_samples, _ = read_audio(Path(target_reference).read_bytes(), Path(target_reference).name, MEANVC2_NATIVE_OUTPUT_RATE)
    except (OSError, ValueError) as exc:
        raise ValueError(f"No se pudo normalizar la referencia autorizada para MeanVC2: {exc}") from exc
    write_wav(target_path, target_samples, MEANVC2_NATIVE_OUTPUT_RATE)

    runner = Path(__file__).with_name("meanvc2_subprocess.py")
    if not runner.is_file():
        raise MeanVC2UnavailableError("Falta el runner aislado de MeanVC2 en la aplicación.")
    command = [
        str(python_executable),
        "-m",
        "largesc_mimi_lab.meanvc2_subprocess",
        "--meanvc-root",
        str(Path(model_root)),
        "--source-wav",
        str(input_path),
        "--target-wav",
        str(target_path),
        "--output-wav",
        str(output_path),
        "--model",
        model,
        "--steps",
        str(max(1, int(steps))),
        "--device",
        device,
        "--seed",
        str(int(seed)),
    ]
    env = os.environ.copy()
    # Run the bridge as a module. Executing its file path directly puts the
    # package directory first on sys.path, where this project's types.py can
    # shadow Python's standard-library types module.
    python_paths = [str(Path(__file__).resolve().parents[1]), str(Path(model_root))]
    # Do not inject the web app's site-packages here: that environment can be
    # built for a different Python ABI than the dedicated MeanVC2 venv.
    # site_packages remains accepted for adapter-call compatibility only.
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["PYTHONHASHSEED"] = str(int(seed))
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["MODELSCOPE_OFFLINE"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=Path(model_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MeanVC2UnavailableError(f"MeanVC2 superó el timeout de {timeout_seconds} s.") from exc
    except OSError as exc:
        raise MeanVC2UnavailableError(f"No se pudo iniciar el entorno aislado de MeanVC2: {exc}") from exc
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "error desconocido").strip()
        raise MeanVC2UnavailableError(f"MeanVC2 falló en modo archivo: {detail[-1600:]}")
    if not output_path.is_file():
        raise MeanVC2UnavailableError("MeanVC2 terminó sin producir el WAV esperado.")
    try:
        restored, _ = read_audio(output_path.read_bytes(), output_path.name, sample_rate)
    except (OSError, ValueError) as exc:
        raise MeanVC2UnavailableError(f"La salida de MeanVC2 no es audio mono 24 kHz válido: {exc}") from exc
    if restored.size == 0 or not np.isfinite(restored).all():
        raise MeanVC2UnavailableError("La salida de MeanVC2 está vacía o contiene valores no finitos.")
    write_wav(canonical, restored, sample_rate)
    duration = float(len(source) / sample_rate)
    return MeanVC2Result(
        samples=restored,
        output_path=str(canonical),
        inference_seconds=elapsed,
        duration_seconds=duration,
        rtf=elapsed / max(duration, 1e-9),
        mode="authorized_target",
        model=f"meanvc2-{model}-offline-experimental",
        model_revision=MEANVC2_MODEL_REVISION,
        source_path=str(input_path),
        target_reference=str(target_reference),
        seed=int(seed),
        sample_rate=sample_rate,
        native_output_sample_rate=MEANVC2_NATIVE_OUTPUT_RATE,
        command=tuple(command),
    )
