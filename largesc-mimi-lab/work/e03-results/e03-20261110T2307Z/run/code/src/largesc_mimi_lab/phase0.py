"""Utilidades puras de la Fase 0 (smoke MIMI independiente, sonda de codebooks, verificador).

Reglas de este módulo:

- No importa ``torch`` ni ``moshi`` a nivel de módulo: todo lo que los necesita
  los importa dentro de la función, así el módulo es importable y testeable en
  CPU sin modelo.
- No lee audio privado ni toca la red.
- No pasa por ``MimiRunner``: las funciones que reciben un modelo trabajan
  directamente sobre el ``MimiModel`` de ``moshi``.

Terminología fijada para la Fase 0: ``frame_rate × bits_por_token × K`` se llama
**tasa teórica bruta de tokens MIMI**. No es un bitrate efectivo de transmisión
(no incluye empaquetado, cabeceras, FEC ni pérdidas).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

RAW_TOKEN_RATE_LABEL = (
    "tasa teórica bruta de tokens MIMI = frame_rate × bits_por_token × K; "
    "no es bitrate efectivo de transmisión"
)

PHASE0_NOTES = (
    "Señal sintética armónica (tonos + ruido débil): no autoriza ninguna conclusión "
    "semántica, de inteligibilidad ni de identidad.",
    "Reducir codebooks valida el mecanismo del códec; no constituye comunicación semántica.",
    "Los tiempos (encode/decode/RTF) son de archivo completo, no latencia de streaming, "
    "y no forman parte del criterio de reproducibilidad.",
)


# --------------------------------------------------------------------------- #
# Tiempo, hashes
# --------------------------------------------------------------------------- #
def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sha256sums(directory: str | Path, files: Iterable[str | Path], name: str = "SHA256SUMS") -> Path:
    """Escribe ``<sha256>  <ruta relativa>`` por línea, formato compatible con ``sha256sum -c``."""
    directory = Path(directory)
    lines = []
    for file_path in sorted(Path(f) for f in files):
        if not file_path.is_file():
            continue
        try:
            relative = file_path.resolve().relative_to(directory.resolve())
        except ValueError:
            relative = Path(file_path.name)
        lines.append(f"{sha256_file(file_path)}  {relative.as_posix()}")
    target = directory / name
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


# --------------------------------------------------------------------------- #
# Métricas de señal (sin torch)
# --------------------------------------------------------------------------- #
def rms_dbfs(samples: np.ndarray) -> float:
    values = np.asarray(samples, dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0
    return 20.0 * math.log10(max(rms, 1e-12))


def si_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    """SI-SDR clásico (Le Roux et al.) sobre la longitud común; None si no es calculable."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    count = min(len(ref), len(est))
    if count == 0:
        return None
    ref, est = ref[:count], est[:count]
    ref = ref - ref.mean()
    est = est - est.mean()
    energy = float(np.dot(ref, ref))
    if energy < 1e-20 or not np.all(np.isfinite(est)):
        return None
    alpha = float(np.dot(est, ref)) / energy
    target = alpha * ref
    noise = est - target
    noise_energy = float(np.dot(noise, noise))
    return 10.0 * math.log10(max(float(np.dot(target, target)), 1e-20) / max(noise_energy, 1e-20))


def tone_peak_diagnostics(
    samples: np.ndarray,
    sample_rate: int,
    frequencies: Sequence[float] = (110.0, 220.0, 440.0),
    tolerance_hz: float = 10.0,
    prominence_db: float = 12.0,
) -> dict[str, Any]:
    """Prominencia (dB sobre la mediana espectral) del pico más alto en ±tolerance_hz de cada tono.

    Diagnóstico, no gate: sirve para ver si la reconstrucción conserva los parciales
    de la señal sintética. Con habla no tiene sentido. El umbral de 12 dB evita que
    el máximo de ~30 bins de ruido blanco (≈7–10 dB sobre la mediana) cuente como tono.
    """
    values = np.asarray(samples, dtype=np.float64)
    if values.size < 2 or not np.all(np.isfinite(values)):
        return {"available": False, "reason": "señal vacía o no finita", "peaks_db_over_median": {}}
    window = np.hanning(values.size)
    spectrum = np.abs(np.fft.rfft(values * window))
    magnitude_db = 20.0 * np.log10(np.maximum(spectrum, 1e-12))
    freqs = np.fft.rfftfreq(values.size, d=1.0 / sample_rate)
    median_db = float(np.median(magnitude_db))
    peaks: dict[str, float] = {}
    for frequency in frequencies:
        mask = np.abs(freqs - frequency) <= tolerance_hz
        if not mask.any():
            peaks[f"{frequency:g}"] = float("nan")
            continue
        peaks[f"{frequency:g}"] = float(np.max(magnitude_db[mask]) - median_db)
    return {
        "available": True,
        "tolerance_hz": tolerance_hz,
        "median_db": median_db,
        "peaks_db_over_median": peaks,
        "prominence_threshold_db": prominence_db,
        "all_peaks_prominent": bool(all(np.isfinite(v) and v >= prominence_db for v in peaks.values())),
    }


def reconstruction_gates(
    input_samples: np.ndarray,
    output_samples: np.ndarray,
    sample_rate: int,
    frame_size: int,
    *,
    silence_dbfs: float = -60.0,
    tone_frequencies: Sequence[float] | None = (110.0, 220.0, 440.0),
) -> dict[str, Any]:
    """Gates rígidos + diagnósticos con tolerancia para una reconstrucción.

    Gates (fallar cualquiera ⇒ ``ok=False``):
      - ``finite``: sin NaN/Inf.
      - ``non_empty``: hay muestras.
      - ``not_silent``: RMS > ``silence_dbfs`` (un decodificador muerto no cuenta como "no vacío").
      - ``duration_coherent``: |len(out) − len(in)| ≤ 2 frames (MIMI rellena hasta múltiplo de frame).
    Diagnósticos (nunca gates): longitud exacta esperada, SI-SDR, RMS, picos de tonos.
    """
    inp = np.asarray(input_samples, dtype=np.float32)
    out = np.asarray(output_samples, dtype=np.float32)
    finite = bool(out.size > 0 and np.all(np.isfinite(out)))
    non_empty = bool(out.size > 0)
    output_rms = rms_dbfs(out) if finite else float("-inf")
    not_silent = bool(finite and output_rms > silence_dbfs)
    length_delta = int(out.size - inp.size)
    duration_coherent = bool(abs(length_delta) <= 2 * frame_size)
    expected_padded = int(math.ceil(inp.size / frame_size) * frame_size) if inp.size else 0
    gates = {
        "finite": finite,
        "non_empty": non_empty,
        "not_silent": not_silent,
        "duration_coherent": duration_coherent,
    }
    diagnostics: dict[str, Any] = {
        "input_samples": int(inp.size),
        "output_samples": int(out.size),
        "length_delta_samples": length_delta,
        "expected_padded_samples": expected_padded,
        "matches_expected_padded_length": bool(out.size == expected_padded),
        "input_duration_seconds": inp.size / sample_rate,
        "output_duration_seconds": out.size / sample_rate,
        "rms_input_dbfs": rms_dbfs(inp) if inp.size else None,
        "rms_output_dbfs": output_rms if finite else None,
        "peak_abs_output": float(np.max(np.abs(out))) if finite else None,
        "si_sdr_db": si_sdr_db(inp, out) if finite else None,
        "silence_threshold_dbfs": silence_dbfs,
    }
    if tone_frequencies and finite:
        diagnostics["tone_peaks"] = tone_peak_diagnostics(out, sample_rate, tone_frequencies)
    return {"ok": all(gates.values()), "gates": gates, "diagnostics": diagnostics}


def raw_token_rate_bps(*, codebooks: int, frame_rate: float, bits_per_token: float) -> float:
    """Tasa teórica bruta de tokens MIMI en bit/s. Ver ``RAW_TOKEN_RATE_LABEL``."""
    return float(codebooks) * float(frame_rate) * float(bits_per_token)


# --------------------------------------------------------------------------- #
# Texto: WER / CER exploratorios
# --------------------------------------------------------------------------- #
_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", _PUNCTUATION.sub(" ", text.lower())).strip()


def edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for index, item in enumerate(reference, start=1):
        current = [index]
        for other_index, other in enumerate(hypothesis, start=1):
            current.append(min(current[-1] + 1, previous[other_index] + 1, previous[other_index - 1] + (item != other)))
        previous = current
    return previous[-1]


def wer_cer(reference: str, hypothesis: str) -> dict[str, Any]:
    """WER y CER normalizados (minúsculas, sin puntuación). Exploratorio; la referencia puede ser pseudo-ASR."""
    ref_norm, hyp_norm = normalize_text(reference), normalize_text(hypothesis)
    ref_words, hyp_words = ref_norm.split(), hyp_norm.split()
    ref_chars, hyp_chars = ref_norm.replace(" ", ""), hyp_norm.replace(" ", "")
    return {
        "wer": edit_distance(ref_words, hyp_words) / max(len(ref_words), 1),
        "cer": edit_distance(ref_chars, hyp_chars) / max(len(ref_chars), 1),
        "reference_words": len(ref_words),
        "hypothesis_words": len(hyp_words),
    }


# --------------------------------------------------------------------------- #
# Modelo MIMI (torch importado perezosamente)
# --------------------------------------------------------------------------- #
def normalize_device(device: str) -> str:
    """``moshi`` exige un dispositivo CUDA indexado; ``cuda`` → ``cuda:0``."""
    return "cuda:0" if device == "cuda" else device


def streaming_modules(model: Any) -> list[str]:
    """Nombres de submódulos con estado streaming activo (``_streaming_state is not None``)."""
    active: list[str] = []
    for name, module in model.named_modules():
        state = getattr(module, "_streaming_state", None)
        if state is not None:
            active.append(name or "<root>")
    return active


def ensure_stateless(model: Any) -> dict[str, Any]:
    """Garantiza que MIMI está en modo no-streaming (sin estado heredado) antes de encode/decode.

    API de ``moshi.modules.streaming.StreamingModule`` usada y documentada:
      - ``is_streaming`` / ``_streaming_state``: ``None`` fuera de un contexto ``streaming()``.
      - ``_stop_streaming()``: pone ``_streaming_state = None`` en todos los submódulos.
    En modo no-streaming ``MimiModel._encode_to_unquantized_latent`` y ``decode`` procesan la
    secuencia completa con relleno por llamada (``pad_for_conv1d``) y sin buffers persistentes,
    así que no hay estado causal que pueda heredarse entre llamadas. Se verifica, no se asume.
    """
    before = streaming_modules(model)
    if before:
        model._stop_streaming()
    after = streaming_modules(model)
    return {
        "api": "StreamingModule.is_streaming/_streaming_state; _stop_streaming() si hubiera estado",
        "streaming_modules_before": before,
        "streaming_modules_after": after,
        "stateless": not after and not bool(getattr(model, "is_streaming", False)),
    }


def model_facts(model: Any) -> dict[str, Any]:
    quantizer = model.quantizer
    cardinality = int(model.cardinality)
    facts: dict[str, Any] = {
        "frame_rate": float(model.frame_rate),
        "sample_rate": int(model.sample_rate),
        "frame_size": int(model.frame_size),
        "cardinality": cardinality,
        "bits_per_token": math.log2(cardinality),
        "num_codebooks_active": int(model.num_codebooks),
        "total_codebooks": int(model.total_codebooks),
        "quantizer_class": type(quantizer).__name__,
        "n_q_semantic": int(getattr(quantizer, "n_q_semantic", -1)),
        "rvq_rest_n_q": int(getattr(getattr(quantizer, "rvq_rest", None), "n_q", -1)),
        "is_streaming": bool(model.is_streaming),
    }
    return facts


def truncate_codebooks(codes: Any, codebooks: int) -> Any:
    """Truncado físico de la dimensión de codebooks: ``codes[:, :K]`` sobre ``[B, K_total, T]``.

    Nunca escribe ni sustituye índices (el 0 es un token válido de MIMI). Devuelve un
    tensor contiguo con exactamente las ``K`` primeras filas del encode original.
    """
    import torch

    if codes.dim() != 3:
        raise ValueError(f"Se esperaba un tensor [B, K, T]; recibido {tuple(codes.shape)}")
    total = int(codes.shape[1])
    if not 1 <= codebooks <= total:
        raise ValueError(f"codebooks debe estar en [1, {total}]; recibido {codebooks}")
    truncated = codes[:, :codebooks].contiguous()
    if not torch.equal(truncated, codes[:, :codebooks]):
        raise RuntimeError("El truncado alteró índices; abortando para no fabricar tokens.")
    return truncated


def tensor_sha256(tensor: Any) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return sha256_bytes(np.ascontiguousarray(array).tobytes())


def codes_summary(codes: Any) -> dict[str, Any]:
    return {
        "shape": [int(v) for v in codes.shape],
        "dtype": str(codes.dtype),
        "min_index": int(codes.min().item()) if codes.numel() else None,
        "max_index": int(codes.max().item()) if codes.numel() else None,
        "frames": int(codes.shape[-1]),
        "token_count": int(codes.numel()),
        "sha256": tensor_sha256(codes),
    }


def load_mimi(weight_path: str | Path, device: str, codebooks: int) -> Any:
    """Carga MIMI directamente con ``moshi.models.loaders.get_mimi`` (sin ``MimiRunner``).

    ``get_mimi`` llama a ``model.set_num_codebooks(codebooks)`` y a ``model.eval()``. El
    checkpoint debe ser un archivo local ya resuelto por el preflight; aquí no se toca la red.
    """
    from moshi.models import loaders

    model = loaders.get_mimi(str(weight_path), device=normalize_device(device), num_codebooks=codebooks)
    model.eval()
    return model


def to_waveform(samples: np.ndarray, device: str) -> Any:
    import torch

    return torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).view(1, 1, -1).to(normalize_device(device))


def synchronize(device: str) -> None:
    if normalize_device(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def to_numpy_audio(decoded: Any) -> np.ndarray:
    return decoded.squeeze().detach().cpu().numpy().astype(np.float32)
