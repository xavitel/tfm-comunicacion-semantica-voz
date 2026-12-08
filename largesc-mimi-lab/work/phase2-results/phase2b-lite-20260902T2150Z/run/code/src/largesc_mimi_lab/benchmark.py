from __future__ import annotations

import json
import platform
import time
import uuid
from pathlib import Path

import numpy as np

from .audio import energy_correlation, read_audio, rms_dbfs, write_wav
from .corpus import load_manifest
from .types import ChannelConfig
from .opus import run_opus_variant
from .types import CodecConfig, ExperimentResult, VariantMetrics, VariantResult
from .vad import detect_voice, metric_applicability
from .network import effective_bitrate, loss_mask


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    count = min(len(ref), len(est))
    if count < 2:
        return None
    ref, est = ref[:count] - ref[:count].mean(), est[:count] - est[:count].mean()
    scale = float(np.dot(est, ref) / max(np.dot(ref, ref), 1e-12))
    target = scale * ref
    noise = est - target
    return float(10 * np.log10(max(np.dot(target, target), 1e-12) / max(np.dot(noise, noise), 1e-12)))


def make_environment() -> dict[str, str]:
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__}


def run_opus_benchmark(manifest_path: Path, output_dir: Path, *, case_slug: str, bitrate_bps: int = 12_000, channel: ChannelConfig = ChannelConfig()) -> ExperimentResult:
    cases = load_manifest(manifest_path)
    case = next((item for item in cases if item.slug == case_slug), None)
    if case is None:
        raise ValueError(f"No existe el caso {case_slug} en el manifiesto.")
    data = Path(case.path).read_bytes()
    samples, info = read_audio(data, Path(case.path).name)
    vad = detect_voice(samples, info.sample_rate)
    applicability = metric_applicability(vad)
    experiment_id = f"benchmark-{uuid.uuid4().hex[:12]}"
    destination = output_dir / experiment_id
    destination.mkdir(parents=True, exist_ok=True)
    variants: list[VariantResult] = []
    decoded, metrics, packets = run_opus_variant(samples, channel, bitrate_bps, info.sample_rate)
    metrics.energy_correlation = energy_correlation(samples, decoded, info.sample_rate)
    metrics.si_sdr_db = si_sdr(samples, decoded)
    metrics.vad = vad
    write_wav(destination / "opus.wav", decoded, info.sample_rate)
    (destination / "channel.json").write_text(json.dumps({"loss_mask": [packet.lost for packet in packets], "applicability": applicability}, indent=2), encoding="utf-8")
    variants.append(VariantResult(f"Opus {bitrate_bps // 1000} kbps", CodecConfig("opus", info.sample_rate, 20, bitrate_bps), channel, metrics, str(destination / "opus.wav")))
    return ExperimentResult(1, experiment_id, case, variants, make_environment(), str(destination))


def run_mimi_loss_variant(runner, samples: np.ndarray, input_filename: str, output_dir: Path, *, channel: ChannelConfig = ChannelConfig()) -> tuple[np.ndarray, VariantMetrics, np.ndarray]:
    """Run one clean MIMI encode, then conceal lost logical frames."""
    input_path = output_dir / "benchmark-input.wav"
    write_wav(input_path, samples, runner.config.sample_rate)
    clean = runner.run(input_path.read_bytes(), input_path.name, output_dir, source="benchmark", include_asr=False)
    codes = np.load(clean.codes_path)
    frames_per_packet = max(1, round(channel.packet_duration_ms / runner.config.frame_duration_ms))
    logical_count = (codes.shape[-1] + frames_per_packet - 1) // frames_per_packet
    mask = loss_mask(logical_count, channel)
    missing = {frame for packet, lost in enumerate(mask) if lost for frame in range(packet * frames_per_packet, min(codes.shape[-1], (packet + 1) * frames_per_packet))}
    start = time.perf_counter()
    decoded = runner.decode_token_frames(codes, missing, channel.concealment)
    decode_seconds = time.perf_counter() - start
    payload = codes.size * 11 / 8
    duration = len(samples) / runner.config.sample_rate
    metrics = VariantMetrics("mimi", payload * 8 / max(duration, 1e-9), effective_bitrate(int(payload), logical_count, duration), logical_count, int(mask.sum()), clean.metrics.encode_seconds, decode_seconds, (clean.metrics.encode_seconds + decode_seconds) / max(duration, 1e-9), energy_correlation(samples, decoded, runner.config.sample_rate), si_sdr(samples, decoded), detect_voice(samples, runner.config.sample_rate))
    return decoded[:len(samples)], metrics, mask


def opus_performance(samples: np.ndarray, *, bitrate_bps: int = 12_000, warmup: int = 3, repeats: int = 20, sample_rate: int = 24_000) -> dict[str, object]:
    """Measure Opus after warm-up and report p50/p95 timings and RTF."""
    config = ChannelConfig(packet_duration_ms=80)
    for _ in range(max(0, warmup)):
        run_opus_variant(samples, config, bitrate_bps, sample_rate)
    rows = [run_opus_variant(samples, config, bitrate_bps, sample_rate)[1] for _ in range(max(1, repeats))]
    def percentile(values: list[float], quantile: float) -> float:
        return float(np.percentile(np.asarray(values, dtype=np.float64), quantile))
    encode = [float(row.encode_seconds or 0.0) for row in rows]
    decode = [float(row.decode_seconds or 0.0) for row in rows]
    rtf = [float(row.rtf or 0.0) for row in rows]
    return {"warmup": warmup, "repeats": repeats, "encode_p50": percentile(encode, 50), "encode_p95": percentile(encode, 95), "decode_p50": percentile(decode, 50), "decode_p95": percentile(decode, 95), "rtf_p50": percentile(rtf, 50), "rtf_p95": percentile(rtf, 95)}


def save_experiment(result: ExperimentResult, output_path: Path) -> None:
    def encode(value):
        if hasattr(value, "value"):
            return value.value
        if hasattr(value, "__dict__"):
            return {key: encode(item) for key, item in value.__dict__.items()}
        if isinstance(value, list):
            return [encode(item) for item in value]
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        return value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(encode(result), ensure_ascii=False, indent=2), encoding="utf-8")
