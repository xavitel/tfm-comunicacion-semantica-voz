"""Tests CPU, sin red, sin modelo, del harness independiente de Fase 0 y sus utilidades."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from largesc_mimi_lab import phase0
from largesc_mimi_lab.preflight import MimiWeightsPreflight, synthetic_clean_audio

ROOT = Path(__file__).resolve().parents[1]
SMOKE_PATH = ROOT / "scripts" / "mimi-clean-smoke.py"


def _load_smoke_module():
    spec = importlib.util.spec_from_file_location("mimi_clean_smoke", SMOKE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Utilidades puras
# --------------------------------------------------------------------------- #
def test_raw_token_rate_is_frame_rate_times_bits_times_codebooks() -> None:
    assert phase0.raw_token_rate_bps(codebooks=8, frame_rate=12.5, bits_per_token=11) == 1100.0
    assert phase0.raw_token_rate_bps(codebooks=1, frame_rate=12.5, bits_per_token=11) == 137.5
    assert "no es bitrate efectivo" in phase0.RAW_TOKEN_RATE_LABEL


def test_si_sdr_is_high_for_identity_and_low_for_noise() -> None:
    signal = synthetic_clean_audio(1.5, seed=0)
    assert phase0.si_sdr_db(signal, signal) > 60.0
    noise = np.random.default_rng(1).normal(scale=0.05, size=len(signal)).astype(np.float32)
    assert phase0.si_sdr_db(signal, noise) < 0.0
    assert phase0.si_sdr_db(signal, np.array([], dtype=np.float32)) is None


def test_tone_peaks_present_for_synthetic_and_absent_for_white_noise() -> None:
    signal = synthetic_clean_audio(1.5, seed=0)
    present = phase0.tone_peak_diagnostics(signal, 24_000)
    assert present["available"] and present["all_peaks_prominent"]
    assert min(present["peaks_db_over_median"].values()) > 20.0
    for seed in range(5):
        noise = np.random.default_rng(seed).normal(scale=0.05, size=len(signal)).astype(np.float32)
        absent = phase0.tone_peak_diagnostics(noise, 24_000)
        assert absent["available"] and not absent["all_peaks_prominent"]


def test_reconstruction_gates_pass_for_identity_and_padding() -> None:
    signal = synthetic_clean_audio(1.5, seed=0)
    identity = phase0.reconstruction_gates(signal, signal, 24_000, 1920)
    assert identity["ok"] and all(identity["gates"].values())
    padded = np.concatenate([signal, np.zeros(480, dtype=np.float32)])  # 36480 = 19 frames
    result = phase0.reconstruction_gates(signal, padded, 24_000, 1920)
    assert result["ok"]
    assert result["diagnostics"]["matches_expected_padded_length"] is True
    assert result["diagnostics"]["length_delta_samples"] == 480


@pytest.mark.parametrize(
    "output_factory, failing_gate",
    [
        (lambda s: np.full_like(s, np.nan), "finite"),
        (lambda s: np.array([], dtype=np.float32), "non_empty"),
        (lambda s: np.zeros_like(s), "not_silent"),
        (lambda s: s[: len(s) // 2], "duration_coherent"),
    ],
)
def test_reconstruction_gates_fail_on_broken_outputs(output_factory, failing_gate) -> None:
    signal = synthetic_clean_audio(1.5, seed=0)
    result = phase0.reconstruction_gates(signal, output_factory(signal), 24_000, 1920)
    assert result["ok"] is False
    assert result["gates"][failing_gate] is False


def test_wer_cer_normalizes_case_and_punctuation() -> None:
    perfect = phase0.wer_cer("Hola, esto es una prueba.", "hola esto es una prueba")
    assert perfect["wer"] == 0.0 and perfect["cer"] == 0.0
    one_sub = phase0.wer_cer("hola esto es una prueba", "hola esto es otra prueba")
    assert one_sub["wer"] == pytest.approx(1 / 5)
    assert phase0.wer_cer("", "algo")["wer"] == 1.0  # una inserción / max(0 palabras, 1)
    assert phase0.wer_cer("", "algo")["cer"] == 4.0  # cuatro inserciones de carácter / max(0, 1)


def test_write_sha256sums_uses_relative_posix_paths(tmp_path) -> None:
    (tmp_path / "a.bin").write_bytes(b"abc")
    target = phase0.write_sha256sums(tmp_path, [tmp_path / "a.bin"])
    line = target.read_text(encoding="utf-8").strip()
    assert line.endswith("  a.bin") and len(line.split()[0]) == 64


def test_truncate_codebooks_slices_without_altering_indices() -> None:
    torch = pytest.importorskip("torch")
    codes = torch.arange(8 * 5, dtype=torch.int64).reshape(1, 8, 5) * 7 % 2048
    truncated = phase0.truncate_codebooks(codes, 3)
    assert tuple(truncated.shape) == (1, 3, 5)
    assert torch.equal(truncated, codes[:, :3])
    assert torch.equal(codes, torch.arange(8 * 5, dtype=torch.int64).reshape(1, 8, 5) * 7 % 2048)
    with pytest.raises(ValueError):
        phase0.truncate_codebooks(codes, 0)
    with pytest.raises(ValueError):
        phase0.truncate_codebooks(codes, 9)


# --------------------------------------------------------------------------- #
# Modelo falso para el harness (requiere torch CPU; sin moshi)
# --------------------------------------------------------------------------- #
class _FakeModel:
    """Imita la superficie del MimiModel usada por el harness: encode/decode/set_num_codebooks/propiedades."""

    def __init__(self, torch, codebooks: int, *, mode: str = "echo"):
        self.torch = torch
        self.frame_rate, self.sample_rate, self.frame_size, self.cardinality = 12.5, 24_000, 1920, 2048
        self.total_codebooks, self.num_codebooks = 8, codebooks
        self.quantizer = SimpleNamespace(n_q_semantic=1, rvq_rest=SimpleNamespace(n_q=codebooks - 1))
        self.is_streaming, self._streaming_state, self.mode, self._last = False, None, mode, None

    def named_modules(self):
        return [("", self)]

    def eval(self):
        return self

    def set_num_codebooks(self, n: int) -> None:
        self.num_codebooks = n

    def encode(self, waveform):
        length = waveform.shape[-1]
        frames = -(-length // self.frame_size)
        padded = self.torch.nn.functional.pad(waveform, (0, frames * self.frame_size - length))
        self._last = padded
        return (self.torch.arange(self.num_codebooks * frames, dtype=self.torch.int64).reshape(1, self.num_codebooks, frames) * 37) % self.cardinality

    def decode(self, codes):
        if self.mode == "nan":
            return self.torch.full_like(self._last, float("nan"))
        if self.mode == "silence":
            return self.torch.zeros_like(self._last)
        return self._last.clone()


def test_smoke_blocks_on_preflight_without_loading_model(tmp_path, monkeypatch) -> None:
    smoke = _load_smoke_module()
    monkeypatch.setattr(smoke, "check_mimi_local_weights", lambda _p: MimiWeightsPreflight(False, "sin pesos", "local_hf_cache"))
    monkeypatch.setattr(smoke, "_load_mimi", lambda *a, **k: pytest.fail("no debe cargar el modelo sin preflight"))
    code = smoke.main(["--output-dir", str(tmp_path), "--run-id", "t-blocked"])
    assert code == 3
    report = json.loads((tmp_path / "run-t-blocked" / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "blocked_preflight" and report["exit_code"] == 3
    assert report["safety"]["download_attempted"] is False and report["safety"]["mimi_runner_used"] is False


def _ready(tmp_path):
    checkpoint = tmp_path / "mimi.safetensors"
    checkpoint.write_bytes(b"fake-weights")
    return lambda _p: MimiWeightsPreflight(True, "ok", "explicit_checkpoint", str(checkpoint))


def test_smoke_passes_with_fake_model_and_records_schema2_invariants(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    smoke = _load_smoke_module()
    monkeypatch.setattr(smoke, "check_mimi_local_weights", _ready(tmp_path))
    created = {}
    monkeypatch.setattr(smoke, "_load_mimi", lambda path, device, codebooks: created.setdefault("model", _FakeModel(torch, codebooks)))
    code = smoke.main(["--output-dir", str(tmp_path), "--run-id", "t-pass", "--codebooks", "4", "--seed", "3"])
    assert code == 0
    run_dir = tmp_path / "run-t-pass"
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 2 and report["status"] == "passed" and report["errors"] == []
    assert report["safety"] == {**report["safety"], "download_attempted": False, "private_audio_used": False, "mimi_runner_used": False, "ecapa": False, "asr": False, "meanvc2": False, "seedvc": False, "moshi_lora": False, "reuse": False, "streaming": False}
    assert report["config"]["codebooks"] == 4 and report["model"]["num_codebooks_active"] == 4
    assert report["metrics"]["raw_token_rate_bps"] == pytest.approx(4 * 12.5 * 11)
    assert report["metrics"]["token_count"] == 4 * 19 and report["metrics"]["frames"] == 19
    assert report["validation"]["ok"] is True
    for name in ("input.wav", "mimi.wav", "tokens.npy", "SHA256SUMS"):
        assert (run_dir / name).is_file()
    assert set(report["outputs"]["sha256"]) == {"input.wav", "mimi.wav", "tokens.npy"}
    assert report["outputs"]["sha256"]["tokens.npy"] == phase0.sha256_file(run_dir / "tokens.npy")
    assert np.load(run_dir / "tokens.npy").shape == (4, 19)
    assert report["streaming_state"]["before_encode"]["stateless"] is True


@pytest.mark.parametrize("mode, gate", [("nan", "finite"), ("silence", "not_silent")])
def test_smoke_returns_exit_4_when_a_validation_gate_fails(tmp_path, monkeypatch, mode, gate) -> None:
    torch = pytest.importorskip("torch")
    smoke = _load_smoke_module()
    monkeypatch.setattr(smoke, "check_mimi_local_weights", _ready(tmp_path))
    monkeypatch.setattr(smoke, "_load_mimi", lambda path, device, codebooks: _FakeModel(torch, codebooks, mode=mode))
    code = smoke.main(["--output-dir", str(tmp_path), "--run-id", f"t-{mode}"])
    assert code == 4
    report = json.loads((tmp_path / f"run-t-{mode}" / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed_validation"
    assert report["validation"]["gates"][gate] is False


def test_smoke_strict_offline_sets_hf_offline_env(tmp_path, monkeypatch) -> None:
    smoke = _load_smoke_module()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(smoke, "check_mimi_local_weights", lambda _p: MimiWeightsPreflight(False, "sin pesos", "local_hf_cache"))
    smoke.main(["--output-dir", str(tmp_path), "--run-id", "t-env"])
    import os

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
