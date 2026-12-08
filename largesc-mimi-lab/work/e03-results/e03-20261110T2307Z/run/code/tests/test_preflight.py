from __future__ import annotations

import hashlib

import numpy as np
import pytest

from largesc_mimi_lab.preflight import (
    MimiWeightsUnavailableError,
    check_mimi_local_weights,
    code_fingerprint,
    model_file_provenance,
    require_mimi_local_weights,
    runtime_versions,
    synthetic_clean_audio,
)


def test_explicit_checkpoint_missing_is_not_ready(tmp_path) -> None:
    result = check_mimi_local_weights(tmp_path / "does-not-exist.safetensors")
    assert result.ready is False
    assert result.source == "explicit_checkpoint"
    assert result.weight_path is None


def test_explicit_checkpoint_found_is_ready_and_returned(tmp_path) -> None:
    checkpoint = tmp_path / "mimi.safetensors"
    checkpoint.write_bytes(b"fake-weights")
    result = check_mimi_local_weights(checkpoint)
    assert result.ready is True
    assert result.source == "explicit_checkpoint"
    assert result.weight_path == str(checkpoint)


def test_explicit_checkpoint_never_calls_the_hf_downloader(tmp_path) -> None:
    checkpoint = tmp_path / "mimi.safetensors"
    checkpoint.write_bytes(b"fake-weights")
    calls: list[tuple[str, str]] = []

    def spy_downloader(repo: str, filename: str) -> str:
        calls.append((repo, filename))
        raise AssertionError("must not be called when an explicit checkpoint is provided")

    result = check_mimi_local_weights(checkpoint, downloader=spy_downloader)
    assert result.ready is True
    assert calls == []


def test_local_cache_hit_via_injected_downloader_does_not_touch_network() -> None:
    result = check_mimi_local_weights(
        None,
        repo="kyutai/moshiko-pytorch-bf16",
        filename="tokenizer-e351c8d8-checkpoint125.safetensors",
        downloader=lambda repo, filename: f"/fake/cache/{repo}/{filename}",
    )
    assert result.ready is True
    assert result.source == "local_hf_cache"
    assert result.weight_path == "/fake/cache/kyutai/moshiko-pytorch-bf16/tokenizer-e351c8d8-checkpoint125.safetensors"


def test_local_cache_miss_via_injected_downloader_is_reported_not_downloaded() -> None:
    def raising_downloader(repo: str, filename: str) -> str:
        raise FileNotFoundError("cache miss")

    result = check_mimi_local_weights(None, repo="org/repo", filename="mimi.safetensors", downloader=raising_downloader)
    assert result.ready is False
    assert result.source == "local_hf_cache"
    assert "No se intentará descargar" in result.reason


def test_check_mimi_local_weights_without_moshi_reports_unavailable() -> None:
    result = check_mimi_local_weights(None)
    assert result.source in {"unavailable", "local_hf_cache"}
    if result.source == "unavailable":
        assert result.ready is False


def test_require_mimi_local_weights_raises_with_reason(tmp_path) -> None:
    with pytest.raises(MimiWeightsUnavailableError) as excinfo:
        require_mimi_local_weights(tmp_path / "missing.safetensors")
    assert "no existe" in str(excinfo.value)


def test_synthetic_clean_audio_is_deterministic_mono_and_bounded() -> None:
    first = synthetic_clean_audio(1.5, sample_rate=24_000, seed=7)
    second = synthetic_clean_audio(1.5, sample_rate=24_000, seed=7)
    assert np.array_equal(first, second)
    assert first.dtype == np.float32
    assert first.ndim == 1
    assert len(first) == round(1.5 * 24_000)
    assert float(np.max(np.abs(first))) <= 0.2 + 1e-6


def test_synthetic_clean_audio_different_seeds_differ() -> None:
    first = synthetic_clean_audio(1.2, seed=1)
    second = synthetic_clean_audio(1.2, seed=2)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("duration", [0.5, 2.5])
def test_synthetic_clean_audio_rejects_out_of_bounds_duration(duration: float) -> None:
    with pytest.raises(ValueError):
        synthetic_clean_audio(duration)


def test_model_file_provenance_hashes_the_given_file(tmp_path) -> None:
    checkpoint = tmp_path / "mimi.safetensors"
    payload = b"deterministic-content"
    checkpoint.write_bytes(payload)
    provenance = model_file_provenance(checkpoint)
    assert provenance["size_bytes"] == len(payload)
    assert provenance["sha256"] == hashlib.sha256(payload).hexdigest()
    assert provenance["path"] == str(checkpoint)


def test_code_fingerprint_has_reproducible_hash_and_expected_keys() -> None:
    first = code_fingerprint()
    second = code_fingerprint()
    assert first["source_sha256"] == second["source_sha256"]
    assert len(first["source_sha256"]) == 64
    assert "runner.py" in first["fingerprinted_files"]
    assert "git_commit" in first and "git_dirty" in first


def test_runtime_versions_is_import_safe_and_reports_python() -> None:
    info = runtime_versions()
    assert info["python"]
    assert "torch" in info
    assert "cuda_available" in info
    if info["torch"] is None:
        assert info["cuda_available"] is False
