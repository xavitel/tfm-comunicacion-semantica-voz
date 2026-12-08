from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wave_patch_holes_replaces_only_holes():
    gen = _load("p2b_gen", "phase2b-generate-lossy.py")
    frame = gen.FRAME
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(10 * frame).astype(np.float32)
    k = [8] * 10
    k[4] = k[5] = 0
    patched = gen.wave_patch_holes(audio, k, overlap=480)
    assert np.array_equal(patched[: 4 * frame], audio[: 4 * frame])
    assert np.array_equal(patched[6 * frame :], audio[6 * frame :])
    hole = patched[4 * frame : 6 * frame]
    assert not np.array_equal(hole, audio[4 * frame : 6 * frame])
    # el interior del parche (fuera de los crossfades) es el audio anterior
    assert np.array_equal(hole[480:-480], audio[2 * frame + 480 : 4 * frame - 480])
    # hueco al inicio: se rellena con el audio posterior
    k2 = [0, 0] + [8] * 8
    patched2 = gen.wave_patch_holes(audio, k2, overlap=480)
    assert np.array_equal(patched2[2 * frame :], audio[2 * frame :])
    assert np.array_equal(patched2[: 2 * frame - 480], audio[2 * frame : 4 * frame - 480])


def test_verify_sha256sums_parser_handles_binary_marker(tmp_path: Path):
    ver = _load("p2b_ver", "phase2b-verify-run.py")
    root = tmp_path / "run"
    (root / "variants" / "s1").mkdir(parents=True)
    (root / "a.txt").write_bytes(b"hello")
    (root / "variants" / "s1" / "x.wav").write_bytes(b"RIFF")
    digest = hashlib.sha256(b"hello").hexdigest()
    (root / "SHA256SUMS").write_text(f"{digest} *./a.txt\n{'0' * 64} *./variants/s1/x.wav\n", encoding="utf-8")
    res = ver.check_sha256sums(root, root / "SHA256SUMS", skip=("variants/",))
    assert res == {"ok": 1, "bad": 0, "missing": 0}
    res_all = ver.check_sha256sums(root, root / "SHA256SUMS")
    assert res_all["bad"] == 1
