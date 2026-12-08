"""Pruebas del anexo 01 de E01 (segundo receptor ASR): funciones puras, sin torch ni red."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from largesc_mimi_lab import e01, e01a1
from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]
AMENDMENT = ROOT / "work" / "e01-prep" / "amendment-01" / "amendment.json"


def test_parent_protocol_hash_is_the_frozen_e01_protocol():
    assert e01a1.PARENT_PROTOCOL_ID == e01.PROTOCOL_ID
    assert p1.sha256_file(ROOT / "work" / "e01-prep" / "protocol.json") == e01a1.PARENT_PROTOCOL_SHA256


def test_receiver_is_pinned_and_without_language_model():
    r = e01a1.RECEIVER
    assert len(r["revision"]) == 40 and int(r["revision"], 16) >= 0
    assert set(r["allow_patterns"]) == set(r["files"])
    assert "language_model/*" in r["ignore_patterns"] and not any(p.startswith("language_model") for p in r["allow_patterns"])
    assert all(len(f["sha256"]) == 64 and f["size"] > 0 for f in r["files"].values())
    assert r["decoding"]["type"] == "ctc_greedy" and r["decoding"]["language_model"] is None
    assert r["preprocessing"]["sample_rate"] == 16000 and r["preprocessing"]["batch_size"] == 1 and r["preprocessing"]["padding"] is False
    assert r["inference"]["dtype"] == "float32" and r["inference"]["cudnn_deterministic"] and not r["inference"]["cudnn_benchmark"]
    assert (ROOT / r["requirements"]).is_file()
    assert e01a1.ASR_SUBDIR == f"asr/{r['key']}" and f"solo_{r['label']}" in e01a1.CONCORDANCE_LABELS


def test_requirements_pin_torch_and_transformers():
    lines = [ln.strip() for ln in (ROOT / e01a1.RECEIVER["requirements"]).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    pins = {ln.split("==")[0].lower(): ln.split("==")[1] for ln in lines if "==" in ln}
    assert {"torch", "transformers", "soundfile", "soxr", "numpy", "huggingface_hub"} <= set(pins)
    assert not any(name in pins for name in ("pyctcdecode", "kenlm"))


def _job(job_id: str, arm: str | None = None) -> dict:
    return {"job_id": job_id, "wav": f"x/{job_id}.wav", **({"arm": arm} if arm else {})}


def test_filter_jobs_keeps_amendment_arms_only():
    s = "fleurs-01700"
    jobs = [_job(f"{s}__clean__{a}", a) for a in e01.CLEAN_ARMS]
    jobs += [_job(f"{s}__iid10__s101__{suffix}", arm) for arm, (_, suffix) in e01.ARMS.items()]
    kept = e01a1.filter_jobs(jobs)
    assert sorted(j["arm"] for j in kept) == sorted(e01a1.CLEAN_ARMS + e01a1.LOSSY_ARMS)
    assert all(j in jobs for j in kept)  # mismo trabajo, misma ruta
    with pytest.raises(ValueError):
        e01a1.filter_jobs([_job(f"{s}__iid10__s101__k8", "R8")])
    with pytest.raises(ValueError):
        e01a1.filter_jobs([_job(f"{s}__iid10__s7__k8")])
    with pytest.raises(ValueError):
        e01a1.parse_job_id(f"{s}__clean__mimi_k8")


def test_expected_job_ids_and_cost():
    ids = e01a1.expected_job_ids(["a", "b"])
    per_sample = len(e01a1.CLEAN_ARMS) + len(e01a1.LOSSY_ARMS) * len(e01.CONDITIONS) * len(e01.MASK_SEEDS)
    assert per_sample == 51 and len(ids) == 2 * per_sample
    assert ids <= e01.expected_job_ids(["a", "b"])
    assert not any(i.endswith(("__t1p", "__k2", "__k4")) for i in ids)
    assert 350 * per_sample + e01a1.SPOT_N * e01a1.SPOT_REPETITIONS == 17_922


def test_spot_is_deterministic_and_own_sample():
    ids = sorted(e01a1.expected_job_ids([f"fleurs-0{1700 + i}" for i in range(10)]))
    jobs = [{"job_id": j} for j in ids]
    spot = e01a1.spot_jobs(list(reversed(jobs)))
    assert [j["job_id"] for j in spot] == e01a1.spot_job_ids(ids) and len(spot) == e01a1.SPOT_N
    assert [j["job_id"] for j in spot] != [j["job_id"] for j in e01.spot_jobs(jobs)]


def test_ctc_greedy_decode():
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 7, "h": 14, "l": 18, "o": 21}
    id_to_token = {i: t for t, i in vocab.items()}
    seq = [0, 14, 14, 0, 21, 18, 0, 18, 7, 7, 4, 4, 3, 0, 1, 7, 2, 0]
    assert e01a1.ctc_greedy_decode(seq, id_to_token, blank_id=0, word_delimiter="|", drop_tokens=["<s>", "</s>", "<unk>"]) == "holla a"
    assert e01a1.ctc_greedy_decode([0, 0, 4, 0], id_to_token, blank_id=0) == ""


def test_verify_snapshot(tmp_path: Path):
    snap = tmp_path / ("a" * 40)
    snap.mkdir()
    (snap / "w.bin").write_bytes(b"pesos")
    (snap / "extra.txt").write_text("x", encoding="utf-8")
    receiver = {"revision": "a" * 40, "files": {"w.bin": {"size": 5, "sha256": p1.sha256_file(snap / "w.bin")}}}
    ok = e01a1.verify_snapshot(snap, receiver)
    assert ok["ok"] and ok["extra_files"] == ["extra.txt"]
    (snap / "w.bin").write_bytes(b"otros")
    assert not e01a1.verify_snapshot(snap, receiver)["ok"]
    assert not e01a1.verify_snapshot(snap, {**receiver, "revision": "b" * 40})["revision_matches"]


def test_bootstrap_generator_differs_from_main_e01():
    main_seed = int(p1.stable_key(e01.BOOTSTRAP_SEED, "iid10", "U8", "R8")[:16], 16)
    a = e01a1.bootstrap_rng("iid10", "U8", "R8").integers(0, 2**31, 5)
    assert np.array_equal(a, e01a1.bootstrap_rng("iid10", "U8", "R8").integers(0, 2**31, 5))
    assert not np.array_equal(a, np.random.default_rng(main_seed).integers(0, 2**31, 5))


@pytest.mark.parametrize(
    "whisper,receiver,expected",
    [
        ([0.01, 0.05], [0.02, 0.2], "concordante"),
        ([-0.05, -0.01], [-0.3, -0.1], "concordante"),
        ([0.01, 0.05], [-0.2, -0.02], "discordante"),
        ([0.01, 0.05], [-0.01, 0.2], "solo_whisper"),
        ([-0.01, 0.05], [0.02, 0.2], f"solo_{e01a1.RECEIVER['label']}"),
        ([-0.01, 0.05], [-0.2, 0.0], "ambos_inconclusos"),
    ],
)
def test_concordance_classes(whisper, receiver, expected):
    assert e01a1.classify_concordance(whisper, receiver, valid=True, receiver_fit=True) == expected
    assert e01a1.classify_concordance(whisper, receiver, valid=False, receiver_fit=True) == "no_valido"
    assert e01a1.classify_concordance(whisper, receiver, valid=True, receiver_fit=False) == "sin_clasificar"


def test_fitness_gate_threshold_and_coverage():
    assert e01a1.FITNESS_MAX_ORIGINAL_WER == 0.30
    assert e01a1.fitness_gate([0.30, 0.30], 2)["passed"]
    assert not e01a1.fitness_gate([0.30, 0.31], 2)["passed"]
    assert not e01a1.fitness_gate([0.0], 2)["passed"]
    assert e01a1.fitness_gate([], 2)["wer_mean_original"] is None


def test_determinism_check():
    ids = ["j1", "j2"]
    main = {"j1": "a b", "j2": "c"}
    good = {"j1": {1: "a b", 2: "a b", 3: "a b"}, "j2": {1: "c", 2: "c", 3: "c"}}
    assert e01a1.determinism_check(good, main, ids)["passed"]
    assert e01a1.determinism_check({**good, "j2": {1: "c", 2: "c"}}, main, ids)["failures"] == ["j2"]
    assert not e01a1.determinism_check({**good, "j1": {1: "a b", 2: "a", 3: "a b"}}, main, ids)["passed"]
    assert not e01a1.determinism_check(good, {**main, "j1": "a c"}, ids)["passed"]
    assert not e01a1.determinism_check({}, {}, [])["passed"]


def test_frozen_amendment_matches_code_constants():
    if not AMENDMENT.is_file():
        pytest.skip("anexo aún no congelado")
    a = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    assert a["amendment_id"] == e01a1.AMENDMENT_ID and a["status"].startswith("FROZEN")
    assert a["parent_protocol_sha256"] == e01a1.PARENT_PROTOCOL_SHA256
    assert {k: a["receiver"][k] for k in e01a1.RECEIVER} == json.loads(json.dumps(e01a1.RECEIVER))
    assert a["arms"]["clean"] == list(e01a1.CLEAN_ARMS) and a["arms"]["lossy"] == list(e01a1.LOSSY_ARMS) and a["arms"]["excluded"] == list(e01a1.EXCLUDED_ARMS)
    assert a["contrasts"]["pairs"] == [f"{x}-{y}" for x, y in e01a1.CONTRASTS]
    assert a["fitness_gate"]["max_wer_mean_original"] == e01a1.FITNESS_MAX_ORIGINAL_WER
    assert a["jobs"]["spot"] == {"n": e01a1.SPOT_N, "repetitions": e01a1.SPOT_REPETITIONS, "seed": e01a1.SPOT_SEED, "label": e01a1.SPOT_LABEL}
    assert a["contrasts"]["bootstrap"]["seed"] == e01a1.BOOTSTRAP_SEED and a["contrasts"]["bootstrap"]["label"] == e01a1.BOOTSTRAP_LABEL and a["contrasts"]["bootstrap"]["n_boot"] == e01a1.N_BOOT
    assert a["concordance"]["labels"] == list(e01a1.CONCORDANCE_LABELS)
