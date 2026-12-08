"""E03 · coherencia del protocolo candidato con el código y con los ficheros de E01 que fija (sin torch ni red)."""

from __future__ import annotations

import json
from pathlib import Path

from largesc_mimi_lab import e03, e03a1
from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "work" / "e03-prep"


def _protocol() -> dict:
    return json.loads((PREP / "protocol.json").read_text(encoding="utf-8"))


def test_protocol_parameters_match_code() -> None:
    proto = _protocol()
    assert proto["protocol_id"] == e03.PROTOCOL_ID
    assert proto["status"].startswith(("CANDIDATO", "FROZEN")) and ("frozen_utc" in proto) == proto["status"].startswith("FROZEN")
    assert "después de conocer los resultados de E01" in " ".join(proto["limits"])
    assert proto["selection"]["seed"] == e03.CORPUS_SEED and proto["selection"]["label"] == e03.SELECTION_LABEL
    assert tuple(proto["losses"]["seeds"]) == e03.MASK_SEEDS and tuple(proto["losses"]["conditions"]) == e03.CONDITIONS
    assert proto["corpus"]["shard_sha256"] == e03.FLEURS_EN_TEST["expected_sha256"] and proto["corpus"]["rows"] == e03.FLEURS_EN_TEST["expected_rows"]
    assert proto["corpus"]["shard_size_bytes"] == e03.FLEURS_EN_TEST["expected_size_bytes"] and proto["corpus"]["revision"] == e03.FLEURS_EN_TEST["revision"]
    assert tuple(proto["analysis_B"]["primary_family"]) == e03.LANG_PRIMARY_IDS
    assert proto["analysis"]["bootstrap_seed"] == e03.BOOTSTRAP_SEED and proto["analysis"]["n_boot"] == e03.N_BOOT
    r2 = proto["receiver_2"]
    assert (r2["repo_id"], r2["revision"], r2["files"], r2["allow_patterns"], r2["ignore_patterns"]) == (e03a1.RECEIVER["repo_id"], e03a1.RECEIVER["revision"], e03a1.RECEIVER["files"], e03a1.RECEIVER["allow_patterns"], e03a1.RECEIVER["ignore_patterns"])
    assert r2["fitness_gate"]["max_wer_mean_original"] == e03a1.FITNESS_MAX_ORIGINAL_WER
    assert proto["e01_inputs"]["protocol_sha256"] == e03.E01_PROTOCOL_SHA256 and proto["e01_inputs"]["amendment_sha256"] == e03.E01_AMENDMENT_SHA256


def test_code_hashes_listed_and_current() -> None:
    proto = _protocol()
    listed = e03.parse_sums((PREP / "code.sha256").read_text(encoding="utf-8"))
    assert listed == proto["code_sha256"] and len(listed) >= 25
    for rel, sha in listed.items():
        assert p1.sha256_file(ROOT / rel) == sha, rel
    for rel in ("scripts/e03-evaluate.py", "scripts/phase1-asr.py", "scripts/e01a1-asr.py", "src/largesc_mimi_lab/e01.py", "requirements-e01a1-w2v.txt"):
        assert rel in listed


def test_e01_pins_match_local_run() -> None:
    pins = _protocol()["e01_inputs"]
    run = ROOT / pins["run_dir_local"]
    assert p1.sha256_file(run / "SHA256SUMS") == pins["run_sha256sums"]
    for rel, sha in pins["files"].items():
        assert p1.sha256_file(run / rel) == sha, rel
    assert p1.sha256_file(ROOT / "work" / "e01-prep" / "protocol.json") == pins["protocol_sha256"]
    assert p1.sha256_file(ROOT / "work" / "e01-prep" / "amendment-01" / "amendment.json") == pins["amendment_sha256"]
