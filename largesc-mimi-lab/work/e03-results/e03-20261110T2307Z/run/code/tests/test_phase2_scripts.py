"""Tests de los scripts de la Fase 2A (privacidad, sellado, verificador) con datos sintéticos; sin red ni AWS."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from largesc_mimi_lab import phase1 as p1
from largesc_mimi_lab import phase2 as p2

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_snapshot(tmp_path: Path, rows: list[dict]) -> Path:
    snap = tmp_path / "snap"
    (snap / "audio" / "clips").mkdir(parents=True)
    out_rows = []
    for r in rows:
        wav = snap / "audio" / "clips" / f"{r['clip_id']}.wav"
        sf.write(wav, np.random.default_rng(1).normal(scale=0.1, size=24_000).astype(np.float32), 24_000, subtype="PCM_16")
        out_rows.append({**r, "audio": f"audio/clips/{r['clip_id']}.wav", "clip_sha256": p1.sha256_file(wav)})
    p1.write_jsonl(snap / "manifest.jsonl", out_rows)
    return snap


@pytest.fixture()
def private_job():
    module = _load("phase2-private-job")  # inserta voice-manifold-explorer/src en sys.path si existe
    pytest.importorskip("corpus_curator.export")
    return module


def test_private_manifest_uses_only_authorized_clips_and_no_text(tmp_path, private_job) -> None:
    rows = [
        {"clip_id": "clip-000001", "speaker_id": "spk-001", "transcript": "texto privado uno", "usage_authorized": True, "publication_allowed": False, "reference_status": "human_verified", "critical_items": []},
        {"clip_id": "clip-000002", "speaker_id": "spk-002", "transcript": "texto privado dos", "usage_authorized": True, "publication_allowed": False, "reference_status": "human_verified", "critical_items": []},
    ]
    snap = _fake_snapshot(tmp_path, rows)
    manifest = private_job.build_private_manifest(p1.read_jsonl(snap / "manifest.jsonl"), snap)
    assert [m["sample_id"] for m in manifest] == ["clip-000001", "clip-000002"]
    text = json.dumps(manifest, ensure_ascii=False)
    assert "texto privado" not in text and "spk-" not in text and "transcript" not in text.replace("reference_text_normalized", "")
    assert all(m["canonical_file"] == f"clips/{m['sample_id']}.wav" and m["reference_text_normalized"] == "" for m in manifest)


def test_private_job_rejects_publication_allowed_or_unverified(tmp_path, private_job, monkeypatch) -> None:
    rows = [{"clip_id": "clip-000001", "speaker_id": "spk-001", "transcript": "x", "usage_authorized": True, "publication_allowed": True, "reference_status": "human_verified", "critical_items": []}]
    snap = _fake_snapshot(tmp_path, rows)
    monkeypatch.setattr("corpus_curator.export.verify_snapshot", lambda _p: [])
    with pytest.raises(SystemExit):
        private_job.load_snapshot(snap, None)


def test_private_job_db_cross_check_rejects_non_included(tmp_path, private_job, monkeypatch) -> None:
    import sqlite3

    rows = [{"clip_id": "clip-000001", "speaker_id": "spk-001", "transcript": "x", "usage_authorized": True, "publication_allowed": False, "reference_status": "human_verified", "critical_items": []}]
    snap = _fake_snapshot(tmp_path, rows)
    db = tmp_path / "c.sqlite3"
    con = sqlite3.connect(db)
    con.execute("create table clip (id text, status text, clip_sha256 text)")
    con.execute("insert into clip values ('clip-000001', 'needs_review', 'abc')")
    con.commit()
    con.close()
    monkeypatch.setattr("corpus_curator.export.verify_snapshot", lambda _p: [])
    with pytest.raises(SystemExit):
        private_job.load_snapshot(snap, db)


def test_stage_and_remote_script_are_sanitized(tmp_path, private_job) -> None:
    rows = [{"clip_id": "clip-000007", "speaker_id": "spk-001", "transcript": "no vayas mañana", "usage_authorized": True, "publication_allowed": False, "reference_status": "human_verified", "critical_items": [{"text": "no", "type": "negation", "normalized": "no"}]}]
    snap = _fake_snapshot(tmp_path, rows)
    manifest = private_job.build_private_manifest(p1.read_jsonl(snap / "manifest.jsonl"), snap)
    upload = private_job.stage(tmp_path / "job", snap, manifest)
    names = sorted(p.relative_to(upload).as_posix() for p in upload.rglob("*") if p.is_file())
    assert names == ["SHA256SUMS", "clips/clip-000007.wav", "private_manifest.jsonl"]
    assert "no vayas" not in (upload / "private_manifest.jsonl").read_text(encoding="utf-8")
    script = private_job.build_remote_script("job-20260902T000000Z-abcd", "/root/code")
    assert "chmod 700" in script and 'rm -rf "$R"' in script and "REMOTE_CLEAN" in script and "--sse AES256" in script
    assert "inputs/spanish/curator/job-20260902T000000Z-abcd/" in script and "listen/curator/job-20260902T000000Z-abcd/" in script
    assert "no vayas" not in script and "clip-000007" not in script
    assert private_job.scan_sanitized("C:\\Users\\alguien\\x") and not private_job.scan_sanitized("clip-000001 spk-001")
    parsed = private_job.parse_status("STAGE=download\nSTAGE=asr\nhola texto\nREMOTE_CLEAN=1\nRC=0\n")
    assert parsed["stages"] == ["download", "asr"] and parsed["remote_clean"] is True and parsed["rc"] == 0 and parsed["unexpected_lines"] == 1


def test_sealed_evaluation_requires_matching_policy_hash(tmp_path) -> None:
    evaluate = _load("phase2-evaluate-policy")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"rule": p2.PolicyRule(name="t").to_dict(), "a_priori_success_targets": {}}), encoding="utf-8")
    manifest = tmp_path / "policy_manifest.json"
    manifest.write_text(json.dumps({"policy_sha256": "0" * 64, "frozen_utc": "2026-01-01T00:00:00Z"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        evaluate.main(["--phase1-run", str(tmp_path), "--features", str(tmp_path / "f.jsonl"), "--policy", str(policy), "--policy-manifest", str(manifest), "--out-dir", str(tmp_path / "out")])


def test_verify_detects_private_leak_under_public(tmp_path) -> None:
    verify = _load("phase2-verify-run")
    results = tmp_path / "res"
    (results / "public" / "gallery").mkdir(parents=True)
    (results / "private" / "eval").mkdir(parents=True)
    (results / "public" / "gallery" / "clip-000001__mimi_k8__PRIVATE.wav").write_bytes(b"x")
    out = verify.verify(results, snapshot=None, addendum_md=None, expect_validation=1, expect_eval=1, expect_private_clips=None)
    assert out["ok"] is False and "no_private_files_under_public" in out["gates_failed"]
    assert out["diagnostics"]["leaked_public"]
