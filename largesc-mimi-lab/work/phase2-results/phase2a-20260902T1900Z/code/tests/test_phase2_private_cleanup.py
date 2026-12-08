"""El trabajo privado AWS limpia S3 y verifica el directorio remoto también cuando la ejecución remota falla (CLI simulada)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("phase2_private_job", ROOT / "scripts" / "phase2-private-job.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    pytest.importorskip("corpus_curator.asr.aws_cli")
    return module


class FakeAws:
    """Simula la CLI: pre-vuelo correcto, SSM del trabajo termina en Failed, limpieza correcta."""

    def __init__(self, instance: str):
        self.instance = instance
        self.sends = 0
        self.uploaded: list[str] = []
        self.removed: list[str] = []

    def __call__(self, args: list[str]) -> subprocess.CompletedProcess:
        def done(stdout: str = "", rc: int = 0) -> subprocess.CompletedProcess:
            return subprocess.CompletedProcess(args, rc, stdout, "")

        if args[:2] == ["sts", "get-caller-identity"]:
            return done(json.dumps({"Account": "1", "Arn": "arn:test", "UserId": "u"}))
        if args[:2] == ["ssm", "describe-instance-information"]:
            return done(json.dumps({"InstanceInformationList": [{"InstanceId": self.instance, "PingStatus": "Online"}]}))
        if args[:2] == ["s3", "cp"]:
            src, dst = args[2], args[3]
            if src.startswith("s3://") and not dst.startswith("s3://"):
                if src.endswith("preflight.txt"):
                    job = src.rstrip("/").split("/")[-2]
                    Path(dst).write_text(f"preflight {job}\n", encoding="utf-8")
                    return done()
                return done("", 1)  # results.tgz no existe: la VM falló
            if dst.startswith("s3://"):
                assert "--sse" in args and "AES256" in args
                self.uploaded.append(dst)
            return done()
        if args[:2] == ["s3", "rm"]:
            self.removed.append(args[2])
            return done()
        if args[:2] == ["s3", "ls"]:
            return done("", 1)  # prefijo vacío
        if args[:2] == ["ssm", "send-command"]:
            self.sends += 1
            return done(f"cmd-{self.sends}")
        if args[:2] == ["ssm", "get-command-invocation"]:
            command_id = args[args.index("--command-id") + 1]
            if command_id == "cmd-1":
                return done(json.dumps({"Status": "Failed", "StandardOutputContent": "STAGE=download\nSTAGE=checksum_failed\nSTAGE=cleanup\nREMOTE_CLEAN=1\nRC=5\n"}))
            return done(json.dumps({"Status": "Success", "StandardOutputContent": "REMOTE_CLEAN=1\nRC=0\n"}))
        raise AssertionError(f"llamada inesperada: {args}")


def test_private_job_cleans_up_when_remote_fails(tmp_path, monkeypatch) -> None:
    module = _load()
    from corpus_curator.asr.aws_cli import AwsCli

    snap = tmp_path / "snap"
    (snap / "audio" / "clips").mkdir(parents=True)
    wav = snap / "audio" / "clips" / "clip-000001.wav"
    sf.write(wav, np.random.default_rng(0).normal(scale=0.1, size=24_000).astype(np.float32), 24_000, subtype="PCM_16")
    p1.write_jsonl(snap / "manifest.jsonl", [{"clip_id": "clip-000001", "audio": "audio/clips/clip-000001.wav", "clip_sha256": p1.sha256_file(wav), "speaker_id": "spk-001", "transcript": "secreto", "usage_authorized": True, "publication_allowed": False, "reference_status": "human_verified", "critical_items": []}])
    monkeypatch.setattr("corpus_curator.export.verify_snapshot", lambda _p: [])
    fake = FakeAws(module.INSTANCE)
    module.CLI_FACTORY = lambda: AwsCli(runner=fake, region="eu-south-2")
    try:
        code = module.main(["--snapshot", str(snap), "--out-dir", str(tmp_path / "private"), "--job-id", "job-20260902T000000Z-test"])
    finally:
        module.CLI_FACTORY = None
    assert code == 1
    receipt = json.loads((tmp_path / "private" / "jobs" / "job-20260902T000000Z-test" / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["s3_clean"] is True and receipt["s3_remaining"] == []
    assert receipt["remote_clean_verified_by_test"] is True
    assert any("inputs/spanish/curator/job-20260902T000000Z-test/" in u for u in fake.removed) and any("listen/curator/job-20260902T000000Z-test/" in u for u in fake.removed)
    assert not (tmp_path / "private" / "jobs" / "job-20260902T000000Z-test" / "upload").exists()
    text = json.dumps(receipt, ensure_ascii=False)
    assert "secreto" not in text and "spk-001" not in text
    # Los argumentos de la CLI registrados no revelan rutas locales (nombre de usuario) ni el fichero de parámetros
    assert str(tmp_path) not in text and "Users" not in text and all(a.startswith(("s3://", "<local-path>", "file://<local-params>")) or ("/" not in a and "\\" not in a) for c in receipt["cli_call_args"] for a in c["args"])
    assert fake.uploaded and all(u.startswith("s3://") for u in fake.uploaded)
