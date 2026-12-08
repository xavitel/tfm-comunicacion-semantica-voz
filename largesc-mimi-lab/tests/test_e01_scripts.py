"""E01 de extremo a extremo sobre un run sintético (sin GPU): plan → trabajos → evaluación con protocolo congelado."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from largesc_mimi_lab import e01
from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _protocol(tmp: Path) -> Path:
    prep = tmp / "prep"
    prep.mkdir()
    code = {rel: p1.sha256_file(ROOT / rel) for rel in ("scripts/e01-evaluate.py", "src/largesc_mimi_lab/e01.py")}
    proto = {"status": "FROZEN (prueba)", "selection": {"seed": e01.CORPUS_SEED}, "corpus": {"shard_sha256": e01.FLEURS_TEST["expected_sha256"]}, "losses": {"seeds": list(e01.MASK_SEEDS)}, "code_sha256": code}
    path = prep / "protocol.json"
    path.write_text(json.dumps(proto), encoding="utf-8")
    (prep / "SHA256SUMS").write_text(f"{p1.sha256_file(path)}  protocol.json\n", encoding="utf-8")
    return path


def test_e01_pipeline_on_synthetic_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
    protocol = _protocol(tmp_path)
    rng = np.random.default_rng(0)
    samples = [f"fleurs-0{1700 + i}" for i in range(4)]
    manifest = []
    for i, sid in enumerate(samples):
        T = 60 + 7 * i
        (run / "variants" / sid).mkdir(parents=True)
        np.save(run / "variants" / sid / "mimi_codes8.npy", rng.integers(0, 2048, size=(8, T)).astype(np.int64))
        for name in e01.CLEAN_ARMS.values():
            (run / "variants" / sid / f"{name}.wav").write_bytes(b"")
        manifest.append({"sample_id": sid, "dataset": "fleurs", "role": "eval", "gender": "female" if i % 2 else "male", "duration_seconds": T * 0.08, "reference_text_normalized": "uno dos tres cuatro"})
    (run / "corpus").mkdir()
    p1.write_jsonl(run / "corpus" / "corpus_manifest.jsonl", manifest)

    assert _load("e01-plan").main(["--run-dir", str(run), "--protocol", str(protocol)]) == 0

    lossy_jobs, diag_jobs, main_jobs = [], [], []
    for sid in samples:
        for c in e01.CONDITIONS:
            for sd in e01.MASK_SEEDS:
                tag = e01.job_tag(c, sd)
                for arm in ("k2", "k4", "k8", "k8wp", "opus_6k", "opus_12k", "opus_24k"):
                    lossy_jobs.append({"job_id": f"{sid}__{tag}__{arm}", "sample_id": sid, "condition": f"{tag}__{arm}", "wav": f"variants/{sid}/{tag}__{arm}.wav"})
                diag_jobs.append({"job_id": f"{sid}__{tag}__t1p", "sample_id": sid, "condition": f"{tag}__t1p", "wav": f"variants/{sid}/{tag}__t1p.wav"})
                for arm in ("r8", "u8", "x8"):
                    main_jobs.append({"job_id": f"{sid}__{tag}__{arm}", "sample_id": sid, "condition": f"{tag}__{arm}", "wav": f"variants/{sid}/{tag}__{arm}.wav"})
    for sub, name, jobs in (("lossy", "asr_jobs.jsonl", lossy_jobs), ("protect", "asr_jobs_diagnostic.jsonl", diag_jobs), ("protect", "asr_jobs_main.jsonl", main_jobs)):
        (run / sub / "variants").mkdir(parents=True, exist_ok=True)
        p1.write_jsonl(run / sub / "variants" / name, jobs)
        for j in jobs:
            (run / sub / j["wav"]).parent.mkdir(parents=True, exist_ok=True)
            (run / sub / j["wav"]).write_bytes(b"")
    assert _load("e01-jobs").main(["--run-dir", str(run)]) == 0
    jobs = p1.read_jsonl(run / "asr" / "jobs_main.jsonl")
    assert len(jobs) == len(e01.expected_job_ids(samples))
    assert not {j["arm"] for j in jobs} & {"k8wp", "opus_12k", "X8"}

    # ASR falso: R8 transcribe bien, U8 pierde una palabra; spot idéntico en 3 repeticiones
    def text_for(job_id: str) -> str:
        return "uno dos tres" if job_id.endswith("__u8") or job_id.endswith("__k8") else "uno dos tres cuatro"

    p1.write_jsonl(run / "asr" / "main.jsonl", [{"job_id": j["job_id"], "rep": 1, "text": text_for(j["job_id"])} for j in jobs])
    spot = p1.read_jsonl(run / "asr" / "jobs_spot.jsonl")
    p1.write_jsonl(run / "asr" / "spot3.jsonl", [{"job_id": j["job_id"], "rep": r, "text": text_for(j["job_id"])} for j in spot for r in (1, 2, 3)])
    n = len(samples)
    p1.write_json(run / "lossy" / "generation_report.json", {"status": "passed", "gate_G0_all_passed": True, "samples": [{"sample_id": s, "opus_packet_sizes": {"opus_6k": [15] * (int(np.load(run / "variants" / s / "mimi_codes8.npy").shape[1]) * 4)}} for s in samples]})
    p1.write_json(run / "protect" / "generation_report_diagnostic.json", {"status": "passed", "identity_gates": {"clean_protected_all_k8": True, "clean_repeat_wav_equals_phase1_k8": n, "f8_a0_wav_equals_2b_lite": n * 36, "f8_a0_kpf_equals_2b_rule": n * 36}, "samples": []})
    p1.write_json(run / "protect" / "generation_report_main.json", {"status": "passed", "samples": []})

    out = tmp_path / "eval"
    code = _load("e01-evaluate").main(["--run-dir", str(run), "--protocol", str(protocol), "--out-dir", str(out)])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert code == 0, summary["validity_gates"]
    assert all(summary["validity_gates"].values())
    assert summary["H1"]["iid10"]["WER_U8_minus_R8"] == 0.25
    assert summary["H1"]["iid10"]["verdict"] == "confirmada"
    assert summary["contrasts"]["iid05"]["U8-R8"]["role"] == "secundaria"
    assert (out / "SUMMARY.md").read_text(encoding="utf-8").startswith("# E01")


def test_e01_evaluate_refuses_unfrozen_or_modified_code(tmp_path: Path) -> None:
    protocol = _protocol(tmp_path)
    data = json.loads(protocol.read_text(encoding="utf-8"))
    data["code_sha256"]["scripts/e01-evaluate.py"] = "0" * 64
    protocol.write_text(json.dumps(data), encoding="utf-8")
    (protocol.parent / "SHA256SUMS").write_text(f"{p1.sha256_file(protocol)}  protocol.json\n", encoding="utf-8")
    ev = _load("e01-evaluate")
    try:
        ev.verify_frozen(protocol)
    except SystemExit as exc:
        assert "hash congelado" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("debía rechazar el código modificado")
