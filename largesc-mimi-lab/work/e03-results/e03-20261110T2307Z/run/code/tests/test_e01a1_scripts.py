"""Anexo 01 de E01 de extremo a extremo sobre un run sintético (sin torch, sin red, sin GPU).

Trabajos de E01 → trabajos del anexo → evaluación del anexo con anexo y protocolo congelados de prueba, evaluación
principal simulada (``eval/summary.json`` y ``eval/contrasts.json``) y salidas simuladas del segundo receptor.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from largesc_mimi_lab import e01, e01a1
from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = [f"fleurs-0{1700 + i}" for i in range(4)]
REF = "uno dos tres cuatro"
CODE = ("src/largesc_mimi_lab/e01a1.py", "scripts/e01a1-evaluate.py")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _sha_lines(entries: dict[str, str]) -> str:
    return "".join(f"{sha}  {rel}\n" for rel, sha in entries.items())


def _frozen(tmp: Path, *, status: str = "FROZEN (prueba)", code: dict[str, str] | None = None) -> tuple[Path, Path]:
    prep = tmp / "prep"
    (prep / "amendment-01").mkdir(parents=True, exist_ok=True)
    protocol = prep / "protocol.json"
    protocol.write_text(json.dumps({"status": "FROZEN (prueba)", "code_sha256": {rel: p1.sha256_file(ROOT / rel) for rel in ("src/largesc_mimi_lab/e01.py", "src/largesc_mimi_lab/phase1.py")}}), encoding="utf-8")
    (prep / "SHA256SUMS").write_text(_sha_lines({"protocol.json": p1.sha256_file(protocol)}), encoding="utf-8")
    code = code or {rel: p1.sha256_file(ROOT / rel) for rel in CODE}
    amendment = prep / "amendment-01" / "amendment.json"
    amendment.write_text(json.dumps({"status": status, "amendment_id": e01a1.AMENDMENT_ID, "parent_protocol_sha256": p1.sha256_file(protocol), "receiver": {"repo_id": e01a1.RECEIVER["repo_id"], "revision": e01a1.RECEIVER["revision"]}, "code_sha256": code}), encoding="utf-8")
    (amendment.parent / "code.sha256").write_text(_sha_lines(code), encoding="utf-8")
    (amendment.parent / "SHA256SUMS").write_text(_sha_lines({"amendment.json": p1.sha256_file(amendment), "code.sha256": p1.sha256_file(amendment.parent / "code.sha256")}), encoding="utf-8")
    return amendment, protocol


def _run(tmp: Path, protocol: Path) -> Path:
    run = tmp / "run"
    manifest = []
    for i, sid in enumerate(SAMPLES):
        (run / "variants" / sid).mkdir(parents=True)
        for name in e01.CLEAN_ARMS.values():
            (run / "variants" / sid / f"{name}.wav").write_bytes(b"")
        manifest.append({"sample_id": sid, "dataset": "fleurs", "role": "eval", "gender": "female" if i % 2 else "male", "duration_seconds": 5.0, "reference_text_normalized": REF})
    p1.write_jsonl(run / "corpus" / "corpus_manifest.jsonl", manifest)
    lossy, diag, main = [], [], []
    for sid in SAMPLES:
        for c in e01.CONDITIONS:
            for sd in e01.MASK_SEEDS:
                tag = e01.job_tag(c, sd)
                lossy += [{"job_id": f"{sid}__{tag}__{a}", "sample_id": sid, "condition": f"{tag}__{a}", "wav": f"variants/{sid}/{tag}__{a}.wav"} for a in ("k2", "k4", "k8", "k8wp", "opus_6k", "opus_12k", "opus_24k")]
                diag.append({"job_id": f"{sid}__{tag}__t1p", "sample_id": sid, "condition": f"{tag}__t1p", "wav": f"variants/{sid}/{tag}__t1p.wav"})
                main += [{"job_id": f"{sid}__{tag}__{a}", "sample_id": sid, "condition": f"{tag}__{a}", "wav": f"variants/{sid}/{tag}__{a}.wav"} for a in ("r8", "u8", "x8")]
    for sub, name, jobs in (("lossy", "asr_jobs.jsonl", lossy), ("protect", "asr_jobs_diagnostic.jsonl", diag), ("protect", "asr_jobs_main.jsonl", main)):
        p1.write_jsonl(run / sub / "variants" / name, jobs)
        for j in jobs:
            (run / sub / j["wav"]).parent.mkdir(parents=True, exist_ok=True)
            (run / sub / j["wav"]).write_bytes(b"")
    assert _load("e01-jobs").main(["--run-dir", str(run)]) == 0
    # plan, Whisper y evaluación principal simulados (mismo protocolo, mismas máscaras, mismo asr/main.jsonl)
    p1.write_jsonl(run / "lossy" / "plan" / "masks.jsonl", [{"sample_id": s} for s in SAMPLES])
    p1.write_json(run / "lossy" / "plan" / "plan.json", {"protocol_sha256": p1.sha256_file(protocol), "masks_sha256": p1.sha256_file(run / "lossy" / "plan" / "masks.jsonl")})
    p1.write_jsonl(run / "asr" / "main.jsonl", [{"job_id": "x", "rep": 1, "text": "whisper"}])
    return run


# Whisper (E01 principal): IC por condición y contraste
WHISPER = {
    "U8-R8": [0.10, 0.20],  # receptor +0,25 → concordante
    "F8-R8": [-0.20, -0.10],  # receptor +0,50 → discordante
    "F8-O6": [-0.05, 0.05],  # receptor +0,50 → solo_wav2vec2
    "R8-O6": [0.01, 0.02],  # receptor 0 → solo_whisper
}


def _main_eval(run: Path, protocol: Path, invalid_arms: list[str] | None = None, invalid_ge05: bool = True) -> None:
    contrasts = {}
    for c in e01.CONDITIONS:
        contrasts[c] = {}
        for key, ci in WHISPER.items():
            ci = [-0.1, 0.1] if (c == "ge10" and key == "R8-O6") else ci  # ambos inconclusos
            valid = not (invalid_ge05 and c == "ge05" and key == "F8-O6")
            contrasts[c][key] = {"role": "x", "n_audio": len(SAMPLES), "diff_mean": sum(ci) / 2, "ci95": ci, "p_two_sided": 0.01, "excludes_zero": ci[0] > 0 or ci[1] < 0, "valid": valid}
        contrasts[c]["F8-T1P"] = {"ci95": [0, 1], "valid": True}
    p1.write_json(run / "eval" / "contrasts.json", contrasts)
    inputs = {"protocol_sha256": p1.sha256_file(protocol), "masks_sha256": p1.sha256_file(run / "lossy" / "plan" / "masks.jsonl"), "asr_main_sha256": p1.sha256_file(run / "asr" / "main.jsonl")}
    p1.write_json(run / "eval" / "summary.json", {"protocol_id": e01.PROTOCOL_ID, "inputs": inputs, "invalid_arms": invalid_arms or [], "contrasts": contrasts})


def _text(job_id: str, original_ok: bool = True) -> str:
    arm, _, _ = e01a1.parse_job_id(job_id)
    if arm == "original":
        return "Uno, dos, tres, cuatro." if original_ok else "uno"
    return {"U8": "uno dos tres", "F8": "uno dos"}.get(arm, REF)


def _receiver_outputs(run: Path, *, original_ok: bool = True, break_spot: bool = False, drop: str | None = None) -> None:
    asr = run / e01a1.ASR_SUBDIR
    jobs = p1.read_jsonl(asr / "jobs_main.jsonl")
    p1.write_jsonl(asr / "main.jsonl", [{"job_id": j["job_id"], "rep": 1, "text": _text(j["job_id"], original_ok)} for j in jobs if j["job_id"] != drop])
    spot = p1.read_jsonl(asr / "jobs_spot.jsonl")
    rows = [{"job_id": j["job_id"], "rep": r, "text": _text(j["job_id"], original_ok)} for r in (1, 2, 3) for j in spot]
    if break_spot:
        rows[-1]["text"] = "otra cosa"
    p1.write_jsonl(asr / "spot3.jsonl", rows)


def _evaluate(amendment: Path, protocol: Path, run: Path, out: Path) -> tuple[int, dict]:
    code = _load("e01a1-evaluate").main(["--run-dir", str(run), "--amendment", str(amendment), "--protocol", str(protocol), "--out-dir", str(out)])
    return code, json.loads((out / "summary.json").read_text(encoding="utf-8"))


def test_e01a1_jobs_and_evaluation_on_synthetic_run(tmp_path: Path) -> None:
    amendment, protocol = _frozen(tmp_path)
    run = _run(tmp_path, protocol)
    assert _load("e01a1-jobs").main(["--run-dir", str(run)]) == 0
    jobs = p1.read_jsonl(run / e01a1.ASR_SUBDIR / "jobs_main.jsonl")
    source = {j["job_id"]: j for j in p1.read_jsonl(run / "asr" / "jobs_main.jsonl")}
    assert len(jobs) == len(SAMPLES) * 51 and {j["arm"] for j in jobs} == set(e01a1.CLEAN_ARMS) | set(e01a1.LOSSY_ARMS)
    assert all(source[j["job_id"]] == j for j in jobs)
    assert len(p1.read_jsonl(run / e01a1.ASR_SUBDIR / "jobs_spot.jsonl")) == e01a1.SPOT_N
    _main_eval(run, protocol)
    _receiver_outputs(run)

    code, s = _evaluate(amendment, protocol, run, tmp_path / "eval_w2v")
    assert code == 0 and all(s["gates"].values()), s["gates"]
    assert s["fitness"]["wer_mean_original"] == 0.0
    c = s["contrasts"]
    assert c["iid10"]["U8-R8"]["diff_mean"] == pytest.approx(0.25) and c["iid10"]["U8-R8"]["concordance"] == "concordante"
    assert c["iid10"]["F8-R8"]["concordance"] == "discordante"
    assert c["iid10"]["F8-O6"]["concordance"] == f"solo_{e01a1.RECEIVER['label']}"
    assert c["iid10"]["R8-O6"]["concordance"] == "solo_whisper"
    assert c["ge10"]["R8-O6"]["concordance"] == "ambos_inconclusos"
    assert c["ge05"]["F8-O6"]["concordance"] == "no_valido" and not c["ge05"]["F8-O6"]["valid_whisper"]
    assert "Holm" not in json.dumps(c) and "verdict" not in json.dumps(c)
    assert set(s["aggregates"]["clean"]) == set(e01a1.CLEAN_ARMS) and "T1P" not in s["aggregates"]["iid10"]
    assert (tmp_path / "eval_w2v" / "SUMMARY.md").read_text(encoding="utf-8").startswith("# E01 · Anexo 01")
    for name in ("contrasts.json", "rows.csv", "by_condition_arm.csv"):
        assert (tmp_path / "eval_w2v" / name).is_file()

    # Brazo invalidado en E01 → no_valido; receptor no apto → sin clasificar
    _main_eval(run, protocol, invalid_arms=["O6"], invalid_ge05=False)
    _, s = _evaluate(amendment, protocol, run, tmp_path / "eval_inv")
    assert all(s["contrasts"][cd][k]["concordance"] == "no_valido" for cd in e01.CONDITIONS for k in ("F8-O6", "R8-O6"))
    assert s["contrasts"]["iid10"]["U8-R8"]["concordance"] == "concordante"
    _receiver_outputs(run, original_ok=False)
    code, s = _evaluate(amendment, protocol, run, tmp_path / "eval_unfit")
    assert code == 0 and not s["gates"]["receiver_fitness_original_wer"] and s["fitness"]["wer_mean_original"] == pytest.approx(0.75)
    assert s["contrasts"]["iid10"]["U8-R8"]["concordance"] == "sin_clasificar" and s["contrasts"]["iid10"]["U8-R8"]["ci95"] is not None


def test_e01a1_coverage_and_determinism_failures_invalidate(tmp_path: Path) -> None:
    amendment, protocol = _frozen(tmp_path)
    run = _run(tmp_path, protocol)
    assert _load("e01a1-jobs").main(["--run-dir", str(run)]) == 0
    _main_eval(run, protocol, invalid_ge05=False)
    spot = {j["job_id"] for j in p1.read_jsonl(run / e01a1.ASR_SUBDIR / "jobs_spot.jsonl")}
    drop = next(f"{s}__iid10__s{sd}__u8" for s in SAMPLES for sd in e01.MASK_SEEDS if f"{s}__iid10__s{sd}__u8" not in spot)
    _receiver_outputs(run, drop=drop)
    code, s = _evaluate(amendment, protocol, run, tmp_path / "e1")
    assert code == 1 and not s["gates"]["asr_coverage_complete"] and s["invalid_arms_receiver"] == ["U8"]
    assert s["contrasts"]["iid10"]["U8-R8"]["concordance"] == "no_valido" and s["contrasts"]["iid10"]["F8-R8"]["concordance"] == "discordante"
    _receiver_outputs(run, break_spot=True)
    code, s = _evaluate(amendment, protocol, run, tmp_path / "e2")
    assert code == 1 and not s["gates"]["asr_determinism_spot"]
    assert {v["concordance"] for cs in s["contrasts"].values() for v in cs.values()} == {"no_valido"}


def test_e01a1_jobs_reports_incomplete_coverage(tmp_path: Path) -> None:
    _, protocol = _frozen(tmp_path)
    run = _run(tmp_path, protocol)
    jobs = [j for j in p1.read_jsonl(run / "asr" / "jobs_main.jsonl") if j["job_id"] != f"{SAMPLES[1]}__ge05__s102__r8"]
    p1.write_jsonl(run / "asr" / "jobs_main.jsonl", jobs)
    assert _load("e01a1-jobs").main(["--run-dir", str(run)]) == 1
    report = json.loads((run / e01a1.ASR_SUBDIR / "jobs_report.json").read_text(encoding="utf-8"))
    assert report["missing"] == [f"{SAMPLES[1]}__ge05__s102__r8"] and not report["ok"]


def test_e01a1_evaluate_refuses_before_writing(tmp_path: Path) -> None:
    amendment, protocol = _frozen(tmp_path)
    run = _run(tmp_path, protocol)
    assert _load("e01a1-jobs").main(["--run-dir", str(run)]) == 0
    _receiver_outputs(run)
    ev = _load("e01a1-evaluate")
    out = tmp_path / "out"
    args = ["--run-dir", str(run), "--amendment", str(amendment), "--protocol", str(protocol), "--out-dir", str(out)]
    with pytest.raises(SystemExit, match="evaluación principal"):
        ev.main(args)
    _main_eval(run, protocol)
    p1.write_jsonl(run / "asr" / "main.jsonl", [{"job_id": "x", "rep": 1, "text": "cambiado"}])
    with pytest.raises(SystemExit, match="mismo que evaluó"):
        ev.main(args)
    assert not out.exists()


@pytest.mark.parametrize("case", ["unfrozen", "code", "parent"])
def test_e01a1_verify_frozen_refuses(tmp_path: Path, case: str) -> None:
    ev = _load("e01a1-evaluate")
    if case == "unfrozen":
        amendment, protocol = _frozen(tmp_path, status="BORRADOR")
        match = "no congelado"
    elif case == "code":
        amendment, protocol = _frozen(tmp_path, code={**{rel: p1.sha256_file(ROOT / rel) for rel in CODE}, "scripts/e01a1-evaluate.py": "0" * 64})
        match = "hash congelado en el anexo"
    else:
        amendment, protocol = _frozen(tmp_path)
        protocol.write_text(protocol.read_text(encoding="utf-8") + " ", encoding="utf-8")
        (protocol.parent / "SHA256SUMS").write_text(_sha_lines({"protocol.json": p1.sha256_file(protocol)}), encoding="utf-8")
        match = "protocolo padre"
    with pytest.raises(SystemExit, match=match):
        ev.verify_frozen(amendment, protocol)


# --------------------------------------------------------------------------- #
# Transcripción y descarga: lógica común sin torch ni red
# --------------------------------------------------------------------------- #
def test_asr_script_imports_without_torch_and_has_adapter() -> None:
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('m', r'{ROOT / 'scripts' / 'e01a1-asr.py'}'); "
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
        "print(int('torch' in sys.modules), int('transformers' in sys.modules), int(m.e01a1.RECEIVER['adapter'] in m.ADAPTERS))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=str(ROOT))
    assert out.stdout.split() == ["0", "0", "1"]


def test_asr_run_jobs_full_passes_and_resumable(tmp_path: Path) -> None:
    asr = _load("e01a1-asr")
    jobs = [{"job_id": f"j{i}", "sample_id": f"s{i}", "condition": "clean__original", "role": "eval", "dataset": "fleurs", "arm": "original", "wav": f"w{i}.wav"} for i in range(3)]
    output = tmp_path / "asr" / "out.jsonl"
    calls: list[str] = []

    def fake(wav: Path) -> dict:
        calls.append(wav.name)
        if wav.name == "w1.wav" and calls.count("w1.wav") == 1:
            raise RuntimeError("fallo simulado")
        return {"text": f"texto {wav.stem}", "audio_duration_seconds": 1.0}

    errors: list = []
    counts, _ = asr.run_jobs(jobs, fake, run_dir=tmp_path, output=output, repetitions=2, model_label="m@r", done=asr.done_pairs(output), errors=errors)
    assert counts == {"transcribed": 5, "skipped": 0, "errors": 1} and calls == ["w0.wav", "w1.wav", "w2.wav", "w0.wav", "w1.wav", "w2.wav"]
    rows = p1.read_jsonl(output)
    assert [(r["job_id"], r["rep"]) for r in rows] == [("j0", 1), ("j1", 1), ("j2", 1), ("j0", 2), ("j1", 2), ("j2", 2)]
    assert rows[1]["text"] is None and "fallo simulado" in rows[1]["error"]
    assert {"job_id", "sample_id", "condition", "role", "dataset", "rep", "wav", "model", "text", "seconds", "audio_duration_seconds", "utc"} <= set(rows[0])
    counts, _ = asr.run_jobs(jobs, fake, run_dir=tmp_path, output=output, repetitions=2, model_label="m@r", done=asr.done_pairs(output), errors=errors)
    assert counts == {"transcribed": 1, "skipped": 5, "errors": 0}
    assert sum(1 for r in p1.read_jsonl(output) if r.get("text") is not None) == 6


def test_fetch_model_with_fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "c" * 40
    snap = tmp_path / "snapshots" / revision
    snap.mkdir(parents=True)
    (snap / "w.bin").write_bytes(b"pesos")
    receiver = {**e01a1.RECEIVER, "revision": revision, "files": {"w.bin": {"size": 5, "sha256": p1.sha256_file(snap / "w.bin")}}, "allow_patterns": ["w.bin"]}
    monkeypatch.setattr(e01a1, "RECEIVER", receiver)
    seen: dict = {}

    def snapshot_download(**kwargs):
        seen.update(kwargs)
        return str(snap)

    class HfApi:
        def model_info(self, repo_id, revision):
            return types.SimpleNamespace(sha=revision)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(__version__="fake", HfApi=HfApi, snapshot_download=snapshot_download))
    fetch = _load("e01a1-fetch-model")
    report = tmp_path / "fetch.json"
    assert fetch.main(["--report", str(report)]) == 0
    assert seen["revision"] == revision and "language_model/*" in seen["ignore_patterns"]
    assert json.loads(report.read_text(encoding="utf-8"))["snapshot"]["files"]["w.bin"]["ok"]
    (snap / "w.bin").write_bytes(b"otros")
    assert fetch.main(["--report", str(report), "--local-files-only"]) == 1
