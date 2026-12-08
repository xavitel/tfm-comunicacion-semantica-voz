"""E03 de extremo a extremo sobre runs sintéticos (sin torch, sin red, sin GPU).

Run de E01 sintético con su sello (manifiesto, ``SHA256SUMS``, ``eval/`` y ``eval_w2v/``) y run de E03 sintético:
plan → trabajos Whisper → trabajos del segundo receptor → paso condicional de capas en limpio → evaluación con un
protocolo congelado de prueba. Frases emparejadas, una solo en español y otra solo en inglés, y un brazo (O6) invalidado
por un trabajo ASR faltante en inglés.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from largesc_mimi_lab import e01, e03, e03a1
from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]
ES_SAMPLES = [f"fleurs-0{1700 + i}" for i in range(4)]  # 1700–1703
EN_SAMPLES = [f"fleurs-0{1701 + i}" for i in range(4)]  # 1701–1704
ES_REF, EN_REF = "uno dos tres cuatro", "one two three four"
CODE = ("scripts/e03-evaluate.py", "src/largesc_mimi_lab/e03.py", "src/largesc_mimi_lab/e03a1.py")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _sha_lines(entries: dict[str, str], prefix: str = "") -> str:
    return "".join(f"{sha}  {prefix}{rel}\n" for rel, sha in entries.items())


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# Run de E01 sintético y su sello
# --------------------------------------------------------------------------- #
def _e01_run(tmp: Path) -> tuple[Path, dict]:
    run = tmp / "e01run"
    manifest = [{"sample_id": s, "sentence_id": int(s[-4:]), "dataset": "fleurs", "role": "eval", "gender": "male", "duration_seconds": 5.0, "reference_text_normalized": ES_REF} for s in ES_SAMPLES]
    p1.write_jsonl(run / "corpus" / "corpus_manifest.jsonl", manifest)
    (run / "asr" / "w2v").mkdir(parents=True)
    p1.write_jsonl(run / "asr" / "main.jsonl", [{"job_id": "x", "text": "y"}])
    p1.write_jsonl(run / "asr" / "w2v" / "main.jsonl", [{"job_id": "x", "text": "z"}])
    for s in ES_SAMPLES:
        (run / "variants" / s).mkdir(parents=True)
        for name in ("mimi_k2", "mimi_k4"):
            (run / "variants" / s / f"{name}.wav").write_bytes(f"{s}-{name}".encode())
    # valores por audio de español: K8 limpio cuesta 0,2 frente al original; U8 pierde 0,25 frente a R8
    wer_es = {"original": 0.0, "K8_clean": 0.2, "O6_clean": 0.1, "F8": 0.5, "K2": 0.6, "K4": 0.55, "O6": 0.3, "T1P": 0.25, "R8": 0.25, "U8": 0.5}
    rows, rows_w2v = [], []
    for s in ES_SAMPLES:
        for arm in ("original", "K8_clean", "O6_clean"):
            rows.append({"sample_id": s, "condition": "clean", "seed": "", "arm": arm, "wer": wer_es[arm], "cer": wer_es[arm] / 2, "text": "t"})
            rows_w2v.append({"sample_id": s, "condition": "clean", "seed": "", "arm": arm, "wer": wer_es[arm] + 0.1, "cer": wer_es[arm] / 2})
        for c in e01.CONDITIONS:
            for sd in e01.MASK_SEEDS:
                for arm in e01.ARMS:
                    rows.append({"sample_id": s, "condition": c, "seed": sd, "arm": arm, "wer": wer_es[arm], "cer": wer_es[arm] / 2, "text": "t", "schedule": "[]"})
                    if arm in ("F8", "R8", "U8", "O6"):
                        rows_w2v.append({"sample_id": s, "condition": c, "seed": sd, "arm": arm, "wer": wer_es[arm] + 0.1, "cer": wer_es[arm] / 2})
    _write_csv(run / "eval" / "rows.csv", rows)
    _write_csv(run / "eval_w2v" / "rows.csv", rows_w2v)
    p1.write_json(run / "eval" / "contrasts.json", {})
    p1.write_json(run / "eval_w2v" / "contrasts.json", {})
    p1.write_json(run / "eval" / "summary.json", {"protocol_id": e01.PROTOCOL_ID, "inputs": {"protocol_sha256": e03.E01_PROTOCOL_SHA256, "asr_main_sha256": p1.sha256_file(run / "asr" / "main.jsonl")}, "invalid_arms": []})
    p1.write_json(run / "eval_w2v" / "summary.json", {"inputs": {"main_eval_summary_sha256": p1.sha256_file(run / "eval" / "summary.json"), "main_eval_contrasts_sha256": p1.sha256_file(run / "eval" / "contrasts.json"), "asr_receiver_main_sha256": p1.sha256_file(run / "asr" / "w2v" / "main.jsonl"), "amendment_sha256": e03.E01_AMENDMENT_SHA256}, "invalid_arms_receiver": [], "fitness": {"passed": True}})
    sealed = [p for p in sorted(run.rglob("*")) if p.is_file() and not p.relative_to(run).as_posix().startswith(("eval", "SHA256SUMS"))]
    (run / "SHA256SUMS").write_text(_sha_lines({p.relative_to(run).as_posix(): p1.sha256_file(p) for p in sealed}, "./"), encoding="utf-8")
    pins = {"run_sha256sums": p1.sha256_file(run / "SHA256SUMS"), "protocol_sha256": e03.E01_PROTOCOL_SHA256, "amendment_sha256": e03.E01_AMENDMENT_SHA256, "files": {rel: p1.sha256_file(run / rel) for rel in ("corpus/corpus_manifest.jsonl", "asr/main.jsonl", "asr/w2v/main.jsonl", "eval/rows.csv", "eval/summary.json", "eval/contrasts.json", "eval_w2v/rows.csv", "eval_w2v/summary.json", "eval_w2v/contrasts.json")}}
    return run, pins


def _protocol(tmp: Path, pins: dict, *, code: tuple[str, ...] = CODE) -> Path:
    prep = tmp / "prep"
    prep.mkdir(exist_ok=True)
    code_sha = {rel: p1.sha256_file(ROOT / rel) for rel in code}
    proto = {
        "status": "FROZEN (prueba)", "protocol_id": e03.PROTOCOL_ID,
        "selection": {"seed": e03.CORPUS_SEED, "label": e03.SELECTION_LABEL},
        "corpus": {"shard": e03.FLEURS_EN_TEST["shard"], "shard_sha256": e03.FLEURS_EN_TEST["expected_sha256"], "revision": e03.FLEURS_EN_TEST["revision"], "config": "en_us"},
        "losses": {"seeds": list(e03.MASK_SEEDS), "conditions": list(e03.CONDITIONS)},
        "analysis": {"bootstrap_seed": e03.BOOTSTRAP_SEED, "n_boot": e03.N_BOOT},
        "analysis_B": {"primary_family": list(e03.LANG_PRIMARY_IDS)},
        "receiver_2": {"repo_id": e03a1.RECEIVER["repo_id"], "revision": e03a1.RECEIVER["revision"]},
        "e01_inputs": pins, "code_sha256": code_sha,
    }
    path = prep / "protocol.json"
    path.write_text(json.dumps(proto), encoding="utf-8")
    (prep / "code.sha256").write_text(_sha_lines(code_sha), encoding="utf-8")
    (prep / "SHA256SUMS").write_text(_sha_lines({"protocol.json": p1.sha256_file(path), "code.sha256": p1.sha256_file(prep / "code.sha256")}), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Run de E03 sintético
# --------------------------------------------------------------------------- #
def _en_run(tmp: Path, protocol: Path) -> Path:
    run = tmp / "e03run"
    rng = np.random.default_rng(0)
    manifest = []
    for i, sid in enumerate(EN_SAMPLES):
        T = 60 + 7 * i
        (run / "variants" / sid).mkdir(parents=True)
        np.save(run / "variants" / sid / "mimi_codes8.npy", rng.integers(0, 2048, size=(8, T)).astype(np.int64))
        for name in e03.CLEAN_ARMS.values():
            (run / "variants" / sid / f"{name}.wav").write_bytes(b"")
        manifest.append({"sample_id": sid, "sentence_id": int(sid[-4:]), "dataset": "fleurs", "language": "en_us", "role": "eval", "gender": "female" if i % 2 else "male", "duration_seconds": T * 0.08, "reference_text_normalized": EN_REF})
    p1.write_jsonl(run / "corpus" / "corpus_manifest.jsonl", manifest)
    assert _load("e03-plan").main(["--run-dir", str(run), "--protocol", str(protocol)]) == 0
    with pytest.raises(SystemExit):  # las máscaras se generan una sola vez
        _load("e03-plan").main(["--run-dir", str(run), "--protocol", str(protocol)])
    lossy_jobs, diag_jobs, main_jobs = [], [], []
    for sid in EN_SAMPLES:
        for c in e03.CONDITIONS:
            for sd in e03.MASK_SEEDS:
                tag = e03.job_tag(c, sd)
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
    n = len(EN_SAMPLES)
    p1.write_json(run / "lossy" / "generation_report.json", {"status": "passed", "gate_G0_all_passed": True, "samples": [{"sample_id": s, "opus_packet_sizes": {"opus_6k": [15] * (int(np.load(run / "variants" / s / "mimi_codes8.npy").shape[1]) * 4)}} for s in EN_SAMPLES]})
    p1.write_json(run / "protect" / "generation_report_diagnostic.json", {"status": "passed", "identity_gates": {"clean_protected_all_k8": True, "clean_repeat_wav_equals_phase1_k8": n, "f8_a0_wav_equals_2b_lite": n * 36, "f8_a0_kpf_equals_2b_rule": n * 36}, "samples": []})
    p1.write_json(run / "protect" / "generation_report_main.json", {"status": "passed", "samples": []})
    return run


def _asr_outputs(run: Path, sub: str, jobs: list[dict], spot: list[dict], text_for, *, language: str | None = None, model: dict | None = None, drop: str | None = None) -> None:
    d = run / sub
    d.mkdir(parents=True, exist_ok=True)
    p1.write_jsonl(d / "main.jsonl", [{"job_id": j["job_id"], "rep": 1, "text": text_for(j["job_id"])} for j in jobs if j["job_id"] != drop])
    p1.write_jsonl(d / "spot3.jsonl", [{"job_id": j["job_id"], "rep": r, "text": text_for(j["job_id"])} for j in spot for r in (1, 2, 3)])
    for name in ("main", "spot3"):
        rep: dict = {"status": "passed"}
        if language:
            rep.update({"kind": "e03-asr", "config": {"language": language}, "e03_wrapper": {"language": language}})
        if model:
            rep.update({"kind": "e03a1-asr", "model": model})
        p1.write_json(d / f"{name}.report.json", rep)


def test_e03_pipeline_bilingual_synthetic(tmp_path: Path) -> None:
    e01_run, pins = _e01_run(tmp_path)
    protocol = _protocol(tmp_path, pins)
    run = _en_run(tmp_path, protocol)

    assert _load("e03-jobs").main(["--run-dir", str(run)]) == 0
    jobs = p1.read_jsonl(run / "asr" / "jobs_main.jsonl")
    assert len(jobs) == len(e03.expected_job_ids(EN_SAMPLES)) == 89 * 4
    assert {j["arm"] for j in jobs} == set(e03.ARMS) | set(e03.CLEAN_ARMS)

    def en_text(job_id: str) -> str:
        return "one two three" if job_id.endswith(("__u8", "__k8")) else EN_REF

    drop = f"{EN_SAMPLES[0]}__ge05__s202__opus_6k"  # un trabajo faltante: invalida O6 en inglés
    _asr_outputs(run, "asr", jobs, p1.read_jsonl(run / "asr" / "jobs_spot.jsonl"), en_text, language="en", drop=drop)

    assert _load("e03a1-jobs").main(["--run-dir", str(run)]) == 0
    w_jobs = p1.read_jsonl(run / "asr" / "w2v" / "jobs_main.jsonl")
    assert len(w_jobs) == 51 * 4 and not any(j["job_id"].endswith(("__t1p", "__k2", "__k4", "K2_clean", "K4_clean")) for j in w_jobs)
    _asr_outputs(run, "asr/w2v", w_jobs, p1.read_jsonl(run / "asr" / "w2v" / "jobs_spot.jsonl"), lambda j: "one two" if j.endswith("__u8") else EN_REF, model={"revision": e03a1.RECEIVER["revision"], "snapshot": {"ok": True}})

    es_cli = _load("e03-es-clean-jobs")
    assert es_cli.main(["--run-dir", str(run), "--e01-run", str(e01_run), "--protocol", str(protocol)]) == 0
    es_jobs = p1.read_jsonl(run / "asr" / "es_clean" / "jobs_main.jsonl")
    assert len(es_jobs) == 2 * len(ES_SAMPLES) and all(Path(j["wav"]).is_absolute() and str(e01_run) in j["wav"] for j in es_jobs)
    _asr_outputs(run, "asr/es_clean", es_jobs, p1.read_jsonl(run / "asr" / "es_clean" / "jobs_spot.jsonl"), lambda j: "uno dos tres", language="es")

    out = tmp_path / "eval"
    ev = _load("e03-evaluate")
    code = ev.main(["--run-dir", str(run), "--protocol", str(protocol), "--e01-run", str(e01_run), "--out-dir", str(out)])
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert code == 1 and s["validity_gates"]["asr_coverage_complete"] is False and s["invalid_arms"] == ["O6"]
    assert all(v for k, v in s["validity_gates"].items() if k != "asr_coverage_complete")
    # A: réplica en inglés con la estadística de E01
    assert s["H1_en"]["iid10"]["WER_U8_minus_R8"] == 0.25 and s["H1_en"]["iid10"]["verdict"] == "confirmada"
    assert s["contrasts"]["iid05"]["F8-O6"]["valid"] is False and s["contrasts"]["iid05"]["U8-R8"]["valid"] is True
    assert s["contrasts"]["clean"]["K2_clean-K8_clean"]["diff_mean"] == 0.0
    assert s["receiver_2"]["available"] and all(s["receiver_2"]["gates"].values()) and s["receiver_2"]["contrasts"]["iid10"]["U8-R8"]["concordance"] == "concordante"
    # paso condicional
    assert s["es_clean"]["available"] is True
    # B: frases emparejadas, una sin pareja en cada lengua
    lang = s["lang"]
    assert lang["pairing"]["n_shared"] == 3 and lang["only_es_sentences"] == [1700] and lang["only_en_sentences"] == [1704]
    prim = lang["primary"]
    assert list(prim) == list(e03.LANG_PRIMARY_IDS)
    assert prim["L1"]["es_minus_en"] == pytest.approx(0.2) and prim["L1"]["verdict"] == "diferencia entre lenguas" and prim["L1"]["n_sentences"] == 3
    assert prim["L3@iid10"]["es_minus_en"] == pytest.approx(0.0) and prim["L3@iid10"]["verdict"] == "inconclusa"
    assert prim["L2@ge10"]["es_minus_en"] == pytest.approx(0.05)  # es: 0,5 − 0,2; en: 0,25 − 0
    cs = lang["contrasts"]["whisper"]
    assert cs["F8-O6@iid05"]["wer"]["valid"] is False and cs["L3@ge05"]["role"] == "secundaria"
    assert cs["K2-K8_clean"]["status"] == "calculada" and cs["K2-K8_clean"]["wer"]["diff_mean"] == pytest.approx(0.05)  # es 0,25 − 0,2; en 0
    assert cs["L1"]["cer"]["diff_mean"] == pytest.approx(0.1)
    w2v = lang["contrasts"]["w2v"]
    assert "K2-K8_clean" not in w2v and w2v["L1"]["wer"]["concordance_with_whisper"] == "concordante"
    assert w2v["F8-O6@iid10"]["wer"]["concordance_with_whisper"] == "no_valido"
    for name in ("SUMMARY.md", "rows.csv", "by_condition_arm.csv", "contrasts.json", "w2v_rows.csv", "w2v_contrasts.json", "es_clean_rows.csv", "lang_contrasts.json", "lang_by_sentence.csv"):
        assert (out / name).is_file(), name
    assert (out / "SUMMARY.md").read_text(encoding="utf-8").startswith("# E03")
    with pytest.raises(SystemExit):  # una sola ejecución
        ev.main(["--run-dir", str(run), "--protocol", str(protocol), "--e01-run", str(e01_run), "--out-dir", str(out)])


def test_es_clean_skipped_when_e01_wav_changed(tmp_path: Path) -> None:
    e01_run, pins = _e01_run(tmp_path)
    protocol = _protocol(tmp_path, pins)
    (e01_run / "variants" / ES_SAMPLES[1] / "mimi_k4.wav").write_bytes(b"cambiado")
    run = tmp_path / "e03run"
    cli = _load("e03-es-clean-jobs")
    assert cli.main(["--run-dir", str(run), "--e01-run", str(e01_run), "--protocol", str(protocol)]) == 2
    elig = json.loads((run / "asr" / "es_clean" / "eligibility.json").read_text(encoding="utf-8"))
    assert elig["eligible"] is False and elig["n_mismatch"] == 1 and not (run / "asr" / "es_clean" / "jobs_main.jsonl").exists()
    (e01_run / "variants" / ES_SAMPLES[1] / "mimi_k4.wav").unlink()
    assert cli.main(["--run-dir", str(run), "--e01-run", str(e01_run), "--protocol", str(protocol)]) == 2
    assert "ausentes" in json.loads((run / "asr" / "es_clean" / "eligibility.json").read_text(encoding="utf-8"))["reason"]
    es = _load("e03-evaluate").evaluate_es_clean(run, e01_run, {s: {"reference_text_normalized": ES_REF} for s in ES_SAMPLES})
    assert es["available"] is False and "saltado" in es["reason"]


@pytest.mark.parametrize("case", ["e01_rows_tampered", "code_modified", "not_frozen"])
def test_evaluate_refuses_before_writing(tmp_path: Path, case: str) -> None:
    e01_run, pins = _e01_run(tmp_path)
    protocol = _protocol(tmp_path, pins)
    ev = _load("e03-evaluate")
    if case == "e01_rows_tampered":
        with (e01_run / "eval" / "rows.csv").open("a", encoding="utf-8") as h:
            h.write("x\n")
        with pytest.raises(SystemExit, match="sello"):
            ev.verify_e01_inputs(e01_run, pins)
        return
    data = json.loads(protocol.read_text(encoding="utf-8"))
    if case == "code_modified":
        data["code_sha256"]["scripts/e03-evaluate.py"] = "0" * 64
        (protocol.parent / "code.sha256").write_text(_sha_lines(data["code_sha256"]), encoding="utf-8")
    else:
        data["status"] = "CANDIDATO (sin congelar)"
    protocol.write_text(json.dumps(data), encoding="utf-8")
    (protocol.parent / "SHA256SUMS").write_text(_sha_lines({"protocol.json": p1.sha256_file(protocol), "code.sha256": p1.sha256_file(protocol.parent / "code.sha256")}), encoding="utf-8")
    out = tmp_path / "eval"
    with pytest.raises(SystemExit):
        ev.main(["--run-dir", str(tmp_path / "nada"), "--protocol", str(protocol), "--e01-run", str(e01_run), "--out-dir", str(out)])
    assert not out.exists()


def test_e01_frozen_files_still_verify() -> None:
    res = _load("e03-evaluate").verify_e01_frozen()
    assert all(v["ok"] for v in res.values()) and res["work/e01-prep/code.sha256"]["entries"] == 21


# --------------------------------------------------------------------------- #
# Envoltorios: Whisper con otro idioma y segundo receptor con otro modelo, sin red ni GPU
# --------------------------------------------------------------------------- #
def _fake_whisper(monkeypatch: pytest.MonkeyPatch, tmp: Path, seen: dict) -> None:
    model_dir = tmp / "whisper-model" / "rev123"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"modelo")

    class WhisperModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, wav, **kwargs):
            seen.update(kwargs)
            return iter([types.SimpleNamespace(text=" hello world ", avg_logprob=-0.1, no_speech_prob=0.0, compression_ratio=1.0)]), types.SimpleNamespace(duration=1.0, language=kwargs["language"], language_probability=1.0)

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = WhisperModel
    fw.__version__ = "fake"
    utils = types.ModuleType("faster_whisper.utils")
    utils.download_model = lambda name, local_files_only=True: str(model_dir)
    ct2 = types.ModuleType("ctranslate2")
    ct2.get_cuda_device_count = lambda: 1
    ct2.__version__ = "fake"
    for name, mod in (("faster_whisper", fw), ("faster_whisper.utils", utils), ("ctranslate2", ct2)):
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.mark.parametrize("language", ["en", "es"])
def test_e03_asr_wrapper_sets_language_and_records_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str) -> None:
    seen: dict = {}
    _fake_whisper(monkeypatch, tmp_path, seen)
    (tmp_path / "a.wav").write_bytes(b"")
    p1.write_jsonl(tmp_path / "jobs.jsonl", [{"job_id": "j1", "sample_id": "s", "condition": "clean__original", "role": "eval", "dataset": "fleurs", "wav": "a.wav"}])
    wrapper = _load("e03-asr")
    code = wrapper.main(["--language", language, "--run-dir", str(tmp_path), "--jobs", "jobs.jsonl", "--output", "out.jsonl", "--repetitions", "1", "--device", "cpu"])
    rep = json.loads((tmp_path / "out.report.json").read_text(encoding="utf-8"))
    assert code == 0 and seen["language"] == language and seen["beam_size"] == 5
    assert rep["config"]["language"] == language and rep["kind"] == "e03-asr" and rep["e03_wrapper"]["recorded_language_matches"]
    assert rep["e03_wrapper"]["wrapped_sha256"] == p1.sha256_file(ROOT / "scripts" / "phase1-asr.py")
    assert p1.read_jsonl(tmp_path / "out.jsonl")[0]["language"] == language
    with pytest.raises(SystemExit):
        wrapper.load_wrapped("fr")
    # la copia cargada no altera la de fase 1
    assert _load("phase1-asr").ASR_CONFIG["language"] == "es"


def test_e03a1_fetch_model_wrapper_uses_english_receiver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = e03a1.RECEIVER
    snap = tmp_path / "snapshots" / rec["revision"]
    snap.mkdir(parents=True)
    (snap / "w.bin").write_bytes(b"pesos")
    monkeypatch.setitem(rec, "files", {"w.bin": {"size": 5, "sha256": p1.sha256_file(snap / "w.bin")}})
    seen: dict = {}

    def snapshot_download(**kwargs):
        seen.update(kwargs)
        return str(snap)

    class HfApi:
        def model_info(self, repo_id, revision):
            return types.SimpleNamespace(sha=revision)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(__version__="fake", HfApi=HfApi, snapshot_download=snapshot_download))
    fetch = _load("e03a1-fetch-model")
    report = tmp_path / "fetch.json"
    assert fetch.main(["--report", str(report)]) == 0
    r = json.loads(report.read_text(encoding="utf-8"))
    assert seen["repo_id"] == rec["repo_id"] and seen["revision"] == rec["revision"] and "tokenizer_config.json" not in seen["allow_patterns"]
    assert r["kind"] == "e03a1-fetch-model" and r["repo_id"] == rec["repo_id"] and r["e03_wrapper"]["revision"] == rec["revision"]
    asr = _load("e03a1-asr")
    mod = asr._fetch.load_wrapped("e01a1-asr")
    assert mod.e01a1.RECEIVER is rec and mod.e01a1.ctc_greedy_decode is e03a1.ctc_greedy_decode
    assert _load("e01a1-asr").e01a1.RECEIVER["repo_id"].endswith("spanish")


def test_prepare_corpus_with_fake_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    e01_run, pins = _e01_run(tmp_path)
    protocol = _protocol(tmp_path, pins)
    prep = _load("e03-prepare-corpus")
    ids = [1700, 1700, 1701, 1702, 1702, 1705]
    cols = {"id": ids, "path": [f"u{i}.wav" for i in range(6)], "gender": [0, 1, 0, 1, 0, 1], "num_samples": [16000] * 6, "transcription": ["one two"] * 6, "raw_transcription": ["One two."] * 6, "audio": [{"bytes": b"x", "path": f"u{i}.wav"} for i in range(6)]}
    monkeypatch.setattr(prep.prep, "fetch_shard", lambda name, cache, local: {"path": "fake", "sha256": e03.FLEURS_EN_TEST["expected_sha256"], "size_bytes": e03.FLEURS_EN_TEST["expected_size_bytes"], "sha256_matches_expected": True, "sha256_matches_hub": True})
    monkeypatch.setattr(prep.prep, "read_parquet_columns", lambda path: cols)
    monkeypatch.setitem(e03.FLEURS_EN_TEST, "expected_rows", 6)

    def qc_pool(rows, dataset, exclusions, frac):
        for r in rows:
            r.update({"qc_ok": r["uid"] != "u2", "qc_failed": [] if r["uid"] != "u2" else ["duration_max"], "qc": {"checks": {}, "metrics": {}}, "qc_speech_ratio_warning": False, "source_sha256": r["uid"]})
        return {"enforced": True}

    monkeypatch.setattr(prep.prep, "qc_pool", qc_pool)
    monkeypatch.setattr(prep.prep, "write_pair", lambda row, d, r, sid: {"duration_seconds": 1.0, "canonical_file": f"corpus/fleurs/canonical/{sid}.wav"})
    run = tmp_path / "prep-run"
    assert prep.main(["--run-dir", str(run), "--protocol", str(protocol), "--e01-manifest", str(e01_run / "corpus" / "corpus_manifest.jsonl")]) == 0
    rep = json.loads((run / "corpus" / "prepare_report.json").read_text(encoding="utf-8"))
    c = rep["counts"]
    assert c["selected"] == 3 and c["sentences_without_eligible_recording"] == 1 and c["shared_with_e01"]["n_shared"] == 2
    assert rep["sentence_id_range_pool"]["ok"] and all(r["language"] == "en_us" for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl"))
    with pytest.raises(SystemExit):  # la selección no se regenera
        prep.main(["--run-dir", str(run), "--protocol", str(protocol), "--e01-manifest", str(e01_run / "corpus" / "corpus_manifest.jsonl")])
    cols["id"][5] = 1500  # fuera del rango de test: se detiene
    run2 = tmp_path / "prep-run2"
    assert prep.main(["--run-dir", str(run2), "--protocol", str(protocol), "--e01-manifest", str(e01_run / "corpus" / "corpus_manifest.jsonl")]) == 1
    assert "rango de test" in json.loads((run2 / "corpus" / "prepare_report.json").read_text(encoding="utf-8"))["errors"][0]
