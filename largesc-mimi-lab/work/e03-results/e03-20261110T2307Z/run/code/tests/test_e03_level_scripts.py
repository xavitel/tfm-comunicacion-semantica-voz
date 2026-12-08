"""E03 · Anexo 01 · scripts sobre datos sintéticos (sin torch, sin red, sin GPU).

Preparación del corpus con ganancia sobre un shard simulado (WAV en coma flotante a ganancia muy baja, decodificados con
las funciones de fase 1) y sensibilidad sobre una evaluación principal simulada. El protocolo padre es el congelado real;
el anexo, uno congelado de prueba en una carpeta temporal.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from largesc_mimi_lab import e03, e03_level
from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "work" / "e03-prep" / "protocol.json"
E01_MANIFEST = ROOT / "work" / "e01-results" / e03.E01_RUN_ID / "run" / "corpus" / "corpus_manifest.jsonl"
CODE = ("src/largesc_mimi_lab/e03_level.py", "scripts/e03-level-prepare-corpus.py", "scripts/e03-level-sensitivity.py")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _amendment(tmp: Path, *, status: str = "FROZEN (prueba)", target: float = e03_level.TARGET_RMS_DBFS) -> Path:
    d = tmp / "amendment-01"
    d.mkdir(parents=True, exist_ok=True)
    code = {rel: p1.sha256_file(ROOT / rel) for rel in CODE}
    am = {"status": status, "amendment_id": e03_level.AMENDMENT_ID, "parent_protocol_sha256": p1.sha256_file(PROTOCOL), "level": {"target_rms_dbfs": target, "full_scale_limit": 1.0}, "sensitivity": {"min_original_rms_dbfs": e03_level.SENSITIVITY_MIN_ORIGINAL_DBFS}, "code_sha256": code}
    (d / "amendment.json").write_text(json.dumps(am), encoding="utf-8")
    (d / "code.sha256").write_text("".join(f"{v}  {k}\n" for k, v in code.items()), encoding="utf-8")
    (d / "SHA256SUMS").write_text(f"{p1.sha256_file(d / 'amendment.json')}  amendment.json\n{p1.sha256_file(d / 'code.sha256')}  code.sha256\n", encoding="utf-8")
    return d / "amendment.json"


def _speech(rms_dbfs: float, seconds: float, seed: int, sr: int = 16000) -> bytes:
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    x = np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) + 0.05 * rng.standard_normal(n)
    x = x / np.sqrt(np.mean(x**2)) * 10 ** (rms_dbfs / 20)
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def test_qc_after_gain_and_manifest_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    am = _amendment(tmp_path)
    mod = _load("e03-level-prepare-corpus")
    # 1700: dos grabaciones (−62 y −27 dBFS); 1701: una de 25 s (falla duration_max); 1702: −45 dBFS
    specs = [(1700, -62.0, 3.0, 1), (1700, -27.0, 3.0, 0), (1701, -60.0, 25.0, 1), (1702, -45.0, 2.5, 0)]
    cols = {"id": [s[0] for s in specs], "path": [f"u{i}.wav" for i in range(len(specs))], "gender": [s[3] for s in specs], "num_samples": [int(s[2] * 16000) for s in specs], "transcription": ["one two"] * len(specs), "raw_transcription": ["One two."] * len(specs), "audio": [{"bytes": _speech(s[1], s[2], i), "path": f"u{i}.wav"} for i, s in enumerate(specs)]}
    monkeypatch.setattr(mod.prep, "fetch_shard", lambda name, cache, local: {"path": "fake", "sha256": e03.FLEURS_EN_TEST["expected_sha256"], "size_bytes": e03.FLEURS_EN_TEST["expected_size_bytes"], "sha256_matches_expected": True, "sha256_matches_hub": True})
    monkeypatch.setattr(mod.prep, "read_parquet_columns", lambda path: cols)
    monkeypatch.setitem(e03.FLEURS_EN_TEST, "expected_rows", len(specs))
    run = tmp_path / "run"
    args = ["--run-dir", str(run), "--protocol", str(PROTOCOL), "--amendment", str(am), "--e01-manifest", str(E01_MANIFEST)]
    assert mod.main(args) == 0
    rep = json.loads((run / "corpus" / "prepare_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "passed" and rep["amendment_sha256"] == p1.sha256_file(am)
    assert rep["counts"]["pool_qc_ok"] == 3 and rep["counts"]["selected"] == 2 and rep["counts"]["sentences_without_eligible_recording"] == 1
    manifest = p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl")
    for r in manifest:
        assert {"level_rms_original_dbfs", "level_gain_db", "level_clipped_fraction", "sample_id", "sentence_id", "duration_seconds", "reference_text_normalized", "canonical_file", "source_sha256", "role", "dataset", "gender"} <= set(r)
        assert r["qc"]["metrics"]["rms_dbfs"] == pytest.approx(e03_level.TARGET_RMS_DBFS, abs=0.05)
        canon, sr = sf.read(run / r["canonical_file"], dtype="float32")
        assert sr == 24000 and p1.rms_dbfs(canon) == pytest.approx(e03_level.TARGET_RMS_DBFS, abs=0.3)
        # la fuente conserva los bytes originales
        assert p1.sha256_file(run / r["source_file"]) == r["source_sha256"]
    by_sid = {r["sentence_id"]: r for r in manifest}
    assert by_sid[1702]["level_gain_db"] == pytest.approx(-24.2 + 45.0, abs=0.01)
    split = json.loads((run / "corpus" / "split_manifest.json").read_text(encoding="utf-8"))
    assert split["amendment"]["amendment_id"] == e03_level.AMENDMENT_ID and split["amendment"]["target_rms_dbfs"] == e03_level.TARGET_RMS_DBFS
    with pytest.raises(SystemExit):  # la selección no se regenera
        mod.main(args)


@pytest.mark.parametrize("case", ["candidate", "constant_changed"])
def test_prepare_refuses_unfrozen_or_inconsistent_amendment(tmp_path: Path, case: str) -> None:
    am = _amendment(tmp_path, status="CANDIDATO") if case == "candidate" else _amendment(tmp_path, target=-20.0)
    with pytest.raises(SystemExit):
        e03_level.verify_frozen_amendment(am, PROTOCOL, ROOT)
    run = tmp_path / "run"
    with pytest.raises(SystemExit):
        _load("e03-level-prepare-corpus").main(["--run-dir", str(run), "--protocol", str(PROTOCOL), "--amendment", str(am), "--e01-manifest", str(E01_MANIFEST)])
    assert not (run / "corpus" / "corpus_manifest.jsonl").exists()


def _main_eval(run: Path) -> Path:
    ev = run / "eval"
    ev.mkdir(parents=True)
    levels = {1700: -25.0, 1701: -30.0, 1702: -60.0, 1703: -55.0}
    p1.write_jsonl(run / "corpus" / "corpus_manifest.jsonl", [{"sample_id": f"fleurs-0{s}", "sentence_id": s, "role": "eval", "level_rms_original_dbfs": v} for s, v in levels.items()])
    rows = []
    for receiver in ("whisper", "w2v"):
        for metric in ("wer", "cer"):
            for cid in e03.LANG_PRIMARY_IDS + ("OPUS_clean",):
                for s in levels:
                    d = 0.1 if levels[s] >= -32.9 else 0.5
                    rows.append({"receiver": receiver, "metric": metric, "contrast": cid, "sentence_id": s, "within_es": d, "within_en": 0.0, "es_minus_en": d})
    with (ev / "lang_by_sentence.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p1.write_json(ev / "summary.json", {"protocol_id": e03.PROTOCOL_ID, "inputs": {"protocol_sha256": p1.sha256_file(PROTOCOL)}, "lang": {"primary": {cid: {"es_minus_en": 0.3, "ci95": [0.1, 0.5], "p_holm": 0.01, "n_sentences": 4, "verdict": "diferencia entre lenguas"} for cid in e03.LANG_PRIMARY_IDS}}})
    (ev / "SUMMARY.md").write_text("# E03\n", encoding="utf-8")
    return ev


def test_level_sensitivity_on_synthetic_evaluation(tmp_path: Path) -> None:
    am = _amendment(tmp_path)
    run = tmp_path / "run"
    ev = _main_eval(run)
    summary_md = (ev / "SUMMARY.md").read_bytes()
    sens = _load("e03-level-sensitivity")
    args = ["--run-dir", str(run), "--protocol", str(PROTOCOL), "--amendment", str(am)]
    assert sens.main(args) == 0
    out = json.loads((ev / "level_sensitivity.json").read_text(encoding="utf-8"))
    assert out["n_english_at_or_above_threshold"] == 2 and set(out["results"]) == {"whisper", "w2v"}
    assert set(out["results"]["whisper"]) == set(e03.LANG_PRIMARY_IDS)
    l1 = out["results"]["whisper"]["L1"]
    assert l1["wer"]["n_sentences"] == 2 and l1["wer"]["diff_mean"] == pytest.approx(0.1) and l1["wer"]["diff_mean_full"] == pytest.approx(0.3)
    assert l1["cer"]["ci95"] == pytest.approx([0.1, 0.1]) and "p_holm" not in l1["wer"] and l1["main_analysis"]["verdict"] == "diferencia entre lenguas"
    assert (ev / "LEVEL_SENSITIVITY.md").read_text(encoding="utf-8").startswith("# E03 · Anexo 01")
    assert (ev / "SUMMARY.md").read_bytes() == summary_md
    with pytest.raises(SystemExit):  # una sola vez
        sens.main(args)


def test_level_sensitivity_refuses_without_main_evaluation(tmp_path: Path) -> None:
    am = _amendment(tmp_path)
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    with pytest.raises(SystemExit, match="evaluación principal"):
        _load("e03-level-sensitivity").main(["--run-dir", str(run), "--protocol", str(PROTOCOL), "--amendment", str(am)])
    assert not (run / "eval" / "level_sensitivity.json").exists()
