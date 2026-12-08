"""Tests CPU, sin red, sin modelo, de las utilidades de la Fase 1 y del verificador."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from largesc_mimi_lab import phase1 as p1

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Texto
# --------------------------------------------------------------------------- #
def test_normalize_text_keeps_accents_digits_and_negations() -> None:
    assert p1.normalize_text("¿Hola, Señor Pérez? ¡No pagué 25 € ayer!") == "hola señor pérez no pagué 25 ayer"
    assert p1.normalize_text("  Múltiples   espacios\tY_tabs ") == "múltiples espacios y tabs"
    assert p1.normalize_text(None) == ""
    # NFC: forma descompuesta y compuesta convergen
    assert p1.normalize_text("café") == p1.normalize_text("café")


def test_wer_cer_values_and_empty_hypothesis() -> None:
    perfect = p1.wer_cer("Quiero ver el saldo.", "quiero ver el saldo")
    assert perfect["wer"] == 0.0 and perfect["cer"] == 0.0 and perfect["empty_hypothesis"] is False
    one = p1.wer_cer("quiero ver el saldo", "quiero ver mi saldo")
    assert one["wer"] == pytest.approx(0.25) and one["word_errors"] == 1
    empty = p1.wer_cer("no quiero", "")
    assert empty["wer"] == 1.0 and empty["empty_hypothesis"] is True and empty["hyp_ref_word_ratio"] == 0.0
    inserted = p1.wer_cer("uno dos", "uno dos tres cuatro")
    assert inserted["wer"] == 1.0 and inserted["hyp_ref_word_ratio"] == 2.0


# --------------------------------------------------------------------------- #
# Selección determinista y particiones
# --------------------------------------------------------------------------- #
def test_stable_key_is_deterministic_and_seed_dependent() -> None:
    assert p1.stable_key(1, "a", "b") == p1.stable_key(1, "a", "b")
    assert p1.stable_key(1, "a", "b") != p1.stable_key(2, "a", "b")
    assert len(p1.stable_key(0, "x")) == 64


def _fleurs_candidates():
    rows = []
    for sentence in range(12):
        for speaker in range(2):
            rows.append({"uid": f"s{sentence}-{speaker}", "sentence_id": sentence, "gender": "female" if speaker == 0 else "male", "qc_ok": sentence != 3, "qc_failed": [] if sentence != 3 else ["duration_max"]})
    return rows


def test_select_fleurs_one_recording_per_sentence_and_balanced() -> None:
    selected, decisions = p1.select_fleurs(_fleurs_candidates(), per_gender=4, seed=7)
    assert len(selected) == 8
    assert sum(1 for s in selected if s["gender"] == "female") == 4
    assert len({s["sentence_id"] for s in selected}) == 8
    assert all(s["qc_ok"] for s in selected)
    again, _ = p1.select_fleurs(_fleurs_candidates(), per_gender=4, seed=7)
    assert [s["uid"] for s in again] == [s["uid"] for s in selected]
    other, _ = p1.select_fleurs(_fleurs_candidates(), per_gender=4, seed=8)
    assert [s["uid"] for s in other] != [s["uid"] for s in selected]
    assert not any(d.get("decision") == "quota_not_met" for d in decisions)
    # Con 12 frases y 4+4 cuotas, en algún orden el segundo género tropieza con frases ya usadas y las omite
    skipped = False
    for seed in range(20):
        chosen, decs = p1.select_fleurs(_fleurs_candidates(), per_gender=4, seed=seed)
        assert len({c["sentence_id"] for c in chosen}) == 8 and all(c["qc_ok"] for c in chosen)
        skipped = skipped or any(d.get("decision") == "skipped_sentence_used" for d in decs)
    assert skipped


def _minds_rows():
    rows = []
    for intent in ("balance", "freeze"):
        for i in range(8):
            rows.append({"uid": f"{intent}-{i}", "intent": intent, "norm_text": f"{intent} frase {i}", "qc_ok": i != 0, "qc_failed": [] if i else ["clipping"], "source_sha256": f"h-{intent}-{i}"})
    # texto duplicado en dos audios de la misma intención
    rows[3]["norm_text"] = rows[2]["norm_text"]
    return rows


def test_select_minds_eval_uses_only_singletons_with_qc() -> None:
    rows = _minds_rows()
    selected, decisions = p1.select_minds_eval(rows, per_class=2, seed=3)
    assert len(selected) == 4
    assert all(s["qc_ok"] for s in selected)
    groups = p1.group_by_text(rows)
    assert all(len(groups[s["norm_text"]]) == 1 for s in selected)
    assert {s["intent"] for s in selected} == {"balance", "freeze"}
    assert not any(d.get("decision") == "quota_not_met" for d in decisions)


def test_split_validation_keeps_text_groups_together_and_no_overlap() -> None:
    rows = _minds_rows()
    eval_rows, _ = p1.select_minds_eval(rows, per_class=1, seed=3)
    remaining = [r for r in rows if r["uid"] not in {e["uid"] for e in eval_rows}]
    validation, train, decisions = p1.split_minds_validation(remaining, per_class=2, seed=3)
    assert len(validation) + len(train) == len(remaining)
    dup_text = rows[2]["norm_text"]
    dup_splits = {("validation" if r in validation else "train") for r in remaining if r["norm_text"] == dup_text}
    assert len(dup_splits) == 1
    assert all(r["qc_ok"] for r in validation)
    overlap = p1.check_overlaps({"eval": eval_rows, "validation": validation, "train": train})
    assert overlap["ok"], overlap
    # Un solapamiento plantado se detecta
    planted = p1.check_overlaps({"a": [{"uid": "x", "source_sha256": "1", "norm_text": "hola"}], "b": [{"uid": "y", "source_sha256": "2", "norm_text": "hola"}]})
    assert planted["ok"] is False and planted["overlaps"][0]["field"] == "norm_text"


# --------------------------------------------------------------------------- #
# Audio: QC y canónico
# --------------------------------------------------------------------------- #
def _burst_signal(sr: int = 16_000, seconds: float = 3.0, duty: float = 0.7, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    x = rng.normal(scale=0.2, size=n).astype(np.float32)
    period = int(sr * 0.5)
    for start in range(0, n, period):
        x[start + int(period * duty) : start + period] = 0.0
    return x


def test_audio_quality_checks_pass_and_fail_cases() -> None:
    ok = p1.audio_quality_checks(_burst_signal(), 16_000)
    assert ok["ok"], ok["failed"]
    assert 0.5 <= ok["metrics"]["speech_ratio"] <= 0.9
    nan = p1.audio_quality_checks(np.full(16_000 * 2, np.nan, dtype=np.float32), 16_000)
    assert "finite" in nan["failed"]
    silent = p1.audio_quality_checks(np.zeros(16_000 * 2, dtype=np.float32), 16_000)
    assert "not_silent" in silent["failed"]
    short = p1.audio_quality_checks(_burst_signal(seconds=1.0), 16_000)
    assert "duration_min" in short["failed"]
    long = p1.audio_quality_checks(_burst_signal(seconds=21.0), 16_000)
    assert "duration_max" in long["failed"]
    clipped = np.clip(_burst_signal() * 20, -1.0, 1.0)
    assert "clipping" in p1.audio_quality_checks(clipped, 16_000)["failed"]
    assert p1.audio_quality_checks(np.array([], dtype=np.float32), 16_000)["failed"]


def test_speech_ratio_policy_downgrades_when_unreliable() -> None:
    results = [{"failed": []}] * 6 + [{"failed": ["speech_ratio"]}] * 4
    policy = p1.speech_ratio_policy(results, max_reject_fraction=0.30)
    assert policy["enforced"] is False and policy["fraction"] == pytest.approx(0.4)
    assert p1.effective_qc({"failed": ["speech_ratio"]}, False) == (True, [])
    assert p1.effective_qc({"failed": ["speech_ratio", "clipping"]}, False) == (False, ["clipping"])
    assert p1.speech_ratio_policy(results[:9], max_reject_fraction=0.5)["enforced"] is True


def test_to_canonical_downmixes_resamples_and_scales_peaks() -> None:
    stereo = np.column_stack([_burst_signal(seconds=2.0), _burst_signal(seconds=2.0, seed=1)]) * 3.0
    canonical = p1.to_canonical(stereo, 16_000, 24_000)
    assert canonical["source_channels"] == 2
    assert abs(canonical["samples"].size - 48_000) <= 4
    assert canonical["peak_scaled"] is True and float(np.max(np.abs(canonical["samples"]))) <= 1.0
    assert canonical["resample_method"] != "none"
    same = p1.to_canonical(_burst_signal(24_000, 1.0), 24_000)
    assert same["resample_method"] == "none" and same["samples"].size == 24_000


# --------------------------------------------------------------------------- #
# Intención: voto, inestabilidad, métricas
# --------------------------------------------------------------------------- #
def test_majority_vote_and_intent_outcome() -> None:
    assert p1.majority_vote(["a", "a", "a"]) == {"prediction": "a", "stable": True, "unanimous": True, "counts": {"a": 3}}
    two = p1.majority_vote(["a", "b", "a"])
    assert two["prediction"] == "a" and two["stable"] and not two["unanimous"]
    unstable = p1.majority_vote(["a", "b", "c"])
    assert unstable["prediction"] == p1.UNSTABLE_LABEL and unstable["stable"] is False
    ok = p1.intent_outcome(["balance", "balance", "freeze"], ["t", "t", "u"], "balance")
    assert ok["correct"] is True and ok["unstable"] is False and ok["identical_asr_outputs"] is False
    bad = p1.intent_outcome(["a", "b", "c"], ["x", "y", "z"], "a")
    assert bad["correct"] is False and bad["unstable"] is True
    empty = p1.intent_outcome(["balance", "balance", "balance"], ["", "", ""], "balance")
    assert empty["correct"] is False and empty["prediction"] == p1.EMPTY_LABEL and empty["n_empty"] == 3 and empty["identical_asr_outputs"] is True


def test_confusion_macro_f1_and_per_class() -> None:
    labels = ["a", "b"]
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "b", "b", p1.UNSTABLE_LABEL]
    matrix, rows, cols = p1.confusion_matrix(y_true, y_pred, labels)
    assert rows == labels and cols == ["a", "b", p1.UNSTABLE_LABEL, p1.EMPTY_LABEL]
    assert matrix.tolist() == [[1, 1, 0, 0], [0, 1, 1, 0]]
    # a: tp1 fp0 fn1 → 2/3 ; b: tp1 fp1 fn1 → 0.5 → macro 0.5833
    assert p1.macro_f1(y_true, y_pred, labels) == pytest.approx((2 / 3 + 0.5) / 2)
    pca = p1.per_class_accuracy(y_true, y_pred, labels)
    assert pca["a"]["accuracy"] == 0.5 and pca["b"]["n"] == 2
    assert p1.paired_change_counts([True, False, True], [True, True, False]) == {"both_correct": 1, "original_only": 1, "condition_only": 1, "neither": 0, "n": 3}


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def test_bootstrap_ci_is_deterministic_and_brackets_mean() -> None:
    values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    first = p1.bootstrap_ci(values, n_boot=500, seed=1)
    second = p1.bootstrap_ci(values, n_boot=500, seed=1)
    assert first == second
    assert first["ci_low"] <= first["estimate"] <= first["ci_high"] and first["n"] == 6
    constant = p1.bootstrap_ci([0.3] * 10, n_boot=100)
    assert constant["ci_low"] == pytest.approx(0.3) and constant["ci_high"] == pytest.approx(0.3)
    paired = p1.paired_difference_ci([0.5, 0.6, 0.7], [0.2, 0.2, 0.2], n_boot=200)
    assert paired["estimate"] == pytest.approx(0.4) and paired["direction"] == "condición − original"
    assert p1.bootstrap_ci([])["estimate"] is None
    f1 = p1.bootstrap_macro_f1(["a", "b", "a", "b"], ["a", "b", "a", "a"], ["a", "b"], n_boot=100)
    assert 0 <= f1["ci_low"] <= f1["estimate"] <= f1["ci_high"] <= 1


# --------------------------------------------------------------------------- #
# Opus TOC, tasas, entorno, archivos
# --------------------------------------------------------------------------- #
def test_parse_opus_toc_known_configs() -> None:
    silk_nb_20 = p1.parse_opus_toc(1 << 3)
    assert (silk_nb_20["mode"], silk_nb_20["bandwidth"], silk_nb_20["frame_duration_ms"]) == ("SILK", "NB", 20.0)
    celt_fb_20 = p1.parse_opus_toc((31 << 3) | 0b100)
    assert (celt_fb_20["mode"], celt_fb_20["bandwidth"], celt_fb_20["frame_duration_ms"], celt_fb_20["stereo"]) == ("CELT", "FB", 20.0, True)
    hybrid = p1.parse_opus_toc(13 << 3)
    assert (hybrid["mode"], hybrid["bandwidth"], hybrid["frame_duration_ms"]) == ("Hybrid", "SWB", 20.0)


def test_rate_table_and_condition_info() -> None:
    rows = p1.rate_table()
    assert [r["condition"] for r in rows] == list(p1.CONDITIONS) and len(rows) == 8
    assert p1.condition_rate_info("mimi_k1")["nominal_bps"] == 137.5
    assert p1.condition_rate_info("mimi_k8")["nominal_bps"] == 1100.0
    assert p1.condition_rate_info("opus_6k")["nominal_bps"] == 6000.0
    assert p1.condition_rate_info("original")["nominal_bps"] is None
    assert "no es bitrate efectivo" in p1.MIMI_RATE_LABEL
    assert not any(r["comparable_as_transport_bitrate"] for r in rows if r["family"] == "mimi")
    with pytest.raises(ValueError):
        p1.condition_rate_info("mimi_k3")


def test_environment_snapshot_detects_shadowing() -> None:
    clean = p1.environment_snapshot(("numpy",), forbidden_path_fragments=("/definitely/not/a/real/path",))
    assert clean["shadowing_check"]["ok"] is True and clean["modules"]["numpy"]["version"]
    import os

    fragment = os.path.dirname(np.__file__)
    dirty = p1.environment_snapshot((), forbidden_path_fragments=(fragment,))
    assert dirty["shadowing_check"]["ok"] is False and "numpy" in dirty["shadowing_check"]["modules_loaded_from_forbidden_paths"]


def test_jsonl_roundtrip_and_numpy_types(tmp_path) -> None:
    rows = [{"a": np.int64(3), "b": np.float32(0.5), "c": np.array([1, 2])}, {"a": "x"}]
    path = p1.write_jsonl(tmp_path / "x.jsonl", rows)
    back = p1.read_jsonl(path)
    assert back[0] == {"a": 3, "b": 0.5, "c": [1, 2]} and back[1] == {"a": "x"}


def test_codes8_prefix_slicing_matches_numpy_semantics() -> None:
    codes = (np.arange(8 * 10).reshape(8, 10) * 37) % 2048
    for k in (1, 2, 4, 8):
        prefix = codes[:k]
        assert prefix.shape == (k, 10) and np.array_equal(prefix, codes[:k, :])
    torch = pytest.importorskip("torch")
    from largesc_mimi_lab.phase0 import truncate_codebooks

    tensor = torch.from_numpy(codes)[None]
    assert torch.equal(truncate_codebooks(tensor, 4)[0], torch.from_numpy(codes[:4]))


# --------------------------------------------------------------------------- #
# Evaluación con clasificador falso
# --------------------------------------------------------------------------- #
class _FakeClassifier:
    def predict(self, texts):
        out = []
        for t in texts:
            out.append("balance" if "saldo" in t else "freeze" if "bloquear" in t else "abroad")
        return out


def test_evaluate_pairs_with_fake_classifier(tmp_path) -> None:
    evaluate = _load_script("phase1-evaluate")
    manifest = {
        "minds-1": {"sample_id": "minds-1", "dataset": "minds14", "role": "eval", "reference_text_normalized": "quiero ver el saldo", "reference_kind": "dataset", "intent": "balance", "duration_seconds": 2.0, "gender": None},
        "fleurs-1": {"sample_id": "fleurs-1", "dataset": "fleurs", "role": "eval", "reference_text_normalized": "hola mundo", "reference_kind": "human", "intent": None, "duration_seconds": 2.0, "gender": "female"},
    }
    asr = {
        ("minds-1", "original"): [{"rep": 1, "text": "Quiero ver el saldo."}, {"rep": 2, "text": "quiero ver el saldo"}, {"rep": 3, "text": "quiero ver el saldo"}],
        ("minds-1", "mimi_k1"): [{"rep": 1, "text": "quiero bloquear"}, {"rep": 2, "text": ""}, {"rep": 3, "text": "algo raro"}],
        ("fleurs-1", "original"): [{"rep": 1, "text": "hola mundo"}, {"rep": 2, "text": "hola mundo"}, {"rep": 3, "text": "hola, Mundo!"}],
    }
    context = {"manifest": manifest, "model": _FakeClassifier(), "asr": asr, "labels": list(p1.MINDS14_INTENTS)}
    long_rows, pairs = evaluate.evaluate_pairs([("minds-1", "original"), ("minds-1", "mimi_k1"), ("fleurs-1", "original")], context, tmp_path, 3)
    assert len(long_rows) == 9
    by = {(p["sample_id"], p["condition"]): p for p in pairs}
    assert by[("minds-1", "original")]["intent_correct"] is True and by[("minds-1", "original")]["wer_median"] == 0.0
    k1 = by[("minds-1", "mimi_k1")]
    assert k1["intent_correct"] is False and k1["intent_unstable"] is True and k1["n_empty"] == 1
    assert by[("fleurs-1", "original")]["identical_asr_outputs"] is True and by[("fleurs-1", "original")]["intent_correct"] is None


# --------------------------------------------------------------------------- #
# Verificador sobre una mini-ejecución sintética
# --------------------------------------------------------------------------- #
def _write_wav(path: Path, seconds: float, sr: int = 24_000, seed: int = 0) -> np.ndarray:
    x = _burst_signal(sr, seconds, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, sr, subtype="PCM_16")
    return sf.read(path, dtype="float32")[0]


def test_verify_run_on_synthetic_mini_run(tmp_path) -> None:
    verify = _load_script("phase1-verify-run")
    run = tmp_path / "run"
    rows = []
    for sample_id, dataset, role, intent in (("fleurs-00001", "fleurs", "eval", None), ("minds-a", "minds14", "eval", "balance"), ("minds-v", "minds14", "validation", "freeze")):
        source = run / "corpus" / dataset / "source" / f"{sample_id}.wav"
        canonical = run / "corpus" / dataset / "canonical" / f"{sample_id}.wav"
        _write_wav(source, 2.0, 16_000)
        audio = _write_wav(canonical, 2.0)
        rows.append({"sample_id": sample_id, "dataset": dataset, "role": role, "uid": sample_id, "sentence_id": 1 if dataset == "fleurs" else None, "intent": intent, "source_file": source.relative_to(run).as_posix(), "source_sha256": p1.sha256_file(source), "canonical_file": canonical.relative_to(run).as_posix(), "canonical_sha256": p1.sha256_file(canonical), "canonical_samples": int(audio.size), "duration_seconds": 2.0, "reference_text_normalized": "hola", "reference_kind": "x"})
    p1.write_jsonl(run / "corpus" / "corpus_manifest.jsonl", rows)
    p1.write_jsonl(run / "corpus" / "minds14_eval_text.jsonl", [{"uid": "minds-a", "source_sha256": "1", "norm_text": "a"}])
    p1.write_jsonl(run / "corpus" / "minds14_validation_text.jsonl", [{"uid": "minds-v", "source_sha256": "2", "norm_text": "b"}])
    p1.write_jsonl(run / "corpus" / "minds14_train_text.jsonl", [{"uid": "minds-t", "source_sha256": "3", "norm_text": "c"}])
    p1.write_json(run / "corpus" / "split_manifest.json", {})
    asr_rows = []
    for r in rows:
        if r["role"] != "eval":
            continue
        sample_dir = run / "variants" / r["sample_id"]
        state = {"status": "ok", "files": {}, "mimi": {}}
        for condition in p1.CONDITIONS:
            audio = _write_wav(sample_dir / f"{condition}.wav", 2.0, seed=1)
            state["files"][condition] = {"sha256": p1.sha256_file(sample_dir / f"{condition}.wav")}
            asr_rows += [{"sample_id": r["sample_id"], "condition": condition, "rep": rep, "text": "hola"} for rep in (1, 2, 3)]
        codes = ((np.arange(8 * 25).reshape(8, 25) * 37) % 2048).astype(np.int64)
        np.save(sample_dir / "mimi_codes8.npy", codes)
        state["mimi"]["codes8_file_sha256"] = p1.sha256_file(sample_dir / "mimi_codes8.npy")
        p1.write_json(sample_dir / "state.json", state)
    p1.write_json(run / "variants" / "generation_report.json", {"truncation_checks": {"checked": 1, "all_equal": 1, "ok": True}})
    p1.write_jsonl(run / "asr" / "campaign.jsonl", asr_rows)
    p1.write_jsonl(run / "asr" / "validation_original.jsonl", [{"sample_id": "minds-v", "condition": "original", "rep": rep, "text": "x"} for rep in (1, 2, 3)])
    result = verify.verify_run(run, expect_fleurs=1, expect_minds=1, expect_validation=1, reps=3, require_eval=False, require_asr=True, require_variants=True)
    assert result["ok"], result["gates_failed"]
    # Romper una repetición y una variante
    broken = [r for r in asr_rows if not (r["sample_id"] == "minds-a" and r["condition"] == "mimi_k2" and r["rep"] == 3)]
    p1.write_jsonl(run / "asr" / "campaign.jsonl", broken)
    (run / "variants" / "minds-a" / "opus_6k.wav").write_bytes(b"")
    result = verify.verify_run(run, expect_fleurs=1, expect_minds=1, expect_validation=1, reps=3, require_eval=False, require_asr=True, require_variants=True)
    assert result["ok"] is False
    assert "asr_campaign_complete" in result["gates_failed"] and "variants_complete" in result["gates_failed"]
