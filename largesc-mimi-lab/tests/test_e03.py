"""E03 · pruebas puras (sin torch ni red): selección, trabajos, sellos, contraste entre lenguas y segundo receptor."""

from __future__ import annotations

import numpy as np
import pytest

from largesc_mimi_lab import e01, e01a1, e03, e03a1
from largesc_mimi_lab import phase1 as p1


def test_constants_follow_protocol_design() -> None:
    assert e03.MASK_SEEDS == (201, 202, 203) and e03.CORPUS_SEED == 20261110 and e03.BOOTSTRAP_SEED == 20261111
    assert e03.FLEURS_EN_TEST["revision"] == e01.FLEURS_TEST["revision"] == "437d9e667fa3a2a08a1957f810bf2c3b5050d221"
    assert e03.FLEURS_EN_TEST["config"] == "en_us" and e03.FLEURS_EN_TEST["shard"] == "en_us/test-00000-of-00001.parquet"
    assert e03.ARMS == e01.ARMS and set(e03.CLEAN_ARMS) == set(e01.CLEAN_ARMS) | {"K2_clean", "K4_clean"}
    assert e03.LANG_PRIMARY_IDS == ("L1", "L2@iid10", "L2@ge10", "L3@iid10", "L3@ge10")
    # E01 sigue intacto: su corpus y su idioma no cambian
    assert p1.DATASETS["fleurs"]["config"] == "es_419" and e01.FLEURS_TEST["shard"].startswith("es_419/")


def test_selection_uses_own_label_and_qc() -> None:
    cands = [{"uid": f"u{i}", "sentence_id": 1700 + i // 3, "gender": "female", "qc_ok": i % 3 != 0} for i in range(9)]
    selected, decisions = e03.select_one_per_sentence(cands)
    assert len(selected) == 3 and all(c["qc_ok"] for c in selected)
    for sid in (1700, 1701, 1702):
        pool = sorted((c for c in cands if c["sentence_id"] == sid), key=lambda c: p1.stable_key(20261110, "fleurs-e03", sid, c["uid"]))
        assert next(c for c in pool if c["qc_ok"]) in selected
    none_ok = [{"uid": "x", "sentence_id": 1800, "qc_ok": False, "qc_failed": ["duration_max"]}]
    sel, dec = e03.select_one_per_sentence(none_ok)
    assert not sel and dec[-1]["decision"] == "sentence_without_eligible_recording"
    # con la etiqueta de E01 el orden cambia en general: la etiqueta forma parte de la regla
    keys_e03 = [p1.stable_key(20261110, "fleurs-e03", 1700, f"u{i}") for i in range(3)]
    keys_e01 = [p1.stable_key(20261110, "fleurs-e01", 1700, f"u{i}") for i in range(3)]
    assert keys_e03 != keys_e01


def test_sentence_range_and_shared() -> None:
    assert e03.sentence_range_check([1660, 2009, 1800])["ok"]
    bad = e03.sentence_range_check([1659, 1700])
    assert not bad["ok"] and bad["outside"] == [1659]
    sh = e03.shared_sentences([1, 2, 3], [2, 3, 4, 5])
    assert (sh["n_shared"], sh["n_only_this"], sh["n_only_other"]) == (2, 1, 2)


def test_jobs_expected_and_filter_rejects_e01_seeds() -> None:
    assert len(e03.expected_job_ids(["fleurs-01700"])) == 5 + 7 * 4 * 3
    ok = [{"job_id": "fleurs-01700__iid10__s201__k8", "wav": "variants/a.wav"}, {"job_id": "fleurs-01700__iid10__s201__k8wp", "wav": "variants/b.wav"}]
    out = e03.filter_jobs(ok, "lossy", "lossy")
    assert [j["arm"] for j in out] == ["F8"] and out[0]["seed"] == 201 and out[0]["wav"] == "lossy/variants/a.wav"
    with pytest.raises(ValueError):
        e03.filter_jobs([{"job_id": "fleurs-01700__iid10__s101__k8", "wav": "x"}], "lossy", "lossy")
    clean = e03.clean_jobs([{"sample_id": "fleurs-01700", "dataset": "fleurs"}])
    assert {j["arm"] for j in clean} == set(e03.CLEAN_ARMS) and any(j["wav"].endswith("mimi_k4.wav") for j in clean)
    spot = e03.spot_jobs([{"job_id": f"j{i}"} for i in range(40)])
    assert len(spot) == 24 and spot == e03.spot_jobs(list(reversed([{"job_id": f"j{i}"} for i in range(40)])))


def test_parse_sums_and_es_clean_eligibility() -> None:
    sums = e03.parse_sums("aa  ./variants/fleurs-01660/mimi_k2.wav\nbb *./variants/fleurs-01660/mimi_k4.wav\n\ncc  corpus/x.jsonl\n")
    assert sums == {"variants/fleurs-01660/mimi_k2.wav": "aa", "variants/fleurs-01660/mimi_k4.wav": "bb", "corpus/x.jsonl": "cc"}
    ok = e03.es_clean_eligibility(["fleurs-01660"], sums, {"variants/fleurs-01660/mimi_k2.wav": "aa", "variants/fleurs-01660/mimi_k4.wav": "bb"})
    assert ok["eligible"] and ok["reason"] is None
    gone = e03.es_clean_eligibility(["fleurs-01660"], sums, {"variants/fleurs-01660/mimi_k2.wav": "aa", "variants/fleurs-01660/mimi_k4.wav": None})
    assert not gone["eligible"] and gone["n_missing"] == 1 and "ausentes" in gone["reason"]
    changed = e03.es_clean_eligibility(["fleurs-01660"], sums, {"variants/fleurs-01660/mimi_k2.wav": "zz", "variants/fleurs-01660/mimi_k4.wav": "bb"})
    assert not changed["eligible"] and changed["n_mismatch"] == 1


def test_within_audio_contrast_modes() -> None:
    v = {("s1", "iid10", 201, "U8"): 0.5, ("s1", "iid10", 202, "U8"): 0.3, ("s1", "iid10", 201, "R8"): 0.1, ("s1", "iid10", 202, "R8"): 0.1, ("s1", "iid10", 203, "R8"): 0.9,
         ("s1", "clean", None, "K8_clean"): 0.2, ("s1", "iid10", 201, "F8"): 0.4, ("s1", "iid10", 202, "F8"): 0.6, ("s2", "clean", None, "K8_clean"): 0.0}
    # misma condición: semillas presentes en ambos brazos (como E01): (0.5+0.3)/2 − 0.1
    assert e03.within_audio_contrast(v, ("iid10", "U8"), ("iid10", "R8"), e03.MASK_SEEDS) == pytest.approx({"s1": 0.3})
    # término limpio: media de F8 sobre sus semillas − K8 limpio; s2 sin F8 queda fuera
    assert e03.within_audio_contrast(v, ("iid10", "F8"), ("clean", "K8_clean"), e03.MASK_SEEDS) == pytest.approx({"s1": 0.3})
    # semillas de otra lengua no se mezclan
    assert e03.within_audio_contrast(v, ("iid10", "F8"), ("clean", "K8_clean"), e01.MASK_SEEDS) == {}


def test_pairing_bootstrap_and_verdict() -> None:
    es = {"fleurs-01700": 0.3, "fleurs-01701": 0.1, "fleurs-01702": 0.2}
    en = {"fleurs-01700": 0.1, "fleurs-01701": 0.1, "fleurs-01703": 0.5}
    sent = {s: int(s[-4:]) for s in set(es) | set(en)}
    shared, diffs, info = e03.pair_by_sentence(es, en, sent, sent)
    assert shared == [1700, 1701] and np.allclose(diffs, [0.2, 0.0]) and (info["n_only_es"], info["n_only_en"]) == (1, 1)
    a = e03.bootstrap_lang(diffs, e03.lang_rng("whisper", "L1"))
    b = e03.bootstrap_lang(diffs, e03.lang_rng("whisper", "L1"))
    assert a == b and a["n_sentences"] == 2 and "n_audio" not in a
    assert e03.lang_rng("whisper", "L1").integers(0, 10**9) != e03.lang_rng("w2v", "L1").integers(0, 10**9)
    assert e03.bootstrap_lang(np.array([]), e03.lang_rng("whisper", "L1"))["diff_mean"] is None
    assert e03.lang_verdict(0.01, True) == "diferencia entre lenguas" and e03.lang_verdict(0.2, True) == "inconclusa" and e03.lang_verdict(0.0, False).startswith("no válida")
    # Holm de E01 sobre cinco
    adj = e01.holm({k: p for k, p in zip(e03.LANG_PRIMARY_IDS, (0.01, 0.02, 0.03, 0.04, 0.5))})
    assert adj["L1"] == pytest.approx(0.05) and adj["L3@ge10"] == 0.5


def test_receiver2_english_pins() -> None:
    rec = e03a1.RECEIVER
    assert rec["repo_id"] == "jonatasgrosman/wav2vec2-xls-r-1b-english" and rec["revision"] == "24ee09749bb6c198a8c90ae24e2d0b5a43efd533"
    assert set(rec["files"]) == set(rec["allow_patterns"]) and "tokenizer_config.json" not in rec["files"]
    assert "language_model/*" in rec["ignore_patterns"] and rec["decoding"]["language_model"] is None
    assert rec["files"]["pytorch_model.bin"]["sha256"].startswith("a89f9eaf") and rec["finetuning"].endswith("Ninguna de las dos menciona FLEURS")
    assert e01a1.RECEIVER["repo_id"].endswith("spanish")  # el receptor de E01 no cambia
    assert e03a1.parse_job_id("fleurs-01700__ge10__s203__opus_6k") == ("O6", "ge10", 203)
    assert e03a1.parse_job_id("fleurs-01700__clean__K2_clean") == ("K2_clean", "clean", None)
    with pytest.raises(ValueError):
        e03a1.parse_job_id("fleurs-01700__ge10__s103__k8")
    assert len(e03a1.expected_job_ids(["a"])) == 3 + 4 * 4 * 3
    kept = e03a1.filter_jobs([{"job_id": "a__clean__K2_clean"}, {"job_id": "a__clean__original"}, {"job_id": "a__iid05__s201__t1p"}, {"job_id": "a__iid05__s201__r8"}])
    assert [j["job_id"] for j in kept] == ["a__clean__original", "a__iid05__s201__r8"]
    assert e03a1.bootstrap_rng("iid10", "U8", "R8").integers(0, 10**9) != e01a1.bootstrap_rng("iid10", "U8", "R8").integers(0, 10**9)
