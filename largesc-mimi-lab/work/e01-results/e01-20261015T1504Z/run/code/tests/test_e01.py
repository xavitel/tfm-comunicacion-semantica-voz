"""Pruebas de E01: selección con exclusiones, filtrado de trabajos, máscaras con semillas nuevas y estadística."""

from __future__ import annotations

import numpy as np
import pytest

from largesc_mimi_lab import e01
from largesc_mimi_lab import phase2b as pb


def _cand(uid: str, sid: int, ok: bool = True, gender: str = "male", text: str | None = None, sha: str | None = None) -> dict:
    return {"uid": uid, "sentence_id": sid, "gender": gender, "qc_ok": ok, "qc_failed": [] if ok else ["duration"], "norm_text": text or f"frase {sid}", "source_sha256": sha or f"h{uid}"}


def test_selection_one_per_sentence_deterministic_and_qc():
    cands = [_cand("a", 1), _cand("b", 1), _cand("c", 2, ok=False), _cand("d", 2), _cand("e", 3, ok=False)]
    sel1, dec1 = e01.select_one_per_sentence(cands, seed=7, exclusion=e01.build_exclusion_index([]))
    sel2, _ = e01.select_one_per_sentence(list(reversed(cands)), seed=7, exclusion=e01.build_exclusion_index([]))
    assert [c["uid"] for c in sel1] == [c["uid"] for c in sel2]
    assert {c["sentence_id"] for c in sel1} == {1, 2}
    assert any(d["decision"] == "sentence_without_eligible_recording" and d["sentence_id"] == 3 for d in dec1)
    assert all(c["qc_ok"] for c in sel1)


@pytest.mark.parametrize("used", [{"sentence_id": 1}, {"uid": "a"}, {"source_sha256": "ha"}, {"reference_text_normalized": "Frase 1."}])
def test_selection_excludes_whole_sentence_on_any_prior_use(used):
    cands = [_cand("a", 1), _cand("b", 1), _cand("d", 2)]
    sel, dec = e01.select_one_per_sentence(cands, seed=7, exclusion=e01.build_exclusion_index([used]))
    assert [c["sentence_id"] for c in sel] == [2]
    assert any(d["decision"] == "excluded_prior_use" and d["sentence_id"] == 1 for d in dec)


def test_filter_jobs_keeps_only_protocol_arms_and_rewrites_paths():
    jobs = [{"job_id": f"fleurs-01700__iid10__s101__{arm}", "sample_id": "fleurs-01700", "condition": "x", "wav": f"variants/fleurs-01700/iid10__s101__{arm}.wav"} for arm in ("k2", "k4", "k8", "k8wp", "opus_6k", "opus_12k", "opus_24k")]
    kept = e01.filter_jobs(jobs, "lossy", "lossy")
    assert sorted(j["arm"] for j in kept) == ["F8", "K2", "K4", "O6"]
    assert all(j["wav"].startswith("lossy/variants/") and j["seed"] == 101 and j["loss_condition"] == "iid10" for j in kept)
    with pytest.raises(ValueError):
        e01.filter_jobs([{"job_id": "fleurs-01700__iid10__s1__k8", "wav": "x.wav"}], "lossy", "lossy")


def test_expected_jobs_count():
    ids = e01.expected_job_ids(["fleurs-01700", "fleurs-01701"])
    assert len(ids) == 2 * (len(e01.CLEAN_ARMS) + len(e01.CONDITIONS) * len(e01.MASK_SEEDS) * len(e01.ARMS))


def test_masks_with_new_seeds_differ_from_2b_lite_seeds_and_are_reproducible():
    a = pb.plan_masks("fleurs-01700", 200, "iid10", e01.MASK_SEEDS[0])
    b = pb.plan_masks("fleurs-01700", 200, "iid10", e01.MASK_SEEDS[0])
    old = pb.plan_masks("fleurs-01700", 200, "iid10", 1)
    assert a == b
    assert a["tier_lost_slots"] != old["tier_lost_slots"]
    assert not set(e01.MASK_SEEDS) & {1, 2, 3}


def test_per_audio_differences_average_seeds():
    ra = {("s1", 101): 0.4, ("s1", 102): 0.2, ("s2", 101): 0.1}
    rb = {("s1", 101): 0.1, ("s1", 102): 0.1, ("s2", 101): 0.1, ("s3", 101): 0.9}
    ids, d = e01.per_audio_differences(ra, rb)
    assert ids == ["s1", "s2"]
    assert d == pytest.approx([0.2, 0.0])


def test_bootstrap_and_holm_and_verdict():
    rng = np.random.default_rng(0)
    pos = e01.bootstrap_mean(np.full(50, 0.05) + rng.normal(0, 0.01, 50), n_boot=500, rng=np.random.default_rng(1))
    assert pos["excludes_zero"] and pos["p_two_sided"] == 0.0 and pos["diff_mean"] > 0
    null = e01.bootstrap_mean(rng.normal(0, 0.1, 50), n_boot=500, rng=np.random.default_rng(2))
    assert 0 < null["p_two_sided"] <= 1
    adj = e01.holm({"iid10": 0.01, "ge10": 0.04})
    assert adj == {"iid10": pytest.approx(0.02), "ge10": pytest.approx(0.04)}
    assert e01.holm({"a": 0.03, "b": 0.02}) == {"b": pytest.approx(0.04), "a": pytest.approx(0.04)}
    assert e01.h1_verdict(0.05, 0.01) == "confirmada"
    assert e01.h1_verdict(0.05, 0.2) == "inconclusa"
    assert e01.h1_verdict(-0.05, 0.01) == "desfavorable"


def test_fleurs_test_spec_pins_same_revision_as_phase1():
    from largesc_mimi_lab import phase1 as p1

    assert e01.FLEURS_TEST["revision"] == p1.DATASETS["fleurs"]["revision"]
    assert e01.FLEURS_TEST["split"] == "test" and e01.FLEURS_TEST["shard"].endswith("test-00000-of-00001.parquet")
    assert p1.DATASETS["fleurs"]["split"] == "validation"  # el registro de fase 1 no se modifica al importar e01
