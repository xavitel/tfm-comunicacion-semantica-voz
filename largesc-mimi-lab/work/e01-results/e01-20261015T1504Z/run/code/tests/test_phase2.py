"""Tests CPU, sin red, sin modelo, de la Fase 2A: estadística, contenedor, política, baselines, ítems críticos."""

from __future__ import annotations

import math

import numpy as np
import pytest

from largesc_mimi_lab import phase2 as p2


# --------------------------------------------------------------------------- #
# Estadística
# --------------------------------------------------------------------------- #
def test_wilson_and_clopper_pearson_do_not_degenerate_at_85_of_85() -> None:
    w = p2.wilson_interval(85, 85)
    assert w["estimate"] == 1.0 and w["ci_high"] == 1.0 and 0.95 < w["ci_low"] < 1.0
    cp = p2.clopper_pearson(85, 85)
    # Con k = n el límite inferior exacto cumple p^n = α/2 → p = 0.025^(1/85) ≈ 0.9575
    assert cp["ci_high"] == 1.0 and cp["ci_low"] == pytest.approx(0.025 ** (1 / 85), rel=1e-6)


def test_clopper_pearson_matches_scipy_beta() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    for k, n in ((84, 85), (57, 70), (13, 70), (0, 10), (3, 3)):
        cp = p2.clopper_pearson(k, n)
        low = 0.0 if k == 0 else scipy_stats.beta.ppf(0.025, k, n - k + 1)
        high = 1.0 if k == n else scipy_stats.beta.ppf(0.975, k + 1, n - k)
        assert cp["ci_low"] == pytest.approx(low, abs=1e-6) and cp["ci_high"] == pytest.approx(high, abs=1e-6)
    w = p2.wilson_interval(84, 85)
    assert 0.93 < w["ci_low"] < 0.988 < w["ci_high"] < 1.0


def test_stratified_bootstrap_preserves_strata_counts_and_is_seeded() -> None:
    strata = ["a"] * 5 + ["b"] * 3
    idx = p2.stratified_bootstrap_indices(strata, 50, seed=1)
    assert idx.shape == (50, 8)
    for row in idx:
        assert sum(1 for i in row if strata[i] == "a") == 5 and sum(1 for i in row if strata[i] == "b") == 3
    assert np.array_equal(idx, p2.stratified_bootstrap_indices(strata, 50, seed=1))
    ci = p2.stratified_bootstrap_ci([1, 1, 1, 0, 0, 1, 0, 1], strata, n_boot=200, seed=2)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    f1 = p2.stratified_bootstrap_macro_f1(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"], n_boot=100)
    assert 0 <= f1["ci_low"] <= f1["estimate"] <= f1["ci_high"] <= 1


def test_mcnemar_sign_test_and_paired_comparison() -> None:
    assert p2.mcnemar_exact(1, 1)["p_value"] == 1.0
    assert p2.mcnemar_exact(0, 0)["p_value"] == 1.0
    assert p2.mcnemar_exact(10, 0)["p_value"] == pytest.approx(2 * 0.5**10)
    assert p2.sign_test(6, 8)["p_value"] > 0.5
    comp = p2.paired_comparison([0.1, 0.2, 0.3, 0.3], [0.1, 0.1, 0.4, 0.3], strata=["x", "x", "y", "y"], n_boot=100)
    assert comp["a_better"] == 1 and comp["b_better"] == 1 and comp["ties"] == 2 and comp["n"] == 4
    assert comp["mean_difference_a_minus_b"] == pytest.approx(0.0)


def test_monotonicity_helpers() -> None:
    assert p2.is_monotone_non_increasing([1.0, 0.5, 0.5, 0.1])
    assert not p2.is_monotone_non_increasing([1.0, 0.5, 0.6])
    assert p2.is_monotone_non_decreasing([0, 0, 1, 1]) and not p2.is_monotone_non_decreasing([1, 0])


# --------------------------------------------------------------------------- #
# Contenedor
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("count", [1, 2, 3, 7, 8, 9, 13, 16, 17, 100])
def test_pack_unpack_11_bits_exact_for_lengths_not_multiple_of_eight(count: int) -> None:
    rng = np.random.default_rng(count)
    values = rng.integers(0, 2048, size=count).tolist()
    values[0], values[-1] = 0, 2047
    packed = p2.pack_indices(values)
    assert len(packed) == p2.packed_size_bytes(count) == math.ceil(count * 11 / 8)
    assert p2.unpack_indices(packed, count) == values


def test_pack_rejects_out_of_range_and_bad_lengths() -> None:
    with pytest.raises(p2.ContainerError):
        p2.pack_indices([2048])
    with pytest.raises(p2.ContainerError):
        p2.pack_indices([-1])
    with pytest.raises(p2.ContainerError):
        p2.unpack_indices(b"\x00\x00", 3)


def test_segment_header_version_crc_and_roundtrip() -> None:
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 2048, size=(8, 13), dtype=np.int64)
    blob = p2.encode_segment(codes[2:4], segment_id=42, layer_first=3)
    assert len(blob) == p2.HEADER_BYTES + p2.packed_size_bytes(2 * 13)
    decoded = p2.decode_segment(blob)
    assert decoded["segment_id"] == 42 and (decoded["layer_first"], decoded["layer_last"]) == (3, 4) and decoded["n_frames"] == 13
    assert np.array_equal(decoded["codes"], codes[2:4])
    assert decoded["sample_rate"] == 24_000 and decoded["frame_size"] == 1920 and decoded["bits"] == 11
    corrupted = bytearray(blob)
    corrupted[p2.HEADER_BYTES + 1] ^= 0x10
    with pytest.raises(p2.ContainerError):
        p2.decode_segment(bytes(corrupted))
    bad_version = bytearray(blob)
    bad_version[4] = 9
    with pytest.raises(p2.ContainerError):
        p2.decode_segment(bytes(bad_version))
    with pytest.raises(p2.ContainerError):
        p2.encode_segment(codes[:2], segment_id=1, layer_first=8)


def test_incremental_transmission_never_retransmits_and_accounts_feedback() -> None:
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 2048, size=(8, 37), dtype=np.int64)
    for final_k, n_messages, n_feedback in ((2, 1, 1), (4, 2, 2), (8, 3, 3)):
        messages, feedbacks, acc = p2.transmit_incremental(codes, final_k, segment_id=7, duration_seconds=37 / 12.5)
        assert acc.messages == n_messages and acc.feedback_messages == n_feedback
        ranges = [(p2.decode_segment(m)["layer_first"], p2.decode_segment(m)["layer_last"]) for m in messages]
        covered = [layer for first, last in ranges for layer in range(first, last + 1)]
        assert covered == list(range(1, final_k + 1))  # capas disjuntas, contiguas, sin repetir
        assert acc.raw_token_bits == final_k * 37 * 11
        assert acc.payload_bytes == sum(p2.packed_size_bytes((last - first + 1) * 37) for first, last in ranges)
        assert acc.header_bytes == 32 * n_messages and acc.feedback_bytes == 16 * n_feedback
        assert acc.total_bytes == acc.payload_bytes + acc.header_bytes + acc.feedback_bytes
        assert acc.effective_bps == pytest.approx(acc.total_bytes * 8 / (37 / 12.5))
        kinds = [p2.decode_feedback(f)["type"] for f in feedbacks]
        assert kinds[-1] == p2.FEEDBACK_ACCEPT and all(k == p2.FEEDBACK_REQUEST for k in kinds[:-1])
    fixed = p2.transmit_fixed(codes, 4, segment_id=7, duration_seconds=1.0)
    assert fixed.messages == 1 and fixed.feedback_bytes == 0 and fixed.raw_token_bits == 4 * 37 * 11
    # bitrate teórico de tokens coincide con 137,5·K cuando la duración es n_frames/12,5
    _, _, acc8 = p2.transmit_incremental(codes, 8, segment_id=1, duration_seconds=37 / 12.5)
    assert acc8.raw_token_bps == pytest.approx(1100.0)


def test_assemble_layers_rejects_gaps() -> None:
    rng = np.random.default_rng(2)
    codes = rng.integers(0, 2048, size=(8, 5), dtype=np.int64)
    a = p2.decode_segment(p2.encode_segment(codes[0:2], segment_id=1, layer_first=1))
    c = p2.decode_segment(p2.encode_segment(codes[4:8], segment_id=1, layer_first=5))
    with pytest.raises(p2.ContainerError):
        p2.assemble_layers([a, c])


# --------------------------------------------------------------------------- #
# Política
# --------------------------------------------------------------------------- #
def _features(p_max: float, k: int, **extra):
    probs = [p_max] + [(1 - p_max) / 13] * 13
    f = p2.receiver_features(probs, "quiero ver el saldo", {"avg_logprob_mean": -0.3, "no_speech_prob_mean": 0.01, "compression_ratio_mean": 1.2}, stage_k=k)
    f.update(extra)
    return f


def test_receiver_features_and_decision_rules() -> None:
    f = _features(0.9, 2)
    assert f["p_max"] == pytest.approx(0.9) and f["margin"] > 0.8 and 0 < f["entropy_norm"] < 1 and f["hyp_words"] == 4
    rule = p2.PolicyRule(name="t", feature="p_max", thresholds=((2, 0.8), (4, 0.6)))
    assert p2.decide(rule, _features(0.9, 2)) == (True, "p_max>=0.8")
    assert p2.decide(rule, _features(0.7, 2))[0] is False
    assert p2.decide(rule, _features(0.7, 4))[0] is True
    assert p2.decide(rule, _features(0.1, 8)) == (True, "final_stage")
    guarded = p2.PolicyRule(name="g", feature="p_max", thresholds=((2, 0.5), (4, 0.5)), guard="avg_logprob", guard_min=-0.2)
    assert p2.decide(guarded, _features(0.9, 2)) == (False, "guard_avg_logprob")
    empty = p2.receiver_features([1 / 14] * 14, "", None, stage_k=2)
    assert p2.decide(rule, empty) == (False, "empty_hypothesis")


def test_policy_cannot_see_labels_or_references() -> None:
    rule = p2.PolicyRule(name="t")
    with pytest.raises(ValueError):
        p2.decide(rule, {**_features(0.9, 2), "intent_truth": "balance"})
    with pytest.raises(ValueError):
        p2.decide(rule, {**_features(0.9, 2), "wer": 0.0})


def test_simulate_policy_paths() -> None:
    rule = p2.PolicyRule(name="t", feature="p_max", thresholds=((2, 0.8), (4, 0.8)))
    feats = {2: _features(0.5, 2), 4: _features(0.9, 4), 8: _features(0.99, 8)}
    preds = {2: "a", 4: "b", 8: "c"}
    out = p2.simulate_policy(rule, feats, preds)
    assert out["final_k"] == 4 and out["prediction"] == "b" and len(out["path"]) == 2
    out8 = p2.simulate_policy(rule, {2: _features(0.1, 2), 4: _features(0.1, 4), 8: _features(0.1, 8)}, preds)
    assert out8["final_k"] == 8 and out8["stop_reason"] == "final_stage"


def test_grid_and_selection_criterion_prefers_cheaper_then_simpler() -> None:
    grid = p2.candidate_grid([0.5, 0.9], features=("p_max",))
    assert len(grid) == 4 and all(isinstance(r, p2.PolicyRule) for r in grid)
    results = [
        {"name": "a", "accuracy": 0.97, "mean_effective_bps": 800.0, "mean_k": 5.0, "complexity": 2},
        {"name": "b", "accuracy": 0.96, "mean_effective_bps": 700.0, "mean_k": 4.5, "complexity": 1},
        {"name": "c", "accuracy": 0.90, "mean_effective_bps": 500.0, "mean_k": 3.0, "complexity": 1},
    ]
    chosen = p2.select_rule(results, reference_accuracy=0.97, tolerance=0.02)
    assert chosen["chosen"]["name"] == "b"
    none = p2.select_rule(results, reference_accuracy=0.99, tolerance=0.0)
    assert none["chosen"] is None
    assert p2.rule_complexity(p2.PolicyRule(name="x", thresholds=((2, 0.9), (4, 0.9)))) == 1
    assert p2.rule_complexity(p2.PolicyRule(name="y", feature="margin", thresholds=((2, 0.9), (4, 0.8)), guard="avg_logprob", guard_min=-1)) == 4


def test_reliability_brier_and_coverage() -> None:
    rows = p2.reliability_table([0.95, 0.85, 0.55, 0.15], [True, True, False, False], n_bins=10)
    assert sum(r["n"] for r in rows) == 4 and rows[9]["accuracy"] == 1.0
    ece = p2.expected_calibration_error([0.9, 0.9, 0.9, 0.9], [True, True, True, False])
    assert ece == pytest.approx(0.15)
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert p2.brier_score(probs, [0, 1]) == pytest.approx((0.0 + 0.5) / 2)
    curve = p2.accuracy_coverage_curve([0.9, 0.6, 0.6, 0.2], [True, True, False, False])
    assert curve[0]["coverage"] == 0.25 and curve[-1]["coverage"] == 1.0 and curve[-1]["accuracy_on_accepted"] == 0.5


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def test_oracle_and_budget_matched_permutations_preserve_k_multiset() -> None:
    assert p2.oracle_min_k({2: False, 4: True, 8: True}) == 4
    assert p2.oracle_min_k({2: False, 4: False, 8: False}) == 8
    final_ks = [2, 2, 4, 8, 8, 8]
    correct = [{2: True, 4: True, 8: True}, {2: False, 4: True, 8: True}, {2: False, 4: True, 8: True}, {2: False, 4: False, 8: True}, {2: True, 4: True, 8: True}, {2: False, 4: False, 8: False}]
    bits = [{2: 100, 4: 200, 8: 400}] * 6
    out = p2.budget_matched_permutations(final_ks, correct, bits, n_perm=200, seed=3, semantic_accuracy=5 / 6)
    assert out["k_multiset"] == {2: 2, 4: 1, 8: 3}
    assert 0 <= out["accuracy_ci95"][0] <= out["accuracy_mean"] <= out["accuracy_ci95"][1] <= 1
    assert out["mean_bits_mean"] == pytest.approx(np.mean([100, 100, 200, 400, 400, 400]))
    again = p2.budget_matched_permutations(final_ks, correct, bits, n_perm=200, seed=3, semantic_accuracy=5 / 6)
    assert again["accuracy_mean"] == out["accuracy_mean"]


# --------------------------------------------------------------------------- #
# Elementos críticos
# --------------------------------------------------------------------------- #
def test_critical_recall_strict_is_exact_and_contiguous() -> None:
    assert p2.critical_recall_strict("no puedo", "hoy no puedo ir")
    assert not p2.critical_recall_strict("no puedo", "hoy puedo ir")
    assert not p2.critical_recall_strict("no puedo", "no hoy puedo")  # no contiguo
    assert p2.critical_recall_strict("María", "llamé a maría ayer")  # normalización de mayúsculas
    assert not p2.critical_recall_strict("María", "llamé a maria ayer")  # tilde exigida en estricto


def test_critical_recall_soft_rules_by_type() -> None:
    assert p2.critical_recall_soft("María", "person", "llamé a maria ayer")
    assert p2.critical_recall_soft("Villanueva", "place", "vamos a villanuevo")  # ≤1 edición, ≥6 chars
    assert not p2.critical_recall_soft("Ana", "person", "vamos con eva")  # tokens cortos: sin fuzzy
    assert p2.critical_recall_soft("veinticinco", "number", "son 25 euros")
    assert p2.critical_recall_soft("25", "number", "son veinticinco euros")
    assert not p2.critical_recall_soft("25", "number", "son veinticuatro euros")  # otro valor: nunca
    assert not p2.critical_recall_soft("no", "negation", "sí quiero")  # negación omitida: nunca
    assert not p2.critical_recall_soft("no", "negation", "nunca quiero")  # sinónimo no vale
    assert p2.critical_recall_soft("jamás", "negation", "jamas lo haré")  # solo diacríticos
    assert p2.number_words_to_int("treinta y dos") == 32 and p2.number_words_to_int("mil quinientos") == 1500 and p2.number_words_to_int("hola") is None


def test_evaluate_critical_items_summary() -> None:
    items = [{"text": "no", "type": "negation"}, {"text": "Pedro", "type": "person"}, {"text": "tres", "type": "number"}]
    out = p2.evaluate_critical_items(items, "no llames a pedro a las 3")
    assert out["n_items"] == 3 and out["strict_hits"] == 2 and out["soft_hits"] == 3
    assert out["utterance_success_strict"] is False and out["utterance_success_soft"] is True
    assert p2.evaluate_critical_items([], "algo")["utterance_success_strict"] is None
