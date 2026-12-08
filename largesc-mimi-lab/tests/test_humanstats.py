"""Tests de ``humanstats``: carga, métricas, puertas y **validación con datos simulados**.

La parte crítica es la §5 de este fichero: un generador con efecto humano *conocido* y pruebas de que
el análisis lo recupera dentro del intervalo, y de que con efecto nulo el intervalo cubre el cero la
mayoría de las veces. Sin esa validación, un intervalo bonito no dice nada.

Los pilotos simulados de los tests usan paneles reducidos (menos enunciados y oyentes) para que la
suite sea rápida, conservando la forma del diseño: tres listas, rotación latina de condiciones, una
sola variante por enunciado y oyente, y una sola salida del receptor por celda.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from largesc_mimi_lab import humanstats as hs
from largesc_mimi_lab import textnorm as tn

SMALL = {"n_minds": 14, "n_fleurs": 7, "n_listeners": 9, "n_lists": 3}
FULL = {"n_minds": 28, "n_fleurs": 14, "n_listeners": 15}

#: Los tests de cobertura con 100 pilotos del diseño completo tardan ~20 min cada uno; se activan con
#: ``VOICEEXP_SLOW_TESTS=1``. La suite rápida conserva un humo con el diseño reducido.
slow = pytest.mark.skipif(not os.environ.get("VOICEEXP_SLOW_TESTS"), reason="fija VOICEEXP_SLOW_TESTS=1 para los tests de cobertura largos")


def analyze(simulation, **kwargs):
    """Atajo: piloto simulado → (ensayos, exclusiones, filas del receptor)."""
    trials, excluded = hs.build_trials(simulation["responses"], simulation["assignment"], simulation["reference"], **kwargs)
    return trials, excluded, hs.simulated_receiver_rows(simulation)


@pytest.fixture(scope="module")
def clean_pilot():
    """Piloto sin incidencias ni repeticiones: sirve para comprobar las puertas de validez."""
    simulation = hs.simulate_pilot(seed=11, incident_rate=0.0, repeated_playback_rate=0.0, **SMALL)
    trials, excluded, receiver = analyze(simulation)
    return simulation, trials, excluded, receiver


# --------------------------------------------------------------------------- #
# 1. Constantes y contratos del módulo
# --------------------------------------------------------------------------- #
def test_frozen_conditions_and_defaults() -> None:
    assert hs.CONDITIONS == ("original", "mimi_k2", "mimi_k4")
    assert hs.CONDITION_K == {"original": None, "mimi_k2": 2, "mimi_k4": 4}
    assert hs.DEFAULT_N_BOOT == 2000
    assert hs.DEFAULT_SEED == 20260904  # semilla publicada
    assert hs.HUMAN_MAJORITY_THRESHOLD == 0.8  # 4 de 5


def test_module_does_not_import_the_model_stack() -> None:
    """El clasificador entra inyectado; el módulo se puede importar y probar sin sklearn ni joblib."""
    import inspect

    source = inspect.getsource(hs)
    for forbidden in ("import sklearn", "import joblib", "import torch", "faster_whisper", "boto3"):
        assert forbidden not in source


def test_dataset_of() -> None:
    assert hs.dataset_of("fleurs-01520") == "fleurs"
    assert hs.dataset_of("minds-60266480") == "minds14"
    with pytest.raises(ValueError):
        hs.dataset_of("otro-123")


# --------------------------------------------------------------------------- #
# 2. Carga de entradas y esquemas declarados
# --------------------------------------------------------------------------- #
def test_round_trip_through_the_declared_file_schemas(tmp_path: Path) -> None:
    simulation = hs.simulate_pilot(seed=3, **SMALL)
    paths = hs.write_simulated_inputs(simulation, tmp_path)
    responses = hs.load_responses(paths["responses"])
    assignment = hs.load_assignment_key(paths["assignment_key"])
    reference = hs.load_reference_adjudication(paths["reference_adjudication"])
    asr = hs.load_asr_texts([paths["asr"]], rep=1)

    assert len(responses) == len(simulation["responses"])
    assert len(assignment) == len(simulation["assignment"])
    assert len(reference) == len(simulation["reference"])
    assert len(asr) == len(simulation["reference"]) * len(hs.CONDITIONS)
    assert {entry["condition"] for entry in assignment.values()} <= set(hs.CONDITIONS)

    from_files, excluded_files = hs.build_trials(responses, assignment, reference)
    from_memory, excluded_memory = hs.build_trials(simulation["responses"], simulation["assignment"], simulation["reference"])
    assert len(from_files) == len(from_memory)
    assert len(excluded_files) == len(excluded_memory)
    a = hs.estimate_all(from_files, hs.receiver_rows(asr, reference))
    b = hs.estimate_all(from_memory, hs.receiver_rows(asr, reference))
    assert a == b


def test_assignment_key_rejects_conditions_outside_the_frozen_set(tmp_path: Path) -> None:
    path = tmp_path / "assignment_key.csv"
    path.write_text("neutral_stimulus_id,sample_id,condition\ns1,minds-1,mimi_k8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no permitida"):
        hs.load_assignment_key(path)


def test_assignment_key_rejects_duplicated_neutral_ids(tmp_path: Path) -> None:
    path = tmp_path / "assignment_key.csv"
    path.write_text("neutral_stimulus_id,sample_id,condition\ns1,minds-1,original\ns1,minds-2,original\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicado"):
        hs.load_assignment_key(path)


def test_load_asr_texts_selects_one_repetition_but_keeps_the_others(tmp_path: Path) -> None:
    path = tmp_path / "asr.jsonl"
    rows = [
        {"sample_id": "minds-1", "condition": "mimi_k2", "rep": 1, "text": "primera pasada"},
        {"sample_id": "minds-1", "condition": "mimi_k2", "rep": 2, "text": "segunda pasada"},
        {"sample_id": "minds-1", "condition": "mimi_k8", "rep": 1, "text": "condición fuera del piloto"},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    asr = hs.load_asr_texts([path], rep=1)
    assert set(asr) == {("minds-1", "mimi_k2")}  # K=8 no entra en 2H-0
    assert asr[("minds-1", "mimi_k2")]["text"] == "primera pasada"
    assert asr[("minds-1", "mimi_k2")]["texts_all_reps"] == ["primera pasada", "segunda pasada"]


# --------------------------------------------------------------------------- #
# 3. Ensayos, abstenciones, exclusiones e ítems críticos
# --------------------------------------------------------------------------- #
def _minimal_inputs():
    assignment = {"s1": {"neutral_stimulus_id": "s1", "sample_id": "minds-1", "condition": "mimi_k2", "dataset": "minds14"}}
    reference = {
        "minds-1": {
            "sample_id": "minds-1",
            "dataset": "minds14",
            "reference_text": "quiero pagar veinticinco euros con la tarjeta",
            "reference_text_dataset": "",
            "reference_kind": "",
            "reference_status": "valid",
            "reference_note": "",
            "intent": "pay_bill",
            "critical_items": [
                {"item_id": "num1", "text": "veinticinco euros", "type": "number", "accepted": []},
                {"item_id": "neg1", "text": "no", "type": "negation", "accepted": []},
            ],
            "duration_seconds": 3.0,
            "n_words": 7,
            "in_gallery": False,
        }
    }
    return assignment, reference


def _response(**overrides):
    base = {
        "participant_pseudonym": "P01",
        "list_id": "L1",
        "participant_slot": 1,
        "trial_order": 1,
        "neutral_stimulus_id": "s1",
        "play_attempts": 1,
        "play_completed": True,
        "transcript_raw": "quiero pagar 25 € con la tarjeta",
        "intent_choice": "pay_bill",
        "critical_items": {"num1": "25 euros", "neg1": "no"},
        "confidence": 4,
        "incidents": [],
        "response_seconds": 20.0,
        "listener_variety": "es-ES",
    }
    base.update(overrides)
    return base


def test_numeric_normalization_is_applied_to_reference_human_and_asr() -> None:
    assignment, reference = _minimal_inputs()
    trials, excluded = hs.build_trials([_response()], assignment, reference)
    assert excluded == []
    trial = trials[0]
    assert trial["human_wer_numeric"] == 0.0  # "25 €" ≡ "veinticinco euros"
    assert trial["human_wer_historic"] > 0.0  # en histórica el símbolo se borra y las palabras difieren
    asr = {("minds-1", "mimi_k2"): {"sample_id": "minds-1", "condition": "mimi_k2", "rep": 1, "text": "quiero pagar veinticinco euros con la tarjeta", "texts_all_reps": [], "source": "test"}}
    row = hs.receiver_rows(asr, reference)[0]
    assert row["asr_wer_numeric"] == 0.0 and row["asr_wer_historic"] == 0.0


def test_abstention_is_never_a_hit() -> None:
    assignment, reference = _minimal_inputs()
    for value in ("no_puedo_determinarlo", "no puedo determinarlo", None, ""):
        trials, _ = hs.build_trials([_response(intent_choice=value)], assignment, reference)
        assert trials[0]["intent_abstained"] is True
        assert trials[0]["intent_correct"] is False


def test_playback_incident_excludes_the_trial_and_is_reported() -> None:
    assignment, reference = _minimal_inputs()
    trials, excluded = hs.build_trials([_response(incidents=["playback_failed"], play_completed=False)], assignment, reference)
    assert trials == []
    assert excluded[0]["reason"] == "incidencia_reproduccion"


def test_a_wrong_answer_is_never_excluded() -> None:
    """§9: no se excluye por fallar audios difíciles."""
    assignment, reference = _minimal_inputs()
    trials, excluded = hs.build_trials([_response(intent_choice="freeze", transcript_raw="no entendí nada")], assignment, reference)
    assert excluded == []
    assert trials[0]["intent_correct"] is False
    assert trials[0]["human_wer_numeric"] > 0.0


def test_repeated_playback_is_kept_as_a_deviation() -> None:
    assignment, reference = _minimal_inputs()
    trials, excluded = hs.build_trials([_response(play_attempts=3)], assignment, reference)
    assert excluded == []
    assert trials[0]["repeated_playback"] is True
    receiver: list[dict] = []
    sensitivity = hs.sensitivity_excluding_repeats(trials, receiver)
    assert sensitivity["excluded_trials"] == 1 and sensitivity["kept_trials"] == 0


def test_unknown_stimulus_or_missing_reference_is_excluded_with_a_reason() -> None:
    assignment, reference = _minimal_inputs()
    trials, excluded = hs.build_trials([_response(neutral_stimulus_id="sX")], assignment, reference)
    assert trials == [] and excluded[0]["reason"] == "estimulo_no_en_clave_de_asignacion"
    trials, excluded = hs.build_trials([_response()], assignment, {})
    assert trials == [] and excluded[0]["reason"] == "sin_referencia_adjudicada"


@pytest.mark.parametrize(
    "answer,correct",
    [
        ("veinticinco euros", True),
        ("25 €", True),
        ("25 euros", True),
        ("veinticinco", False),
        ("treinta euros", False),
        ("no entendido", False),
        ("", False),
    ],
)
def test_critical_items_use_the_frozen_numeric_equivalences(answer: str, correct: bool) -> None:
    item = {"item_id": "num1", "text": "veinticinco euros", "type": "number", "accepted": []}
    assert hs.score_critical_item(item, answer)["correct"] is correct


def test_critical_items_by_type_reports_denominators(clean_pilot) -> None:
    _, trials, _, _ = clean_pilot
    table = hs.critical_items_by_type(trials)
    assert table
    for row in table:
        assert row["n_items"] > 0
        assert 0.0 <= row["accuracy"] <= 1.0
        assert row["condition"] in hs.CONDITIONS


# --------------------------------------------------------------------------- #
# 4. El receptor entra una vez por celda: nunca ×5
# --------------------------------------------------------------------------- #
def test_receiver_has_exactly_one_row_per_cell(clean_pilot) -> None:
    simulation, trials, _, receiver = clean_pilot
    keys = [(row["sample_id"], row["condition"]) for row in receiver]
    assert len(keys) == len(set(keys)) == len(simulation["reference"]) * len(hs.CONDITIONS)
    cells = {(t["sample_id"], t["condition"]) for t in trials}
    assert cells <= set(keys)


def test_duplicating_listeners_does_not_move_the_receiver_estimate(clean_pilot) -> None:
    """Prueba directa del requisito: la salida del receptor no se multiplica por el nº de oyentes."""
    _, trials, _, receiver = clean_pilot
    single = hs.estimate_all(trials, receiver)
    doubled = hs.estimate_all(list(trials) + list(trials), receiver)
    for condition in hs.CONDITIONS:
        assert single[f"minds_intent_receiver__{condition}"] == doubled[f"minds_intent_receiver__{condition}"]
        assert single[f"fleurs_wer_asr_macro_numeric__{condition}"] == doubled[f"fleurs_wer_asr_macro_numeric__{condition}"]
        # El promedio humano macro tampoco cambia al duplicar juicios idénticos.
        assert single[f"minds_intent_human_macro__{condition}"] == pytest.approx(doubled[f"minds_intent_human_macro__{condition}"])


def test_macro_and_micro_are_distinct_statistics(clean_pilot) -> None:
    _, trials, _, receiver = clean_pilot
    estimates = hs.estimate_all(trials, receiver)
    macro = estimates["fleurs_wer_human_macro_numeric__mimi_k2"]
    micro = estimates["fleurs_wer_human_micro_numeric__mimi_k2"]
    assert macro is not None and micro is not None
    assert macro != micro  # denominadores distintos: por enunciado frente a por palabra


def test_paired_counts_apply_the_four_of_five_rule() -> None:
    assignment, reference = _minimal_inputs()
    responses = [_response(participant_pseudonym=f"P{i:02d}", intent_choice="pay_bill" if i < 4 else "freeze") for i in range(5)]
    trials, _ = hs.build_trials(responses, assignment, reference)
    receiver = [
        {"sample_id": "minds-1", "condition": "mimi_k2", "dataset": "minds14", "intent_truth": "pay_bill", "receiver_correct": False, "receiver_prediction": "freeze"}
    ]
    counts = hs.paired_counts(trials, receiver)["mimi_k2"]
    assert counts["human_recovers_receiver_fails"] == 1  # 4/5 = 0,8 ≥ umbral
    assert counts["receiver_recovers_human_fails"] == 0
    assert counts["net"] == 1

    # Con 3/5 correctos la celda ya no cuenta como recuperación humana.
    responses = [_response(participant_pseudonym=f"P{i:02d}", intent_choice="pay_bill" if i < 3 else "freeze") for i in range(5)]
    trials, _ = hs.build_trials(responses, assignment, reference)
    counts = hs.paired_counts(trials, receiver)["mimi_k2"]
    assert counts["human_recovers_receiver_fails"] == 0

    # Recuento inverso: mayoría humana falla y el receptor acierta.
    receiver[0]["receiver_correct"] = True
    receiver[0]["receiver_prediction"] = "pay_bill"
    counts = hs.paired_counts(trials, receiver)["mimi_k2"]
    assert counts["receiver_recovers_human_fails"] == 1 and counts["net"] == -1


def test_paired_cell_table_classifies_disagreement(clean_pilot) -> None:
    _, trials, _, receiver = clean_pilot
    table = hs.paired_cell_table(trials, receiver)
    assert table
    kinds = {row["disagreement"] for row in table}
    assert kinds <= {"agree", "human_recovers_receiver_fails", "receiver_recovers_human_fails", "na"}
    assert all(row["dataset"] == "fleurs" or row["disagreement"] != "na" for row in table)


# --------------------------------------------------------------------------- #
# 5. VALIDACIÓN DEL ANÁLISIS CON EFECTO CONOCIDO
# --------------------------------------------------------------------------- #
def _delta_ci(*, gain: float, seed: int, n_boot: int, boot_seed: int | None = None, secondary: bool = True, **kwargs):
    simulation = hs.simulate_pilot(
        seed=seed,
        incident_rate=0.0,
        repeated_playback_rate=0.0,
        human_intent_gain={"original": 0.0, "mimi_k2": gain, "mimi_k4": 0.0},
        **{**SMALL, **kwargs},
    )
    trials, _, receiver = analyze(simulation)
    bootstrap = hs.bootstrap_crossed(trials, receiver, n_boot=n_boot, seed=seed + 1 if boot_seed is None else boot_seed, secondary=secondary)
    return bootstrap["metrics"]["minds_intent_delta__mimi_k2"]


def _delta_point(*, gain: float, seed: int, **kwargs) -> float:
    simulation = hs.simulate_pilot(
        seed=seed,
        incident_rate=0.0,
        repeated_playback_rate=0.0,
        human_intent_gain={"original": 0.0, "mimi_k2": gain, "mimi_k4": 0.0},
        **{**SMALL, **kwargs},
    )
    trials, _, receiver = analyze(simulation)
    return hs.estimate_all(trials, receiver)["minds_intent_delta__mimi_k2"]


def test_analysis_recovers_a_known_plus_fifteen_point_human_effect() -> None:
    """El estimador de la ventaja humana es centrado en el efecto verdadero de +15 pp en K=2.

    Se promedia sobre varias realizaciones del piloto: con 28 celdas MInDS y **una sola** salida del
    receptor por celda, una realización concreta puede desviarse bastante (es justo la incertidumbre
    que el intervalo describe), así que la propiedad comprobable es la del estimador, no la de un
    sorteo. La cobertura del intervalo se comprueba en el test siguiente.
    """
    full = {"n_minds": 28, "n_fleurs": 14, "n_listeners": 15}
    estimates = [_delta_point(gain=0.15, seed=seed, **full) for seed in range(101, 111)]
    assert abs(float(np.mean(estimates)) - 0.15) < 0.05
    # La desviación entre realizaciones es grande (≈0,16) porque el receptor aporta una sola
    # observación por celda: en torno a un piloto de cada cinco puede dar signo nulo o contrario. Es
    # información relevante para leer el informe, no un fallo del estimador.
    assert sum(1 for value in estimates if value > 0.0) >= 7
    assert float(np.median(estimates)) > 0.05
    assert float(np.std(estimates)) > 0.05


def _coverage(*, gain: float, truth: float, seeds, n_boot: int, calibrated_seeds: bool = False, **kwargs) -> tuple[int, int]:
    """(pilotos cuyo IC principal cubre ``truth``, pilotos cuyo IC secundario la cubre).

    Con ``calibrated_seeds`` la semilla del bootstrap es ``DEFAULT_SEED + semilla`` y se omite el intervalo
    secundario: exactamente la configuración de ``scripts/phase2h0-calibrate-ci.py``.
    """
    main = secondary = 0
    for seed in seeds:
        if calibrated_seeds:
            metric = _delta_ci(gain=gain, seed=seed, n_boot=n_boot, boot_seed=hs.DEFAULT_SEED + seed, secondary=False, **kwargs)
        else:
            metric = _delta_ci(gain=gain, seed=seed, n_boot=n_boot, **kwargs)
        main += int(metric["ci_low"] <= truth <= metric["ci_high"])
        if metric["ci_low_secondary"] is not None:
            secondary += int(metric["ci_low_secondary"] <= truth <= metric["ci_high_secondary"])
    return main, secondary


def test_smoke_known_effect_and_null_are_covered_on_the_small_design() -> None:
    """Humo rápido (diseño reducido, 10 pilotos por escenario). La calibración real está en los tests lentos
    y en ``docs/PHASE2H0_CI_CALIBRATION.md``; aquí solo se exige que nada esté roto de forma grosera."""
    covered, _ = _coverage(gain=0.15, truth=0.15, seeds=range(201, 211), n_boot=200)
    assert covered >= 8, f"cobertura del efecto +0,15: {covered}/10"
    included, _ = _coverage(gain=0.0, truth=0.0, seeds=range(301, 311), n_boot=200)
    assert included >= 8, f"el cero quedó dentro solo en {included}/10 pilotos simulados"


@slow
def test_slow_known_effect_coverage_is_at_least_93_percent_on_the_full_design() -> None:
    """Cobertura del IC principal sobre el efecto verdadero (+0,15 en K=2), 100 pilotos del diseño completo.

    Reproduce el primer centenar de pilotos de ``scripts/phase2h0-calibrate-ci.py`` (semillas 101..200,
    2000 réplicas, semilla de bootstrap ``DEFAULT_SEED + S``), donde la calibración con 300 pilotos midió
    0,947 ± 0,013 (`docs/PHASE2H0_CI_CALIBRATION.md`). El umbral 0,93 está a menos de un error de Monte
    Carlo de la cobertura real (±0,022 con 100 pilotos) y con 250–500 réplicas el ruido del percentil lo
    hace fallar por azar, así que el test es determinista y usa la configuración publicada: es una
    comprobación de regresión de que el módulo reproduce la calibración, no una prueba independiente.
    """
    seeds = range(101, 201)
    covered, _ = _coverage(gain=0.15, truth=0.15, seeds=seeds, n_boot=hs.DEFAULT_N_BOOT, calibrated_seeds=True, **FULL)
    assert covered / len(seeds) >= 0.93, f"cobertura {covered}/{len(seeds)}"


@slow
def test_slow_null_effect_coverage_is_at_least_93_percent_on_the_full_design() -> None:
    """Sin efecto humano verdadero, el IC principal debe cubrir el cero en ≥ 93 % de 100 pilotos completos
    (misma configuración que el test anterior; la calibración midió 0,953 ± 0,012 con 300 pilotos)."""
    seeds = range(101, 201)
    included, _ = _coverage(gain=0.0, truth=0.0, seeds=seeds, n_boot=hs.DEFAULT_N_BOOT, calibrated_seeds=True, **FULL)
    assert included / len(seeds) >= 0.93, f"el cero quedó dentro solo en {included}/{len(seeds)} pilotos simulados"


def test_main_interval_is_the_calibrated_method(clean_pilot) -> None:
    """El intervalo principal es el calibrado en ``docs/PHASE2H0_CI_CALIBRATION.md``; el previo queda como secundario."""
    assert hs.CI_METHOD_MAIN == "percentil_cruzado_multiplicidad"
    assert hs.CI_METHOD_SECONDARY == "percentil_cruzado_colapsado"
    _, trials, _, receiver = clean_pilot
    bootstrap = hs.bootstrap_crossed(trials, receiver, n_boot=30, seed=5)
    assert bootstrap["ci_method"] == hs.CI_METHOD_MAIN
    assert bootstrap["ci_method_secondary"] == hs.CI_METHOD_SECONDARY
    assert hs.CI_METHOD_MAIN in bootstrap["algorithm"] and hs.CI_METHOD_SECONDARY in bootstrap["algorithm"]
    entry = bootstrap["metrics"]["minds_intent_delta__mimi_k2"]
    assert entry["ci_method"] == hs.CI_METHOD_MAIN and entry["ci_method_secondary"] == hs.CI_METHOD_SECONDARY
    for key in ("ci_low", "ci_high", "ci_low_secondary", "ci_high_secondary", "boot_std", "boot_std_secondary"):
        assert entry[key] is not None, key
    assert entry["ci_low_secondary"] <= entry["ci_high_secondary"]
    assert entry["n_replicates"] == entry["n_replicates_secondary"] == 30
    # Sin secundario (atajo para tests largos): el principal no cambia y los campos secundarios quedan vacíos.
    only_main = hs.bootstrap_crossed(trials, receiver, n_boot=30, seed=5, secondary=False)
    main_entry = only_main["metrics"]["minds_intent_delta__mimi_k2"]
    assert (main_entry["ci_low"], main_entry["ci_high"]) == (entry["ci_low"], entry["ci_high"])
    assert main_entry["ci_low_secondary"] is None and only_main["ci_method_secondary"] is None
    # La regla INCONCLUSIVE (§9) se evalúa sobre el intervalo principal y lo deja registrado.
    verdict = hs.decision(bootstrap, hs.paired_counts(trials, receiver))
    assert verdict["ci_method"] == hs.CI_METHOD_MAIN
    finding = next(f for f in verdict["findings"] if f["condition"] == "mimi_k2")
    assert finding["intent_ci"] == [entry["ci_low"], entry["ci_high"]]


def test_main_replicate_weights_utterances_by_multiplicity(clean_pilot, monkeypatch) -> None:
    """Causa diagnosticada en la calibración: la réplica colapsaba las copias de un enunciado en una celda.

    Se fuerza un sorteo en el que el primer enunciado de cada corpus sale n−1 veces y el segundo una vez,
    con los oyentes fijos. El intervalo principal debe ponderar las celdas por multiplicidad (igual que el
    receptor); el secundario conserva el colapso (media de las dos celdas distintas).
    """
    _, trials, _, receiver = clean_pilot
    real_default_rng = np.random.default_rng

    class ForcedGenerator:
        def __init__(self, seed):  # noqa: ANN001
            self._rng = real_default_rng(seed)

        def integers(self, low, high=None, size=None, **kwargs):  # noqa: ANN001
            if size is not None and size >= 7:  # pools de enunciados (14 MInDS, 7 FLEURS)
                return np.array([0] * (size - 1) + [1])
            return np.arange(size)  # pools de oyentes: identidad

    monkeypatch.setattr(np.random, "default_rng", ForcedGenerator)
    bootstrap = hs.bootstrap_crossed(trials, receiver, n_boot=1, seed=5)
    monkeypatch.undo()

    cells = {(c["sample_id"], c["condition"]): c for c in hs.paired_cell_table(trials, receiver)}
    minds = sorted(s for s in {t["sample_id"] for t in trials} if hs.dataset_of(s) == "minds14")
    n = len(minds)
    first, second = cells[(minds[0], "mimi_k2")], cells[(minds[1], "mimi_k2")]
    human = bootstrap["metrics"]["minds_intent_human_macro__mimi_k2"]
    expected_main = ((n - 1) * first["human_intent_rate"] + second["human_intent_rate"]) / n
    expected_secondary = (first["human_intent_rate"] + second["human_intent_rate"]) / 2
    assert human["ci_low"] == pytest.approx(expected_main) and human["ci_high"] == pytest.approx(expected_main)
    assert human["ci_low_secondary"] == pytest.approx(expected_secondary)
    receiver_metric = bootstrap["metrics"]["minds_intent_receiver__mimi_k2"]
    expected_receiver = ((n - 1) * float(first["receiver_correct"]) + float(second["receiver_correct"])) / n
    assert receiver_metric["ci_low"] == pytest.approx(expected_receiver)
    assert receiver_metric["ci_low_secondary"] == pytest.approx(expected_receiver)  # el receptor nunca se colapsó
    delta = bootstrap["metrics"]["minds_intent_delta__mimi_k2"]
    assert delta["ci_low"] == pytest.approx(expected_main - expected_receiver)


def test_null_effect_decision_is_not_a_discrepancy_and_never_claims_equivalence() -> None:
    simulation = hs.simulate_pilot(seed=401, incident_rate=0.0, repeated_playback_rate=0.0, **SMALL)
    trials, _, receiver = analyze(simulation)
    bootstrap = hs.bootstrap_crossed(trials, receiver, n_boot=200, seed=7)
    verdict = hs.decision(bootstrap, hs.paired_counts(trials, receiver))
    assert verdict["status"] in ("NO_DISCREPANCY_DETECTED", "INCONCLUSIVE")
    assert "no se afirma equivalencia" in verdict["note"].lower() or verdict["status"] == "INCONCLUSIVE"


def test_large_effect_reaches_the_section_nine_thresholds() -> None:
    simulation = hs.simulate_pilot(
        seed=402,
        incident_rate=0.0,
        repeated_playback_rate=0.0,
        n_minds=28,
        n_fleurs=14,
        n_listeners=15,
        # Se baja la accuracy del receptor en K=2 para que la ventaja humana tenga margen: con 0,70 el
        # techo de 0,95 comprimiría el efecto y la puerta de 10 pp dependería del sorteo.
        receiver_intent_accuracy={"original": 0.95, "mimi_k2": 0.50, "mimi_k4": 0.85},
        human_intent_gain={"original": 0.0, "mimi_k2": 0.35, "mimi_k4": 0.0},
        human_wer_gain={"original": 0.0, "mimi_k2": 0.20, "mimi_k4": 0.0},
    )
    trials, _, receiver = analyze(simulation)
    bootstrap = hs.bootstrap_crossed(trials, receiver, n_boot=300, seed=8)
    counts = hs.paired_counts(trials, receiver)
    verdict = hs.decision(bootstrap, counts)
    finding = next(f for f in verdict["findings"] if f["condition"] == "mimi_k2")
    assert finding["intent_gate_met"] is True
    assert finding["wer_gate_met"] is True
    assert finding["paired_gate_met"] is True
    assert verdict["status"] == "DISCREPANCY_RELEVANT"


def test_known_wer_gain_is_recovered_in_both_normalizations() -> None:
    simulation = hs.simulate_pilot(
        seed=403,
        incident_rate=0.0,
        repeated_playback_rate=0.0,
        n_minds=28,
        n_fleurs=14,
        n_listeners=15,
        human_wer_gain={"original": 0.0, "mimi_k2": 0.20, "mimi_k4": 0.0},
    )
    trials, _, receiver = analyze(simulation)
    estimates = hs.estimate_all(trials, receiver)
    for mode in tn.NORMALIZATIONS:
        delta = estimates[f"fleurs_wer_delta_{mode}__mimi_k2"]
        assert delta is not None and delta < -0.10  # el humano comete menos errores que el ASR
        assert estimates[f"fleurs_wer_delta_{mode}__mimi_k4"] > delta


# --------------------------------------------------------------------------- #
# 6. Bootstrap cruzado
# --------------------------------------------------------------------------- #
def test_bootstrap_is_deterministic_given_the_seed(clean_pilot) -> None:
    _, trials, _, receiver = clean_pilot
    first = hs.bootstrap_crossed(trials, receiver, n_boot=40, seed=5)
    second = hs.bootstrap_crossed(trials, receiver, n_boot=40, seed=5)
    third = hs.bootstrap_crossed(trials, receiver, n_boot=40, seed=6)
    assert first["metrics"] == second["metrics"]
    assert first["metrics"]["minds_intent_delta__mimi_k2"] != third["metrics"]["minds_intent_delta__mimi_k2"]


def test_bootstrap_point_estimate_equals_estimate_all(clean_pilot) -> None:
    _, trials, _, receiver = clean_pilot
    bootstrap = hs.bootstrap_crossed(trials, receiver, n_boot=20, seed=5)
    assert bootstrap["point"] == hs.estimate_all(trials, receiver)
    for name, entry in bootstrap["metrics"].items():
        assert entry["estimate"] == bootstrap["point"][name]
        if entry["ci_low"] is not None:
            assert entry["ci_low"] <= entry["ci_high"]


def test_bootstrap_resamples_both_listeners_and_utterances(clean_pilot, monkeypatch) -> None:
    """Contrato del remuestreo cruzado: se sortean las dos dimensiones, no solo una."""
    _, trials, _, receiver = clean_pilot
    calls: list[int] = []
    real_default_rng = np.random.default_rng

    class SpyGenerator:
        def __init__(self, seed):  # noqa: ANN001
            self._rng = real_default_rng(seed)

        def integers(self, low, high=None, size=None, **kwargs):  # noqa: ANN001
            calls.append(int(size) if size is not None else 1)
            return self._rng.integers(low, high, size=size, **kwargs)

    monkeypatch.setattr(np.random, "default_rng", SpyGenerator)
    hs.bootstrap_crossed(trials, receiver, n_boot=1, seed=5)
    monkeypatch.undo()
    # 2 corpus (14 MInDS + 7 FLEURS) y 3 listas (3 oyentes cada una).
    assert sorted(calls) == [3, 3, 3, 7, 14]


def test_bootstrap_strata_preserve_the_design(clean_pilot) -> None:
    _, trials, _, _ = clean_pilot
    lists = {t["list_id"] for t in trials}
    assert lists == {"L1", "L2", "L3"}
    datasets = {hs.dataset_of(t["sample_id"]) for t in trials}
    assert datasets == {"fleurs", "minds14"}


def test_bootstrap_on_empty_input_is_safe() -> None:
    bootstrap = hs.bootstrap_crossed([], [], n_boot=10, seed=1)
    assert bootstrap["n_boot"] == 0 and bootstrap["metrics"] == {}


def test_interval_narrows_with_a_bigger_panel() -> None:
    small = _delta_ci(gain=0.15, seed=501, n_boot=300)
    large = _delta_ci(gain=0.15, seed=501, n_boot=300, n_minds=28, n_fleurs=14, n_listeners=15)
    assert (large["ci_high"] - large["ci_low"]) < (small["ci_high"] - small["ci_low"])


# --------------------------------------------------------------------------- #
# 7. Puertas de validez y sensibilidades
# --------------------------------------------------------------------------- #
def test_validity_report_passes_on_a_clean_pilot(clean_pilot) -> None:
    simulation, trials, excluded, receiver = clean_pilot
    report = hs.validity_report(
        trials, excluded, simulation["assignment"], receiver, expected_utterances=SMALL["n_minds"] + SMALL["n_fleurs"], expected_judgements=3
    )
    assert report["passed"] is True, report["checks"]
    assert report["utterances"] == SMALL["n_minds"] + SMALL["n_fleurs"]
    assert report["audio_conditions"] == report["utterances"] * 3
    assert report["cells_missing"] == []
    assert report["listeners_with_repeated_utterance"] == {}


def test_validity_report_flags_a_listener_hearing_two_variants() -> None:
    assignment = {
        "s1": {"neutral_stimulus_id": "s1", "sample_id": "minds-1", "condition": "original", "dataset": "minds14"},
        "s2": {"neutral_stimulus_id": "s2", "sample_id": "minds-1", "condition": "mimi_k2", "dataset": "minds14"},
    }
    _, reference = _minimal_inputs()
    responses = [_response(neutral_stimulus_id="s1"), _response(neutral_stimulus_id="s2", trial_order=2)]
    trials, _ = hs.build_trials(responses, assignment, reference)
    report = hs.validity_report(trials, [], assignment, [], expected_utterances=1, expected_judgements=1)
    assert report["checks"]["no_listener_hears_two_variants"] is False
    assert report["listeners_with_repeated_utterance"] == {"P01": ["minds-1"]}
    assert report["passed"] is False


def test_validity_report_flags_missing_judgements(clean_pilot) -> None:
    simulation, trials, excluded, receiver = clean_pilot
    report = hs.validity_report(trials[:-1], excluded, simulation["assignment"], receiver, expected_utterances=21, expected_judgements=3)
    assert report["checks"]["cells_with_expected_judgements"] is False


def test_sensitivity_by_list_covers_every_list(clean_pilot) -> None:
    _, trials, _, receiver = clean_pilot
    rows = hs.sensitivity_by_list(trials, receiver)
    assert [row["list_id"] for row in rows] == ["L1", "L2", "L3"]
    assert all(row["trials"] > 0 for row in rows)
    assert all("minds_intent_human_macro__mimi_k2" in row for row in rows)


def test_sensitivity_by_variety_is_descriptive_only(clean_pilot) -> None:
    _, trials, _, receiver = clean_pilot
    rows = hs.sensitivity_by_variety(trials, receiver)
    assert sum(row["trials"] for row in rows) == len(trials)
    assert all(key.startswith("minds_intent") or key in ("listener_variety", "listeners", "trials") for row in rows for key in row)


# --------------------------------------------------------------------------- #
# 8. Clasificador inyectado
# --------------------------------------------------------------------------- #
def test_injected_classifier_is_applied_to_human_and_reference_texts() -> None:
    assignment, reference = _minimal_inputs()
    seen: list[list[str]] = []

    def predict(texts):
        seen.append(list(texts))
        return ["pay_bill"] * len(texts)

    trials, _ = hs.build_trials([_response()], assignment, reference, predict_texts=predict)
    assert trials[0]["clf_on_human_prediction"] == "pay_bill"
    assert trials[0]["clf_on_human_correct"] is True
    # Recibe la normalización histórica, la misma con la que se entrenó el clasificador congelado.
    assert seen[0] == [trials[0]["transcript_historic"]]

    rows = hs.classifier_on_reference(reference, predict_texts=predict)
    assert rows == [{"sample_id": "minds-1", "intent_truth": "pay_bill", "clf_on_reference_prediction": "pay_bill", "clf_on_reference_correct": True}]


def test_receiver_rows_without_a_classifier_still_give_valid_wer() -> None:
    _, reference = _minimal_inputs()
    asr = {("minds-1", "mimi_k2"): {"sample_id": "minds-1", "condition": "mimi_k2", "rep": 1, "text": "quiero pagar treinta euros", "texts_all_reps": [], "source": "t"}}
    row = hs.receiver_rows(asr, reference)[0]
    assert row["receiver_prediction"] is None and row["receiver_correct"] is None
    assert row["asr_wer_numeric"] > 0.0 and row["reference_words_numeric"] > 0


# --------------------------------------------------------------------------- #
# 9. Generador simulado: propiedades declaradas
# --------------------------------------------------------------------------- #
def test_simulator_design_has_one_variant_per_listener_and_utterance() -> None:
    simulation = hs.simulate_pilot(seed=601, incident_rate=0.0, **SMALL)
    trials, _, _ = analyze(simulation)
    seen: dict[tuple[str, str], set[str]] = {}
    for trial in trials:
        key = (trial["participant_pseudonym"], trial["sample_id"])
        seen.setdefault(key, set()).add(trial["condition"])
    assert all(len(conditions) == 1 for conditions in seen.values())
    assert len(seen) == SMALL["n_listeners"] * (SMALL["n_minds"] + SMALL["n_fleurs"])


def test_simulator_is_deterministic_and_records_its_truth() -> None:
    a = hs.simulate_pilot(seed=602, **SMALL)
    b = hs.simulate_pilot(seed=602, **SMALL)
    assert a["responses"] == b["responses"]
    assert a["truth"]["human_intent_gain"] == {"original": 0.0, "mimi_k2": 0.0, "mimi_k4": 0.0}
    c = hs.simulate_pilot(seed=603, **SMALL)
    assert c["responses"] != a["responses"]


def test_simulated_inputs_are_marked_as_simulated(tmp_path: Path) -> None:
    simulation = hs.simulate_pilot(seed=604, **SMALL)
    paths = hs.write_simulated_inputs(simulation, tmp_path)
    truth = json.loads(paths["truth"].read_text(encoding="utf-8"))
    assert truth["simulated"] is True and truth["seed"] == 604


def test_simulator_reaches_the_requested_asr_wer_levels() -> None:
    simulation = hs.simulate_pilot(seed=605, incident_rate=0.0, n_minds=28, n_fleurs=14, n_listeners=15)
    _, _, receiver = analyze(simulation)
    by_condition = {
        condition: float(np.mean([r["asr_wer_historic"] for r in receiver if r["condition"] == condition])) for condition in hs.CONDITIONS
    }
    assert by_condition["original"] < by_condition["mimi_k4"] < by_condition["mimi_k2"]
    assert math.isclose(by_condition["mimi_k2"], 0.45, abs_tol=0.12)


# --------------------------------------------------------------------------- #
# 10. Script de análisis de punta a punta
# --------------------------------------------------------------------------- #
def _load_script():
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    spec = importlib.util.spec_from_file_location("phase2h0_analyze", root / "scripts" / "phase2h0-analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script()


def test_script_runs_end_to_end_on_a_simulated_pilot(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    code = SCRIPT.main(
        [
            "--simulate",
            "--out-dir",
            str(out_dir),
            "--n-boot",
            "60",
            "--simulate-minds",
            "14",
            "--simulate-fleurs",
            "7",
            "--simulate-listeners",
            "9",
            "--no-figures",
        ]
    )
    assert code == 0
    for name in ("report.md", "summary.json", "SHA256SUMS"):
        assert (out_dir / name).exists(), name
    for name in ("metrics.csv", "cells.csv", "trials.csv", "paired_counts.csv", "receiver.csv", "sensitivity_by_list.csv"):
        assert (out_dir / "tables" / name).exists(), name

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["simulated"] is True
    assert summary["conditions"] == list(hs.CONDITIONS)
    assert summary["bootstrap"]["seed"] == hs.DEFAULT_SEED
    assert summary["bootstrap"]["ci_method"] == hs.CI_METHOD_MAIN
    assert summary["bootstrap"]["ci_method_secondary"] == hs.CI_METHOD_SECONDARY
    assert summary["decision"]["ci_method"] == hs.CI_METHOD_MAIN
    delta = summary["metrics"]["minds_intent_delta__mimi_k2"]
    assert delta["ci_low_secondary"] is not None and delta["ci_high_secondary"] is not None
    metrics_header = (out_dir / "tables" / "metrics.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "ci_low_secondary" in metrics_header and "ci_method" in metrics_header
    assert summary["textnorm"]["id"] == tn.NUMERIC_CANON_ID
    assert summary["validity"]["passed"] is True
    assert summary["decision"]["status"] in ("DISCREPANCY_RELEVANT", "INCONCLUSIVE", "NO_DISCREPANCY_DETECTED")

    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "DATOS SIMULADOS" in report  # el informe simulado se identifica como tal
    assert "una** observación por audio-condición" in report
    assert hs.CI_METHOD_MAIN in report and hs.CI_METHOD_SECONDARY in report
    assert "equivalencia humano–máquina" in report  # la advertencia de §9 no puede desaparecer


def test_script_does_not_publish_individual_free_text(tmp_path: Path) -> None:
    """Las transcripciones individuales quedan fuera de las tablas publicables (plan §11)."""
    out_dir = tmp_path / "run"
    SCRIPT.main(["--simulate", "--out-dir", str(out_dir), "--n-boot", "10", "--simulate-minds", "14",
                 "--simulate-fleurs", "7", "--simulate-listeners", "9", "--no-figures"])
    header = (out_dir / "tables" / "trials.csv").read_text(encoding="utf-8").splitlines()[0]
    for forbidden in ("transcript_raw", "transcript_historic", "transcript_numeric"):
        assert forbidden not in header
    assert "human_wer_numeric" in header


def test_script_requires_real_inputs_when_not_simulating(tmp_path: Path, capsys) -> None:
    assert SCRIPT.main(["--out-dir", str(tmp_path / "run")]) == 2
    assert "Faltan entradas obligatorias" in capsys.readouterr().err


def test_script_reports_missing_files(tmp_path: Path, capsys) -> None:
    code = SCRIPT.main(
        [
            "--out-dir", str(tmp_path / "run"),
            "--responses", str(tmp_path / "nope.jsonl"),
            "--assignment-key", str(tmp_path / "nope.csv"),
            "--reference-adjudication", str(tmp_path / "nope2.csv"),
            "--asr", str(tmp_path / "nope3.jsonl"),
        ]
    )
    assert code == 2
    assert "No existen estas entradas" in capsys.readouterr().err


def test_script_default_asr_paths_include_the_original_condition() -> None:
    """La condición ``original`` de los MInDS de validación vive en ``validation_original.jsonl``."""
    assert any("validation_original.jsonl" in path for path in SCRIPT.DEFAULT_ASR_PATHS)
    assert any("validation_mimi.jsonl" in path for path in SCRIPT.DEFAULT_ASR_PATHS)
    assert any("campaign.jsonl" in path for path in SCRIPT.DEFAULT_ASR_PATHS)
