"""Tests de ``textnorm``: envoltorio histórico intacto, canonicalización numérica y falsos positivos.

Los casos adversos (``uno`` pronombre, ``un``/``una`` artículo, ordinales, ``dos y tres``, ``cinco
cien``, ``el metro``, ``segundo`` ordinal) son parte del contrato congelado: si un cambio futuro los
altera, la comparación de WER entre referencia, humano y ASR deja de ser la de 2H-0.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from largesc_mimi_lab import phase1 as p1
from largesc_mimi_lab import phase2 as p2
from largesc_mimi_lab import textnorm as tn

# --------------------------------------------------------------------------- #
# 1. Normalizador histórico: envoltorio sin cambios
# --------------------------------------------------------------------------- #
HISTORIC_SAMPLES = [
    None,
    "",
    "   ",
    "Hola, ¿qué tal?",
    "Desde 2008, entre los 1400 encuestados hubo un crecimiento del 8 %.",
    "«Hazañas memorables» — David Klöcker Ehrenstrahl, 1690",
    "MAYÚSCULAS y   espacios\tmúltiples\n",
    "guion_bajo y sub_rayado",
]


@pytest.mark.parametrize("text", HISTORIC_SAMPLES)
def test_normalize_historic_is_a_pure_wrapper(text: str | None) -> None:
    assert tn.normalize_historic(text) == p1.normalize_text(text)


def test_normalize_historic_still_drops_symbols() -> None:
    # Contrato de Fase 1: el porcentaje desaparece y la coma decimal separa tokens.
    assert tn.normalize_historic("8 % y 3,5") == "8 y 3 5"


def test_normalize_dispatch_and_unknown_mode() -> None:
    assert tn.normalize("8 %", "historic") == "8"
    assert tn.normalize("8 %", "numeric") == "8 pct"
    with pytest.raises(ValueError):
        tn.normalize("8 %", "semantica")


def test_normalized_variants_keeps_raw() -> None:
    variants = tn.normalized_variants("Son las 15:45, 8 %.")
    assert variants["raw"] == "Son las 15:45, 8 %."
    assert variants["historic"] == "son las 15 45 8"
    assert variants["numeric"] == "son las 15h45 8 pct"


# --------------------------------------------------------------------------- #
# 2. Cardinales
# --------------------------------------------------------------------------- #
CARDINAL_CASES = [
    ("cero", "0"),
    ("dos", "2"),
    ("diez", "10"),
    ("quince", "15"),
    ("dieciséis", "16"),
    ("veinte", "20"),
    ("veintiuno", "21"),
    ("veintiún euros", "21 eur"),
    ("veintiuna", "21"),
    ("treinta y cinco", "35"),
    ("treinta y un años", "31 años"),
    ("noventa y nueve", "99"),
    ("cien", "100"),
    ("ciento uno", "101"),
    ("ciento cuarenta y dos", "142"),
    ("doscientos", "200"),
    ("doscientas cincuenta personas", "250 personas"),
    ("quinientos setenta y seis", "576"),
    ("novecientos noventa y nueve", "999"),
    ("mil", "1000"),
    ("mil cuatrocientos", "1400"),
    ("dos mil ocho", "2008"),
    ("dos mil veinticuatro", "2024"),
    ("treinta y cinco mil", "35000"),
    ("veintiún mil", "21000"),
    ("cuatrocientas mil", "400000"),
    ("cien mil doscientos treinta y cuatro", "100234"),
    ("novecientos noventa y nueve mil", "999000"),
    ("novecientos noventa y nueve mil novecientos noventa y nueve", "999999"),
    ("un millón", "1000000"),
    ("un millón doscientos mil", "1200000"),
    ("tres millones cuatrocientos mil doscientos", "3400200"),
    ("el once de septiembre", "el 11 de septiembre"),
]


@pytest.mark.parametrize("raw,expected", CARDINAL_CASES)
def test_cardinals(raw: str, expected: str) -> None:
    assert tn.canonicalize_numeric(raw) == expected


def test_full_range_zero_to_999999_round_trips() -> None:
    """Cada valor exigido por el encargo (0…999 999) se recupera desde su forma en palabras."""
    values = list(range(0, 1001)) + [1001, 1100, 2008, 12345, 100000, 123456, 999000, 999999]
    for value in values:
        words = _spanish_cardinal(value)
        if value == 1:
            continue  # "uno" a solas nunca se convierte (artículo/pronombre); ver test específico
        assert tn.canonicalize_numeric(words) == str(value), (value, words)


def _spanish_cardinal(value: int) -> str:
    """Generador auxiliar de la forma canónica en palabras (solo para los tests)."""
    ones = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
            "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve",
            "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis",
            "veintisiete", "veintiocho", "veintinueve"]
    tens = {30: "treinta", 40: "cuarenta", 50: "cincuenta", 60: "sesenta", 70: "setenta", 80: "ochenta", 90: "noventa"}
    hundreds = {1: "ciento", 2: "doscientos", 3: "trescientos", 4: "cuatrocientos", 5: "quinientos",
                6: "seiscientos", 7: "setecientos", 8: "ochocientos", 9: "novecientos"}
    if value < 30:
        return ones[value]
    if value < 100:
        ten, unit = divmod(value, 10)
        base = tens[ten * 10]
        return base if unit == 0 else f"{base} y {ones[unit]}"
    if value < 1000:
        hundred, rest = divmod(value, 100)
        if value == 100:
            return "cien"
        base = hundreds[hundred]
        return base if rest == 0 else f"{base} {_spanish_cardinal(rest)}"
    if value < 1_000_000:
        thousand, rest = divmod(value, 1000)
        base = "mil" if thousand == 1 else f"{_spanish_cardinal(thousand)} mil"
        return base if rest == 0 else f"{base} {_spanish_cardinal(rest)}"
    raise AssertionError("fuera del rango de la prueba")


# --------------------------------------------------------------------------- #
# 3. Decimales
# --------------------------------------------------------------------------- #
DECIMAL_CASES = [
    ("tres coma cinco", "3 punto 5"),
    ("tres punto cinco", "3 punto 5"),
    ("3,5", "3 punto 5"),
    ("3.5", "3 punto 5"),
    ("3.14", "3 punto 14"),
    ("tres coma uno cuatro", "3 punto 14"),
    ("tres coma cinco cinco", "3 punto 55"),
    ("tres coma veinticinco", "3 punto 25"),
    ("cero coma cinco", "0 punto 5"),
    ("uno coma cinco", "1 punto 5"),
    ("1,5 kg", "1 punto 5 kg"),
    ("dos coma cinco kilos", "2 punto 5 kg"),
    ("1.400", "1400"),
    ("1.234.567", "1234567"),
    ("veintitrés coma siete grados", "23 punto 7 grados"),
]


@pytest.mark.parametrize("raw,expected", DECIMAL_CASES)
def test_decimals(raw: str, expected: str) -> None:
    assert tn.canonicalize_numeric(raw) == expected


def test_decimal_and_thousands_conventions_agree_between_digits_and_words() -> None:
    assert tn.canonicalize_numeric("1.500 euros") == tn.canonicalize_numeric("mil quinientos euros")
    assert tn.canonicalize_numeric("0,5 litros") == tn.canonicalize_numeric("cero coma cinco litros")


# --------------------------------------------------------------------------- #
# 4. Horas
# --------------------------------------------------------------------------- #
TIME_CASES = [
    ("las tres y media", "las 3h30"),
    ("las tres y cuarto", "las 3h15"),
    ("las tres y veinte", "las 3h20"),
    ("las tres menos cuarto", "las 2h45"),
    ("las tres menos veinte", "las 2h40"),
    ("la una menos cuarto", "la 12h45"),
    ("las tres en punto", "las 3h00"),
    ("a las tres y media de la tarde", "a las 15h30 de la tarde"),
    ("son las nueve de la mañana", "son las 9h00 de la mañana"),
    ("las doce de la noche", "las 0h00 de la noche"),
    ("las diez de la noche", "las 22h00 de la noche"),
    ("las 15:45", "las 15h45"),
    ("a las 21:05", "a las 21h05"),
    ("las 09:05", "las 9h05"),
    ("las 3 y media de la tarde", "las 15h30 de la tarde"),
]


@pytest.mark.parametrize("raw,expected", TIME_CASES)
def test_times(raw: str, expected: str) -> None:
    assert tn.canonicalize_numeric(raw) == expected


def test_time_words_and_digits_converge() -> None:
    assert tn.canonicalize_numeric("a las tres y media de la tarde").split()[2] == tn.canonicalize_numeric("a las 15:30").split()[2]


NON_TIME_CASES = [
    ("las tres condiciones", "las 3 condiciones"),
    ("tres y media tazas", "3 y media tazas"),
    ("las dos personas", "las 2 personas"),
    ("12:30:45", "12 30 45"),
    ("dos horas y media", "2 h y media"),
]


@pytest.mark.parametrize("raw,expected", NON_TIME_CASES)
def test_time_context_is_required(raw: str, expected: str) -> None:
    assert tn.canonicalize_numeric(raw) == expected


# --------------------------------------------------------------------------- #
# 5. Monedas, porcentajes, unidades
# --------------------------------------------------------------------------- #
UNIT_CASES = [
    ("veinte euros", "20 eur"),
    ("20 €", "20 eur"),
    ("€20", "20 eur"),
    ("mil quinientos euros", "1500 eur"),
    ("cincuenta céntimos", "50 cent"),
    ("veinte dólares", "20 usd"),
    ("20 $", "20 usd"),
    ("ocho por ciento", "8 pct"),
    ("8 %", "8 pct"),
    ("20 % de descuento", "20 pct de descuento"),
    ("cincuenta por ciento", "50 pct"),
    ("tres kilos", "3 kg"),
    ("tres kilómetros", "3 km"),
    ("doscientos metros", "200 m"),
    ("cinco litros", "5 l"),
    ("dos horas", "2 h"),
    ("diez minutos", "10 min"),
    ("cinco segundos", "5 s"),
    ("medio kilo", "0 punto 5 kg"),
    ("media hora", "0 punto 5 h"),
    ("22 °C", "22 grados c"),
    ("quinientos megas", "500 mb"),
]


@pytest.mark.parametrize("raw,expected", UNIT_CASES)
def test_units_and_currency(raw: str, expected: str) -> None:
    assert tn.canonicalize_numeric(raw) == expected


def test_units_require_a_preceding_number() -> None:
    # "el metro" (transporte), "la hora" y "los euros" sin cifra no se convierten en códigos.
    assert tn.canonicalize_numeric("el metro de Madrid") == "el metro de madrid"
    assert tn.canonicalize_numeric("a la hora de comer") == "a la hora de comer"
    assert tn.canonicalize_numeric("pagar en euros") == "pagar en euros"


def test_libras_stays_ambiguous_on_purpose() -> None:
    assert tn.canonicalize_numeric("cinco libras") == "5 libras"


# --------------------------------------------------------------------------- #
# 6. Secuencias de dígitos deletreadas
# --------------------------------------------------------------------------- #
DIGIT_RUN_CASES = [
    ("mi código es cuatro cinco seis", "mi código es 456"),
    ("nueve uno dos tres", "9123"),
    ("cero cero siete", "007"),
    ("uno dos tres cuatro cinco seis", "123456"),
]


@pytest.mark.parametrize("raw,expected", DIGIT_RUN_CASES)
def test_spelled_digit_sequences(raw: str, expected: str) -> None:
    assert tn.canonicalize_numeric(raw) == expected


def test_short_runs_are_not_joined() -> None:
    assert tn.canonicalize_numeric("cuatro cinco") == "4 5"
    assert tn.canonicalize_numeric("dos tres") == "2 3"


def test_digit_run_does_not_eat_a_scale_word() -> None:
    # La palabra pegada a la escala vuelve al lector de cardinales; el resto no llega al mínimo.
    assert tn.canonicalize_numeric("cuatro cinco seis mil") == "4 5 6000"
    assert tn.canonicalize_numeric("tres cuatro dos mil") == "3 4 2000"


def test_already_digit_tokens_are_never_joined() -> None:
    # Regla explícita: solo se unen dígitos *deletreados*; así la canonicalización es idempotente.
    assert tn.canonicalize_numeric("el 9 1 2 3") == "el 9 1 2 3"
    assert tn.canonicalize_numeric("20 30 40") == "20 30 40"


# --------------------------------------------------------------------------- #
# 7. Falsos positivos y negaciones
# --------------------------------------------------------------------------- #
FALSE_POSITIVE_CASES = [
    "uno nunca sabe",
    "un coche",
    "una vez",
    "unos días",
    "unas cuantas",
    "el primero de mayo",
    "su milésimo sello",
    "el segundo intento",
    "la tercera vez",
    "un cuarto de hora",
    "el décimo aniversario",
    "cientos de personas",
    "la media de los datos",
]


@pytest.mark.parametrize("raw", FALSE_POSITIVE_CASES)
def test_false_positives_are_left_alone(raw: str) -> None:
    assert tn.canonicalize_numeric(raw) == tn.normalize_historic(raw)


@pytest.mark.parametrize("word", sorted(tn.ORDINAL_WORDS))
def test_no_ordinal_is_ever_converted(word: str) -> None:
    out = tn.canonicalize_numeric(f"el {word} caso")
    assert out == f"el {word} caso".lower()


@pytest.mark.parametrize("word", sorted(tn.NEGATION_WORDS))
def test_negations_survive(word: str) -> None:
    out = tn.canonicalize_numeric(f"{word} tengo veinticinco euros")
    assert out.split()[0] == word.lower()
    assert out == f"{word} tengo 25 eur"


def test_negation_survives_in_long_sentence() -> None:
    raw = "no quiero pagar mil quinientos euros ni el ocho por ciento de comisión"
    assert tn.canonicalize_numeric(raw) == "no quiero pagar 1500 eur ni el 8 pct de comisión"


def test_conjunction_is_not_a_sum() -> None:
    # ``phase2.number_words_to_int`` suma cualquier secuencia; aquí la gramática lo impide.
    assert p2.number_words_to_int("dos y tres") == 5
    assert tn.canonicalize_numeric("dos y tres") == "2 y 3"
    assert tn.canonicalize_numeric("quiero cinco cafés y dos tés") == "quiero 5 cafés y 2 tés"


def test_invalid_number_sequences_are_split_not_summed() -> None:
    assert p2.number_words_to_int("cinco cien") == 105
    assert tn.canonicalize_numeric("cinco cien") == "5 100"
    assert tn.canonicalize_numeric("cien uno") == "100 uno"


def test_full_sentence_is_never_passed_to_number_words_to_int() -> None:
    import inspect

    source = inspect.getsource(tn)
    assert "number_words_to_int" not in source.replace("phase2.number_words_to_int", "")


# --------------------------------------------------------------------------- #
# 8. Idempotencia y punto fijo
# --------------------------------------------------------------------------- #
ALL_CASES = (
    [c[0] for c in CARDINAL_CASES]
    + [c[0] for c in DECIMAL_CASES]
    + [c[0] for c in TIME_CASES]
    + [c[0] for c in NON_TIME_CASES]
    + [c[0] for c in UNIT_CASES]
    + [c[0] for c in DIGIT_RUN_CASES]
    + FALSE_POSITIVE_CASES
    + HISTORIC_SAMPLES[3:]
    + [
        "Desde 2008, entre los 1400 encuestados en forma previa a las elecciones federales de 2010 hubo un "
        "crecimiento del 8 % de quienes se oponen a que Australia se convierta en república.",
        "Incluido en el libro Guinness de los récords mundiales, su milésimo sello fue el formidable "
        "«Hazañas memorables de los reyes suecos» (David Klöcker Ehrenstrahl, 1690).",
        "hola buenos días vivo en la calle 2385 de Blue y me gustaría cambiar mi dirección gracias",
    ]
)


@pytest.mark.parametrize("raw", ALL_CASES)
def test_idempotent_and_fixed_point_of_historic(raw: str) -> None:
    once = tn.canonicalize_numeric(raw)
    assert tn.canonicalize_numeric(once) == once
    assert tn.normalize_historic(once) == once


def test_idempotent_on_random_mixed_phrases() -> None:
    rng = np.random.default_rng(20260904)
    vocabulary = [
        "no", "quiero", "pagar", "mil", "quinientos", "euros", "y", "media", "las", "tres", "de", "la", "tarde",
        "uno", "un", "una", "veinticinco", "por", "ciento", "coma", "cinco", "kilos", "primero", "milésimo",
        "cuatro", "seis", "cero", "8", "%", "3,5", "15:45", "metros", "segundos", "millones", "cien", "ciento",
    ]
    for _ in range(600):
        length = int(rng.integers(1, 12))
        raw = " ".join(str(vocabulary[int(i)]) for i in rng.integers(0, len(vocabulary), size=length))
        once = tn.canonicalize_numeric(raw)
        assert tn.canonicalize_numeric(once) == once, raw
        assert tn.normalize_historic(once) == once, raw


def test_no_token_is_silently_dropped_outside_numeric_spans() -> None:
    """Las palabras no numéricas se conservan todas y en orden."""
    rng = np.random.default_rng(7)
    fillers = ["quiero", "no", "tarjeta", "cuenta", "banco", "gracias", "porque", "nunca"]
    numerics = ["veinticinco euros", "las tres y media", "8 %", "tres coma cinco", "mil cuatrocientos"]
    for _ in range(200):
        words = [fillers[int(i)] for i in rng.integers(0, len(fillers), size=4)]
        numeric = numerics[int(rng.integers(0, len(numerics)))]
        raw = " ".join(words[:2] + [numeric] + words[2:])
        out = tn.canonicalize_numeric(raw).split()
        assert [w for w in out if w in fillers] == words


# --------------------------------------------------------------------------- #
# 9. Simetría de la aplicación y WER
# --------------------------------------------------------------------------- #
def test_numeric_normalization_reduces_spurious_wer() -> None:
    reference = "hubo un crecimiento del 8 % desde 2008"
    human = "hubo un crecimiento del ocho por ciento desde dos mil ocho"
    historic = tn.wer_cer(reference, human, mode="historic")
    numeric = tn.wer_cer(reference, human, mode="numeric")
    assert historic["wer"] > 0.0
    assert numeric["wer"] == 0.0
    assert numeric["normalization"] == "numeric"


def test_wer_cer_both_returns_two_normalizations() -> None:
    both = tn.wer_cer_both("subió un 8 % en 2008", "subió un ocho por ciento en dos mil ocho")
    assert set(both) == set(tn.NORMALIZATIONS)
    assert both["numeric"]["wer"] == 0.0
    assert both["historic"]["wer"] > 0.0


def test_twelve_versus_twentyfour_hour_ambiguity_is_a_documented_limit() -> None:
    """Sin parte del día no se puede resolver 3h30 ↔ 15h30; se deja explícito, no se adivina."""
    assert tn.canonicalize_numeric("son las tres y media") == "son las 3h30"
    assert tn.canonicalize_numeric("son las 15:30") == "son las 15h30"
    assert tn.wer_cer("son las tres y media", "son las 15:30", mode="numeric")["wer"] > 0.0


def test_wer_is_not_clipped_at_one() -> None:
    result = tn.wer_cer("veinticinco", "veinticinco veinticinco veinticinco", mode="numeric")
    assert result["wer"] == 2.0


def test_empty_and_none_inputs() -> None:
    assert tn.canonicalize_numeric(None) == ""
    assert tn.canonicalize_numeric("") == ""
    assert tn.wer_cer("dos", "", mode="numeric")["empty_hypothesis"] is True


def test_denominators_may_differ_between_normalizations() -> None:
    historic = tn.wer_cer("8 % de subida", "8 % de subida", mode="historic")
    numeric = tn.wer_cer("8 % de subida", "8 % de subida", mode="numeric")
    assert historic["reference_words"] == 3
    assert numeric["reference_words"] == 4


# --------------------------------------------------------------------------- #
# 10. Congelación de reglas
# --------------------------------------------------------------------------- #
def test_rules_fingerprint_is_stable_and_documents_tables() -> None:
    first, second = tn.rules_fingerprint(), tn.rules_fingerprint()
    assert first == second
    assert first["id"] == tn.NUMERIC_CANON_ID == "numeric-canon-v1"
    assert len(first["sha256"]) == 64
    assert first["rules"]["stages"][0] == "symbols"
    assert first["rules"]["digit_run_min"] == tn.DIGIT_RUN_MIN


def test_phase2_units_table_is_reused_not_copied() -> None:
    for word, value in p2._UNITS.items():
        assert tn.CARDINAL_WORDS[word] == value
    assert set(tn.EXTRA_CARDINAL_WORDS) & set(p2._UNITS) == set()


def test_canonicalize_many() -> None:
    assert tn.canonicalize_many(["8 %", "dos"]) == ["8 pct", "2"]
    assert tn.canonicalize_many(["8 %"], mode="historic") == ["8"]
