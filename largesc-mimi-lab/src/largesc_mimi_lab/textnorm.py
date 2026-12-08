"""Fase 2H-0 · Normalización de texto para comparar transcripciones humanas, ASR y referencia.

Dos normalizaciones, ambas aplicadas **por igual** a referencia, humano y ASR (plan 2H-0 §8):

1. ``historic`` (:func:`normalize_historic`): envoltorio exacto de
   :func:`largesc_mimi_lab.phase1.normalize_text`. No cambia una coma de su comportamiento; existe
   para poder nombrar la normalización congelada de Fase 1/2A en las tablas y en ``verification.json``.
2. ``numeric`` (:func:`canonicalize_numeric`): canonicalización palabra↔dígito sobre el mismo texto,
   con reglas congeladas y documentadas en ``docs/TEXTNORM_NUMERICA.md``.

Reglas del módulo:

- No importa ``torch``, ``moshi``, ``sklearn`` ni ``faster_whisper``; no toca la red ni audio.
- ``canonicalize_numeric`` es **idempotente**: ``f(f(x)) == f(x)`` para todo texto, y su salida es
  además un punto fijo del normalizador histórico (``normalize_historic(f(x)) == f(x)``).
- Nunca se borran palabras que no formen parte de la expresión numérica reescrita. En particular, las
  negaciones (``no``, ``ni``, ``nunca``, ``nada``, ``nadie``, ``ningún…``, ``tampoco``, ``sin``) son
  intocables.
- No se aplica :func:`largesc_mimi_lab.phase2.number_words_to_int` a frases completas: ese ayudante
  suma cualquier secuencia de palabras numéricas (``dos y tres`` → 5) y sirve solo para ítems
  numéricos acotados. Aquí se reutiliza su **tabla de unidades léxicas** (``phase2._UNITS``) y se
  amplía con formas femeninas y variantes, pero el análisis sintáctico es propio y restrictivo.
- El WER puede superar 1 y no se recorta. Las dos normalizaciones producen recuentos de palabras
  distintos (p. ej. ``8 %`` → ``8`` en histórica y ``8 pct`` en numérica), así que sus denominadores
  no son comparables entre sí: se publican como dos estadísticas separadas.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable, Sequence

from .phase1 import normalize_text as _phase1_normalize_text
from .phase1 import wer_cer as _phase1_wer_cer
from .phase2 import _UNITS as _PHASE2_UNITS

__all__ = [
    "NORMALIZATIONS",
    "NUMERIC_CANON_ID",
    "canonicalize_numeric",
    "normalize",
    "normalize_historic",
    "normalized_variants",
    "rules_fingerprint",
    "wer_cer",
    "wer_cer_both",
]

NORMALIZATIONS: tuple[str, ...] = ("historic", "numeric")
NUMERIC_CANON_ID = "numeric-canon-v1"
DIGIT_RUN_MIN = 3  # longitud mínima de una secuencia de dígitos deletreada para unirse ("cuatro cinco seis" → 456)

# --------------------------------------------------------------------------- #
# Tablas léxicas
# --------------------------------------------------------------------------- #
#: Ampliación auditada de ``phase2._UNITS``: formas femeninas y variantes sin tilde que faltaban.
EXTRA_CARDINAL_WORDS: dict[str, int] = {
    "veintiuna": 21,
    "veintiúna": 21,
    "doscientas": 200,
    "trescientas": 300,
    "cuatrocientas": 400,
    "quinientas": 500,
    "seiscientas": 600,
    "setecientas": 700,
    "ochocientas": 800,
    "novecientas": 900,
}
CARDINAL_WORDS: dict[str, int] = {**_PHASE2_UNITS, **EXTRA_CARDINAL_WORDS}

#: Palabras que jamás se convierten solas: artículo/pronombre ``un``/``una``/``uno``.
AMBIGUOUS_ONE_WORDS: frozenset[str] = frozenset({"un", "una", "uno"})

#: Ordinales y fracciones: nunca se convierten (no están en ``CARDINAL_WORDS``; se listan para poder
#: probarlo explícitamente y para la tabla de decisiones).
ORDINAL_WORDS: frozenset[str] = frozenset(
    {
        "primer", "primero", "primera", "segundo", "segunda", "tercer", "tercero", "tercera",
        "cuarto", "cuarta", "quinto", "quinta", "sexto", "sexta", "séptimo", "septimo", "séptima",
        "octavo", "octava", "noveno", "novena", "décimo", "decimo", "décima", "undécimo",
        "duodécimo", "vigésimo", "trigésimo", "centésimo", "milésimo", "milésima", "último", "última",
    }
)

#: Negaciones protegidas (nunca se eliminan ni se reescriben).
NEGATION_WORDS: frozenset[str] = frozenset(
    {"no", "ni", "nunca", "jamás", "jamas", "nada", "nadie", "ningún", "ningun", "ninguno", "ninguna", "tampoco", "sin"}
)

_MILLION_WORDS: frozenset[str] = frozenset({"millón", "millon", "millones"})
_THOUSAND_WORD = "mil"

_UNITS_1_9: dict[str, int] = {w: v for w, v in CARDINAL_WORDS.items() if 1 <= v <= 9}
_SUB100: dict[str, int] = {w: v for w, v in CARDINAL_WORDS.items() if 0 <= v <= 29}
_TENS: dict[str, int] = {w: v for w, v in CARDINAL_WORDS.items() if v in (20, 30, 40, 50, 60, 70, 80, 90)}
_HUNDREDS: dict[str, int] = {w: v for w, v in CARDINAL_WORDS.items() if v >= 100 and v % 100 == 0}
#: Dígitos deletreables uno a uno; ``un``/``una`` quedan fuera a propósito (artículos).
_DIGIT_WORDS: dict[str, int] = {w: v for w, v in CARDINAL_WORDS.items() if 0 <= v <= 9 and w not in ("un", "una")}

#: Unidades: palabra → código canónico. Solo se aplican si el token anterior ya es un número.
UNIT_WORDS: dict[str, str] = {
    "kilogramo": "kg", "kilogramos": "kg", "kilo": "kg", "kilos": "kg", "kg": "kg",
    "gramo": "g", "gramos": "g", "gr": "g", "g": "g",
    "miligramo": "mg", "miligramos": "mg", "mg": "mg",
    "tonelada": "t", "toneladas": "t",
    "kilómetro": "km", "kilómetros": "km", "kilometro": "km", "kilometros": "km", "km": "km",
    "metro": "m", "metros": "m", "m": "m",
    "centímetro": "cm", "centímetros": "cm", "centimetro": "cm", "centimetros": "cm", "cm": "cm",
    "milímetro": "mm", "milímetros": "mm", "milimetro": "mm", "milimetros": "mm", "mm": "mm",
    "litro": "l", "litros": "l", "l": "l",
    "mililitro": "ml", "mililitros": "ml", "ml": "ml",
    "hora": "h", "horas": "h", "h": "h",
    "minuto": "min", "minutos": "min", "min": "min",
    "segundos": "s", "seg": "s",  # "segundo" en singular es ordinal ambiguo: no se convierte
    "kilobyte": "kb", "kilobytes": "kb", "kb": "kb",
    "megabyte": "mb", "megabytes": "mb", "mega": "mb", "megas": "mb", "mb": "mb",
    "gigabyte": "gb", "gigabytes": "gb", "giga": "gb", "gigas": "gb", "gb": "gb",
}

#: Monedas: palabra → código canónico. ``libras`` queda fuera (peso o divisa, ambiguo).
CURRENCY_WORDS: dict[str, str] = {
    "euro": "eur", "euros": "eur", "eur": "eur",
    "dólar": "usd", "dólares": "usd", "dolar": "usd", "dolares": "usd", "usd": "usd",
    "céntimo": "cent", "céntimos": "cent", "centimo": "cent", "centimos": "cent", "cent": "cent",
}

_CURRENCY_SYMBOLS: dict[str, str] = {"€": "eur", "$": "usd", "£": "gbp", "¥": "jpy"}

_PERCENT_TOKEN = "pct"
_DECIMAL_TOKEN = "punto"
_DECIMAL_SEPARATOR_WORDS: frozenset[str] = frozenset({"coma", "punto"})

#: Partes del día que fijan la lectura de 24 h de una hora reconstruida a partir de palabras.
_DAYPARTS: dict[str, str] = {"mañana": "am", "manana": "am", "madrugada": "am", "tarde": "pm", "noche": "night"}

_NUMBER_TOKEN_RE = re.compile(r"^\d+$")
#: Espacios finos/duros usados como separador de millares.
_THIN_SPACES = "    "


# --------------------------------------------------------------------------- #
# 1. Normalización histórica congelada
# --------------------------------------------------------------------------- #
def normalize_historic(text: str | None) -> str:
    """Normalización congelada de Fase 1/2A: envoltorio de ``phase1.normalize_text`` sin cambios."""
    return _phase1_normalize_text(text)


# --------------------------------------------------------------------------- #
# 2. Análisis sintáctico restrictivo de cardinales
# --------------------------------------------------------------------------- #
def _sub100(tokens: Sequence[str], i: int) -> tuple[int, int] | None:
    """``0``–``99``: decena (``y`` unidad)? | palabra única ``cero``–``veintinueve``."""
    if i >= len(tokens):
        return None
    token = tokens[i]
    if token in _TENS:
        value = _TENS[token]
        if i + 2 < len(tokens) and tokens[i + 1] == "y" and tokens[i + 2] in _UNITS_1_9:
            return value + _UNITS_1_9[tokens[i + 2]], i + 3
        return value, i + 1
    if token in _SUB100:
        return _SUB100[token], i + 1
    return None


def _sub1000(tokens: Sequence[str], i: int) -> tuple[int, int] | None:
    """``0``–``999``: centena? resto<100?. ``cien`` no admite resto (``cien uno`` no es número)."""
    if i >= len(tokens):
        return None
    token = tokens[i]
    if token in _HUNDREDS:
        base, j = _HUNDREDS[token], i + 1
        if token == "cien":
            return base, j
        rest = _sub100(tokens, j)
        if rest is not None:
            return base + rest[0], rest[1]
        return base, j
    return _sub100(tokens, i)


def _parse_cardinal(tokens: Sequence[str], i: int, *, allow_single_one: bool = False) -> tuple[int, int] | None:
    """Prefijo cardinal válido más largo desde ``i``: ``(valor, índice_siguiente)`` o ``None``.

    Gramática (no una suma libre): ``[sub1000] millón/millones`` ``[sub1000] mil`` ``[sub1000]``.
    Por eso ``dos y tres`` **no** es 5 y ``cinco cien`` **no** es 105: la ``y`` solo une decena+unidad
    y una centena no puede seguir a una unidad.
    """
    n, j, total, got = len(tokens), i, 0, False
    lead = _sub1000(tokens, j)
    lead_end = lead[1] if lead else j
    if lead_end < n and tokens[lead_end] in _MILLION_WORDS:
        total += (lead[0] if lead else 1) * 1_000_000
        j, got = lead_end + 1, True
    lead = _sub1000(tokens, j)
    lead_end = lead[1] if lead else j
    if lead_end < n and tokens[lead_end] == _THOUSAND_WORD:
        total += (lead[0] if lead else 1) * 1_000
        j, got = lead_end + 1, True
    elif lead is not None:
        total, j, got = total + lead[0], lead[1], True
        return _guard_single_one(tokens, i, total, j, allow_single_one)
    if got:
        rest = _sub1000(tokens, j)
        if rest is not None:
            total, j = total + rest[0], rest[1]
    if not got:
        return None
    return _guard_single_one(tokens, i, total, j, allow_single_one)


def _guard_single_one(tokens: Sequence[str], start: int, value: int, end: int, allow_single_one: bool = False) -> tuple[int, int] | None:
    """``un``/``una``/``uno`` a solas nunca se convierten (artículo o pronombre).

    Única excepción: parte entera de un decimal explícito (``uno coma cinco``), donde la lectura
    numérica es forzosa; la habilita el llamante con ``allow_single_one``.
    """
    if end - start == 1 and tokens[start] in AMBIGUOUS_ONE_WORDS and not allow_single_one:
        return None
    return value, end


# --------------------------------------------------------------------------- #
# 3. Pasada de símbolos (antes de que el normalizador histórico borre la puntuación)
# --------------------------------------------------------------------------- #
def _symbol_pass(text: str) -> str:
    out = unicodedata.normalize("NFC", text or "").lower()
    # Horas con dos puntos: 15:45 → 15h45 (H:MM:SS se deja al camino histórico).
    out = re.sub(r"\b(([01]?\d)|(2[0-3])):([0-5]\d)(?!\s*:\s*\d)", lambda m: f"{int(m.group(1))}h{m.group(4)}", out)
    # Porcentaje y grados.
    out = re.sub(r"[%‰]", f" {_PERCENT_TOKEN} ", out)
    out = re.sub(r"[°º]\s*c\b", " grados c ", out)
    out = re.sub(r"[°º]\s*f\b", " grados f ", out)
    out = re.sub(r"[°º]", " grados ", out)
    # Monedas: símbolo delante o detrás de la cifra, y símbolo suelto.
    symbols = "".join(re.escape(s) for s in _CURRENCY_SYMBOLS)
    out = re.sub(rf"([{symbols}])\s*(\d[\d.,\s]*\d|\d)", lambda m: f"{m.group(2)} {_CURRENCY_SYMBOLS[m.group(1)]} ", out)
    out = re.sub(rf"(\d)\s*([{symbols}])", lambda m: f"{m.group(1)} {_CURRENCY_SYMBOLS[m.group(2)]} ", out)
    out = re.sub(rf"[{symbols}]", lambda m: f" {_CURRENCY_SYMBOLS[m.group(0)]} ", out)
    # Separador de millares a la española (punto o espacio fino) y decimales (coma o punto).
    out = re.sub(rf"(?<=\d)[.{_THIN_SPACES}](?=\d{{3}}(?!\d))", "", out)
    out = re.sub(r"(?<=\d)[,.](?=\d)", f" {_DECIMAL_TOKEN} ", out)
    return out


# --------------------------------------------------------------------------- #
# 4. Pasadas sobre tokens
# --------------------------------------------------------------------------- #
def _percent_and_half_pass(tokens: Sequence[str]) -> list[str]:
    """``por ciento`` → ``pct`` (protege ``ciento``) y ``medio/media`` + unidad → ``0 punto 5 <unidad>``."""
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        token = tokens[i]
        if token == "por" and i + 1 < n and tokens[i + 1] in ("ciento", "cientos", "cien"):
            out.append(_PERCENT_TOKEN)
            i += 2
            continue
        if token == "porciento":
            out.append(_PERCENT_TOKEN)
            i += 1
            continue
        if token in ("medio", "media") and i + 1 < n and (tokens[i + 1] in UNIT_WORDS or tokens[i + 1] in CURRENCY_WORDS):
            unit = UNIT_WORDS.get(tokens[i + 1]) or CURRENCY_WORDS[tokens[i + 1]]
            out += ["0", _DECIMAL_TOKEN, "5", unit]
            i += 2
            continue
        out.append(token)
        i += 1
    return out


def _hour_value(tokens: Sequence[str], i: int) -> tuple[int, int] | None:
    if i >= len(tokens):
        return None
    token = tokens[i]
    if _NUMBER_TOKEN_RE.match(token) and 0 <= int(token) <= 24:
        return int(token), i + 1
    parsed = _sub100(tokens, i)
    if parsed is not None and 0 <= parsed[0] <= 24:
        return parsed
    return None


def _daypart_at(tokens: Sequence[str], i: int) -> tuple[str, int] | None:
    """``de la tarde`` / ``de la mañana`` / ``am`` / ``pm`` a partir de ``i``."""
    if i < len(tokens) and tokens[i] in ("am", "pm"):
        return ("am" if tokens[i] == "am" else "pm"), i + 1
    if i + 2 < len(tokens) and tokens[i] == "de" and tokens[i + 1] in ("la", "el") and tokens[i + 2] in _DAYPARTS:
        return _DAYPARTS[tokens[i + 2]], i + 3
    return None


def _time_pass(tokens: Sequence[str]) -> list[str]:
    """``las tres y media`` → ``las 3h30``; ``las tres de la tarde`` → ``las 15h00``.

    Exige contexto explícito de hora: artículo ``la``/``las`` inmediatamente antes, o parte del día /
    ``am``/``pm`` inmediatamente después. Exige además una expresión de minutos, ``en punto`` o parte
    del día; ``las tres condiciones`` nunca se convierte en hora.
    """
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        parsed = _hour_value(tokens, i)
        if parsed is None:
            out.append(tokens[i])
            i += 1
            continue
        hour, j = parsed
        has_article = bool(out) and out[-1] in ("la", "las")
        minute: int | None = None
        if j + 1 < n and tokens[j] == "en" and tokens[j + 1] == "punto":
            minute, j = 0, j + 2
        elif j < n and tokens[j] == "y":
            if j + 1 < n and tokens[j + 1] == "media":
                minute, j = 30, j + 2
            elif j + 1 < n and tokens[j + 1] == "cuarto":
                minute, j = 15, j + 2
            else:
                extra = _sub100(tokens, j + 1)
                if extra is not None and 1 <= extra[0] <= 59:
                    minute, j = extra[0], extra[1]
        elif j < n and tokens[j] == "menos":
            if j + 1 < n and tokens[j + 1] == "cuarto":
                minute, j = -15, j + 2
            else:
                extra = _sub100(tokens, j + 1)
                if extra is not None and 1 <= extra[0] <= 59:
                    minute, j = -extra[0], extra[1]
        daypart = _daypart_at(tokens, j)
        if minute is None and daypart is not None:
            minute = 0
        if minute is None or not (has_article or daypart is not None):
            out.append(tokens[i])
            i += 1
            continue
        if minute < 0:
            hour = ((hour - 1) % 12) or 12
            minute = 60 + minute
        if daypart is not None:
            kind = daypart[0]
            if kind == "pm" and 1 <= hour <= 11:
                hour += 12
            elif kind == "night":
                if 6 <= hour <= 11:
                    hour += 12
                elif hour == 12:
                    hour = 0
        out.append(f"{hour}h{minute:02d}")
        i = j
    return out


def _digit_run_pass(tokens: Sequence[str]) -> list[str]:
    """Secuencias deletreadas de ``DIGIT_RUN_MIN`` dígitos o más: ``cuatro cinco seis`` → ``456``.

    Tras un separador decimal la parte fraccionaria se lee siempre dígito a dígito, así que ahí basta
    con una palabra (``tres coma uno cuatro`` → ``3 punto 14``).
    """
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        j = i
        while j < n and tokens[j] in _DIGIT_WORDS:
            j += 1
        if j < n and (tokens[j] == _THOUSAND_WORD or tokens[j] in _MILLION_WORDS):
            j -= 1  # la última palabra pertenece a un cardinal con escala ("… dos mil")
        minimum = 1 if out and out[-1] in _DECIMAL_SEPARATOR_WORDS else DIGIT_RUN_MIN
        if j - i >= minimum:
            out.append("".join(str(_DIGIT_WORDS[t]) for t in tokens[i:j]))
            i = j
            continue
        out.append(tokens[i])
        i += 1
    return out


def _cardinal_pass(tokens: Sequence[str]) -> list[str]:
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        decimal_ahead = i + 2 < n and tokens[i + 1] in _DECIMAL_SEPARATOR_WORDS and (tokens[i + 2] in CARDINAL_WORDS or _NUMBER_TOKEN_RE.match(tokens[i + 2]) is not None)
        parsed = _parse_cardinal(tokens, i, allow_single_one=decimal_ahead)
        if parsed is None:
            out.append(tokens[i])
            i += 1
            continue
        value, j = parsed
        out.append(str(value))
        i = j
    return out


def _decimal_pass(tokens: Sequence[str]) -> list[str]:
    """``3 coma 5`` → ``3 punto 5``; los dígitos de la parte fraccionaria se concatenan."""
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        if (
            i + 2 < n
            and _NUMBER_TOKEN_RE.match(tokens[i])
            and tokens[i + 1] in _DECIMAL_SEPARATOR_WORDS
            and _NUMBER_TOKEN_RE.match(tokens[i + 2])
        ):
            j = i + 3
            fraction = tokens[i + 2]
            while j < n and _NUMBER_TOKEN_RE.match(tokens[j]) and len(tokens[j]) == 1:
                fraction += tokens[j]
                j += 1
            out += [tokens[i], _DECIMAL_TOKEN, fraction]
            i = j
            continue
        out.append(tokens[i])
        i += 1
    return out


def _unit_pass(tokens: Sequence[str]) -> list[str]:
    """Unidades y monedas inmediatamente después de un número → código canónico."""
    out: list[str] = []
    for token in tokens:
        previous_is_number = bool(out) and bool(_NUMBER_TOKEN_RE.match(out[-1]))
        if previous_is_number and token in UNIT_WORDS:
            out.append(UNIT_WORDS[token])
            continue
        if previous_is_number and token in CURRENCY_WORDS:
            out.append(CURRENCY_WORDS[token])
            continue
        out.append(token)
    return out


# --------------------------------------------------------------------------- #
# 5. Canonicalización numérica
# --------------------------------------------------------------------------- #
def canonicalize_numeric(text: str | None) -> str:
    """Normalización histórica **más** canonicalización numérica congelada (``numeric-canon-v1``).

    Acepta texto bruto o ya normalizado históricamente: la pasada de símbolos es un no-operación
    sobre texto sin puntuación, de modo que ``canonicalize_numeric(normalize_historic(x))`` difiere de
    ``canonicalize_numeric(x)`` únicamente en la información que el normalizador histórico ya había
    destruido (``%``, ``€``, comas decimales, ``:`` de las horas).

    Orden de pasadas (fijo): símbolos → normalización histórica → ``por ciento``/``medio`` → horas →
    secuencias deletreadas → cardinales → decimales → unidades y monedas.
    """
    tokens = normalize_historic(_symbol_pass(text)).split()
    for stage in (_percent_and_half_pass, _time_pass, _digit_run_pass, _cardinal_pass, _decimal_pass, _unit_pass):
        tokens = stage(tokens)
    return normalize_historic(" ".join(tokens))


def normalize(text: str | None, mode: str = "historic") -> str:
    """Despacho por identificador de normalización (``historic`` | ``numeric``)."""
    if mode == "historic":
        return normalize_historic(text)
    if mode == "numeric":
        return canonicalize_numeric(text)
    raise ValueError(f"Normalización desconocida: {mode!r}; use una de {NORMALIZATIONS}")


def normalized_variants(text: str | None) -> dict[str, str]:
    """``{'raw', 'historic', 'numeric'}``: el texto bruto se conserva siempre (plan §8)."""
    return {"raw": text or "", "historic": normalize_historic(text), "numeric": canonicalize_numeric(text)}


# --------------------------------------------------------------------------- #
# 6. WER/CER en ambas normalizaciones
# --------------------------------------------------------------------------- #
def wer_cer(reference: str | None, hypothesis: str | None, *, mode: str = "historic") -> dict[str, Any]:
    """``phase1.wer_cer`` sobre texto ya normalizado con ``mode``. No recorta el WER a 1."""
    result = _phase1_wer_cer(normalize(reference, mode), normalize(hypothesis, mode))
    result["normalization"] = mode
    return result


def wer_cer_both(reference: str | None, hypothesis: str | None) -> dict[str, dict[str, Any]]:
    return {mode: wer_cer(reference, hypothesis, mode=mode) for mode in NORMALIZATIONS}


# --------------------------------------------------------------------------- #
# 7. Huella de las reglas (para congelarlas en verification.json)
# --------------------------------------------------------------------------- #
def rules_fingerprint() -> dict[str, Any]:
    payload = {
        "id": NUMERIC_CANON_ID,
        "digit_run_min": DIGIT_RUN_MIN,
        "cardinal_words": dict(sorted(CARDINAL_WORDS.items())),
        "extra_cardinal_words": dict(sorted(EXTRA_CARDINAL_WORDS.items())),
        "ambiguous_one_words": sorted(AMBIGUOUS_ONE_WORDS),
        "unit_words": dict(sorted(UNIT_WORDS.items())),
        "currency_words": dict(sorted(CURRENCY_WORDS.items())),
        "currency_symbols": dict(sorted(_CURRENCY_SYMBOLS.items())),
        "dayparts": dict(sorted(_DAYPARTS.items())),
        "percent_token": _PERCENT_TOKEN,
        "decimal_token": _DECIMAL_TOKEN,
        "stages": ["symbols", "historic", "percent_half", "time", "digit_runs", "cardinals", "decimals", "units"],
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {"id": NUMERIC_CANON_ID, "sha256": hashlib.sha256(blob).hexdigest(), "rules": payload}


def canonicalize_many(texts: Iterable[str | None], *, mode: str = "numeric") -> list[str]:
    return [normalize(t, mode) for t in texts]
