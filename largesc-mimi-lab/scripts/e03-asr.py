"""E03 · ASR con Whisper large-v3-turbo: ``scripts/phase1-asr.py`` sin cambios salvo el idioma.

``phase1-asr.py`` fija ``ASR_CONFIG["language"] = "es"``. Este envoltorio lo carga con importlib, comprueba que su
configuración es exactamente la registrada en el protocolo de E03 (salvo el idioma), sustituye solo ``language`` en la
copia cargada y llama a su ``main``. Todo lo demás (beam 5, temperatura 0, sin VAD, pasadas completas, reanudación,
informe de entorno y modelo) es el código de fase 1. El idioma se elige por argumento y solo admite ``en`` (run inglés)
o ``es`` (paso condicional de capas en limpio sobre los WAV de E01).

Después, añade al ``<salida>.report.json`` de fase 1 el bloque ``e03_wrapper`` (script envuelto y su SHA-256,
configuración efectiva) y cambia ``kind`` a ``e03-asr``, de modo que el informe no diga «es» si el idioma es «en».
Comprueba además que la configuración registrada por fase 1 en el informe lleva el idioma pedido.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e03  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

WRAPPED = ROOT / "scripts" / "phase1-asr.py"
LANGUAGES = (e03.LANGUAGE, e03.ES_CLEAN_LANGUAGE)
# Configuración de phase1-asr.py que se espera encontrar (la de E01); solo se sustituye ``language``
EXPECTED_BASE: dict[str, Any] = {"language": "es", "beam_size": 5, "temperature": 0.0, "condition_on_previous_text": False, "vad_filter": False, "without_timestamps": False, "word_timestamps": False, "best_of": 5, "patience": 1.0, "length_penalty": 1.0}


def load_wrapped(language: str) -> Any:
    if language not in LANGUAGES:
        raise SystemExit(f"idioma no admitido: {language} (solo {LANGUAGES})")
    spec = importlib.util.spec_from_file_location("phase1_asr_e03", WRAPPED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    base = {k: mod.ASR_CONFIG.get(k) for k in EXPECTED_BASE}
    if base != EXPECTED_BASE:
        raise SystemExit(f"phase1-asr.py no tiene la configuración esperada: {base}")
    mod.ASR_CONFIG["language"] = language
    return mod


def split_args(argv: list[str]) -> tuple[str, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False)
    parser.add_argument("--language", required=True, choices=LANGUAGES)
    known, rest = parser.parse_known_args(argv)
    return known.language, rest


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    language, rest = split_args(argv)
    mod = load_wrapped(language)
    effective = dict(mod.ASR_CONFIG)
    code = mod.main(rest)
    parsed = mod.build_parser().parse_args(rest)
    run_dir = Path(parsed.run_dir).resolve()
    output = Path(parsed.output) if Path(parsed.output).is_absolute() else run_dir / parsed.output
    report_path = output.with_suffix(".report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    recorded = report.get("config", {}).get("language")
    report["kind"] = "e03-asr"
    report["e03_wrapper"] = {"protocol_id": e03.PROTOCOL_ID, "script": "scripts/e03-asr.py", "wrapped_script": "scripts/phase1-asr.py", "wrapped_sha256": p1.sha256_file(WRAPPED), "language": language, "effective_asr_config": effective, "recorded_language_matches": recorded == language}
    p1.write_json(report_path, report)
    if recorded != language:
        print(json.dumps({"error": f"el informe de fase 1 registra language={recorded}, se pidió {language}"}, ensure_ascii=False))
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
