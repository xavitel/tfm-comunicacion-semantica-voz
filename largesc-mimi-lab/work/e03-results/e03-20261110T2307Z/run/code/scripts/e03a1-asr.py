"""E03 · Transcripción con el segundo receptor inglés (sin red, entorno ``venv-w2v`` del anexo 01 de E01).

Envoltorio de ``scripts/e01a1-asr.py`` sin cambios (adaptador ``hf-wav2vec2-ctc-greedy``, bucle reanudable en pasadas
completas, esquema de salida e informe): lo carga con importlib y sustituye en esa copia el módulo ``e01a1`` por un
espacio de nombres con las mismas funciones y el receptor de ``e03a1.RECEIVER``. El adaptador vuelve a comprobar la
revisión y el tamaño y SHA-256 de los ficheros fijados antes de cargar el modelo y se niega si no coinciden. Después marca
el informe como ``e03a1-asr`` y le añade el bloque ``e03_wrapper``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("e03a1_fetch_model", ROOT / "scripts" / "e03a1-fetch-model.py")
_fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fetch)  # type: ignore[union-attr]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    mod = _fetch.load_wrapped("e01a1-asr")
    code = mod.main(argv)
    args = mod.build_parser().parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    output = Path(args.output) if Path(args.output).is_absolute() else run_dir / args.output
    _fetch.annotate(output.with_suffix(".report.json"), "e03a1-asr", "e01a1-asr")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
