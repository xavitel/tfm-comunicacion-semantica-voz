"""E03 · Descarga (con red, una sola vez) y verificación del segundo receptor inglés en la revisión fijada.

Envoltorio de ``scripts/e01a1-fetch-model.py`` sin cambios: lo carga con importlib y sustituye en esa copia el módulo
``e01a1`` por un espacio de nombres con las mismas funciones y el receptor de ``e03a1.RECEIVER`` (repositorio, revisión,
lista cerrada de cinco ficheros con tamaño y SHA-256, sin ``language_model/`` ni ``alphabet.json``). Después marca el
informe como ``e03a1-fetch-model`` y le añade el bloque ``e03_wrapper``. Sale con 1 si algo no coincide.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01a1, e03, e03a1  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

RECEIVER_ID = f"{e03.PROTOCOL_ID}-receiver2"


def receiver_namespace() -> types.SimpleNamespace:
    """``e01a1`` con el receptor de E03: mismas funciones, otro ``RECEIVER`` y otro identificador."""
    return types.SimpleNamespace(**{**{k: v for k, v in vars(e01a1).items() if not k.startswith("__")}, "RECEIVER": e03a1.RECEIVER, "AMENDMENT_ID": RECEIVER_ID})


def load_wrapped(name: str) -> Any:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_") + "_e03", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    mod.e01a1 = receiver_namespace()
    return mod


def annotate(report_path: Path, kind: str, wrapped: str) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["kind"] = kind
    report["e03_wrapper"] = {"protocol_id": e03.PROTOCOL_ID, "receiver_id": RECEIVER_ID, "wrapped_script": f"scripts/{wrapped}.py", "wrapped_sha256": p1.sha256_file(ROOT / "scripts" / f"{wrapped}.py"), "repo_id": e03a1.RECEIVER["repo_id"], "revision": e03a1.RECEIVER["revision"]}
    p1.write_json(report_path, report)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    mod = load_wrapped("e01a1-fetch-model")
    code = mod.main(argv)
    annotate(Path(mod.build_parser().parse_args(argv).report), "e03a1-fetch-model", "e01a1-fetch-model")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
