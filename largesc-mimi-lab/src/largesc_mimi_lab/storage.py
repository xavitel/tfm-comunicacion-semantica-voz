from __future__ import annotations

import json
import shutil
from pathlib import Path

from .types import MimiTestResult


def save_with_consent(result: MimiTestResult, library_dir: Path) -> Path:
    """Archive a completed run only after the user explicitly requests it."""
    source_dir = Path(result.input_path).parent
    destination = library_dir / result.run_id
    if destination.exists():
        raise FileExistsError("Ya existe una prueba con este identificador.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dir, destination)
    result.saved_with_consent = True
    (destination / "result.json").write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return destination

