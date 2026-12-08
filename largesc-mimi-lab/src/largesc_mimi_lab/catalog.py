from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LibraryCase:
    slug: str
    title: str
    source_filename: str
    prepared: bool = False
    observation: str = "Pendiente de ejecutar con MIMI."


VOICEEXP_CASES = (
    LibraryCase("jorge1", "Jorge · caso validado", "jorge1.ogg", True, "Buena conservación de energía e identidad ECAPA."),
    LibraryCase("luis1", "Luis · caso validado", "luis1.ogg", True, "Caso breve con top-1 ECAPA correcto."),
    LibraryCase("sara1", "Sara · caso validado", "sara1.ogg", True, "Caso largo; útil para observar textura e inteligibilidad."),
    LibraryCase("javier-prueba", "Javier · caso validado", "Grabación (2).m4a", True, "Contenido conservado; es el caso con mayor cambio de envolvente."),
    LibraryCase("grabacion-3", "Grabación (3)", "Grabación (3).m4a"),
    LibraryCase("grabacion-4", "Grabación (4)", "Grabación (4).ogg"),
    LibraryCase("grabacion-4-texto", "Grabación (4) · texto", "Grabación (4) gilipollas.m4a"),
    LibraryCase("grabacion-7", "Grabación (7)", "Grabación (7) en.m4a"),
    LibraryCase("grabacion-8", "Grabación (8)", "Grabación (8nana).m4a"),
    LibraryCase("luis2", "Luis · segunda toma", "luis2.ogg"),
    LibraryCase("sara2", "Sara · segunda toma", "sara2.ogg"),
)


def local_case_path(case: LibraryCase, voiceexp_data_dir: Path) -> Path:
    return voiceexp_data_dir / case.source_filename

