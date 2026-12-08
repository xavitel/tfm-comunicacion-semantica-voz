from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from .catalog import VOICEEXP_CASES, local_case_path
from .types import ContentKind, CorpusCase, ReferenceStatus


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_voiceexp_manifest(data_dir: Path) -> list[CorpusCase]:
    cases: list[CorpusCase] = []
    for case in VOICEEXP_CASES:
        path = local_case_path(case, data_dir)
        if not path.exists():
            continue
        kind = ContentKind.VOCALIZATION if case.slug == "grabacion-8" else ContentKind.SPEECH
        cases.append(CorpusCase(case.slug, str(path), "VoiceExp", "private-user-data", None, None, "es", kind, None, ReferenceStatus.ASR_ONLY, sha256_file(path)))
    return cases


def write_manifest(cases: Iterable[CorpusCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "cases": [case.__dict__ | {"content_kind": case.content_kind.value, "reference_status": case.reference_status.value} for case in cases]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_manifest(path: Path) -> list[CorpusCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Versión de manifiesto no soportada.")
    return [CorpusCase(**{**item, "content_kind": ContentKind(item.get("content_kind", "unknown")), "reference_status": ReferenceStatus(item.get("reference_status", "none"))}) for item in payload.get("cases", [])]
