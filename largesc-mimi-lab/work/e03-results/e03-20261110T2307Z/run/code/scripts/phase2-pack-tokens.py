"""Fase 2A · Serializa tokens MIMI (``mimi_codes8.npy``) con el contenedor ``MIMI-LAYERED-v1`` y audita bytes.

Para cada archivo de tokens: mensajes incrementales K=2→4→8 y política fija K∈{2,4,8}; comprueba el round-trip
exacto de índices y escribe una tabla de contabilidad (bits brutos de tokens, bytes de payload, cabeceras, feedback,
bitrate efectivo). Opcionalmente guarda los mensajes binarios (``.mlv1``) para inspección.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2 as p2  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--codes", nargs="+", required=True, help="Rutas a mimi_codes8.npy (o directorios variants/<id>/)")
    parser.add_argument("--duration-from-manifest", default=None, help="corpus_manifest.jsonl para tomar duration_seconds por sample_id (por defecto n_frames/12,5)")
    parser.add_argument("--out", required=True, help="JSON de salida")
    parser.add_argument("--write-messages", default=None, help="Directorio donde guardar los mensajes .mlv1 y feedbacks .mlf1")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    durations: dict[str, float] = {}
    if args.duration_from_manifest:
        durations = {r["sample_id"]: float(r["duration_seconds"]) for r in p1.read_jsonl(args.duration_from_manifest)}
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(args.codes):
        path = Path(raw)
        if path.is_dir():
            path = path / "mimi_codes8.npy"
        codes = np.load(path)
        sample_id = path.parent.name
        duration = durations.get(sample_id, codes.shape[1] / p2.MIMI_FRAME_RATE if hasattr(p2, "MIMI_FRAME_RATE") else codes.shape[1] / 12.5)
        entry: dict[str, Any] = {"sample_id": sample_id, "codes_file": str(path), "codes_sha256": p1.sha256_file(path), "shape": list(codes.shape), "dtype": str(codes.dtype), "duration_seconds": duration, "incremental": {}, "fixed": {}}
        for k in p2.STAGE_ORDER:
            messages, feedbacks, acc = p2.transmit_incremental(codes, k, segment_id=index, duration_seconds=duration)
            entry["incremental"][str(k)] = {**acc.to_dict(), "message_bytes": [len(m) for m in messages], "message_sha256": [p2.sha256_bytes(m) for m in messages]}
            entry["fixed"][str(k)] = p2.transmit_fixed(codes, k, segment_id=index, duration_seconds=duration).to_dict()
            if args.write_messages:
                target = Path(args.write_messages) / sample_id
                target.mkdir(parents=True, exist_ok=True)
                for i, m in enumerate(messages):
                    (target / f"k{k}-msg{i + 1}.mlv1").write_bytes(m)
                for i, f in enumerate(feedbacks):
                    (target / f"k{k}-fb{i + 1}.mlf1").write_bytes(f)
        rows.append(entry)
    payload = {"kind": "phase2a-token-packing", "spec": p2.CONTAINER_SPEC_DOC, "header_bytes": p2.HEADER_BYTES, "feedback_bytes": p2.FEEDBACK_BYTES, "rows": rows}
    p1.write_json(args.out, payload)
    print(json.dumps({"files": len(rows), "example": rows[0]["incremental"]["8"] if rows else None}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
