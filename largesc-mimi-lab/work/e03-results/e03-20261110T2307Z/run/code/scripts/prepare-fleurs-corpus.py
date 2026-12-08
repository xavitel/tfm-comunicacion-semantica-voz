"""Download a small reproducible FLEURS Spanish slice when network is available."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("corpus/fleurs-es"))
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Instala datasets para descargar FLEURS: python -m pip install datasets") from exc
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_dataset("google/fleurs", "es_419", split="validation", streaming=True, trust_remote_code=False)
    cases = []
    for index, row in enumerate(rows):
        if index >= args.count:
            break
        audio = row["audio"]
        path = args.output / f"fleurs-es-{index:03d}.wav"
        sf.write(path, np.asarray(audio["array"], dtype=np.float32), int(audio["sampling_rate"]))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cases.append({"slug": path.stem, "path": str(path.resolve()), "source": "Google FLEURS es_419 validation", "license": "CC-BY-4.0", "speaker": None, "duration_seconds": len(audio["array"]) / audio["sampling_rate"], "language": "es", "content_kind": "speech", "transcript": row.get("transcription"), "reference_status": "human_verified", "sha256": digest})
    manifest = args.output.parent / "fleurs-manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest written: {manifest}")


if __name__ == "__main__":
    main()
