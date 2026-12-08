"""E01 · Máscaras de pérdida (local o VM, sin GPU). Protocolo ``work/e01-prep/protocol.json``.

Mismo generador y parámetros que 2B-Lite (``phase2b.plan_masks``: IID 5/10 %, Gilbert simple 5/10 % con ráfaga media de
2 slots, un stream por franja y el del tier 1 común con Opus), con las **semillas nuevas** del protocolo. Necesita los
``mimi_codes8.npy`` de ``phase1-generate-variants.py`` solo para el número de frames; se ejecuta antes de cualquier
decodificación con pérdidas. Escribe ``<run>/lossy/plan/masks.jsonl`` y ``plan.json``, que es donde los esperan
``phase2b-generate-lossy.py`` (``--masks``) y ``phase2c-generate.py`` (``--phase2b-run <run>/lossy``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="raíz del run E01 (corpus/ y variants/)")
    parser.add_argument("--protocol", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run = Path(args.run_dir).resolve()
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    if not str(protocol.get("status", "")).startswith("FROZEN") or tuple(protocol["losses"]["seeds"]) != e01.MASK_SEEDS:
        raise SystemExit("protocolo no congelado o semillas distintas de las del código")
    out = run / "lossy" / "plan"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "masks.jsonl").exists():
        raise SystemExit("masks.jsonl ya existe: las máscaras se generan una sola vez")
    manifest = sorted((r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"), key=lambda r: r["sample_id"])
    rows: list[dict[str, Any]] = []
    realized: dict[str, list[float]] = defaultdict(list)
    bursts: dict[str, list[int]] = defaultdict(list)
    for row in manifest:
        codes = np.load(run / "variants" / row["sample_id"] / "mimi_codes8.npy")
        n_frames = int(codes.shape[1])
        for condition in ("clean",) + e01.CONDITIONS:
            for seed in ((e01.MASK_SEEDS[0],) if condition == "clean" else e01.MASK_SEEDS):
                plan = pb.plan_masks(row["sample_id"], n_frames, condition, seed)
                plan["dataset"] = row["dataset"]
                plan["duration_seconds"] = row["duration_seconds"]
                rows.append(plan)
                if condition != "clean":
                    realized[condition].append(plan["realized_loss"]["1"])
                    bursts[condition] += pb.burst_lengths(plan["tier_lost_slots"]["1"])
    p1.write_jsonl(out / "masks.jsonl", rows)
    summary = {
        "kind": "e01-plan",
        "protocol_id": e01.PROTOCOL_ID,
        "protocol_sha256": p1.sha256_file(Path(args.protocol)),
        "created_utc": p1.utc_now_iso(),
        "n_samples": len(manifest),
        "seeds": list(e01.MASK_SEEDS),
        "conditions": {c: pb.LOSS_CONDITIONS[c] for c in ("clean",) + e01.CONDITIONS},
        "realizations": len(rows),
        "realized_loss_base_by_condition": {c: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for c, v in realized.items()},
        "burst_length_base_by_condition": {c: {"mean": float(np.mean(v)) if v else None, "max": int(np.max(v)) if v else None} for c, v in bursts.items()},
        "mask_streams": {str(t): s for t, s in pb.MASK_STREAMS.items()},
        "masks_sha256": p1.sha256_file(out / "masks.jsonl"),
    }
    p1.write_json(out / "plan.json", summary)
    print(json.dumps({k: summary[k] for k in ("n_samples", "realizations", "realized_loss_base_by_condition", "masks_sha256")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
