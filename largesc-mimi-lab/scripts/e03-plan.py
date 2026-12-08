"""E03 · Máscaras de pérdida (local o VM, sin GPU). Protocolo ``work/e03-prep/protocol.json``.

Envoltorio de E03 para ``scripts/e01-plan.py``, que valida las semillas de E01 (101–103) contra su protocolo y no admite
otras por argumento. Mismo generador y parámetros (``phase2b.plan_masks``: IID 5/10 %, Gilbert simple 5/10 % con ráfaga
media de 2 slots, un stream por franja y el del tier 1 común con Opus), con las semillas de E03 (201–203). Se ejecuta una
sola vez, antes de cualquier decodificación con pérdidas, y escribe ``<run>/lossy/plan/masks.jsonl`` y ``plan.json``, donde
los esperan ``phase2b-generate-lossy.py`` (``--masks``) y ``phase2c-generate.py`` (``--phase2b-run <run>/lossy``).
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

from largesc_mimi_lab import e03  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="raíz del run E03 (corpus/ y variants/)")
    parser.add_argument("--protocol", required=True)
    args = parser.parse_args(argv)
    run = Path(args.run_dir).resolve()
    protocol_path = Path(args.protocol)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = p1.sha256_file(protocol_path)
    sums = e03.parse_sums((protocol_path.parent / "SHA256SUMS").read_text(encoding="utf-8")) if (protocol_path.parent / "SHA256SUMS").is_file() else {}
    if not str(protocol.get("status", "")).startswith("FROZEN") or sums.get("protocol.json") != protocol_sha or protocol.get("protocol_id") != e03.PROTOCOL_ID:
        raise SystemExit("protocolo E03 no congelado o distinto de su SHA256SUMS")
    if tuple(protocol["losses"]["seeds"]) != e03.MASK_SEEDS or tuple(protocol["losses"]["conditions"]) != e03.CONDITIONS:
        raise SystemExit("semillas o condiciones del protocolo distintas de las del código")
    out = run / "lossy" / "plan"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "masks.jsonl").exists():
        raise SystemExit("masks.jsonl ya existe: las máscaras se generan una sola vez")
    manifest = sorted((r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"), key=lambda r: r["sample_id"])
    rows: list[dict[str, Any]] = []
    realized: dict[str, list[float]] = defaultdict(list)
    bursts: dict[str, list[int]] = defaultdict(list)
    for row in manifest:
        n_frames = int(np.load(run / "variants" / row["sample_id"] / "mimi_codes8.npy").shape[1])
        for condition in ("clean",) + e03.CONDITIONS:
            for seed in ((e03.MASK_SEEDS[0],) if condition == "clean" else e03.MASK_SEEDS):
                plan = pb.plan_masks(row["sample_id"], n_frames, condition, seed)
                plan["dataset"] = row["dataset"]
                plan["duration_seconds"] = row["duration_seconds"]
                rows.append(plan)
                if condition != "clean":
                    realized[condition].append(plan["realized_loss"]["1"])
                    bursts[condition] += pb.burst_lengths(plan["tier_lost_slots"]["1"])
    p1.write_jsonl(out / "masks.jsonl", rows)
    summary = {
        "kind": "e03-plan",
        "protocol_id": e03.PROTOCOL_ID,
        "protocol_sha256": protocol_sha,
        "created_utc": p1.utc_now_iso(),
        "n_samples": len(manifest),
        "seeds": list(e03.MASK_SEEDS),
        "conditions": {c: pb.LOSS_CONDITIONS[c] for c in ("clean",) + e03.CONDITIONS},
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
