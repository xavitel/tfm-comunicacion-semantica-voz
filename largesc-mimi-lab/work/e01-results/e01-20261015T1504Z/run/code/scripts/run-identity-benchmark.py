"""Create a no-audio dry-run report for the identity benchmark gates.

This command intentionally does not download models, start a VM, invoke either
voice-conversion engine, or read private audio. It records why a reproducible
Seed-VC/MeanVC2 comparison is or is not currently executable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab.meanvc2 import MEANVC2_FEATURE_FLAG, check_meanvc2_health, meanvc2_feature_enabled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "identity-engine-benchmark-dry-run.json")
    args = parser.parse_args()
    model_root = Path(os.getenv("LARGESC_MEANVC2_MODEL_DIR", "/opt/largesc-web/models/meanvc2"))
    python = Path(os.getenv("LARGESC_MEANVC2_PYTHON", "/opt/largesc-web/meanvc2-venv/bin/python"))
    health = check_meanvc2_health(model_root, python)
    report = {
        "protocol": "identity-engine-v1",
        "mode": "dry-run-no-audio",
        "status": "ready" if health.ready else "blocked",
        "feature_flag": MEANVC2_FEATURE_FLAG,
        "feature_flag_enabled": meanvc2_feature_enabled(),
        "meanvc2_health": {
            "ready": health.ready,
            "reason": health.reason,
            "github_revision": health.github_revision,
            "model_revision": health.model_revision,
            "artifact_status": health.artifact_status,
        },
        "arms": ["original", "seedvc-v2", "meanvc2"],
        "audio_used": False,
        "gpu_used": False,
        "vm_started": False,
        "next_step": "Run the synthetic 1.5 s smoke only after the MeanVC2 provenance gate is approved and green.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
