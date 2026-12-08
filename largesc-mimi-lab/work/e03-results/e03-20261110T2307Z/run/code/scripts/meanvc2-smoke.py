"""Safe MeanVC2 smoke test: synthetic audio only, offline, no CPU fallback."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab.audio import write_wav
from largesc_mimi_lab.meanvc2 import check_meanvc2_health, run_meanvc2_variant


def synthetic_tone(frequency: float, duration: float = 1.5, sample_rate: int = 24_000) -> np.ndarray:
    frames = np.arange(round(duration * sample_rate), dtype=np.float32)
    return (0.08 * np.sin(2 * np.pi * frequency * frames / sample_rate)).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--python", dest="python_executable", required=True)
    parser.add_argument("--execute", action="store_true", help="Only runs after an all-green health check.")
    args = parser.parse_args()
    health = check_meanvc2_health(Path(args.model_root), args.python_executable)
    report = {
        "kind": "meanvc2-synthetic-smoke",
        "source": "synthetic 220 Hz sine, 1.5 s, mono 24 kHz",
        "target": "synthetic 330 Hz sine, 1.5 s, local temporary WAV",
        "health_ready": health.ready,
        "health_reason": health.reason,
        "execute_requested": args.execute,
    }
    if not health.ready:
        report["status"] = "blocked_preflight"
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 3
    if not args.execute:
        report["status"] = "ready_not_executed"
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    with tempfile.TemporaryDirectory(prefix="voiceexp-meanvc2-smoke-") as temporary:
        run_dir = Path(temporary)
        target = run_dir / "target.wav"
        write_wav(target, synthetic_tone(330), 24_000)
        result = run_meanvc2_variant(
            synthetic_tone(220),
            run_dir / "output",
            model_root=Path(args.model_root),
            target_reference=target,
            python_executable=args.python_executable,
            seed=42,
        )
        report.update({"status": "passed", "rtf": result.rtf, "output_sample_rate": result.sample_rate})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
