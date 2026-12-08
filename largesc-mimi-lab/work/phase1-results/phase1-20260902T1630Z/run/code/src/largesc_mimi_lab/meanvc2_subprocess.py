"""Seeded, offline subprocess bridge for the approved MeanVC2 lab runner."""

from __future__ import annotations

import argparse
import random
import runpy
import sys
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meanvc-root", required=True)
    parser.add_argument("--source-wav", required=True)
    parser.add_argument("--target-wav", required=True)
    parser.add_argument("--output-wav", required=True)
    parser.add_argument("--model", choices=("120ms", "40ms"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--device", choices=("cuda:0",), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise RuntimeError("El entorno MeanVC2 no tiene numpy/torch aislados instalados.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible; se rechaza cualquier fallback a CPU.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(0)

    root = Path(args.meanvc_root).resolve()
    if os.getenv("LARGESC_ENABLE_MEANVC2_LAB_ECAPA", "0").strip().casefold() not in {"1", "true", "yes", "on"}:
        raise RuntimeError("El runner ECAPA sólo está habilitado para el perfil de laboratorio aprobado.")
    runner = root / "evidence" / "meanvc2_ecapa_e2e_smoke.py"
    helper = root / "evidence" / "ecapa_vm_smoke.py"
    speaker = root / "runtime" / "src" / "speaker.py"
    config = root / "external" / "microsoft-wavlm-large" / "wavlm_large_cfg.json"
    checkpoint = root / "external" / "aslp-ecapa" / "wavlm_large_finetune.pth"
    if not all(path.is_file() for path in (runner, helper, speaker, config, checkpoint)):
        raise RuntimeError("Faltan los artefactos o runners aislados del perfil MeanVC2 ECAPA.")
    sys.argv = [
        str(runner),
        "--root", str(root),
        "--checkpoint", str(checkpoint),
        "--config", str(config),
        "--speaker", str(speaker),
        "--helper", str(helper),
        "--source-wav", args.source_wav,
        "--target-wav", args.target_wav,
        "--output-wav", args.output_wav,
        "--output-json", str(Path(args.output_wav).with_suffix(".json")),
    ]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
