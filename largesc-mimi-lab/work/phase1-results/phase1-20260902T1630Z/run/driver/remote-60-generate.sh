#!/usr/bin/env bash
# Paso 60 · Generación de variantes (venv MIMI, GPU): original, MIMI K=1,2,4,8 (un encode a 8 + truncación), Opus CBR 6/12/24.
set +e
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
echo "=== generate variants ($(date -u +%T)) ==="
$VMIMI scripts/phase1-generate-variants.py --run-dir "$R" --device cuda:0 --truncation-check-count 8; echo "exit=$?"
echo "=== resumen ==="
$VMIMI - "$R" <<'PY'
import json, sys
from pathlib import Path
R = Path(sys.argv[1]); rep = json.load((R / "variants" / "generation_report.json").open(encoding="utf-8"))
print("status", rep["status"], "counts", rep.get("counts"), "truncation", rep.get("truncation_checks"))
print("model", rep.get("model")); print("libopus", rep.get("libopus_version")); print("warmup_s", rep.get("warmup_seconds"))
print("errors", rep.get("errors")[:5])
PY
du -sh "$R/variants"; ls "$R/variants" | wc -l
echo DONE
