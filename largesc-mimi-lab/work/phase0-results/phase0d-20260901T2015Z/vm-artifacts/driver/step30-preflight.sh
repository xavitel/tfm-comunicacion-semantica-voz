#!/usr/bin/env bash
# Paso 30 · Preflight offline: resolver el checkpoint local sin red (local_files_only + HF_HUB_OFFLINE).
set +e
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
PYTHONPATH="$R/code/src" "$V" - > "$R/preflight.json" <<'PY'
import json, os, dataclasses
from largesc_mimi_lab.preflight import check_mimi_local_weights, model_file_provenance
result = check_mimi_local_weights(None)
out = {"env": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}, "preflight": dataclasses.asdict(result)}
if result.ready:
    out["model_file"] = model_file_provenance(result.weight_path)
    out["model_file"]["realpath"] = os.path.realpath(result.weight_path)
# Segunda comprobación: un checkpoint explícito inexistente debe bloquear sin red.
out["negative_check_missing_explicit"] = dataclasses.asdict(check_mimi_local_weights("/nonexistent/mimi.safetensors"))
print(json.dumps(out, indent=2, ensure_ascii=False))
PY
cat "$R/preflight.json"
