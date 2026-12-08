#!/usr/bin/env bash
# Paso 10 · preflight de la sensibilidad ASR large-v3: entorno, GPU, disco y descarga unica del modelo.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
ASR_PY=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=$($ASR_PY -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib"
mkdir -p "$R/inventory" "$R/asr" "$R/smoke" "$R/logs"

echo "=== 1. host"
date -u; uptime
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader
df -h / | tail -1
echo "=== 2. venv-asr"
$ASR_PY -c "import sys,faster_whisper,ctranslate2,numpy,huggingface_hub;print(sys.version.split()[0],'fw',faster_whisper.__version__,'ct2',ctranslate2.__version__,'np',numpy.__version__,'hf',huggingface_hub.__version__)"
$ASR_PY -c "import ctranslate2;print('cuda_devices',ctranslate2.get_cuda_device_count())"
echo "=== 3. descarga large-v3 (autorizada 12-sep-2026, una sola vez)"
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE $ASR_PY - <<'PY' > "$R/inventory/model-large-v3.json"
import json, hashlib, pathlib
from faster_whisper.utils import download_model, _MODELS
d = pathlib.Path(download_model("large-v3", local_files_only=False))
mb = d / "model.bin"
h = hashlib.sha256()
with mb.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
print(json.dumps({
    "name": "large-v3", "repo": _MODELS["large-v3"], "snapshot_dir": str(d),
    "snapshot_revision": d.name, "model_bin_size_bytes": mb.stat().st_size,
    "model_bin_sha256": h.hexdigest(),
    "files": sorted(p.name for p in d.iterdir()),
}, ensure_ascii=False, indent=2))
PY
cat "$R/inventory/model-large-v3.json"
echo "=== 4. acceso offline al snapshot desde venv-asr"
$ASR_PY - <<'PY'
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from faster_whisper.utils import download_model
print("offline_resolve_ok", download_model("large-v3", local_files_only=True))
PY
echo "=== 5. codigo phase1 disponible"
ls -d /root/voiceexp-phase1/phase1-20260902T1630Z/code/scripts/phase1-asr.py
echo "=== 6. arboles historicos"
for d in /root/voiceexp-phase1/phase1-20260902T1630Z /root/voiceexp-phase2/phase2a-20260902T1900Z /root/voiceexp-phase2/phase2b-lite-20260902T2150Z /root/voiceexp-phase2/phase2c-20260904T1735Z; do
  echo "$d wav=$(find "$d" -name '*.wav' | wc -l)"
done
df -h / | tail -1
echo "=== PREFLIGHT_10_DONE"
