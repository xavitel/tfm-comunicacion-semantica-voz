#!/usr/bin/env bash
# Paso 10 · Inventario sanitizado del entorno de la VM (solo lectura). $R lo fija el driver.
set +e
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/vm"
{
  echo "run_id=$RUN_ID"; echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "uptime_seconds=$(cut -d' ' -f1 /proc/uptime)"
  . /etc/os-release; echo "os=$PRETTY_NAME"; echo "kernel=$(uname -r)"; echo "nproc=$(nproc)"; echo "mem_total_gb=$(free -g | awk '/Mem:/{print $2}')"
  echo "disk_root=$(df -h / | awk 'NR==2{print $2" total, "$4" free, "$5" used"}')"
  echo "ffmpeg=$(ffmpeg -version 2>&1 | head -1)"
  echo "user=$(whoami)"; echo "remote_root=$R"
  echo "venv_mimi=$V"
  echo "instance_id_from_imds=$(curl -s -m 2 -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' -X PUT http://169.254.169.254/latest/api/token 2>/dev/null | xargs -I{} curl -s -m 2 -H 'X-aws-ec2-metadata-token: {}' http://169.254.169.254/latest/meta-data/instance-id 2>/dev/null)"
  echo "instance_type_from_imds=$(curl -s -m 2 -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' -X PUT http://169.254.169.254/latest/api/token 2>/dev/null | xargs -I{} curl -s -m 2 -H 'X-aws-ec2-metadata-token: {}' http://169.254.169.254/latest/meta-data/instance-type 2>/dev/null)"
  echo "gpu_processes=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | wc -l)"
} > "$R/vm/inventory.txt"
nvidia-smi > "$R/vm/nvidia-smi.txt" 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,compute_cap --format=csv >> "$R/vm/nvidia-smi.txt" 2>&1
"$V" -m pip freeze > "$R/vm/pip-freeze.txt" 2>&1
cat > "$R/driver/envprobe.py" <<'PY'
import json, platform, sys, os, hashlib
if len(sys.argv) > 1:
    sys.path.append(sys.argv[1])  # ANEXADO al final: no sombrea numpy/huggingface_hub del venv
info = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(), "sys_path_appended": sys.argv[1] if len(sys.argv) > 1 else None}
for m in ("torch","torchaudio","moshi","huggingface_hub","numpy","soundfile","speechbrain","pytest","safetensors","sentencepiece","faster_whisper","ctranslate2"):
    try:
        mod = __import__(m); info[m] = {"version": getattr(mod, "__version__", "?"), "location": os.path.dirname(getattr(mod, "__file__", "") or "")}
    except Exception as e:
        info[m] = {"version": None, "error": type(e).__name__}
try:
    import torch
    info["cuda"] = {"version": torch.version.cuda, "available": torch.cuda.is_available(), "cudnn": torch.backends.cudnn.version()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0); info["gpu"] = {"name": p.name, "vram_bytes": p.total_memory, "capability": f"{p.major}.{p.minor}"}
except Exception as e:
    info["cuda"] = {"error": repr(e)}
try:
    from moshi.models import loaders
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME, local_files_only=True)
    rp = os.path.realpath(p); h = hashlib.sha256()
    with open(rp, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    info["mimi_checkpoint"] = {"repo": loaders.DEFAULT_REPO, "filename": loaders.MIMI_NAME, "size_bytes": os.path.getsize(rp), "sha256": h.hexdigest(), "resolved_via": "hf_hub_download(local_files_only=True)", "cache_root": "/root/.cache/huggingface/hub"}
except Exception as e:
    info["mimi_checkpoint"] = {"error": repr(e)}
info["env_offline"] = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
print(json.dumps(info, indent=2))
PY
"$V" "$R/driver/envprobe.py" > "$R/vm/env.json"
"$V" "$R/driver/envprobe.py" /opt/largesc-web/site-packages > "$R/vm/env-with-asr-sitepackages-appended.json"
PYTHONPATH=/opt/largesc-web/site-packages "$V" -c "import numpy, huggingface_hub; print(json.dumps({'warning': 'PYTHONPATH=/opt/largesc-web/site-packages ANTEPUESTO sombrea paquetes del venv (así lo usa la app Streamlit)', 'numpy': numpy.__version__, 'huggingface_hub': huggingface_hub.__version__}))" > "$R/vm/env-shadowing-warning.json" 2>&1
"$V" - > "$R/vm/moshi-api-source.txt" <<'PY'
import inspect, textwrap, moshi
from moshi.models import loaders
import moshi.models.compression as C
import moshi.quantization.vq as VQ
import moshi.quantization.core_vq as CVQ
import moshi.modules.streaming as S
print("moshi", moshi.__version__)
def src(obj, name):
    print(f"\n--- {name} ---")
    try: print(textwrap.dedent(inspect.getsource(obj.fget if isinstance(obj, property) else obj)))
    except Exception as e: print("ERR", repr(e))
src(loaders.get_mimi, "loaders.get_mimi")
for n in ("set_num_codebooks","encode","decode","decode_latent","_encode_to_unquantized_latent","_to_framerate","_to_encoder_framerate","num_codebooks","total_codebooks","cardinality","frame_rate","frame_size"):
    src(getattr(C.MimiModel, n), "MimiModel."+n)
for n in ("__init__","encode","decode","set_num_codebooks","num_codebooks","total_codebooks","cardinality","n_q"):
    src(getattr(VQ.SplitResidualVectorQuantizer, n), "SplitResidualVectorQuantizer."+n)
for n in ("encode","decode","set_num_codebooks"):
    src(getattr(VQ.ResidualVectorQuantizer, n), "ResidualVectorQuantizer."+n)
for n in ("encode","decode"):
    src(getattr(CVQ.ResidualVectorQuantization, n), "core_vq.ResidualVectorQuantization."+n)
for n in ("is_streaming","streaming","reset_streaming","_start_streaming","_stop_streaming"):
    src(getattr(S.StreamingModule, n), "StreamingModule."+n)
PY
echo "inventory written:"; ls -la "$R/vm"
head -c 1500 "$R/vm/env.json"
