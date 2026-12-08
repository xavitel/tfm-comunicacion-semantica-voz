#!/usr/bin/env bash
# Paso 10 · Entornos aislados de la Fase 1 (venv-aux 3.11 y venv-asr 3.11) + inventario. No toca el venv MIMI ni /opt.
set +e
BASEPY=/root/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11
ENVS=/root/voiceexp-phase1/envs
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
mkdir -p "$ENVS" "$R/environment" "$R/logs" "$R/code"
echo "utc=$(date -u +%FT%TZ) run_id=$RUN_ID R=$R"
cat > "$R/code/requirements-phase1-aux.txt" <<'REQ'
numpy==2.2.6
scipy==1.17.1
soundfile==0.14.0
soxr==1.1.0
pyarrow==24.0.0
pandas==3.0.5
scikit-learn==1.9.0
joblib>=1.5,<2
huggingface_hub>=0.36,<2
matplotlib>=3.9,<4
boto3>=1.35,<2
pytest>=8,<10
REQ
cat > "$R/code/requirements-phase1-asr.txt" <<'REQ'
faster-whisper==1.2.1
ctranslate2==4.8.1
nvidia-cublas-cu12==12.6.4.1
nvidia-cudnn-cu12==9.5.1.17
huggingface_hub==0.36.2
tokenizers==0.22.2
numpy==2.2.6
soundfile==0.14.0
REQ
echo "=== venv-aux ==="
[ -x "$ENVS/venv-aux/bin/python" ] || "$BASEPY" -m venv "$ENVS/venv-aux"
"$ENVS/venv-aux/bin/python" -m pip install -q --upgrade pip 2>&1 | tail -2
"$ENVS/venv-aux/bin/python" -m pip install -q -r "$R/code/requirements-phase1-aux.txt" 2>&1 | tail -5; echo "pip aux exit=${PIPESTATUS[0]}"
"$ENVS/venv-aux/bin/python" -m pip freeze > "$R/environment/pip-freeze-aux.txt"
"$ENVS/venv-aux/bin/python" -c "import sys, sklearn, pyarrow, soxr, soundfile, pandas, numpy, matplotlib, huggingface_hub, boto3; print('aux ok', sys.version.split()[0], sys.executable, 'sklearn', sklearn.__version__, 'pyarrow', pyarrow.__version__, 'soxr', soxr.__version__, 'pandas', pandas.__version__, 'numpy', numpy.__version__, 'mpl', matplotlib.__version__, 'hf', huggingface_hub.__version__)"
echo "=== venv-asr ==="
[ -x "$ENVS/venv-asr/bin/python" ] || "$BASEPY" -m venv "$ENVS/venv-asr"
"$ENVS/venv-asr/bin/python" -m pip install -q --upgrade pip 2>&1 | tail -2
"$ENVS/venv-asr/bin/python" -m pip install -q -r "$R/code/requirements-phase1-asr.txt" 2>&1 | tail -5; echo "pip asr exit=${PIPESTATUS[0]}"
"$ENVS/venv-asr/bin/python" -m pip freeze > "$R/environment/pip-freeze-asr.txt"
SITE="$ENVS/venv-asr/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$ENVS/venv-asr/bin/python" - <<'PY'
import sys, json, ctranslate2, faster_whisper, numpy
print("asr env", sys.version.split()[0], sys.executable)
print("ctranslate2", ctranslate2.__version__, "faster_whisper", faster_whisper.__version__, "numpy", numpy.__version__)
print("cuda devices", ctranslate2.get_cuda_device_count())
try:
    print("compute types cuda", sorted(ctranslate2.get_supported_compute_types("cuda")))
except Exception as e:
    print("compute types error", type(e).__name__, e)
from faster_whisper.utils import download_model
p = download_model("large-v3-turbo", local_files_only=True); print("model dir", p)
bad = [m for m, mod in sys.modules.items() if getattr(mod, "__file__", None) and "/opt/largesc-web/site-packages" in mod.__file__]
print("shadowing from /opt/largesc-web/site-packages:", bad)
PY
echo "asr probe exit=$?"
echo "=== inventory ==="
{
  echo "utc=$(date -u +%FT%TZ)"; . /etc/os-release; echo "os=$PRETTY_NAME"; echo "kernel=$(uname -r)"; echo "nproc=$(nproc)"
  echo "mem_gb=$(free -g | awk '/Mem:/{print $2}')"; echo "disk=$(df -h / | awk 'NR==2{print $2" total, "$4" free"}')"
  echo "ffmpeg=$(ffmpeg -version 2>&1 | head -1)"; echo "libopus=$(dpkg-query -W -f='${Version}' libopus0 2>/dev/null)"
  echo "aws_cli=$(aws --version 2>&1 | head -1)"; echo "which_aws=$(which aws)"; echo "base_python=$($BASEPY --version)"
  echo "venv_mimi=$($VMIMI -c 'import sys,torch,moshi; print(sys.version.split()[0], torch.__version__, moshi.__version__)')"
} > "$R/environment/inventory.txt"
nvidia-smi > "$R/environment/nvidia-smi.txt" 2>&1
cat "$R/environment/inventory.txt"
echo DONE
