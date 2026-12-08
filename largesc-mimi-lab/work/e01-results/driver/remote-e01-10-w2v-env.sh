#!/usr/bin/env bash
# E01 · anexo 01, pasos A0 (entorno aislado venv-w2v) y A1 (descarga verificada del modelo). Con red, sin GPU.
set -u
W2V=/root/voiceexp-phase1/envs/venv-w2v/bin/python
cd "$R/code" || exit 2
echo "=== A0 $(date -u +%T)"; df -h /root
# Mismo intérprete base que venv-aux y venv-asr (CPython 3.11.15 de uv).
if [ ! -x "$W2V" ]; then /root/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11 -m venv /root/voiceexp-phase1/envs/venv-w2v || exit 10; fi
$W2V -m pip install --no-cache-dir -r requirements-e01a1-w2v.txt > "$R/logs/w2v_pip.log" 2>&1; rc=$?; echo "pip exit=$rc"; tail -3 "$R/logs/w2v_pip.log"
[ $rc -eq 0 ] || exit 11
mkdir -p "$R/environment" && $W2V -m pip freeze > "$R/environment/pip-freeze-w2v.txt"
env -u LD_LIBRARY_PATH $W2V -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 12
echo "=== A1 $(date -u +%T)"
mkdir -p "$R/asr/w2v"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 $W2V scripts/e01a1-fetch-model.py --report "$R/asr/w2v/model_fetch.json" > "$R/logs/w2v_fetch.out" 2> "$R/logs/w2v_fetch.err"; rc=$?; echo "fetch exit=$rc"
tail -c 2000 "$R/logs/w2v_fetch.out"; tail -c 1000 "$R/logs/w2v_fetch.err"
[ $rc -eq 0 ] || exit 13
df -h /root
echo "W2V_OK $(date -u +%T)"
