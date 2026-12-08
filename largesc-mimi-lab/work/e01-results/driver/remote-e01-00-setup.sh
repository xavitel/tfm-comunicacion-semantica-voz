#!/usr/bin/env bash
# E01 · paso 0 del RUNBOOK (código y comprobación de hashes) + comprobaciones de entorno y disco. Síncrono.
# El código llega por trozos SSM (ssm_upload, como en 2C) a $R/upload y se extrae, verificado su SHA-256, en $R/code.
# El rol de la VM no puede leer listen/ de S3. La carpeta upload se saca del run para no contaminar su SHA256SUMS.
set -u
EXP=/root/voiceexp-e01
echo "utc=$(date -u +%FT%TZ) RUN_ID=$RUN_ID R=$R"
[ -d "$R/code/scripts" ] || { echo "falta el código extraído en $R/code"; exit 3; }
if [ -d "$R/upload" ]; then rm -rf "$EXP/$RUN_ID-upload"; mv "$R/upload" "$EXP/$RUN_ID-upload"; fi
echo "pkg.tgz $(sha256sum "$EXP/$RUN_ID-upload/pkg.tgz" | awk '{print $1}')"
cd "$R/code" || exit 2
echo "=== hashes del protocolo principal"
sha256sum -c work/e01-prep/code.sha256 || exit 6
(cd work/e01-prep && sha256sum -c SHA256SUMS) || exit 6
echo "=== hashes del anexo 01"
sha256sum -c work/e01-prep/amendment-01/code.sha256 || exit 7
(cd work/e01-prep/amendment-01 && sha256sum -c SHA256SUMS) || exit 7
echo "=== entorno"
for p in /root/voiceexp-phase1/envs/venv-aux/bin/python /opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python /root/voiceexp-phase1/envs/venv-asr/bin/python; do
  if [ -x "$p" ]; then echo "ok $p"; else echo "FALTA $p"; exit 8; fi
done
[ -x /root/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11 ] && /root/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11 --version || { echo "FALTA python3.11 (uv)"; exit 8; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
df -h /root
du -sh /root/voiceexp-* /root/.cache/huggingface 2>/dev/null
echo "SETUP_OK $(date -u +%T)"
