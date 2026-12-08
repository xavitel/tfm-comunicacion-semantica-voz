#!/usr/bin/env bash
# E03 · anexo 01 · paso 0: como remote-e03-00-setup.sh y además comprueba los hashes del anexo 01 de E03 y copia a
# $R/driver el generate del anexo con el nombre de bloque que espera remote-e03-90-chain.sh (e03-20-generate). Sin red.
# El código llega por trozos SSM (ssm_upload, como en E01) a $R/upload y se extrae, verificado su SHA-256, en $R/code.
# El rol de la VM no puede leer listen/ de S3. upload/ se queda dentro del run y se excluye de SHA256SUMS y del paquete.
set -u
: "${R:?}" "${RUN_ID:?}"
E01R=/root/voiceexp-e01/e01-20261015T1504Z
MIN_FREE_GB=60
echo "utc=$(date -u +%FT%TZ) RUN_ID=$RUN_ID R=$R"
FREE=$(df --output=avail -B1G /root | tail -1 | tr -d ' ')
echo "libres_GB=$FREE (mínimo $MIN_FREE_GB)"
[ "$FREE" -ge "$MIN_FREE_GB" ] || { echo "DISCO INSUFICIENTE: $FREE GB < $MIN_FREE_GB GB; se detiene sin tocar nada"; exit 4; }
[ -d "$R/code/scripts" ] || { echo "falta el código extraído en $R/code"; exit 3; }
echo "pkg.tgz $(sha256sum "$R/upload/pkg.tgz" | awk '{print $1}')"
cd "$R/code" || exit 2
echo "=== hashes congelados de E01 y del anexo 01 (no deben cambiar)"
sha256sum -c --quiet work/e01-prep/code.sha256 && (cd work/e01-prep && sha256sum -c --quiet SHA256SUMS) || exit 6
sha256sum -c --quiet work/e01-prep/amendment-01/code.sha256 && (cd work/e01-prep/amendment-01 && sha256sum -c --quiet SHA256SUMS) || exit 6
echo "E01 OK"
echo "=== hashes de E03"
grep -q '"status": "FROZEN' work/e03-prep/protocol.json || { echo "protocolo E03 sin congelar"; exit 7; }
sha256sum -c --quiet work/e03-prep/code.sha256 && (cd work/e03-prep && sha256sum -c --quiet SHA256SUMS) || exit 7
echo "E03 OK ($(wc -l < work/e03-prep/code.sha256) ficheros de código)"
echo "=== hashes del anexo 01 de E03"
grep -q '"status": "FROZEN' work/e03-prep/amendment-01/amendment.json || { echo "anexo 01 de E03 sin congelar"; exit 7; }
sha256sum -c --quiet work/e03-prep/amendment-01/code.sha256 && (cd work/e03-prep/amendment-01 && sha256sum -c --quiet SHA256SUMS) || exit 7
echo "anexo E03 OK ($(wc -l < work/e03-prep/amendment-01/code.sha256) ficheros de código)"
echo "=== guiones remotos a $R/driver (el encadenador los ejecuta desde ahí; generate = el del anexo)"
mkdir -p "$R/driver"
for f in work/e03-results/driver/remote-e03-*.sh; do b=$(basename "$f" .sh); b=${b#remote-}; case "$b" in e03-00-setup|e03-20-generate) continue;; esac; cp "$f" "$R/driver/$b.sh"; done
cp work/e03-results/driver/remote-e03a01-20-generate.sh "$R/driver/e03-20-generate.sh"
ls "$R/driver"
echo "=== entorno"
for p in /root/voiceexp-phase1/envs/venv-aux/bin/python /opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python /root/voiceexp-phase1/envs/venv-asr/bin/python; do
  if [ -x "$p" ]; then echo "ok $p"; else echo "FALTA $p"; exit 8; fi
done
if [ -x /root/voiceexp-phase1/envs/venv-w2v/bin/python ]; then echo "ok venv-w2v (se comprueba en A0)"; else echo "sin venv-w2v (A0 creará uno propio)"; fi
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
echo "=== run de E01 (solo lectura; paso condicional de capas en limpio)"
if [ -f "$E01R/SHA256SUMS" ]; then
  echo "E01 SHA256SUMS $(sha256sum "$E01R/SHA256SUMS" | awk '{print $1}')"
  echo "WAV mimi_k2=$(ls "$E01R"/variants/*/mimi_k2.wav 2>/dev/null | wc -l) mimi_k4=$(ls "$E01R"/variants/*/mimi_k4.wav 2>/dev/null | wc -l)"
else
  echo "run de E01 ausente"
fi
df -h /root
echo "SETUP_OK $(date -u +%T)"
