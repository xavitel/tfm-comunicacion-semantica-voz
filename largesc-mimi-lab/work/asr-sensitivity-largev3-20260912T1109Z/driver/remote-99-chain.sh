#!/usr/bin/env bash
# Paso 99 · cadena: espera al lote ASR y encadena spot de determinismo, rescoring, verificacion y empaquetado.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
D="$R/driver"; L="$R/logs"
mkdir -p "$L"

echo "[chain] esperando step60-batch-asr $(date -u +%H:%M:%SZ)"
for i in $(seq 1 480); do   # hasta 8 h
  [ -f "$L/step60-batch-asr.exit" ] && break
  sleep 60
done
if [ ! -f "$L/step60-batch-asr.exit" ]; then echo "[chain] TIMEOUT esperando el lote"; exit 1; fi
BATCH=$(cat "$L/step60-batch-asr.exit")
echo "[chain] lote terminado: $BATCH $(date -u +%H:%M:%SZ)"
if [ "$BATCH" != "EXIT=0" ]; then echo "[chain] el lote no termino bien; no se continua"; exit 2; fi

run_step() {  # $1 = script, $2 = log basename
  echo "[chain] === $2 $(date -u +%H:%M:%SZ)"
  RUN_ID="$RUN_ID" R="$R" bash "$D/$1" > "$L/$2.out" 2> "$L/$2.err"
  local rc=$?
  echo "EXIT=$rc" > "$L/$2.exit"
  echo "[chain] $2 rc=$rc"
  tail -c 2500 "$L/$2.out"
  [ "$rc" = "0" ] || { echo "[chain] fallo en $2; se detiene la cadena"; tail -c 2000 "$L/$2.err"; return "$rc"; }
}

run_step remote-65-spot-asr.sh step65-spot-asr || exit $?
run_step remote-70-rescore.sh step70-rescore || exit $?
run_step remote-90-verify.sh step90-verify || exit $?
run_step remote-95-package.sh step95-package || exit $?
echo "[chain] === CHAIN_DONE $(date -u +%H:%M:%SZ)"
