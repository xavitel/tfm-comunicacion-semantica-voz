#!/usr/bin/env bash
# E01 · encadenador: espera a que termine la generación (pasos 1–7) y ejecuta, parando en el primer fallo,
# A0–A1 (entorno y modelo del anexo; red y CPU) en paralelo con el paso 8 (ASR de Whisper; GPU), después A2–A3
# (ASR del anexo) y por último el empaquetado del paso 8. Cada bloque deja su .out, .err y .exit en logs/.
set -u
D="$R/driver"; LG="$R/logs"
run_block() {  # $1 = nombre del bloque
  bash "$D/$1.sh" > "$LG/$1.out" 2> "$LG/$1.err"; local rc=$?; echo "EXIT=$rc" > "$LG/$1.exit"; return $rc
}
echo "chain start $(date -u +%T)"
while [ ! -f "$LG/e01-20-generate.exit" ]; do sleep 30; done
grep -q "EXIT=0" "$LG/e01-20-generate.exit" || { echo "generación fallida: $(cat "$LG/e01-20-generate.exit")"; exit 90; }
echo "generación OK $(date -u +%T)"
run_block e01-10-w2v-env & PW=$!
run_block e01-30-asr; RA=$?
wait $PW; RW=$?
echo "asr=$RA w2v_env=$RW $(date -u +%T)"
[ $RA -eq 0 ] || exit 91
[ $RW -eq 0 ] || exit 92
run_block e01-40-w2v-asr || exit 93
echo "w2v asr OK $(date -u +%T)"
run_block e01-50-package || exit 94
echo "CHAIN_OK $(date -u +%T)"
