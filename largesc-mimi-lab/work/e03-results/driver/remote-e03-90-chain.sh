#!/usr/bin/env bash
# E03 · encadenador: espera a la generación (pasos 1–7) y ejecuta A0–A1 (entorno y modelo del segundo receptor; red y CPU)
# en paralelo con el paso 8 (Whisper en inglés; GPU); después el paso condicional de capas en limpio en español (su salto
# o su fallo no detienen la cadena), A2–A3 (segundo receptor) y el empaquetado. Whisper es el camino principal: si falla,
# la cadena se detiene sin empaquetar. Cada bloque deja su .out, .err y .exit en logs/.
set -u
: "${R:?}" "${RUN_ID:?}"
D="$R/driver"; LG="$R/logs"
run_block() {  # $1 = nombre del bloque
  bash "$D/$1.sh" > "$LG/$1.out" 2> "$LG/$1.err"; local rc=$?; echo "EXIT=$rc" > "$LG/$1.exit"; return $rc
}
echo "chain start $(date -u +%T)"
while [ ! -f "$LG/e03-20-generate.exit" ]; do sleep 30; done
grep -q "EXIT=0" "$LG/e03-20-generate.exit" || { echo "generación fallida: $(cat "$LG/e03-20-generate.exit")"; exit 90; }
echo "generación OK $(date -u +%T)"
run_block e03-10-w2v-env & PW=$!
run_block e03-30-asr; RA=$?
wait $PW; RW=$?
echo "asr=$RA w2v_env=$RW $(date -u +%T)"
[ $RA -eq 0 ] || exit 91
run_block e03-35-es-clean; RE=$?
echo "es_clean=$RE (0 transcrito, 2 saltado, otro fallo) $(date -u +%T)"
if [ $RW -eq 0 ]; then run_block e03-40-w2v-asr; RV=$?; else RV=$RW; echo "segundo receptor no disponible: A0–A1 fallaron"; fi
echo "w2v=$RV $(date -u +%T)"
run_block e03-50-package || exit 94
[ $RV -eq 0 ] || exit 93
case $RE in 0|2) ;; *) exit 95;; esac
echo "CHAIN_OK $(date -u +%T)"
