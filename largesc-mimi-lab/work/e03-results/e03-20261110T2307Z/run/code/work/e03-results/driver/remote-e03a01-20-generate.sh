#!/usr/bin/env bash
# E03 · anexo 01 · pasos 1–7: como remote-e03-20-generate.sh salvo el paso 1, que usa scripts/e03-level-prepare-corpus.py
# (igualación de nivel del anexo 01). Se lanza con el nombre de bloque e03-20-generate, el que espera el encadenador.
# Se detiene en el primer fallo para corregir la causa y reanudar (las máscaras y la selección no se regeneran).
# Solo imprime puertas y recuentos, nunca transcripciones ni WER. Solo borra dentro de $R (WAV no analizados, con registro).
set -u
: "${R:?}" "${RUN_ID:?}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
P=work/e03-prep/protocol.json
A=work/e03-prep/amendment-01/amendment.json
E01M=work/e01-results/e01-20261015T1504Z/run/corpus/corpus_manifest.jsonl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2

echo "=== 1 corpus con igualación de nivel (anexo 01) $(date -u +%T)"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 $AUX scripts/e03-level-prepare-corpus.py --run-dir "$R" --protocol $P --amendment $A --e01-manifest $E01M \
  --hf-cache-dir /root/voiceexp-phase1/hf-datasets-cache > "$R/logs/prepare.json" 2> "$R/logs/prepare.err"; rc=$?; echo "exit=$rc"
cat "$R/logs/prepare.json"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/prepare.err"; exit 21; }

echo "=== 2 variantes limpias $(date -u +%T)"
$VMIMI scripts/phase1-generate-variants.py --run-dir "$R" --device cuda:0 --truncation-check-count 8 > "$R/logs/variants.jsonl" 2> "$R/logs/variants.err"; rc=$?; echo "exit=$rc"
tail -1 "$R/logs/variants.jsonl" | cut -c1-1500
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/variants.err"; exit 22; }

echo "=== 3 máscaras $(date -u +%T)"
$AUX scripts/e03-plan.py --run-dir "$R" --protocol $P > "$R/logs/plan.json" 2> "$R/logs/plan.err"; rc=$?; echo "exit=$rc"
cut -c1-1500 "$R/logs/plan.json"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/plan.err"; exit 23; }

echo "=== 4 ruta sin protección (2B-Lite, G0) $(date -u +%T)"
$VMIMI scripts/phase2b-generate-lossy.py --run-dir "$R/lossy" --phase1-run "$R" --masks "$R/lossy/plan/masks.jsonl" --device cuda:0 > "$R/logs/lossy.jsonl" 2> "$R/logs/lossy.err"; rc=$?; echo "exit=$rc"
tail -1 "$R/logs/lossy.jsonl" | cut -c1-1500
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/lossy.err"; exit 24; }

# k8wp y Opus 12/24k: se generan, no se transcriben ni analizan y ningún paso posterior los lee (2C solo lee k2/k4/k8).
echo "=== 4b retirada de WAV no analizados de la ruta sin protección $(date -u +%T)"
(cd "${R:?}" && find lossy/variants -type f \( -name '*__k8wp.wav' -o -name '*__opus_12k.wav' -o -name '*__opus_24k.wav' \) | sort > logs/unanalysed_lossy_wavs.txt
 echo "n=$(wc -l < logs/unanalysed_lossy_wavs.txt)"; xargs -r -a logs/unanalysed_lossy_wavs.txt -d '\n' sha256sum > logs/unanalysed_lossy_wavs.sha256 && xargs -r -a logs/unanalysed_lossy_wavs.txt -d '\n' rm -f --)
df -h /root

echo "=== 5 protección, diagnóstico $(date -u +%T)"
$VMIMI scripts/phase2c-generate.py --run-dir "$R/protect" --phase1-run "$R" --phase2b-run "$R/lossy" --stage diagnostic --device cuda:0 > "$R/logs/protect_diag.jsonl" 2> "$R/logs/protect_diag.err"; rc=$?; echo "exit=$rc"
tail -1 "$R/logs/protect_diag.jsonl" | cut -c1-1500
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/protect_diag.err"; exit 25; }

echo "=== 6 protección, principal $(date -u +%T)"
$VMIMI scripts/phase2c-generate.py --run-dir "$R/protect" --phase1-run "$R" --phase2b-run "$R/lossy" --stage main --skip-adaptive --skip-opus-fec --device cuda:0 > "$R/logs/protect_main.jsonl" 2> "$R/logs/protect_main.err"; rc=$?; echo "exit=$rc"
tail -1 "$R/logs/protect_main.jsonl" | cut -c1-1500
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/protect_main.err"; exit 26; }

echo "=== 6b retirada de WAV no analizados de X8 (descartada en 2C) $(date -u +%T)"
(cd "${R:?}" && find protect/variants -type f -name '*__x8.wav' | sort > logs/unanalysed_x8_wavs.txt
 echo "n=$(wc -l < logs/unanalysed_x8_wavs.txt)"; xargs -r -a logs/unanalysed_x8_wavs.txt -d '\n' sha256sum > logs/unanalysed_x8_wavs.sha256 && xargs -r -a logs/unanalysed_x8_wavs.txt -d '\n' rm -f --)
df -h /root

echo "=== 7 trabajos ASR $(date -u +%T)"
$AUX scripts/e03-jobs.py --run-dir "$R" > "$R/logs/jobs.json"; rc=$?; echo "exit=$rc"
cat "$R/logs/jobs.json"
[ $rc -eq 0 ] || exit 27
df -h /root; du -sh "$R"
echo "GENERATE_OK $(date -u +%T)"
