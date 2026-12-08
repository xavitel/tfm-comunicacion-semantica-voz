#!/usr/bin/env bash
# E03 · paso condicional: Whisper (language="es") sobre K2 y K4 en canal limpio del run de E01, solo si sus 674 WAV siguen
# en el disco y coinciden con el SHA256SUMS sellado de E01. Solo lee el run de E01; las salidas van a $R/asr/es_clean/.
# Salida 0: transcrito; 2: paso saltado (registrado en asr/es_clean/eligibility.json); otra: fallo técnico. Sin WER.
set -u
: "${R:?}" "${RUN_ID:?}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
E01R=/root/voiceexp-e01/e01-20261015T1504Z
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
echo "=== E capas en limpio en español: elegibilidad $(date -u +%T)"
$AUX scripts/e03-es-clean-jobs.py --run-dir "$R" --e01-run "$E01R" --protocol work/e03-prep/protocol.json > "$R/logs/es_clean_jobs.json" 2> "$R/logs/es_clean_jobs.err"; rc=$?; echo "exit=$rc"
cut -c1-1500 "$R/logs/es_clean_jobs.json"
if [ $rc -eq 2 ]; then echo "ES_CLEAN_SKIPPED $(date -u +%T)"; exit 2; fi
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/es_clean_jobs.err"; exit 35; }
echo "=== E ASR principal (es) $(date -u +%T)"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/e03-asr.py --language es --run-dir "$R" --jobs asr/es_clean/jobs_main.jsonl --output asr/es_clean/main.jsonl --repetitions 1 > "$R/logs/es_clean_asr_main.out" 2> "$R/logs/es_clean_asr_main.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/es_clean_asr_main.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/es_clean_asr_main.err"; exit 36; }
echo "=== E ASR determinismo (es) $(date -u +%T)"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/e03-asr.py --language es --run-dir "$R" --jobs asr/es_clean/jobs_spot.jsonl --output asr/es_clean/spot3.jsonl --repetitions 3 > "$R/logs/es_clean_asr_spot.out" 2> "$R/logs/es_clean_asr_spot.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/es_clean_asr_spot.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/es_clean_asr_spot.err"; exit 37; }
echo "ES_CLEAN_OK $(date -u +%T)"
