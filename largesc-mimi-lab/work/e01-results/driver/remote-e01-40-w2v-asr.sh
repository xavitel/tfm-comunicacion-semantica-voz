#!/usr/bin/env bash
# E01 · anexo 01, pasos A2 (trabajos) y A3 (ASR del segundo receptor: principal y determinismo). GPU, sin red.
# Va después de las dos órdenes ASR del paso 8 y antes de su empaquetado. Reanudable. Sin WER.
set -u
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
W2V=/root/voiceexp-phase1/envs/venv-w2v/bin/python
cd "$R/code" || exit 2
echo "=== A2 $(date -u +%T)"
$AUX scripts/e01a1-jobs.py --run-dir "$R" > "$R/logs/w2v_jobs.json"; rc=$?; echo "exit=$rc"; cat "$R/logs/w2v_jobs.json"
[ $rc -eq 0 ] || exit 41
echo "=== A3 principal $(date -u +%T)"
env -u LD_LIBRARY_PATH $W2V scripts/e01a1-asr.py --run-dir "$R" --jobs asr/w2v/jobs_main.jsonl --output asr/w2v/main.jsonl --repetitions 1 --device cuda > "$R/logs/w2v_asr_main.out" 2> "$R/logs/w2v_asr_main.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/w2v_asr_main.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/w2v_asr_main.err"; exit 42; }
echo "=== A3 determinismo $(date -u +%T)"
env -u LD_LIBRARY_PATH $W2V scripts/e01a1-asr.py --run-dir "$R" --jobs asr/w2v/jobs_spot.jsonl --output asr/w2v/spot3.jsonl --repetitions 3 --device cuda > "$R/logs/w2v_asr_spot.out" 2> "$R/logs/w2v_asr_spot.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/w2v_asr_spot.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/w2v_asr_spot.err"; exit 43; }
echo "W2V_ASR_OK $(date -u +%T)"
