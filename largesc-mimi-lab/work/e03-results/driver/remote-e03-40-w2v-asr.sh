#!/usr/bin/env bash
# E03 · pasos A2 (trabajos) y A3 (ASR del segundo receptor inglés: principal y determinismo). GPU, sin red. Reanudable. Sin WER.
set -u
: "${R:?}" "${RUN_ID:?}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
W2V=$(cat "$R/environment/w2v-python.txt" 2>/dev/null) || { echo "falta environment/w2v-python.txt (paso A0)"; exit 40; }
cd "$R/code" || exit 2
echo "=== A2 $(date -u +%T) ($W2V)"
$AUX scripts/e03a1-jobs.py --run-dir "$R" > "$R/logs/w2v_jobs.json"; rc=$?; echo "exit=$rc"; cat "$R/logs/w2v_jobs.json"
[ $rc -eq 0 ] || exit 41
echo "=== A3 principal $(date -u +%T)"
env -u LD_LIBRARY_PATH $W2V scripts/e03a1-asr.py --run-dir "$R" --jobs asr/w2v/jobs_main.jsonl --output asr/w2v/main.jsonl --repetitions 1 --device cuda > "$R/logs/w2v_asr_main.out" 2> "$R/logs/w2v_asr_main.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/w2v_asr_main.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/w2v_asr_main.err"; exit 42; }
echo "=== A3 determinismo $(date -u +%T)"
env -u LD_LIBRARY_PATH $W2V scripts/e03a1-asr.py --run-dir "$R" --jobs asr/w2v/jobs_spot.jsonl --output asr/w2v/spot3.jsonl --repetitions 3 --device cuda > "$R/logs/w2v_asr_spot.out" 2> "$R/logs/w2v_asr_spot.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/w2v_asr_spot.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/w2v_asr_spot.err"; exit 43; }
echo "W2V_ASR_OK $(date -u +%T)"
