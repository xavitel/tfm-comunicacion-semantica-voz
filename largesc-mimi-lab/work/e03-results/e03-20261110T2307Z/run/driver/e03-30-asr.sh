#!/usr/bin/env bash
# E03 · paso 8, ASR Whisper large-v3-turbo con language="en" (scripts/e03-asr.py envuelve phase1-asr.py sin cambios):
# pasada principal y muestra de determinismo. Reanudable: si se interrumpe, se relanza igual. Sin WER.
set -u
: "${R:?}" "${RUN_ID:?}"
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
echo "=== 8 ASR principal (en) $(date -u +%T)"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/e03-asr.py --language en --run-dir "$R" --jobs asr/jobs_main.jsonl --output asr/main.jsonl --repetitions 1 > "$R/logs/asr_main.out" 2> "$R/logs/asr_main.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/asr_main.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/asr_main.err"; exit 31; }
echo "=== 8 ASR determinismo (en) $(date -u +%T)"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/e03-asr.py --language en --run-dir "$R" --jobs asr/jobs_spot.jsonl --output asr/spot3.jsonl --repetitions 3 > "$R/logs/asr_spot.out" 2> "$R/logs/asr_spot.err"; rc=$?; echo "exit=$rc"
tail -c 800 "$R/logs/asr_spot.out"
[ $rc -eq 0 ] || { tail -c 2000 "$R/logs/asr_spot.err"; exit 32; }
grep -o '"recorded_language_matches": [a-z]*' "$R/asr/main.report.json" "$R/asr/spot3.report.json"
echo "ASR_OK $(date -u +%T)"
