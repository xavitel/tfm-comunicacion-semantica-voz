#!/usr/bin/env bash
# Paso 80 · Evaluación de la campaña, galería auditiva, láminas de inspección y verificación final.
set +e
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
cd "$R/code" || exit 2
echo "=== evaluate campaign ($(date -u +%T)) ==="
$AUX scripts/phase1-evaluate.py --run-dir "$R" --mode campaign --n-boot 2000 --seed 20260902; echo "exit=$?"
echo "=== inspect gallery wavs ==="
IDS=$($AUX -c "import json,sys; s=json.load(open('$R/eval/summary.json', encoding='utf-8')); print(' '.join('--sample-id '+v['sample_id'] for v in (s.get('gallery') or {}).get('slots', {}).values()))")
$AUX scripts/phase1-inspect-wavs.py --run-dir "$R" $IDS; echo "exit=$?"
echo "=== verify ==="
$AUX scripts/phase1-verify-run.py --run-dir "$R" --expect-fleurs 30 --expect-minds 70 --reps 3 --require-eval --require-asr --require-variants; echo "exit=$?"
echo "=== SUMMARY ==="
cat "$R/eval/SUMMARY.md"
echo DONE
