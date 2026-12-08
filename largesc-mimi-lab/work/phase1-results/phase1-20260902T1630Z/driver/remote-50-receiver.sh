#!/usr/bin/env bash
# Paso 50 · Receptor: entrenamiento + puerta 1 (texto validación), ASR de los originales de validación (×3) y puerta 2.
set +e
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
echo "=== train receiver + gate 1 ($(date -u +%T)) ==="
$AUX scripts/phase1-train-receiver.py --run-dir "$R" --seed 20260902 --gate1-threshold 0.80; echo "exit=$?"
echo "=== ASR validation originals x3 ($(date -u +%T)) ==="
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs corpus/asr_jobs_validation.jsonl --output asr/validation_original.jsonl --repetitions 3; echo "exit=$?"
echo "=== gate 2 ($(date -u +%T)) ==="
$AUX scripts/phase1-evaluate.py --run-dir "$R" --mode gates --gate2-threshold 0.75 --n-boot 2000; echo "exit=$?"
cat "$R/receiver/gates_report.json" | head -60
echo DONE
