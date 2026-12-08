#!/usr/bin/env bash
# Paso 70 · ASR de la campaña (venv-asr aislado): 100 audios × 8 condiciones × 3 repeticiones en pasadas completas.
set +e
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
echo "=== ASR campaign ($(date -u +%T)) ==="
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs_campaign.jsonl --output asr/campaign.jsonl --repetitions 3; echo "exit=$?"
echo "rows=$(wc -l < "$R/asr/campaign.jsonl")"
echo DONE
