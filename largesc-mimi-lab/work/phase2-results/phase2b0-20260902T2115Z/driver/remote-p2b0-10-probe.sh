#!/usr/bin/env bash
# Fase 2B-0 · Sonda de decodificación con K variable (mezcla de latentes) + ASR (1 repetición) sobre los WAV producidos.
# Reutiliza código y corpus de la Fase 1 en la VM. Solo datos públicos (MInDS-14/FLEURS).
set +e
R1=/root/voiceexp-phase1/phase1-20260902T1630Z
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/logs" "$R/asr"
echo "utc=$(date -u +%FT%TZ) run_id=$RUN_ID R=$R"
cd "$R1/code" || exit 2
echo "=== probe ($(date -u +%T)) ==="
$VMIMI scripts/phase2b0-latent-mix-probe.py --run-dir "$R" --phase1-run "$R1" --device cuda:0 --n-minds 6 --n-fleurs 4 --min-duration 8.0; echo "exit=$?"
echo "=== ASR x1 ($(date -u +%T)) ==="
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs probe/asr_jobs.jsonl --output asr/probe.jsonl --repetitions 1; echo "exit=$?"
echo "=== determinism spot check (5 jobs x 3 reps) ==="
head -5 "$R/probe/asr_jobs.jsonl" > "$R/probe/asr_jobs_spot.jsonl"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs probe/asr_jobs_spot.jsonl --output asr/probe_spot3.jsonl --repetitions 3; echo "exit=$?"
echo "=== package → S3 listen/$RUN_ID/ ==="
cd "$R" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
mkdir -p /root/voiceexp-phase2/export
OUT=/root/voiceexp-phase2/export/$RUN_ID-probe.tgz
tar czf "$OUT" -C "$R" . && sha256sum "$OUT" | tee "$OUT.sha256"
aws s3 cp "$OUT" "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/$(basename "$OUT")" --only-show-errors && aws s3 cp "$OUT.sha256" "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/$(basename "$OUT").sha256" --only-show-errors && echo uploaded
du -sh "$R"; echo DONE
