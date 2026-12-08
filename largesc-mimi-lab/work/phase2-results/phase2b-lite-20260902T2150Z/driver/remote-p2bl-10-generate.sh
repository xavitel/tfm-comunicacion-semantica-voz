#!/usr/bin/env bash
# Fase 2B-Lite · Generación de variantes bajo pérdidas (mezcla de latentes + Opus PLC) + ASR (1 repetición) + empaquetado a S3.
# Solo datos públicos (MInDS-14/FLEURS de la Fase 1). No arranca/detiene/reconfigura la instancia.
set +e
R1=/root/voiceexp-phase1/phase1-20260902T1630Z
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
BUCKET=largesc-lab-154281998833-20260812
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/logs" "$R/asr"
echo "utc=$(date -u +%FT%TZ) run_id=$RUN_ID R=$R"
echo "masks sha256: $(sha256sum "$R/plan/masks.jsonl" | awk '{print $1}')"
cd "$R/code" || exit 2
echo "=== generate ($(date -u +%T)) ==="
$VMIMI scripts/phase2b-generate-lossy.py --run-dir "$R" --phase1-run "$R1" --masks "$R/plan/masks.jsonl" --device cuda:0 > "$R/logs/generate.jsonl" 2> "$R/logs/generate.err"; echo "exit=$?"
tail -1 "$R/logs/generate.jsonl"; tail -c 1500 "$R/logs/generate.err"
echo "jobs=$(wc -l < "$R/variants/asr_jobs.jsonl")"
cd "$R1/code" || exit 2
echo "=== ASR x1 ($(date -u +%T)) ==="
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs.jsonl --output asr/lossy.jsonl --repetitions 1 > "$R/logs/asr.out" 2> "$R/logs/asr.err"; echo "exit=$?"
tail -c 800 "$R/logs/asr.out"
echo "=== determinism spot check (10 jobs x 3 reps) ($(date -u +%T)) ==="
awk 'NR % 840 == 1' "$R/variants/asr_jobs.jsonl" | head -10 > "$R/variants/asr_jobs_spot.jsonl"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs_spot.jsonl --output asr/lossy_spot3.jsonl --repetitions 3 > "$R/logs/asr_spot.out" 2> "$R/logs/asr_spot.err"; echo "exit=$?"
echo "=== package ($(date -u +%T)) ==="
cd "$R" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
mkdir -p /root/voiceexp-phase2/export
RES=/root/voiceexp-phase2/export/$RUN_ID-results.tgz
WAV=/root/voiceexp-phase2/export/$RUN_ID-wavs.tgz
tar czf "$RES" -C "$R" --exclude='variants/*/*.wav' . && sha256sum "$RES" | tee "$RES.sha256"
tar czf "$WAV" -C "$R" --wildcards 'variants/*/*.wav' && sha256sum "$WAV" | tee "$WAV.sha256"
ls -la /root/voiceexp-phase2/export/
for f in "$RES" "$RES.sha256" "$WAV" "$WAV.sha256"; do aws s3 cp "$f" "s3://$BUCKET/listen/$RUN_ID/$(basename "$f")" --only-show-errors && echo "uploaded $(basename "$f")"; done
du -sh "$R"; echo "DONE $(date -u +%T)"
