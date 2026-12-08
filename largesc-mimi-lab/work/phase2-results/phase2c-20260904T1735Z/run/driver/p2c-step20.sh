#!/usr/bin/env bash
# Fase 2C · ventana 2: matriz principal (R8/U8/X8, AR/AX K=2/K=4, Opus-FEC) + ASR + empaquetado a S3.
# Variables: GEN_FLAGS (p. ej. "--skip-adaptive" para el cierre reducido R3, "--skip-opus-fec" si el smoke R5 falla).
set +e
R1=/root/voiceexp-phase1/phase1-20260902T1630Z
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
P2B=/root/voiceexp-phase2/phase2b-lite-20260902T2150Z
BUCKET=largesc-lab-154281998833-20260812
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/logs" "$R/asr"
GEN_FLAGS="${GEN_FLAGS:---skip-opus-fec}"
echo "utc=$(date -u +%FT%TZ) run_id=$RUN_ID R=$R GEN_FLAGS=$GEN_FLAGS"
cd "$R/code" || exit 2
echo "=== main generation ($(date -u +%T)) ==="
if [ -f "$R/generation_report_main.json" ] && grep -q '"status": "passed"' "$R/generation_report_main.json"; then echo "generation already done: skipping (resume)"; else
$VMIMI scripts/phase2c-generate.py --run-dir "$R" --phase1-run "$R1" --phase2b-run "$P2B" --stage main --device cuda:0 $GEN_FLAGS > "$R/logs/gen_main.jsonl" 2> "$R/logs/gen_main.err"; echo "exit=$?"
fi
tail -1 "$R/logs/gen_main.jsonl" | cut -c1-2000; tail -c 1500 "$R/logs/gen_main.err"
echo "jobs=$(wc -l < "$R/variants/asr_jobs_main.jsonl")"
cd "$R1/code" || exit 2
echo "=== ASR main ($(date -u +%T)) ==="
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs_main.jsonl --output asr/main.jsonl --repetitions 1 > "$R/logs/asr_main.out" 2> "$R/logs/asr_main.err"; echo "exit=$?"
tail -c 600 "$R/logs/asr_main.out"
echo "=== determinism spot (10 x 3) ($(date -u +%T)) ==="
awk 'NR % 1080 == 1' "$R/variants/asr_jobs_main.jsonl" | head -10 > "$R/variants/asr_jobs_spot.jsonl"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs_spot.jsonl --output asr/main_spot3.jsonl --repetitions 3 > "$R/logs/asr_spot.out" 2> "$R/logs/asr_spot.err"; echo "exit=$?"
echo "=== package ($(date -u +%T)) ==="
cd "$R" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
mkdir -p /root/voiceexp-phase2/export
RES=/root/voiceexp-phase2/export/$RUN_ID-results.tgz
WAV=/root/voiceexp-phase2/export/$RUN_ID-wavs.tgz
tar czf "$RES" -C "$R" --exclude='./variants/*/*.wav' --exclude='./smoke/*/*.wav' --exclude='./stimuli/*.tgz' . && sha256sum "$RES" | tee "$RES.sha256"
cd "$R" && { find variants -name '*.wav'; find smoke -name '*.wav'; } | sort | tar czf "$WAV" -T - && sha256sum "$WAV" | tee "$WAV.sha256"
echo "wavs in tar: $(tar tzf "$WAV" | wc -l)"
for f in "$RES" "$RES.sha256" "$WAV" "$WAV.sha256"; do aws s3 cp "$f" "s3://$BUCKET/listen/$RUN_ID/$(basename "$f")" --only-show-errors && echo "uploaded $(basename "$f")"; done
aws s3 ls "s3://$BUCKET/listen/$RUN_ID/"
du -sh "$R"; echo "DONE $(date -u +%T)"
