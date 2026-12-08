#!/usr/bin/env bash
# Fase 2C · ventana 1: (T6) recuperación de los WAV K=2/K=4 de validación de 2A, smoke R4/R5 y diagnóstico R2 con ASR.
# Solo datos públicos. No arranca/detiene/reconfigura la instancia.
set +e
R1=/root/voiceexp-phase1/phase1-20260902T1630Z
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
P2B=/root/voiceexp-phase2/phase2b-lite-20260902T2150Z
P2A=/root/voiceexp-phase2/phase2a-20260902T1900Z
BUCKET=largesc-lab-154281998833-20260812
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/logs" "$R/asr" "$R/stimuli"
echo "utc=$(date -u +%FT%TZ) run_id=$RUN_ID R=$R"
echo "=== inputs ==="
for p in "$P2B/plan/masks.jsonl" "$P2B/variants" "$P2A/variants" "$R1/variants" "$R/code/scripts/phase2c-generate.py" "$R/code/src/largesc_mimi_lab/phase2c.py"; do [ -e "$p" ] && echo "ok  $p" || echo "MISSING $p"; done
echo "masks sha256: $(sha256sum "$P2B/plan/masks.jsonl" | awk '{print $1}')"
echo "2B-Lite wavs on disk: $(find "$P2B/variants" -name '*.wav' | wc -l)"
df -h / | tail -1; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

echo "=== T6: WAV K=2/K=4 de validación (2A) ==="
cd "$P2A" || exit 2
find variants -type f \( -name 'mimi_k2.wav' -o -name 'mimi_k4.wav' \) | sort > "$R/stimuli/list.txt"
echo "files=$(wc -l < "$R/stimuli/list.txt")"
xargs -a "$R/stimuli/list.txt" sha256sum > "$R/stimuli/SHA256SUMS.validation-k2k4"
tar czf "$R/stimuli/validation-k2k4.tgz" -T "$R/stimuli/list.txt" && sha256sum "$R/stimuli/validation-k2k4.tgz" | tee "$R/stimuli/validation-k2k4.tgz.sha256"
for f in "$R/stimuli/validation-k2k4.tgz" "$R/stimuli/validation-k2k4.tgz.sha256" "$R/stimuli/SHA256SUMS.validation-k2k4"; do aws s3 cp "$f" "s3://$BUCKET/listen/phase2h0-stimuli-$RUN_ID/$(basename "$f")" --only-show-errors && echo "uploaded $(basename "$f")"; done

cd "$R/code" || exit 2
echo "=== smoke R4/R5 ($(date -u +%T)) ==="
$VMIMI scripts/phase2c-generate.py --run-dir "$R" --phase1-run "$R1" --phase2b-run "$P2B" --stage smoke --dev-variants "$P2A/variants" --dev-samples 3 --device cuda:0 > "$R/logs/gen_smoke.jsonl" 2> "$R/logs/gen_smoke.err"; echo "exit=$?"
tail -1 "$R/logs/gen_smoke.jsonl" | cut -c1-3000; tail -c 1500 "$R/logs/gen_smoke.err"
echo "=== diagnostic R2 + identidad ($(date -u +%T)) ==="
$VMIMI scripts/phase2c-generate.py --run-dir "$R" --phase1-run "$R1" --phase2b-run "$P2B" --stage diagnostic --device cuda:0 > "$R/logs/gen_diag.jsonl" 2> "$R/logs/gen_diag.err"; echo "exit=$?"
tail -1 "$R/logs/gen_diag.jsonl" | cut -c1-2000; tail -c 1500 "$R/logs/gen_diag.err"
cd "$R1/code" || exit 2
echo "=== ASR diagnóstico + smoke ($(date -u +%T)) ==="
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs_diagnostic.jsonl --output asr/diagnostic.jsonl --repetitions 1 > "$R/logs/asr_diag.out" 2> "$R/logs/asr_diag.err"; echo "exit=$?"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs smoke/asr_jobs_smoke.jsonl --output asr/smoke.jsonl --repetitions 1 > "$R/logs/asr_smoke.out" 2> "$R/logs/asr_smoke.err"; echo "exit=$?"
echo "asr rows: diag=$(wc -l < "$R/asr/diagnostic.jsonl") smoke=$(wc -l < "$R/asr/smoke.jsonl")"
echo "=== package step10 ($(date -u +%T)) ==="
cd "$R" && tar czf /root/voiceexp-phase2/export/$RUN_ID-step10.tgz generation_report_smoke.json generation_report_diagnostic.json asr/diagnostic.jsonl asr/diagnostic.report.json asr/smoke.jsonl variants/asr_jobs_diagnostic.jsonl smoke/asr_jobs_smoke.jsonl stimuli/SHA256SUMS.validation-k2k4 logs && sha256sum /root/voiceexp-phase2/export/$RUN_ID-step10.tgz | tee /root/voiceexp-phase2/export/$RUN_ID-step10.tgz.sha256
aws s3 cp /root/voiceexp-phase2/export/$RUN_ID-step10.tgz "s3://$BUCKET/listen/$RUN_ID/" --only-show-errors && aws s3 cp /root/voiceexp-phase2/export/$RUN_ID-step10.tgz.sha256 "s3://$BUCKET/listen/$RUN_ID/" --only-show-errors && echo uploaded
du -sh "$R"; echo "DONE $(date -u +%T)"
