#!/usr/bin/env bash
# Fase 2A · Paso 10 · Variantes MIMI K=1,2,4,8 (+Opus, coste despreciable) y ASR ×3 para los 85 audios MInDS de
# validación de Fase 1. Reutiliza el código y el corpus de Fase 1 en la VM; escribe en /root/voiceexp-phase2/<run-id>/.
# Registra los hashes de las entradas reutilizadas. Solo datos públicos (MInDS-14, CC BY 4.0).
set +e
R1=/root/voiceexp-phase1/phase1-20260902T1630Z
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/logs" "$R/asr" "$R/inputs"
[ -e "$R/corpus" ] || ln -s "$R1/corpus" "$R/corpus"
echo "utc=$(date -u +%FT%TZ) run_id=$RUN_ID R=$R"
echo "=== input hashes (reused from phase 1) ==="
{ for f in corpus/corpus_manifest.jsonl corpus/split_manifest.json receiver/model.joblib receiver/receiver_report.json receiver/gates_report.json asr/validation_original.jsonl asr/campaign.jsonl variants/generation_report.json; do sha256sum "$R1/$f"; done; } | sed "s|$R1/||" | tee "$R/inputs/phase1-input-hashes.sha256"
echo "=== generate validation variants ($(date -u +%T)) ==="
cd "$R1/code" || exit 2
$VMIMI scripts/phase1-generate-variants.py --run-dir "$R" --roles validation --device cuda:0 --truncation-check-count 4; echo "exit=$?"
echo "=== ASR jobs (mimi only, role=validation) ==="
$AUX - "$R" <<'PY'
import json, sys
from pathlib import Path
R = Path(sys.argv[1])
rows = [json.loads(l) for l in (R / "variants" / "asr_jobs_campaign.jsonl").open(encoding="utf-8")]
keep = [dict(r, role="validation") for r in rows if r["condition"].startswith("mimi_")]
with (R / "variants" / "asr_jobs_validation_mimi.jsonl").open("w", encoding="utf-8") as f:
    for r in keep: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("jobs", len(keep))
PY
echo "=== ASR x3 ($(date -u +%T)) ==="
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs_validation_mimi.jsonl --output asr/validation_mimi.jsonl --repetitions 3; echo "exit=$?"
echo "=== package (sin WAV) → S3 listen/$RUN_ID/ ==="
cd "$R" && find . -type f ! -name SHA256SUMS ! -name '*.wav' ! -path './corpus/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
mkdir -p /root/voiceexp-phase2/export
OUT=/root/voiceexp-phase2/export/$RUN_ID-validation.tgz
tar czf "$OUT" --exclude='*.wav' --exclude='./corpus' -C "$R" .
sha256sum "$OUT" | tee "$OUT.sha256"
aws s3 cp "$OUT" "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/$(basename "$OUT")" --only-show-errors && aws s3 cp "$OUT.sha256" "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/$(basename "$OUT").sha256" --only-show-errors && echo "uploaded"
du -sh "$R"
echo DONE
