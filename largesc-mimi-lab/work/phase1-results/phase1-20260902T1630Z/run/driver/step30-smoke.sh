#!/usr/bin/env bash
# Paso 30 · Smoke extremo a extremo en la VM (2 FLEURS + 2 intenciones MInDS, 8 condiciones, ASR ×3, puertas, evaluación, verificación, láminas).
set +e
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
S="$R/smoke"; rm -rf "$S"; mkdir -p "$S"
cd "$R/code" || exit 2
step() { echo; echo "=== $1 ($(date -u +%T)) ==="; }
step prepare;        HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 $AUX scripts/phase1-prepare-corpus.py --run-dir "$S" --smoke --hf-cache-dir /root/voiceexp-phase1/hf-datasets-cache; echo "exit=$?"
step train;          $AUX scripts/phase1-train-receiver.py --run-dir "$S"; echo "exit=$?"
step asr-validation; LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$S" --jobs corpus/asr_jobs_validation.jsonl --output asr/validation_original.jsonl; echo "exit=$?"
step gates;          $AUX scripts/phase1-evaluate.py --run-dir "$S" --mode gates --n-boot 500; echo "exit=$?"
step generate;       $VMIMI scripts/phase1-generate-variants.py --run-dir "$S" --device cuda:0 --truncation-check-count 4; echo "exit=$?"
step asr-campaign;   LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$S" --jobs variants/asr_jobs_campaign.jsonl --output asr/campaign.jsonl; echo "exit=$?"
step evaluate;       $AUX scripts/phase1-evaluate.py --run-dir "$S" --mode campaign --n-boot 500; echo "exit=$?"
step verify;         $AUX scripts/phase1-verify-run.py --run-dir "$S" --expect-fleurs 2 --expect-minds 2 --expect-validation 2 --require-eval --require-asr --require-variants; echo "exit=$?"
step inspect;        $AUX scripts/phase1-inspect-wavs.py --run-dir "$S" --max-samples 4; echo "exit=$?"
step summary
cat "$S/eval/SUMMARY.md" 2>/dev/null | head -60
echo; echo "--- transcripciones ASR del smoke (rep 1) ---"
$AUX - "$S" <<'PY'
import json, sys
from pathlib import Path
s = Path(sys.argv[1])
rows = [json.loads(l) for l in (s / "asr" / "campaign.jsonl").open(encoding="utf-8")]
man = {json.loads(l)["sample_id"]: json.loads(l) for l in (s / "corpus" / "corpus_manifest.jsonl").open(encoding="utf-8")}
for r in sorted(rows, key=lambda r: (r["sample_id"], r["condition"], r["rep"])):
    if r["rep"] == 1:
        print(f"{r['sample_id']:32s} {r['condition']:9s} {r.get('seconds', 0):.2f}s | {r['text'][:110]}")
for sid, m in man.items():
    print("REF", sid, "|", m["reference_text_normalized"][:110])
PY
echo DONE
