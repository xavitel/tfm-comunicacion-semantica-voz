#!/usr/bin/env bash
# Paso 71 · rescoring de 2A, 2B-Lite y 2C con el codigo de evaluacion subido a $R/code.
# Corrige el paso 70: los evaluadores de fase 2 no existen en el arbol de codigo de Fase 1.
# Propaga errores: si un evaluador falla, el paso falla.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
CODE="$R/code"
P1=/root/voiceexp-phase1/phase1-20260902T1630Z
P2A=/root/voiceexp-phase2/phase2a-20260902T1900Z
P2B=/root/voiceexp-phase2/phase2b-lite-20260902T2150Z
P2C=/root/voiceexp-phase2/phase2c-20260904T1735Z
POL="$R/config/policy"
S1="$R/shadow/p1"
FAIL=0
cd "$CODE"
export PYTHONPATH="$CODE/src"

step() { echo; echo "############ $* $(date -u +%H:%M:%SZ)"; }
check() { if [ "$1" != "0" ]; then echo "!!! FALLO rc=$1 en $2"; FAIL=1; fi; }

step "0 · comprobacion de codigo"
ls scripts/ && $AUX -c "import largesc_mimi_lab.phase2, largesc_mimi_lab.phase2b, largesc_mimi_lab.phase2c; print('modulos fase2 ok')"
check $? "import modulos"
[ -s "$S1/eval/per_sample_condition.csv" ] || { echo "falta el eval sombra de Fase 1"; exit 3; }

step "2A · features large-v3"
S2A="$R/shadow/p2a"; rm -rf "$S2A"; mkdir -p "$S2A/features" "$S2A/eval"
$AUX scripts/phase2-extract-features.py --phase1-run "$S1" --split validation \
  --asr "$R/asr/p1_validation.jsonl" --asr "$R/asr/p2a_validation.jsonl" \
  --variants-dir "$P2A/variants" \
  --out "$S2A/features/features_validation.jsonl"; check $? "features validation"
$AUX scripts/phase2-extract-features.py --phase1-run "$S1" --split eval \
  --asr "$R/asr/p1_campaign.jsonl" \
  --out "$S2A/features/features_eval.jsonl"; check $? "features eval"

step "2A · politica congelada sobre el receptor large-v3"
$AUX scripts/phase2-evaluate-policy.py --phase1-run "$S1" \
  --features "$S2A/features/features_eval.jsonl" \
  --policy "$POL/policy.json" --policy-manifest "$POL/policy_manifest.json" \
  --out-dir "$S2A/eval" --n-boot 2000 --n-perm 2000 --seed 20260902 --no-gallery; check $? "politica 2A"

step "2B-Lite · rescoring"
S2B="$R/shadow/p2b"; rm -rf "$S2B"; mkdir -p "$S2B/asr" "$S2B/plan" "$S2B/eval"
cp "$P2B/plan/plan.json" "$P2B/plan/masks.jsonl" "$S2B/plan/"
cp "$P2B/generation_report.json" "$S2B/"
ln -sfn "$P2B/variants" "$S2B/variants"
ln -sfn "$R/asr/p2b_lossy.jsonl" "$S2B/asr/lossy.jsonl"
ln -sfn "$R/asr/p2b_spot.jsonl" "$S2B/asr/lossy_spot3.jsonl"
$AUX scripts/phase2b-evaluate.py --run "$S2B" --phase1-run "$S1" \
  --policy "$POL/policy.json" --policy-manifest "$POL/policy_manifest.json" \
  --out-dir "$S2B/eval" --seed 20260902 --no-figures; check $? "2B-Lite"

step "2C · rescoring"
S2C="$R/shadow/p2c"; rm -rf "$S2C"; mkdir -p "$S2C/asr" "$S2C/eval"
cp "$P2C/generation_report_diagnostic.json" "$P2C/generation_report_main.json" "$S2C/"
ln -sfn "$P2C/variants" "$S2C/variants"
ln -sfn "$R/asr/p2c_diagnostic.jsonl" "$S2C/asr/diagnostic.jsonl"
ln -sfn "$R/asr/p2c_main.jsonl" "$S2C/asr/main.jsonl"
ln -sfn "$R/asr/p2c_spot.jsonl" "$S2C/asr/main_spot3.jsonl"
$AUX scripts/phase2c-evaluate.py --run "$S2C" --phase2b-run "$S2B" --phase1-run "$S1" \
  --policy "$POL/policy.json" --policy-manifest "$POL/policy_manifest.json" \
  --protocol "$R/config/protocol.json" --out-dir "$S2C/eval" --n-boot 2000 --seed 20260904 --no-figures
check $? "2C"

step "artefactos"
for d in "$S2A/features" "$S2A/eval" "$S2B/eval" "$S2C/eval"; do echo "-- $d"; ls "$d" 2>/dev/null | head -14; done
echo "=== RESCORE_71 FAIL=$FAIL"
exit "$FAIL"
