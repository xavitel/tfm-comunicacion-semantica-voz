#!/usr/bin/env bash
# Paso 70 · rescoring completo con las transcripciones large-v3, en runs sombra.
# Cadena: Fase 1 -> 2A (features + politica congelada) -> 2B-Lite -> 2C.
# Los arboles historicos solo se leen; los ficheros pequenos se copian, nunca se escribe en ellos.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
CODE=/root/voiceexp-phase1/phase1-20260902T1630Z/code
P1=/root/voiceexp-phase1/phase1-20260902T1630Z
P2A=/root/voiceexp-phase2/phase2a-20260902T1900Z
P2B=/root/voiceexp-phase2/phase2b-lite-20260902T2150Z
P2C=/root/voiceexp-phase2/phase2c-20260904T1735Z
POL="$R/config/policy"
mkdir -p "$R/metrics" "$R/logs"
cd "$CODE"

step() { echo; echo "############ $* $(date -u +%H:%M:%SZ)"; }

# ---------------------------------------------------------------- Fase 1
step "shadow p1 (3 repeticiones)"
S1="$R/shadow/p1"; rm -rf "$S1"; mkdir -p "$S1/asr" "$S1/receiver" "$S1/eval"
ln -s "$P1/corpus" "$S1/corpus"; ln -s "$P1/variants" "$S1/variants"
cp "$P1/receiver/receiver_report.json" "$P1/receiver/model.joblib" "$S1/receiver/"
ln -s "$R/asr/p1_validation.jsonl" "$S1/asr/validation_original.jsonl"
ln -s "$R/asr/p1_campaign.jsonl" "$S1/asr/campaign.jsonl"
echo "rows val=$(wc -l < "$S1/asr/validation_original.jsonl") camp=$(wc -l < "$S1/asr/campaign.jsonl")"
$AUX scripts/phase1-evaluate.py --run-dir "$S1" --mode gates --reps 3 --no-gallery --no-figures; echo "rc_gates=$?"
$AUX scripts/phase1-evaluate.py --run-dir "$S1" --mode campaign --reps 3 --n-boot 2000 --seed 20260902 --no-gallery; echo "rc_campaign=$?"

# ---------------------------------------------------------------- 2A
step "2A · features large-v3 (validation y eval)"
S2A="$R/shadow/p2a"; rm -rf "$S2A"; mkdir -p "$S2A/features" "$S2A/eval"
$AUX scripts/phase2-extract-features.py --phase1-run "$S1" --split validation \
  --asr "$R/asr/p1_validation.jsonl" --asr "$R/asr/p2a_validation.jsonl" \
  --out "$S2A/features/features_validation.jsonl"; echo "rc_feat_val=$?"
$AUX scripts/phase2-extract-features.py --phase1-run "$S1" --split eval \
  --asr "$R/asr/p1_campaign.jsonl" \
  --out "$S2A/features/features_eval.jsonl"; echo "rc_feat_eval=$?"
step "2A · politica congelada aplicada al receptor large-v3 (contrafactual)"
$AUX scripts/phase2-evaluate-policy.py --phase1-run "$S1" \
  --features "$S2A/features/features_eval.jsonl" \
  --policy "$POL/policy.json" --policy-manifest "$POL/policy_manifest.json" \
  --out-dir "$S2A/eval" --n-boot 2000 --n-perm 2000 --seed 20260902 --no-gallery; echo "rc_policy=$?"

# ---------------------------------------------------------------- 2B-Lite
step "2B-Lite · rescoring"
S2B="$R/shadow/p2b"; rm -rf "$S2B"; mkdir -p "$S2B/asr" "$S2B/plan" "$S2B/eval"
cp "$P2B/plan/plan.json" "$P2B/plan/masks.jsonl" "$S2B/plan/"
cp "$P2B/generation_report.json" "$S2B/"
ln -s "$P2B/variants" "$S2B/variants"
ln -s "$R/asr/p2b_lossy.jsonl" "$S2B/asr/lossy.jsonl"
ln -s "$R/asr/p2b_spot.jsonl" "$S2B/asr/lossy_spot3.jsonl"
echo "rows lossy=$(wc -l < "$S2B/asr/lossy.jsonl") spot=$(wc -l < "$S2B/asr/lossy_spot3.jsonl")"
$AUX scripts/phase2b-evaluate.py --run "$S2B" --phase1-run "$S1" \
  --policy "$POL/policy.json" --policy-manifest "$POL/policy_manifest.json" \
  --out-dir "$S2B/eval" --seed 20260902; echo "rc_2b=$?"

# ---------------------------------------------------------------- 2C
step "2C · rescoring"
S2C="$R/shadow/p2c"; rm -rf "$S2C"; mkdir -p "$S2C/asr" "$S2C/eval"
cp "$P2C/generation_report_diagnostic.json" "$P2C/generation_report_main.json" "$S2C/"
ln -s "$P2C/variants" "$S2C/variants"
ln -s "$R/asr/p2c_diagnostic.jsonl" "$S2C/asr/diagnostic.jsonl"
ln -s "$R/asr/p2c_main.jsonl" "$S2C/asr/main.jsonl"
ln -s "$R/asr/p2c_spot.jsonl" "$S2C/asr/main_spot3.jsonl"
echo "rows diag=$(wc -l < "$S2C/asr/diagnostic.jsonl") main=$(wc -l < "$S2C/asr/main.jsonl") spot=$(wc -l < "$S2C/asr/main_spot3.jsonl")"
$AUX scripts/phase2c-evaluate.py --run "$S2C" --phase2b-run "$S2B" --phase1-run "$S1" \
  --policy "$POL/policy.json" --policy-manifest "$POL/policy_manifest.json" \
  --protocol "$R/config/protocol.json" --out-dir "$S2C/eval" --n-boot 2000 --seed 20260904; echo "rc_2c=$?"

step "resumen de artefactos"
for d in "$S1/eval" "$S1/receiver" "$S2A/eval" "$S2B/eval" "$S2C/eval"; do echo "-- $d"; ls "$d" | head -20; done
echo "=== RESCORE_70_DONE"
