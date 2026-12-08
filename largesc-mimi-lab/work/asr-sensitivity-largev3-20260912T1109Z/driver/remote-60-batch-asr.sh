#!/usr/bin/env bash
# Motor de ejecucion ASR large-v3 sobre manifiestos historicos. PLAN se sustituye al generar cada paso.
# Nunca escribe dentro de los arboles historicos: --output y el informe van al directorio de sensibilidad.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
ASR_PY=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=$($ASR_PY -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib"
CODE=/root/voiceexp-phase1/phase1-20260902T1630Z/code
P1=/root/voiceexp-phase1/phase1-20260902T1630Z
P2A=/root/voiceexp-phase2/phase2a-20260902T1900Z
P2AP=/root/voiceexp-phase2/phase2a-20260902T1900Z-private
P2B=/root/voiceexp-phase2/phase2b-lite-20260902T2150Z
P2C=/root/voiceexp-phase2/phase2c-20260904T1735Z
mkdir -p "$R/asr" "$R/logs"

PLAN="p2a_validation:1 p2a_private:1 p2b_lossy:1 p2c_diagnostic:1 p2c_main:1 p1_validation:3 p1_campaign:3 p2a_validation:3 p2a_private:3"

block_root() { case "$1" in
  p1_validation|p1_campaign) echo "$P1";;
  p2a_validation) echo "$P2A";;
  p2a_private) echo "$P2AP";;
  p2b_lossy) echo "$P2B";;
  p2c_diagnostic|p2c_main) echo "$P2C";;
  *) echo ""; return 1;; esac; }

block_manifest() { case "$1" in
  p1_validation) echo "corpus/asr_jobs_validation.jsonl";;
  p1_campaign) echo "variants/asr_jobs_campaign.jsonl";;
  p2a_validation) echo "variants/asr_jobs_validation_mimi.jsonl";;
  p2a_private) echo "variants/asr_jobs_campaign.jsonl";;
  p2b_lossy) echo "variants/asr_jobs.jsonl";;
  p2c_diagnostic) echo "variants/asr_jobs_diagnostic.jsonl";;
  p2c_main) echo "variants/asr_jobs_main.jsonl";;
  *) echo ""; return 1;; esac; }

cd "$CODE"
for item in $PLAN; do
  block="${item%%:*}"; reps="${item##*:}"
  root=$(block_root "$block"); man=$(block_manifest "$block")
  echo "=========== $block reps=$reps root=$root manifest=$man  $(date -u +%H:%M:%SZ)"
  $ASR_PY scripts/phase1-asr.py \
    --run-dir "$root" \
    --jobs "$root/$man" \
    --output "$R/asr/$block.jsonl" \
    --model large-v3 --repetitions "$reps"
  rc=$?
  echo "--- $block rc=$rc rows=$(wc -l < "$R/asr/$block.jsonl") $(date -u +%H:%M:%SZ)"
  echo "{\"block\":\"$block\",\"reps\":$reps,\"rc\":$rc,\"rows\":$(wc -l < "$R/asr/$block.jsonl"),\"utc\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$R/asr/checkpoints.jsonl"
  [ "$rc" = "0" ] || { echo "BLOCK_FAILED $block"; exit "$rc"; }
done
echo "=== ASR_RUN_DONE FULL"
