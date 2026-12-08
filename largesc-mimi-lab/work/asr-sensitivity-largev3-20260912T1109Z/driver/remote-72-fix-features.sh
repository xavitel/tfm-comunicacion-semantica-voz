#!/usr/bin/env bash
# Paso 72 · rehace features_validation con las mismas condiciones que el historico
# (mimi_k1..k8 + original; la validacion de 2A nunca tuvo variantes Opus) y reempaqueta.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
CODE="$R/code"; export PYTHONPATH="$CODE/src"
P2A=/root/voiceexp-phase2/phase2a-20260902T1900Z
S1="$R/shadow/p1"; S2A="$R/shadow/p2a"
cd "$CODE"

$AUX scripts/phase2-extract-features.py --phase1-run "$S1" --split validation \
  --asr "$R/asr/p1_validation.jsonl" --asr "$R/asr/p2a_validation.jsonl" \
  --variants-dir "$P2A/variants" \
  --conditions mimi_k1 mimi_k2 mimi_k4 mimi_k8 original \
  --out "$S2A/features/features_validation.jsonl"
rc=$?
echo "rc_features_validation=$rc"
echo "filas=$(wc -l < "$S2A/features/features_validation.jsonl")"
[ "$rc" = "0" ] || exit "$rc"

echo "=== reempaquetado"
cd "$R" && rm -rf upload && mkdir -p upload
tar -czf upload/asr-largev3.tgz asr
tar -czf upload/metrics-shadow.tgz --exclude='*.wav' \
  shadow/p1/eval shadow/p1/receiver shadow/p2a/eval shadow/p2a/features shadow/p2b/eval shadow/p2c/eval
tar -czf upload/inventory-verification.tgz inventory verification logs
cd upload && sha256sum *.tgz > SHA256SUMS && cat SHA256SUMS
S3="s3://largesc-lab-154281998833-20260812/listen/$RUN_ID"
for f in *.tgz SHA256SUMS; do aws s3 cp "$f" "$S3/$f" --region eu-south-2 >/dev/null || echo "UPLOAD_FAIL $f"; done
ls -l
echo "=== FIX_72_DONE"
