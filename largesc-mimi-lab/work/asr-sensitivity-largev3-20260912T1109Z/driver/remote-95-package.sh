#!/usr/bin/env bash
# Paso 95 · empaqueta ASR, metricas y verificacion, y los sube a S3 listen/<run-id>/.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
S3="s3://largesc-lab-154281998833-20260812/listen/$RUN_ID"
cd "$R"
rm -rf upload && mkdir -p upload

echo "=== ASR nuevo"
tar -czf upload/asr-largev3.tgz asr
echo "=== metricas de los runs sombra (sin enlaces a WAV historicos)"
tar -czf upload/metrics-shadow.tgz \
  --exclude='*.wav' \
  shadow/p1/eval shadow/p1/receiver shadow/p2a/eval shadow/p2a/features \
  shadow/p2b/eval shadow/p2c/eval 2>/dev/null
echo "=== inventario y verificacion"
tar -czf upload/inventory-verification.tgz inventory verification logs

cd upload && sha256sum *.tgz > SHA256SUMS && cat SHA256SUMS && ls -l
for f in *.tgz SHA256SUMS; do aws s3 cp "$f" "$S3/$f" --region eu-south-2 >/dev/null || echo "UPLOAD_FAIL $f"; done
aws s3 ls "$S3/" --region eu-south-2
echo "=== PACKAGE_95_DONE"
