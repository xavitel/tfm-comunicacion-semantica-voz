#!/usr/bin/env bash
# Descarga los artefactos de la sensibilidad desde S3 y verifica hashes en local.
set -uo pipefail
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
RUN_ID="${RUN_ID:-asr-sensitivity-largev3-20260912T1109Z}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S3="s3://largesc-lab-154281998833-20260812/listen/$RUN_ID"
mkdir -p "$HERE/s3-download" "$HERE/metrics/shadow"

aws s3 cp "$S3/" "$HERE/s3-download/" --recursive --exclude "inventory/*" --region eu-south-2 --only-show-errors
cd "$HERE/s3-download" && sha256sum -c SHA256SUMS
tar xzf asr-largev3.tgz -C "$HERE"
tar xzf inventory-verification.tgz -C "$HERE"
tar xzf metrics-shadow.tgz -C "$HERE/metrics/shadow" --strip-components=1
echo "--- descargado:"
find "$HERE/asr" -name '*.jsonl' | wc -l
find "$HERE/metrics/shadow" -type f | wc -l
