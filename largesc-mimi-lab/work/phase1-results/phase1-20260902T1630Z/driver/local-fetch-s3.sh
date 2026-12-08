#!/usr/bin/env bash
# Recuperación local de los artefactos de la Fase 1 desde el prefijo S3 autorizado (listen/<run-id>/).
# Descarga los tarballs, verifica SHA-256 contra <run-id>.SHA256SUMS y extrae el tarball completo en run/.
# Uso: bash local-fetch-s3.sh [full|core|gallery]   (por defecto: full)
set -eu
RUN_ID="${RUN_ID:-phase1-20260902T1630Z}"
BUCKET="${BUCKET:-largesc-lab-154281998833-20260812}"
PREFIX="listen/$RUN_ID"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHAT="${1:-full}"
mkdir -p "$HERE/s3-download"
cd "$HERE/s3-download"
aws s3 cp "s3://$BUCKET/$PREFIX/$RUN_ID.SHA256SUMS" . --only-show-errors
aws s3 cp "s3://$BUCKET/$PREFIX/$RUN_ID-$WHAT.tgz" . --only-show-errors
grep " $RUN_ID-$WHAT.tgz\$" "$RUN_ID.SHA256SUMS" | sha256sum -c -
mkdir -p "$HERE/run"
tar xzf "$RUN_ID-$WHAT.tgz" -C "$HERE/run"
echo "extraído en $HERE/run ($(find "$HERE/run" -type f | wc -l) archivos)"
