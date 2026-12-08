#!/usr/bin/env bash
# Paso 82 · Tarballs separados para descarga por trozos vía SSM (sin túnel, sin S3).
set +e
cd "$R" || exit 2
mkdir -p "$R/export"
tar czf "$R/export/essentials.tgz" --exclude='*.wav' --exclude='./upload' --exclude='./code' --exclude='./.pytest-tmp' --exclude='./.pytest_cache' --exclude='./export' -C "$R" .
tar czf "$R/export/synthetic-wavs.tgz" -C "$R" $(cd "$R" && ls smoke/run-*/*.wav probe/run-P2/*.wav 2>/dev/null)
tar czf "$R/export/speech-s01-s03.tgz" -C "$R" $(cd "$R" && ls speech/run-S2/s01/K*.wav speech/run-S2/s03/K*.wav 2>/dev/null)
for f in essentials synthetic-wavs speech-s01-s03; do echo "$f $(stat -c %s "$R/export/$f.tgz") $(sha256sum "$R/export/$f.tgz" | awk '{print $1}')"; done
