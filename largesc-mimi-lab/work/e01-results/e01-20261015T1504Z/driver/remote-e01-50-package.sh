#!/usr/bin/env bash
# E01 · cierre del paso 8 del RUNBOOK: SHA256SUMS del run y paquete sin WAV; subida a S3 (listen/$RUN_ID/).
# Los WAV se archivan aparte, como en 2C, si hay disco; si no, se conservan en el disco de la VM.
set -u
BUCKET=largesc-lab-154281998833-20260812
EXP=/root/voiceexp-e01
cd "$R" || exit 2
echo "=== SHA256SUMS $(date -u +%T)"
find . -path ./code -prune -o -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
wc -l SHA256SUMS
tar czf "$EXP/$RUN_ID-results.tgz" -C "$R" --exclude='*.wav' . && sha256sum "$EXP/$RUN_ID-results.tgz" | tee "$EXP/$RUN_ID-results.tgz.sha256" || exit 51
ls -la "$EXP/$RUN_ID-results.tgz"
for f in "$EXP/$RUN_ID-results.tgz" "$EXP/$RUN_ID-results.tgz.sha256"; do aws s3 cp "$f" "s3://$BUCKET/listen/$RUN_ID/$(basename "$f")" --only-show-errors && echo "subido $(basename "$f")" || exit 52; done
NW=$(find . -name '*.wav' | wc -l); WAVGB=$(du -sb --exclude=code . | awk '{printf "%.1f", $1/1e9}'); FREE=$(df --output=avail -B1G /root | tail -1 | tr -d ' ')
echo "wav=$NW run_GB=$WAVGB libres_GB=$FREE"
if [ "$FREE" -gt 25 ]; then
  find . -name '*.wav' | sort | tar czf "$EXP/$RUN_ID-wavs.tgz" -T - && sha256sum "$EXP/$RUN_ID-wavs.tgz" | tee "$EXP/$RUN_ID-wavs.tgz.sha256"
  for f in "$EXP/$RUN_ID-wavs.tgz" "$EXP/$RUN_ID-wavs.tgz.sha256"; do aws s3 cp "$f" "s3://$BUCKET/listen/$RUN_ID/$(basename "$f")" --only-show-errors && echo "subido $(basename "$f")"; done
  echo "wavs en tar: $(tar tzf "$EXP/$RUN_ID-wavs.tgz" | wc -l)"
  rm -f "$EXP/$RUN_ID-wavs.tgz"
else
  echo "sin disco para archivar WAV; se conservan en $R"
fi
aws s3 ls "s3://$BUCKET/listen/$RUN_ID/"
df -h /root; echo "PACKAGE_OK $(date -u +%T)"
