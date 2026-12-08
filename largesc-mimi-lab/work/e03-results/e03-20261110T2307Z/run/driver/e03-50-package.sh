#!/usr/bin/env bash
# E03 · cierre: SHA256SUMS del run y paquete sin WAV; subida a S3 (listen/$RUN_ID/), como en E01.
# Todo se escribe dentro de $R (paquetes en $R/_pkg, excluido del sello y del tar, igual que upload/); solo se borra el tar
# de WAV de $R/_pkg tras subirlo. Fuera de $R no se escribe ni se borra nada.
set -u
: "${R:?}" "${RUN_ID:?}"
BUCKET=largesc-lab-154281998833-20260812
PKG="${R:?}/_pkg"
mkdir -p "$PKG"
cd "$R" || exit 2
echo "=== SHA256SUMS $(date -u +%T)"
find . \( -path ./code -o -path ./upload -o -path ./_pkg \) -prune -o -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
wc -l SHA256SUMS
tar czf "$PKG/$RUN_ID-results.tgz" -C "$R" --exclude='*.wav' --exclude='./upload' --exclude='./_pkg' . && (cd "$PKG" && sha256sum "$RUN_ID-results.tgz" | tee "$RUN_ID-results.tgz.sha256") || exit 51
ls -la "$PKG/$RUN_ID-results.tgz"
for f in "$PKG/$RUN_ID-results.tgz" "$PKG/$RUN_ID-results.tgz.sha256"; do aws s3 cp "$f" "s3://$BUCKET/listen/$RUN_ID/$(basename "$f")" --only-show-errors && echo "subido $(basename "$f")" || exit 52; done
NW=$(find . -path ./_pkg -prune -o -name '*.wav' -print | wc -l); FREE=$(df --output=avail -B1G /root | tail -1 | tr -d ' ')
echo "wav=$NW libres_GB=$FREE"
if [ "$FREE" -gt 25 ]; then
  find . -path ./_pkg -prune -o -name '*.wav' -print | sort | tar czf "$PKG/$RUN_ID-wavs.tgz" -T - && (cd "$PKG" && sha256sum "$RUN_ID-wavs.tgz" | tee "$RUN_ID-wavs.tgz.sha256")
  for f in "$PKG/$RUN_ID-wavs.tgz" "$PKG/$RUN_ID-wavs.tgz.sha256"; do aws s3 cp "$f" "s3://$BUCKET/listen/$RUN_ID/$(basename "$f")" --only-show-errors && echo "subido $(basename "$f")"; done
  echo "wavs en tar: $(tar tzf "$PKG/$RUN_ID-wavs.tgz" | wc -l)"
  rm -f -- "${PKG:?}/${RUN_ID:?}-wavs.tgz"
else
  echo "sin disco para archivar WAV; se conservan en $R"
fi
aws s3 ls "s3://$BUCKET/listen/$RUN_ID/"
df -h /root; echo "PACKAGE_OK $(date -u +%T)"
