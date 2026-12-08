#!/usr/bin/env bash
# Fase 2B-Lite · Re-empaqueta correctamente los WAV (el patrón --wildcards no se expande al crear) y sobreescribe el objeto S3.
set +e
BUCKET=largesc-lab-154281998833-20260812
WAV=/root/voiceexp-phase2/export/$RUN_ID-wavs.tgz
ls -la /root/voiceexp-phase2/export/
rm -f "$WAV" "$WAV.sha256"
cd "$R" && find variants -name '*.wav' -print0 | sort -z | tar czf "$WAV" --null -T - && sha256sum "$WAV" | tee "$WAV.sha256"
echo "wavs in tar: $(tar tzf "$WAV" | wc -l)"
for f in "$WAV" "$WAV.sha256"; do aws s3 cp "$f" "s3://$BUCKET/listen/$RUN_ID/$(basename "$f")" --only-show-errors && echo "uploaded $(basename "$f")"; done
aws s3 ls "s3://$BUCKET/listen/$RUN_ID/"
echo "DONE $(date -u +%T)"
