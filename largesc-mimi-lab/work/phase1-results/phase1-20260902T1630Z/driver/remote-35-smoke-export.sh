#!/usr/bin/env bash
# Paso 35 · Exporta el smoke (láminas, figuras, manifiestos y los WAV de las 4 muestras) a S3 bajo listen/<run-id>/ para inspección local.
# Solo material derivado de FLEURS/MInDS-14 (CC BY 4.0).
set +e
BUCKET=largesc-lab-154281998833-20260812
PREFIX="listen/$RUN_ID"
mkdir -p /root/voiceexp-phase1/export
OUT=/root/voiceexp-phase1/export/$RUN_ID-smoke.tgz
cd "$R" && tar czf "$OUT" smoke/inspection smoke/eval smoke/gallery smoke/corpus/corpus_manifest.jsonl smoke/corpus/split_manifest.json smoke/corpus/exclusions.jsonl smoke/corpus/prepare_report.json smoke/receiver/receiver_report.json smoke/receiver/gates_report.json smoke/asr smoke/variants smoke/verification 2>/dev/null
ls -la "$OUT"; sha256sum "$OUT" | tee "$OUT.sha256"
aws s3 cp "$OUT" "s3://$BUCKET/$PREFIX/$(basename "$OUT")" --only-show-errors && aws s3 cp "$OUT.sha256" "s3://$BUCKET/$PREFIX/$(basename "$OUT").sha256" --only-show-errors && echo "uploaded s3://$BUCKET/$PREFIX/$(basename "$OUT")"
echo DONE
