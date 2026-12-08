#!/usr/bin/env bash
# Paso 90 · Empaquetado: config.json, environment.json, README, SHA256SUMS, tarballs y subida a S3 (prefijo exclusivo listen/<run-id>/).
# Solo sube resultados derivados de FLEURS/MInDS-14 (CC BY 4.0): sin audio privado, credenciales ni cachés de modelos.
set +e
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
BUCKET=largesc-lab-154281998833-20260812
PREFIX="listen/$RUN_ID"
cd "$R" || exit 2
echo "=== consolidar config/environment ($(date -u +%T)) ==="
$AUX - "$R" "$RUN_ID" <<'PY'
import json, sys, subprocess
from pathlib import Path
R = Path(sys.argv[1]); run_id = sys.argv[2]
def load(p):
    p = R / p
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
config = {
    "run_id": run_id,
    "title": "Benchmark de preservación lingüística y semántica en canal limpio (Fase 1)",
    "remote_root": str(R),
    "corpus": (load("corpus/prepare_report.json") or {}).get("config"),
    "split_parameters": (load("corpus/split_manifest.json") or {}).get("parameters"),
    "receiver": (load("receiver/receiver_report.json") or {}).get("config"),
    "asr_validation": (load("asr/validation_original.report.json") or {}).get("config"),
    "asr_campaign": (load("asr/campaign.report.json") or {}).get("config"),
    "generation": (load("variants/generation_report.json") or {}).get("config"),
    "bootstrap": (load("eval/summary.json") or {}).get("bootstrap"),
    "text_normalization": (load("eval/summary.json") or {}).get("text_normalization"),
    "conditions": ["original", "mimi_k1", "mimi_k2", "mimi_k4", "mimi_k8", "opus_6k", "opus_12k", "opus_24k"],
}
(R / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
env = {
    "inventory": (R / "environment" / "inventory.txt").read_text(encoding="utf-8") if (R / "environment" / "inventory.txt").is_file() else None,
    "nvidia_smi": (R / "environment" / "nvidia-smi.txt").read_text(encoding="utf-8") if (R / "environment" / "nvidia-smi.txt").is_file() else None,
    "pip_freeze_aux": (R / "environment" / "pip-freeze-aux.txt").read_text(encoding="utf-8").splitlines() if (R / "environment" / "pip-freeze-aux.txt").is_file() else None,
    "pip_freeze_asr": (R / "environment" / "pip-freeze-asr.txt").read_text(encoding="utf-8").splitlines() if (R / "environment" / "pip-freeze-asr.txt").is_file() else None,
    "corpus_process": (load("corpus/prepare_report.json") or {}).get("environment"),
    "receiver_process": (load("receiver/receiver_report.json") or {}).get("environment"),
    "asr_validation_process": (load("asr/validation_original.report.json") or {}).get("environment"),
    "asr_campaign_process": (load("asr/campaign.report.json") or {}).get("environment"),
    "asr_model": (load("asr/campaign.report.json") or {}).get("model"),
    "generation_process": (load("variants/generation_report.json") or {}).get("environment"),
    "generation_runtime": (load("variants/generation_report.json") or {}).get("runtime"),
    "mimi_model": (load("variants/generation_report.json") or {}).get("model"),
    "mimi_checkpoint": (load("variants/generation_report.json") or {}).get("model_file"),
    "libopus": (load("variants/generation_report.json") or {}).get("libopus_version"),
}
(R / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
print("config.json / environment.json escritos")
PY
echo "=== SHA256SUMS ==="
find . -type f ! -name SHA256SUMS ! -path './upload/*' ! -path './.pytest-tmp*/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
wc -l SHA256SUMS
echo "=== tarballs ==="
mkdir -p /root/voiceexp-phase1/export
FULL=/root/voiceexp-phase1/export/$RUN_ID-full.tgz
CORE=/root/voiceexp-phase1/export/$RUN_ID-core.tgz
GAL=/root/voiceexp-phase1/export/$RUN_ID-gallery.tgz
tar czf "$FULL" --exclude='./upload' --exclude='./.pytest-tmp*' -C "$R" .
tar czf "$CORE" --exclude='./upload' --exclude='./.pytest-tmp*' --exclude='*.wav' --exclude='*.npy' --exclude='./smoke/variants' -C "$R" .
tar czf "$GAL" -C "$R" gallery inspection eval/SUMMARY.md eval/examples.md 2>/dev/null
ls -la /root/voiceexp-phase1/export/
( cd /root/voiceexp-phase1/export && sha256sum "$RUN_ID"-*.tgz > "$RUN_ID.SHA256SUMS" && cat "$RUN_ID.SHA256SUMS" )
echo "=== S3 upload → s3://$BUCKET/$PREFIX/ ==="
if command -v aws >/dev/null 2>&1; then
  for f in "$FULL" "$CORE" "$GAL" "/root/voiceexp-phase1/export/$RUN_ID.SHA256SUMS"; do aws s3 cp "$f" "s3://$BUCKET/$PREFIX/$(basename "$f")" --only-show-errors && echo "uploaded $(basename "$f")"; done
else
  $AUX - "$BUCKET" "$PREFIX" "$FULL" "$CORE" "$GAL" "/root/voiceexp-phase1/export/$RUN_ID.SHA256SUMS" <<'PY'
import sys, boto3, os
bucket, prefix, *files = sys.argv[1:]
s3 = boto3.client("s3")
for f in files:
    key = f"{prefix}/{os.path.basename(f)}"
    s3.upload_file(f, bucket, key); print("uploaded", key)
PY
fi
echo "upload exit=$?"
echo DONE
