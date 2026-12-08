#!/usr/bin/env bash
# Paso 20 · inventario y hash de todos los WAV referenciados por los manifiestos ASR historicos.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
ASR_PY=/root/voiceexp-phase1/envs/venv-asr/bin/python
mkdir -p "$R/inventory"

$ASR_PY - "$R" <<'PY'
import json, hashlib, pathlib, sys

R = pathlib.Path(sys.argv[1])
P1 = pathlib.Path("/root/voiceexp-phase1/phase1-20260902T1630Z")
P2A = pathlib.Path("/root/voiceexp-phase2/phase2a-20260902T1900Z")
P2B = pathlib.Path("/root/voiceexp-phase2/phase2b-lite-20260902T2150Z")
P2C = pathlib.Path("/root/voiceexp-phase2/phase2c-20260904T1735Z")

BLOCKS = [
    ("p1_validation", P1, "corpus/asr_jobs_validation.jsonl", 3, "asr/validation_original.jsonl"),
    ("p1_campaign", P1, "variants/asr_jobs_campaign.jsonl", 3, "asr/campaign.jsonl"),
    ("p2a_validation", P2A, "variants/asr_jobs_validation_mimi.jsonl", 3, "asr/validation_mimi.jsonl"),
    ("p2b_lossy", P2B, "variants/asr_jobs.jsonl", 1, "asr/lossy.jsonl"),
    ("p2c_diagnostic", P2C, "variants/asr_jobs_diagnostic.jsonl", 1, "asr/diagnostic.jsonl"),
    ("p2c_main", P2C, "variants/asr_jobs_main.jsonl", 1, "asr/main.jsonl"),
]

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

summary = []
inv_path = R / "inventory" / "wav-inventory.jsonl"
seen = {}
with inv_path.open("w", encoding="utf-8") as sink:
    for block, root, manifest, reps, hist in BLOCKS:
        mpath = root / manifest
        rows = [json.loads(l) for l in mpath.open(encoding="utf-8") if l.strip()]
        hist_path = root / hist
        hist_rows = sum(1 for l in hist_path.open(encoding="utf-8") if l.strip()) if hist_path.exists() else None
        missing = 0
        for job in rows:
            wav = root / job["wav"]
            key = str(wav)
            if key in seen:
                rec = dict(seen[key])
            elif wav.exists():
                rec = {"exists": True, "size": wav.stat().st_size, "sha256": sha256(wav)}
                seen[key] = rec
            else:
                rec = {"exists": False, "size": None, "sha256": None}
                seen[key] = rec
            if not rec["exists"]:
                missing += 1
            sink.write(json.dumps({
                "block": block, "root": str(root), "job_id": job["job_id"],
                "sample_id": job["sample_id"], "condition": job["condition"],
                "dataset": job.get("dataset"), "wav": job["wav"], "reps_historic": reps,
                **rec,
            }, ensure_ascii=False) + "\n")
        summary.append({
            "block": block, "root": str(root), "manifest": manifest, "jobs": len(rows),
            "unique_wav": len({j["wav"] for j in rows}), "missing": missing,
            "reps_historic": reps, "historic_asr": hist, "historic_asr_rows": hist_rows,
            "expected_new_rows": len(rows) * reps,
        })

total = {
    "jobs": sum(b["jobs"] for b in summary),
    "expected_new_rows": sum(b["expected_new_rows"] for b in summary),
    "historic_asr_rows": sum(b["historic_asr_rows"] or 0 for b in summary),
    "missing": sum(b["missing"] for b in summary),
    "unique_wav_hashed": len(seen),
}
(R / "inventory" / "inventory-summary.json").write_text(
    json.dumps({"kind": "asr-sensitivity-inventory", "blocks": summary, "total": total}, ensure_ascii=False, indent=2),
    encoding="utf-8")
print(json.dumps({"blocks": summary, "total": total}, ensure_ascii=False, indent=2))
PY

echo "=== subida a S3"
cd "$R/inventory" && sha256sum wav-inventory.jsonl inventory-summary.json model-large-v3.json > SHA256SUMS
gzip -kf wav-inventory.jsonl
aws s3 cp inventory-summary.json "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/inventory/" --region eu-south-2 >/dev/null
aws s3 cp model-large-v3.json "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/inventory/" --region eu-south-2 >/dev/null
aws s3 cp wav-inventory.jsonl.gz "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/inventory/" --region eu-south-2 >/dev/null
aws s3 cp SHA256SUMS "s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/inventory/" --region eu-south-2 >/dev/null
echo uploaded
echo "=== INVENTORY_20_DONE"
