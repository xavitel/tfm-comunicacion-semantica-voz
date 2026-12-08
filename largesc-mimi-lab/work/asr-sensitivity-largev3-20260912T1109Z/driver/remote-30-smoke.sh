#!/usr/bin/env bash
# Paso 30 · prueba de humo: 3 WAV representativos con large-v3, midiendo tiempo real.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
ASR_PY=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=$($ASR_PY -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib"
CODE=/root/voiceexp-phase1/phase1-20260902T1630Z/code
P1=/root/voiceexp-phase1/phase1-20260902T1630Z
mkdir -p "$R/smoke"

# Manifiesto de humo: original, mimi_k1 y mimi_k8 del mismo audio FLEURS (rango completo de degradacion).
$ASR_PY - "$P1" "$R" <<'PY'
import json, pathlib, sys
p1, R = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rows = [json.loads(l) for l in (p1 / "variants/asr_jobs_campaign.jsonl").open(encoding="utf-8") if l.strip()]
want = {"fleurs-01520__original", "fleurs-01520__mimi_k1", "fleurs-01520__mimi_k8"}
sel = [r for r in rows if r["job_id"] in want]
assert len(sel) == 3, sel
out = R / "smoke/asr_jobs_smoke.jsonl"
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sel), encoding="utf-8")
print("smoke jobs:", [r["job_id"] for r in sel])
PY

echo "=== ejecucion large-v3"
cd "$CODE"
/usr/bin/time -f "wall=%e s maxrss=%M KB" $ASR_PY scripts/phase1-asr.py \
  --run-dir "$P1" \
  --jobs "$R/smoke/asr_jobs_smoke.jsonl" \
  --output "$R/smoke/smoke_largev3.jsonl" \
  --model large-v3 --repetitions 1
echo "=== salida"
$ASR_PY - "$R" <<'PY'
import json, pathlib, sys
R = pathlib.Path(sys.argv[1])
rep = json.loads((R / "smoke/smoke_largev3.report.json").read_text(encoding="utf-8"))
print("status", rep["status"], "| model", rep["model"]["name"], rep["model"]["snapshot_revision"])
print("model_bin_sha256", rep["model"]["model_bin_sha256"])
print("load_s", round(rep["model_load_seconds"], 1), "| timing", rep["timing"])
print("shadowing_ok", rep["environment"]["shadowing_check"]["ok"], "| cuda", rep["environment"]["ctranslate2_cuda_device_count"])
print("config", {k: rep["config"][k] for k in ("language", "beam_size", "temperature", "condition_on_previous_text", "vad_filter", "compute_type", "device")})
for row in (json.loads(l) for l in (R / "smoke/smoke_largev3.jsonl").open(encoding="utf-8") if l.strip()):
    print(f'  {row["job_id"]}: {row["seconds"]:.2f}s dur={row["audio_duration_seconds"]:.1f}s lang={row["language"]} :: {row["text"][:110]}')
PY
echo "=== SMOKE_30_DONE"
