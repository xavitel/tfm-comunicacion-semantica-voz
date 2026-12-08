#!/usr/bin/env bash
# Paso 50 · Verificador sin torch: gates, diagnósticos, repetibilidad A/B(/C), sonda si existe.
set +e
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
cd "$R/code" || exit 2
PROBE=""
[ -f "$R/probe/run-P2/probe.json" ] && PROBE="--probe-dir $R/probe/run-P2"
"$V" scripts/phase0-verify-run.py --run-dir "$R/smoke/run-A" --run-dir "$R/smoke/run-B" --run-dir "$R/smoke/run-C" $PROBE --out-dir "$R/verification"
RC=$?
echo "verify exit=$RC"
"$V" - <<PY
import json
v = json.load(open("$R/verification/verification.json"))
print("ok:", v["ok"], "failed:", v["gates_failed"])
for name, run in v["runs"].items():
    print(name, "gates_ok=", run["ok"], "| recon diag:", json.dumps({k: run["diagnostics"].get("reconstruction", {}).get(k) for k in ("output_samples","length_delta_samples","matches_expected_padded_length","si_sdr_db","rms_output_dbfs")}), "| tones:", json.dumps(run["diagnostics"].get("reconstruction", {}).get("tone_peaks", {}).get("peaks_db_over_median")))
print("repeatability:", json.dumps(v["repeatability"]["gates"]), json.dumps({k: v["repeatability"]["diagnostics"].get(k) for k in ("mimi_wav_identical","mimi_wav_vs_first")}))
if v.get("probe"): print("probe gates:", json.dumps(v["probe"]["gates"]))
PY
exit $RC
