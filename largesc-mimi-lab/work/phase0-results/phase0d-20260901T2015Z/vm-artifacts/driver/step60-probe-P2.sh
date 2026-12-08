#!/usr/bin/env bash
# Paso 60 · Validación empírica de la jerarquía y reducción de codebooks MIMI.
# P1 (ya ejecutada, conservada): referencia = total_codebooks del checkpoint (32) — evidencia complementaria.
# P2 (principal): referencia = 8, punto de operación del proyecto. Ambas con control negativo etiquetado.
set +e
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
mkdir -p "$R/probe"
RUN=${PROBE_RUN:-P2}
REF=${PROBE_REF:-8}
"$V" scripts/mimi-codebook-probe.py --device cuda:0 --duration-seconds 1.5 --seed 0 --codebooks 1 2 4 8 --reference-codebooks "$REF" --include-zero-fill-control --output-dir "$R/probe" --run-id "$RUN" > "$R/probe/stdout-$RUN.json" 2> "$R/probe/stderr-$RUN.log"
RC=$?; echo "probe $RUN (reference=$REF) exit=$RC"
cat "$R/probe/stdout-$RUN.json"
echo "=== per-K summary ==="
"$V" - <<PY
import json
p = json.load(open("$R/probe/run-$RUN/probe.json"))
print("model:", json.dumps(p["model"]))
print("reference_encode:", json.dumps({k: v for k, v in p["reference_encode"].items() if k != "streaming_state"}))
for k, arm in p["arms"].items():
    for m in ("A", "B", "Bprime"):
        r = arm[m]
        print(f"K={k} {m}: ok={r['ok']} shape={r.get('tokens_shape')} idx=[{r.get('tokens_min_index')},{r.get('tokens_max_index')}] dec_s={r.get('decoded_duration_seconds')} raw_bps={r.get('raw_token_rate_bps')} si_sdr={r.get('diagnostics',{}).get('si_sdr_db')} tones={r.get('diagnostics',{}).get('tone_peaks',{}).get('peaks_db_over_median')} prefix={r.get('tokens_identical_to_prefix_of_total_encode')} err={r.get('error')}")
    print(f"K={k} cmp: {json.dumps(arm['comparisons'])}")
print("order:", json.dumps(p["order_independence"]))
print("zero_fill:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'wav_path'} for k, v in p.get("zero_fill_negative_control", {}).items() if k not in ('label','why')}))
print("final_state:", json.dumps(p["final_state"]))
PY
echo "=== stderr (tail) ==="; tail -c 2000 "$R/probe/stderr-$RUN.log"
exit $RC
