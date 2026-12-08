#!/usr/bin/env bash
# Paso 40 · Smoke MIMI limpio (harness independiente) × 3: A y B idénticos (caché HF local), C con checkpoint explícito.
set +e
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
mkdir -p "$R/smoke"
CKPT=$("$V" -c "import json; print(json.load(open('$R/preflight.json'))['preflight']['weight_path'])")
echo "checkpoint=$CKPT"
RC_ALL=0
for RUN in A B; do
  echo "=== smoke run $RUN (cache HF local, seed 0, 1.5 s, cuda:0) ==="
  "$V" scripts/mimi-clean-smoke.py --device cuda:0 --duration-seconds 1.5 --seed 0 --output-dir "$R/smoke" --run-id "$RUN" > "$R/smoke/stdout-$RUN.json" 2> "$R/smoke/stderr-$RUN.log"
  RC=$?; echo "exit=$RC"; RC_ALL=$((RC_ALL + RC))
  "$V" -c "import json; r=json.load(open('$R/smoke/stdout-$RUN.json')); print(json.dumps({k: r.get(k) for k in ('status','exit_code','errors')})); print('metrics:', json.dumps(r.get('metrics'))); print('validation:', json.dumps(r.get('validation',{}).get('gates'))); print('sha256:', json.dumps(r.get('outputs',{}).get('sha256')))"
done
echo "=== smoke run C (checkpoint explícito) ==="
"$V" scripts/mimi-clean-smoke.py --device cuda:0 --duration-seconds 1.5 --seed 0 --checkpoint-path "$CKPT" --output-dir "$R/smoke" --run-id C > "$R/smoke/stdout-C.json" 2> "$R/smoke/stderr-C.log"
RC=$?; echo "exit=$RC"; RC_ALL=$((RC_ALL + RC))
"$V" -c "import json; r=json.load(open('$R/smoke/stdout-C.json')); print(json.dumps({k: r.get(k) for k in ('status','exit_code','errors')})); print('preflight:', json.dumps(r.get('preflight')))"
echo "=== stderr sizes ==="; wc -c "$R"/smoke/stderr-*.log
exit $RC_ALL
