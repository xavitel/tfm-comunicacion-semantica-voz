#!/usr/bin/env bash
# E03 · sondeo remoto (se envía con ssm_run): estado de los bloques y recuentos de líneas; nunca transcripciones ni WER.
: "${R:?}"
L=$R/logs
for b in e03-20-generate e03-90-chain e03-10-w2v-env e03-30-asr e03-35-es-clean e03-40-w2v-asr e03-50-package; do printf "%s: " $b; if [ -f "$L/$b.exit" ]; then cat "$L/$b.exit"; else echo "(sin exit)"; fi; done
echo "--- chain"; cat "$L/e03-90-chain.out" 2>/dev/null
for f in asr/jobs_main.jsonl asr/main.jsonl asr/spot3.jsonl asr/es_clean/jobs_main.jsonl asr/es_clean/main.jsonl asr/w2v/jobs_main.jsonl asr/w2v/main.jsonl asr/w2v/spot3.jsonl; do [ -f "$R/$f" ] && echo "$f lineas=$(wc -l < "$R/$f")"; done
grep -ho '"status": "[a-z_]*"' "$R"/asr/*.report.json "$R"/asr/*/*.report.json 2>/dev/null | sort | uniq -c
pgrep -af "e03-asr|e03a1-asr|pip install|generate" | cut -c1-150
df -h /root | tail -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; date -u +%T
