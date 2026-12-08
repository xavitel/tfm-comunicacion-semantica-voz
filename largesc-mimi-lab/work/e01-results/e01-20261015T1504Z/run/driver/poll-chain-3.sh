#!/usr/bin/env bash
L=/root/voiceexp-e01/e01-20261015T1504Z/logs
for b in e01-90-chain e01-10-w2v-env e01-30-asr e01-40-w2v-asr e01-50-package; do printf "%s: " $b; [ -f $L/$b.exit ] && cat $L/$b.exit || echo "(sin exit)"; done
echo "--- chain"; cat $L/e01-90-chain.out
echo "--- w2v env"; tail -c 1500 $L/e01-10-w2v-env.out
echo "--- asr progreso"; R=/root/voiceexp-e01/e01-20261015T1504Z; for f in $R/asr/main.jsonl $R/asr/spot3.jsonl $R/asr/w2v/main.jsonl $R/asr/w2v/spot3.jsonl; do [ -f $f ] && echo "$(basename $(dirname $f))/$(basename $f) lineas=$(wc -l < $f)"; done
tail -c 400 $L/e01-30-asr.out; tail -c 300 $L/asr_main.err
pgrep -af "phase1-asr|e01a1-asr|pip install" | cut -c1-150
df -h /root | tail -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; date -u +%T
