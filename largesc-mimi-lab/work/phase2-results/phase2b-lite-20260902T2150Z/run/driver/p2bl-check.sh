#!/usr/bin/env bash
echo "remote masks sha256: $(sha256sum $R/plan/masks.jsonl | awk "{print \$1}")"
ls $R/code/scripts $R/code/src/largesc_mimi_lab | head -40
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
df -h / | tail -1
