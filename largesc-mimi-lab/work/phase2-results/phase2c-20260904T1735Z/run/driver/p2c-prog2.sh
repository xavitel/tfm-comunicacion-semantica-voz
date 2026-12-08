#!/usr/bin/env bash
date -u +%T; wc -l $R/logs/gen_main.jsonl 2>/dev/null; tail -1 $R/logs/gen_main.jsonl 2>/dev/null | cut -c1-600; tail -c 500 $R/logs/gen_main.err 2>/dev/null; wc -l $R/asr/main.jsonl 2>/dev/null; cat $R/logs/p2c-step20.exit 2>/dev/null; df -h / | tail -1
