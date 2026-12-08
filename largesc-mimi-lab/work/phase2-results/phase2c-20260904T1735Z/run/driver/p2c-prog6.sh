#!/usr/bin/env bash
date -u +%T; wc -l $R/asr/main.jsonl; tail -c 300 $R/logs/p2c-step20.out; cat $R/logs/p2c-step20.exit 2>/dev/null
