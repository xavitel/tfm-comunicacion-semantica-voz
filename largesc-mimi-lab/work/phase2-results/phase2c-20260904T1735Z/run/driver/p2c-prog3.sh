#!/usr/bin/env bash
date -u +%T; tail -1 $R/logs/gen_main.jsonl | cut -c1-700; tail -c 300 $R/logs/gen_main.err; wc -l $R/variants/asr_jobs_main.jsonl $R/asr/main.jsonl 2>/dev/null; cat $R/logs/p2c-step20.exit 2>/dev/null
