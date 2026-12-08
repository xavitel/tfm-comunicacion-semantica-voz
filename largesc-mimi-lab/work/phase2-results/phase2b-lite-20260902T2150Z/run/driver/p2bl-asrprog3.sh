#!/usr/bin/env bash
date -u +%T; wc -l $R/asr/lossy.jsonl; cat $R/logs/p2bl-step10.exit 2>/dev/null; tail -c 300 $R/logs/p2bl-step10.out
