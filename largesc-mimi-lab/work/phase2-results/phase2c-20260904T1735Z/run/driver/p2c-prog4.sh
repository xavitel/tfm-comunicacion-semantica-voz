#!/usr/bin/env bash
date -u +%T; wc -l $R/asr/main.jsonl; cat $R/logs/p2c-step20.exit 2>/dev/null
