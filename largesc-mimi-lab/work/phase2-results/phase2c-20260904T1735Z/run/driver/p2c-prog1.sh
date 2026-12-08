#!/usr/bin/env bash
date -u +%T; wc -l $R/logs/gen_diag.jsonl 2>/dev/null; tail -2 $R/logs/gen_diag.jsonl 2>/dev/null | cut -c1-400; tail -c 400 $R/logs/gen_diag.err 2>/dev/null; ls $R/asr 2>/dev/null; wc -l $R/asr/diagnostic.jsonl 2>/dev/null; cat $R/logs/p2c-step10.exit 2>/dev/null
