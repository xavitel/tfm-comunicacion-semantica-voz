#!/usr/bin/env bash
date -u +%T; wc -l $R/asr/lossy.jsonl; tail -c 300 $R/logs/asr.err
