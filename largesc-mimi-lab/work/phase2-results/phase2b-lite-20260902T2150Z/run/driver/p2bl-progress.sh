#!/usr/bin/env bash
wc -l $R/logs/generate.jsonl; tail -2 $R/logs/generate.jsonl; tail -c 600 $R/logs/generate.err; ls $R/variants | wc -l
