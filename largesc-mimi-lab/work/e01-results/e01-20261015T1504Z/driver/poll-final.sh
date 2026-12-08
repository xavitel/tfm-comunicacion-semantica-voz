#!/usr/bin/env bash
L=/root/voiceexp-e01/e01-20261015T1504Z/logs
for b in e01-90-chain e01-10-w2v-env e01-30-asr e01-40-w2v-asr e01-50-package; do printf "%s: " $b; cat $L/$b.exit; done
echo "--- chain"; cat $L/e01-90-chain.out
echo "--- w2v asr"; tail -c 1600 $L/e01-40-w2v-asr.out
echo "--- package"; cat $L/e01-50-package.out | tail -30; tail -c 800 $L/e01-50-package.err
