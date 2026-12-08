#!/usr/bin/env bash
cat /root/voiceexp-phase1/envs/venv-aux/pyvenv.cfg; cat /root/voiceexp-phase1/envs/venv-asr/pyvenv.cfg
ls -la /usr/bin/python3* /usr/local/bin/python3* 2>/dev/null; command -v python3; python3 --version
ls /root/.local/share/uv/python 2>/dev/null; command -v uv
df -h /root; du -sh /root/voiceexp-* /root/.cache/huggingface 2>/dev/null; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
