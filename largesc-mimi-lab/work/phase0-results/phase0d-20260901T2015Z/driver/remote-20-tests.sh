#!/usr/bin/env bash
# Paso 20 · Tests unitarios de Fase 0 en el venv MIMI real de la VM (CPU, sin red, sin modelo).
set +e
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/tests"
cd "$R/code" || exit 2
CMD="$V -m pytest tests -q -p no:cacheprovider --basetemp=$R/.pytest-tmp -o cache_dir=$R/.pytest_cache"
{
  echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cwd=$(pwd)"
  echo "command=$CMD"
  echo "interpreter=$V"
  echo "python=$("$V" -c 'import sys; print(sys.version.split()[0])')"
  echo "pytest=$("$V" -c 'import pytest; print(pytest.__version__)')"
  echo "torch=$("$V" -c 'import torch; print(torch.__version__)' 2>&1)"
  echo "moshi=$("$V" -c 'import moshi; print(moshi.__version__)' 2>&1)"
  echo "numpy=$("$V" -c 'import numpy; print(numpy.__version__)' 2>&1)"
  echo "files_under_test:"; find tests src scripts -type f -name '*.py' | sort
  echo "=== pytest output ==="
} > "$R/tests/tests-vm.txt"
$CMD >> "$R/tests/tests-vm.txt" 2>&1
RC=$?
echo "pytest_exit_code=$RC" >> "$R/tests/tests-vm.txt"
cat "$R/tests/tests-vm.txt"
exit $RC
