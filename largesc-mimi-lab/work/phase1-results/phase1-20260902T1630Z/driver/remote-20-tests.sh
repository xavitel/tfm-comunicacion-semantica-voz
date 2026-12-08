#!/usr/bin/env bash
# Paso 20 · Tests en la VM: venv-aux (Fase 1, CPU) y venv MIMI (Fase 1 + Fase 0 + preflight).
set +e
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$R/tests"
cd "$R/code" || exit 2
echo "=== tests venv-aux (tests/test_phase1.py) ==="
{ echo "interpreter=$AUX"; $AUX -c 'import sys, numpy, sklearn, soundfile; print("python", sys.version.split()[0], "numpy", numpy.__version__, "sklearn", sklearn.__version__, "soundfile", soundfile.__version__)'; $AUX -m pytest tests/test_phase1.py -q -p no:cacheprovider --basetemp="$R/.pytest-tmp-aux" 2>&1; echo "pytest_exit=${PIPESTATUS[0]}"; } | tee "$R/tests/tests-aux.txt" | tail -6
echo "=== tests venv MIMI (test_phase1 + test_phase0_smoke + test_preflight) ==="
{ echo "interpreter=$VMIMI"; $VMIMI -c 'import sys, torch, moshi, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "moshi", moshi.__version__, "numpy", numpy.__version__)'; $VMIMI -m pytest tests/test_phase1.py tests/test_phase0_smoke.py tests/test_preflight.py -q -p no:cacheprovider --basetemp="$R/.pytest-tmp-mimi" 2>&1; echo "pytest_exit=${PIPESTATUS[0]}"; } | tee "$R/tests/tests-mimi.txt" | tail -6
echo DONE
