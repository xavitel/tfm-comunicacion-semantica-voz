#!/usr/bin/env bash
# Paso 11 · Registrar el sombreado de paquetes que produce PYTHONPATH antepuesto (solo lectura).
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
PYTHONPATH=/opt/largesc-web/site-packages "$V" -c "import json, numpy, huggingface_hub; print(json.dumps({'warning': 'PYTHONPATH=/opt/largesc-web/site-packages ANTEPUESTO sombrea paquetes del venv MIMI (asi lo usa la app Streamlit)', 'numpy_with_pythonpath': numpy.__version__, 'huggingface_hub_with_pythonpath': huggingface_hub.__version__, 'numpy_location': numpy.__file__, 'huggingface_hub_location': huggingface_hub.__file__}))" | tee "$R/vm/env-shadowing-warning.json"
