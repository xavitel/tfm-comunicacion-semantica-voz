#!/usr/bin/env bash
# E03 · pasos A0 (entorno del segundo receptor) y A1 (descarga verificada del modelo inglés). Con red, sin GPU.
# Reutiliza venv-w2v del anexo 01 de E01 si existe y su pip freeze coincide con el registrado en E01; si no, crea uno
# propio (venv-w2v-e03) con el mismo requirements-e01a1-w2v.txt. No modifica ni borra el venv-w2v existente.
set -u
: "${R:?}" "${RUN_ID:?}"
E01_FREEZE=/root/voiceexp-e01/e01-20261015T1504Z/environment/pip-freeze-w2v.txt
OLD=/root/voiceexp-phase1/envs/venv-w2v
NEW=/root/voiceexp-phase1/envs/venv-w2v-e03
cd "$R/code" || exit 2
mkdir -p "$R/environment" "$R/asr/w2v"
echo "=== A0 $(date -u +%T)"; df -h /root
W2V=""
if [ -x "$OLD/bin/python" ] && [ -f "$E01_FREEZE" ]; then
  "$OLD/bin/python" -m pip freeze > "$R/environment/pip-freeze-w2v-existing.txt" 2>/dev/null
  if cmp -s "$R/environment/pip-freeze-w2v-existing.txt" "$E01_FREEZE"; then
    W2V="$OLD/bin/python"; echo "reutilizado $OLD (pip freeze idéntico al de E01)"
  else
    echo "venv-w2v existe pero difiere del de E01: no se toca"; diff "$E01_FREEZE" "$R/environment/pip-freeze-w2v-existing.txt" | head -20
  fi
fi
if [ -z "$W2V" ]; then
  [ -x "$NEW/bin/python" ] || /root/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11 -m venv "$NEW" || exit 10
  "$NEW/bin/python" -m pip install --no-cache-dir -r requirements-e01a1-w2v.txt > "$R/logs/w2v_pip.log" 2>&1; rc=$?; echo "pip exit=$rc"; tail -3 "$R/logs/w2v_pip.log"
  [ $rc -eq 0 ] || exit 11
  W2V="$NEW/bin/python"; echo "creado $NEW"
fi
echo "$W2V" > "$R/environment/w2v-python.txt"
$W2V -m pip freeze > "$R/environment/pip-freeze-w2v.txt"
env -u LD_LIBRARY_PATH $W2V -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 12
echo "=== A1 $(date -u +%T)"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 $W2V scripts/e03a1-fetch-model.py --report "$R/asr/w2v/model_fetch.json" > "$R/logs/w2v_fetch.out" 2> "$R/logs/w2v_fetch.err"; rc=$?; echo "fetch exit=$rc"
tail -c 2000 "$R/logs/w2v_fetch.out"; tail -c 1000 "$R/logs/w2v_fetch.err"
[ $rc -eq 0 ] || exit 13
echo "=== A1b carga del tokenizador sin tokenizer_config.json (la revisión no lo trae)"
SNAP=$(env -u LD_LIBRARY_PATH $W2V -c "import json; print(json.load(open('$R/asr/w2v/model_fetch.json'))['snapshot']['snapshot_dir'])")
env -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 $W2V -c "from transformers import Wav2Vec2CTCTokenizer as T; t=T.from_pretrained('$SNAP', local_files_only=True); print('tokenizer ok', len(t), t.word_delimiter_token, t.pad_token)" || exit 14
df -h /root
echo "W2V_OK $(date -u +%T)"
