#!/usr/bin/env bash
# Paso 70 · Validación exploratoria con habla autorizada: matriz K=1,2,4,8 (método B) + WER/CER si el ASR es local.
# El paquete ASR (faster-whisper) vive en /opt/largesc-web/site-packages; se ANEXA al final de sys.path para no
# sombrear numpy/huggingface_hub del venv MIMI (PYTHONPATH antepuesto sí los sombrearía).
set +e
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R/code" || exit 2
mkdir -p "$R/speech"
echo "=== ASR availability (faster-whisper, sys.path appended, local cache only) ==="
"$V" - <<'PY'
import sys; sys.path.append("/opt/largesc-web/site-packages")
try:
    import numpy, huggingface_hub, faster_whisper, ctranslate2
    print("numpy", numpy.__version__, "| huggingface_hub", huggingface_hub.__version__, "| faster_whisper", faster_whisper.__version__, "| ctranslate2", ctranslate2.__version__)
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16", local_files_only=True)
    print("large-v3-turbo loaded from local cache: OK")
except Exception as e:
    print("ASR NOT available offline:", type(e).__name__, str(e)[:300])
PY
RUN=${SPEECH_RUN:-S2}
REF=${SPEECH_REF:-8}
echo "=== speech matrix $RUN (reference_codebooks=$REF) ==="
"$V" scripts/mimi-speech-codebook-matrix.py --manifest "$R/speech/manifest-input.json" --device cuda:0 --codebooks 1 2 4 8 --reference-codebooks "$REF" --max-cases 4 --asr large-v3-turbo --extra-sys-path /opt/largesc-web/site-packages --output-dir "$R/speech" --run-id "$RUN" > "$R/speech/stdout-$RUN.json" 2> "$R/speech/stderr-$RUN.log"
RC=$?; echo "speech exit=$RC"
cat "$R/speech/stdout-$RUN.json"
echo "=== listening matrix ==="
cat "$R/speech/run-$RUN/listening-matrix.md"
echo "=== stderr (tail) ==="; tail -c 2500 "$R/speech/stderr-$RUN.log"
exit $RC
