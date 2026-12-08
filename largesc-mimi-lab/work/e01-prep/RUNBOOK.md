# E01 · Runbook de ejecución (FLEURS es_419 test)

Protocolo congelado en `protocol.json` (ver `SHA256SUMS`). Lo ejecuta Javier; ningún encargo de redacción arranca la VM ni recursos de pago. Mismas rutas de entorno que en fase 1 y 2C. Coste estimado: 3–6 h de VM L4. Es una estimación, no una medida.

## Reglas

- Seguir los pasos en orden y una sola vez. No mirar transcripciones ni WER antes del paso 9.
- Si un paso falla por causa técnica, se corrige la causa, se documenta en `logs/` y se reanuda. Las máscaras (paso 3) y la selección (paso 1) no se regeneran nunca: los scripts se niegan si ya existen.
- No se cambia código después de la congelación. `e01-evaluate.py` comprueba los hashes de `protocol.json → code_sha256` y no calcula nada si alguno difiere.

## 0. Código y comprobación de hashes (VM)

Copiar `scripts/`, `src/`, `work/e01-prep/` y los cinco manifiestos de exclusión a `$R/code` con el mismo método que en 2C, respetando sus rutas relativas. Los manifiestos son:

- `work/phase1-results/phase1-20260902T1630Z/run/corpus/{corpus_manifest.jsonl,split_manifest.json}`
- `work/phase2h0-prep/{selection_manifest,reserve_2h1,training_material}.csv`

```bash
RUN_ID=e01-$(date -u +%Y%m%dT%H%MZ); R=/root/voiceexp-e01/$RUN_ID; mkdir -p "$R/logs"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python
SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages
cd "$R/code" && sha256sum -c work/e01-prep/code.sha256 && (cd work/e01-prep && sha256sum -c SHA256SUMS)
P=work/e01-prep/protocol.json
```

## 1. Corpus (entorno auxiliar, con red)

```bash
P1C=work/phase1-results/phase1-20260902T1630Z/run/corpus; H=work/phase2h0-prep
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 $AUX scripts/e01-prepare-corpus.py --run-dir "$R" --protocol $P \
  --hf-cache-dir /root/voiceexp-phase1/hf-datasets-cache \
  --exclude-jsonl $P1C/corpus_manifest.jsonl --exclude-split-manifest $P1C/split_manifest.json \
  --exclude-csv $H/selection_manifest.csv --exclude-csv $H/reserve_2h1.csv --exclude-csv $H/training_material.csv \
  > "$R/logs/prepare.json" 2> "$R/logs/prepare.err"; echo "exit=$?"
```

Comprobar en `corpus/prepare_report.json`:

- `status: passed`;
- `sentences_excluded_prior_use: 0` (si no es 0, se informa sin cambiar la regla);
- el número de seleccionadas y el reparto por sexo.

## 2. Variantes limpias (MIMI K=8 y Opus de fase 1, GPU)

```bash
$VMIMI scripts/phase1-generate-variants.py --run-dir "$R" --device cuda:0 --truncation-check-count 8 > "$R/logs/variants.jsonl" 2> "$R/logs/variants.err"; echo "exit=$?"
```

## 3. Máscaras (una sola vez, antes de decodificar con pérdidas)

```bash
$AUX scripts/e01-plan.py --run-dir "$R" --protocol $P > "$R/logs/plan.json" 2> "$R/logs/plan.err"; echo "exit=$?"
```

## 4. Ruta sin protección (2B-Lite: k2/k4/k8, Opus, puerta G0)

```bash
$VMIMI scripts/phase2b-generate-lossy.py --run-dir "$R/lossy" --phase1-run "$R" --masks "$R/lossy/plan/masks.jsonl" --device cuda:0 > "$R/logs/lossy.jsonl" 2> "$R/logs/lossy.err"; echo "exit=$?"
```

## 5–6. Protección (2C: diagnóstico T1P e identidades; principal R8/U8 sin política ni Opus-FEC)

```bash
$VMIMI scripts/phase2c-generate.py --run-dir "$R/protect" --phase1-run "$R" --phase2b-run "$R/lossy" --stage diagnostic --device cuda:0 > "$R/logs/protect_diag.jsonl" 2> "$R/logs/protect_diag.err"; echo "exit=$?"
$VMIMI scripts/phase2c-generate.py --run-dir "$R/protect" --phase1-run "$R" --phase2b-run "$R/lossy" --stage main --skip-adaptive --skip-opus-fec --device cuda:0 > "$R/logs/protect_main.jsonl" 2> "$R/logs/protect_main.err"; echo "exit=$?"
```

## 7. Trabajos ASR (solo los brazos del protocolo)

```bash
$AUX scripts/e01-jobs.py --run-dir "$R" > "$R/logs/jobs.json"; echo "exit=$?"
```

Debe salir `ok: true`, con `jobs` igual a `expected`.

## 8. ASR (pasada principal y muestra de determinismo)

```bash
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs asr/jobs_main.jsonl --output asr/main.jsonl --repetitions 1 > "$R/logs/asr_main.out" 2> "$R/logs/asr_main.err"; echo "exit=$?"
LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs asr/jobs_spot.jsonl --output asr/spot3.jsonl --repetitions 3 > "$R/logs/asr_spot.out" 2> "$R/logs/asr_spot.err"; echo "exit=$?"
cd "$R" && find . -path ./code -prune -o -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
tar czf /root/voiceexp-e01/$RUN_ID-results.tgz -C "$R" --exclude='*.wav' . && sha256sum /root/voiceexp-e01/$RUN_ID-results.tgz
```

Descargar el paquete sin WAV. Los WAV pueden archivarse aparte, como en 2C. Apagar la VM.

## 9. Evaluación (local, una sola vez)

```powershell
python scripts/e01-evaluate.py --run-dir <run descargado> --protocol work/e01-prep/protocol.json --out-dir <run descargado>/eval
```

Salidas: `eval/SUMMARY.md`, `summary.json`, `contrasts.json`, `rows.csv` y `by_condition_arm.csv`. Si alguna puerta falla, los brazos afectados salen invalidados y se informan como tales.
