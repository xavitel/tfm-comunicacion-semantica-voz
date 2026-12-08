# E01 · Anexo 01 · Runbook del segundo receptor ASR (wav2vec2 XLS-R 1B, CTC voraz)

Anexo congelado en `amendment.json` (ver `SHA256SUMS`); su protocolo padre es `../protocol.json`, que no cambia. Lo ejecuta Javier en la VM del E01; ningún encargo de redacción arranca la VM ni recursos de pago. Mismas variables (`$R`, `$AUX`, `$P`) y rutas que el RUNBOOK principal. Coste estimado: del orden de 1 h adicional de VM L4 o menos. Es una estimación, no una medida.

## Reglas

- El RUNBOOK principal no cambia: sus pasos 0–9 se ejecutan igual, en el mismo orden y una sola vez. Los pasos A se intercalan donde indica la tabla.
- No mirar transcripciones ni WER del anexo antes de A4.
- Si un paso A falla por causa técnica, se corrige la causa, se documenta en `logs/` y se reanuda: la transcripción es reanudable. Nunca se repite por el resultado. Un fallo del anexo no detiene ni invalida E01.
- No se cambia código después de la congelación. `e01a1-evaluate.py` comprueba los hashes de `amendment.json → code_sha256` y los del protocolo principal, y no calcula nada si alguno difiere.

## Dónde se intercalan

| Pasos | Momento | Red | GPU |
|---|---|---|---|
| A0–A1 · entorno y modelo | después del paso 0 (recomendado: un fallo de instalación o descarga se detecta antes de gastar GPU) y, como tarde, antes de A2 | sí | no |
| A2–A3 · trabajos y ASR | después de las dos órdenes ASR del paso 8 y **antes** de sus líneas `SHA256SUMS` y `tar`, para que las salidas entren en el paquete | no | sí |
| A4 · evaluación | en local, una sola vez, después del paso 9 | no | no |

## A0. Código y entorno aislado (VM, con red)

La copia del paso 0 a `$R/code` debe incluir también `requirements-e01a1-w2v.txt` y `tests/` (con el mismo método que en 2C). Si la sesión es nueva, redefinir `RUN_ID`, `R`, `AUX` y `P` como en el paso 0.

```bash
cd "$R/code" && sha256sum -c work/e01-prep/amendment-01/code.sha256 && (cd work/e01-prep/amendment-01 && sha256sum -c SHA256SUMS)
df -h /root   # hacen falta unos 10 GB libres: entorno ≈ 5 GB y modelo ≈ 3,9 GB, fuera de $R
python3.11 -m venv /root/voiceexp-phase1/envs/venv-w2v
W2V=/root/voiceexp-phase1/envs/venv-w2v/bin/python
$W2V -m pip install --no-cache-dir -r requirements-e01a1-w2v.txt > "$R/logs/w2v_pip.log" 2>&1; echo "exit=$?"
mkdir -p "$R/environment" && $W2V -m pip freeze > "$R/environment/pip-freeze-w2v.txt"
env -u LD_LIBRARY_PATH $W2V -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Debe imprimir `2.6.0+cu124 12.4 4.49.0 True NVIDIA L4`. El venv MIMI, `venv-asr` y `venv-aux` no se tocan.

## A1. Modelo (VM, con red, una sola vez)

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 $W2V scripts/e01a1-fetch-model.py --report "$R/asr/w2v/model_fetch.json" > "$R/logs/w2v_fetch.out" 2> "$R/logs/w2v_fetch.err"; echo "exit=$?"
```

Debe salir `ok: true`: revisión resuelta `c5a0ece512e3…` igual a la fijada y tamaño y SHA-256 de los seis ficheros iguales a los fijados (`pytorch_model.bin` 3 850 517 681 B, `8ebf5dc11c60…`). Solo se descargan esos seis ficheros: ni `language_model/` ni `alphabet.json`. El modelo queda en la caché HF de root, fuera de `$R`.

## A2. Trabajos del anexo (tras las dos órdenes ASR del paso 8)

```bash
$AUX scripts/e01a1-jobs.py --run-dir "$R" > "$R/logs/w2v_jobs.json"; echo "exit=$?"
```

Debe salir `ok: true`, con `jobs` igual a `expected` (51 por audio) y `spot.n` 24.

## A3. ASR del anexo (pasada principal y muestra de determinismo, GPU, sin red)

```bash
env -u LD_LIBRARY_PATH $W2V scripts/e01a1-asr.py --run-dir "$R" --jobs asr/w2v/jobs_main.jsonl --output asr/w2v/main.jsonl --repetitions 1 --device cuda > "$R/logs/w2v_asr_main.out" 2> "$R/logs/w2v_asr_main.err"; echo "exit=$?"
env -u LD_LIBRARY_PATH $W2V scripts/e01a1-asr.py --run-dir "$R" --jobs asr/w2v/jobs_spot.jsonl --output asr/w2v/spot3.jsonl --repetitions 3 --device cuda > "$R/logs/w2v_asr_spot.out" 2> "$R/logs/w2v_asr_spot.err"; echo "exit=$?"
```

Ambas deben terminar con `status: passed`. El script fuerza `HF_HUB_OFFLINE=1`, comprueba de nuevo revisión, tamaños y SHA-256 antes de cargar y se niega si no coinciden. Si se interrumpe, se relanza la misma orden: omite los pares `(job_id, rep)` ya escritos. Después se vuelve al paso 8 principal y se ejecutan sus líneas `SHA256SUMS` y `tar`, que ya recogen `asr/w2v/` y `environment/`.

## A4. Evaluación del anexo (local, una sola vez, después del paso 9)

```powershell
python scripts/e01a1-evaluate.py --run-dir <run descargado> --amendment work/e01-prep/amendment-01/amendment.json --protocol work/e01-prep/protocol.json
```

Lee la evaluación principal en `<run descargado>/eval` y escribe en `<run descargado>/eval_w2v`: `SUMMARY.md`, `summary.json`, `contrasts.json`, `rows.csv` y `by_condition_arm.csv`. Si falta la evaluación principal o el run no es el que evaluó E01, se niega sin escribir nada. Si falla la cobertura o el determinismo, los brazos afectados salen invalidados y se informan como tales. Si el receptor no es apto (WER media del original limpio > 0,30), agregados y contrastes se informan como descriptivos y sin clasificación de concordancia.
