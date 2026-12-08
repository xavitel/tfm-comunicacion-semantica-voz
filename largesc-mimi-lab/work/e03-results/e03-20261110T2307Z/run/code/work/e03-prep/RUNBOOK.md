# E03 · Runbook (FLEURS en_us test, control de lengua)

Protocolo en `protocol.json`. Mismo método que E01: VM `i-0d42b6d90be4caf04` (g6.2xlarge, L4, eu-south-2) por SSM, código por trozos SSM (el rol de la VM no lee `listen/` de S3), guiones en `work/e03-results/driver/`. Estimación: 5–5,5 h de VM. Es una estimación, no una medida.

## Reglas

- Pasos en orden y una sola vez. No mirar transcripciones ni WER antes del paso 9. Los guiones remotos solo imprimen puertas y recuentos.
- Fallo técnico: se corrige la causa, se documenta en `logs/` y se reanuda (ASR reanudable). Selección (paso 1) y máscaras (paso 3) no se regeneran: los scripts se niegan.
- No se cambia código después de congelar. `e03-evaluate.py` comprueba `code.sha256`, los ficheros congelados de E01 y su anexo y el sello de la evaluación de E01, y no calcula nada si algo difiere.
- Fuera de `$R` no se borra nada. El run de E01 en la VM es de solo lectura.
- La VM se apaga al terminar, también si falla (`local-watch-and-stop.sh`).

## F. Congelación (local, antes de cualquier descarga de audio)

1. Revisión final del código y de `protocol.json`.
2. Si se tocó algún fichero de `code_sha256` tras esta versión: recalcular `code_sha256` en `protocol.json` y `code.sha256` (mismas entradas y orden) y volver a pasar las pruebas.
3. En `protocol.json`: `status` → `FROZEN · congelado antes de descargar audio de en_us test y de generar máscaras`, añadir `frozen_utc`. Actualizar la primera línea de `protocol.md`.
4. Desde la raíz del laboratorio:

```bash
sha256sum -c work/e03-prep/code.sha256
python -m pytest -q -p no:cacheprovider --basetemp="$TEMP/e03-pytest" tests/test_e03*.py tests/test_e01*.py tests/test_phase2b*.py tests/test_phase2c.py
(cd work/e03-prep && sha256sum protocol.json protocol.md RUNBOOK.md code.sha256 > SHA256SUMS)
sha256sum -c work/e01-prep/code.sha256 && (cd work/e01-prep && sha256sum -c SHA256SUMS) && sha256sum -c work/e01-prep/amendment-01/code.sha256 && (cd work/e01-prep/amendment-01 && sha256sum -c SHA256SUMS)
```

## 0. Código y comprobaciones (VM)

Local, Git Bash, en `work/e03-results/`:

```bash
RUN_ID=e03-$(date -u +%Y%m%dT%H%MZ); export RUN_ID
mkdir -p $RUN_ID && bash driver/make-code-package.sh $RUN_ID/code.tgz
cd $RUN_ID && export LOGDIR=$PWD/logs && source ../driver/ssm-lib.sh     # REMOTE_ROOT=/root/voiceexp-e03/$RUN_ID
ssm_upload code.tgz /root/voiceexp-e03/$RUN_ID/code
ssm_run ../driver/remote-e03-00-setup.sh 300 e03-00-setup
```

Debe terminar con `SETUP_OK`: al menos 60 GB libres en `/root` (si no, se detiene sin tocar nada), hashes de E01 (21 + 4), del anexo (8 + 4) y de E03 OK, entornos presentes y guiones copiados a `$R/driver`.

## 1–7. Generación (VM, en segundo plano)

```bash
ssm_start_bg ../driver/remote-e03-20-generate.sh e03-20-generate
ssm_start_bg ../driver/remote-e03-90-chain.sh e03-90-chain
```

`e03-20-generate`: corpus (`e03-prepare-corpus.py`: shard verificado, rango 1660–2009, frases compartidas con E01), variantes limpias (fase 1), máscaras (`e03-plan.py`, semillas 201–203), ruta sin protección (2B-Lite, G0), retirada de k8wp y Opus 12/24k con nombre y SHA-256 en `logs/unanalysed_lossy_wavs.*`, protección (2C diagnóstico y principal sin política ni Opus-FEC), retirada de X8 (`logs/unanalysed_x8_wavs.*`) y trabajos ASR (`e03-jobs.py`: 89 por audio, `ok: true`).

## 8 y A0–A3, E. ASR y cierre (encadenador)

`e03-90-chain` espera a la generación y ejecuta:

| Bloque | Contenido | Red | GPU |
|---|---|---|---|
| `e03-10-w2v-env` (A0–A1), en paralelo con 8 | reutiliza `venv-w2v` si su `pip freeze` es idéntico al de E01; si no, crea `venv-w2v-e03` con `requirements-e01a1-w2v.txt`; descarga verificada del modelo inglés (cinco ficheros, sin `language_model/`); carga del tokenizador | sí | no |
| `e03-30-asr` (8) | `e03-asr.py --language en`: principal y muestra de determinismo (24 × 3) | no | sí |
| `e03-35-es-clean` (E) | `e03-es-clean-jobs.py`: si los 674 WAV K2/K4 limpios de E01 siguen en la VM y coinciden con su sello, `e03-asr.py --language es` (principal y 8 × 3) en `asr/es_clean/`; si no, se salta (salida 2) y queda en `eligibility.json` | no | sí |
| `e03-40-w2v-asr` (A2–A3) | `e03a1-jobs.py` (51 por audio) y `e03a1-asr.py`: principal y determinismo (24 × 3) | no | sí |
| `e03-50-package` | `SHA256SUMS` (sin `code/`, `upload/`, `_pkg/`), paquete sin WAV y WAV a `s3://largesc-lab-154281998833-20260812/listen/$RUN_ID/` | sí | no |

Seguimiento sin ver resultados: `ssm_run ../driver/poll-chain.sh 120 poll-chain`. Apagado al terminar: `bash ../driver/local-watch-and-stop.sh` (espera al `.exit` de la cadena, o al fallo de la generación, y ejecuta `stop-instances`).

## 9. Evaluación (local, una sola vez)

Descargar `$RUN_ID-results.tgz` (S3 o `ssm_fetch_fast`), comprobar su SHA-256 y extraerlo en `work/e03-results/$RUN_ID/run`. Después:

```powershell
python scripts/e03-evaluate.py --run-dir work/e03-results/<RUN_ID>/run --protocol work/e03-prep/protocol.json
```

Lee el run de E01 de `work/e01-results/e01-20261015T1504Z/run` y escribe en `<run>/eval`: `SUMMARY.md`, `summary.json`, `contrasts.json`, `rows.csv`, `by_condition_arm.csv` (A, Whisper), `w2v_*` (A, segundo receptor), `es_clean_rows.csv`, `lang_contrasts.json` y `lang_by_sentence.csv` (B). Si una puerta falla, los brazos afectados salen invalidados y se informan como tales. Se niega si ya existe `eval/summary.json`.
