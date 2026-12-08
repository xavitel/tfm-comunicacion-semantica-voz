# E03 · Anexo 01 · Runbook (diferencias respecto a `../RUNBOOK.md`)

Todo lo que no se cita aquí sigue igual que en el RUNBOOK principal (reglas, pasos 8, A0–A3, E, empaquetado y 9). Run nuevo con identificador nuevo; el run `e03-20261110T2214Z` no se toca ni se reutiliza.

## F′. Congelación del anexo (local, antes de cualquier transcripción)

1. Javier rellena `approved_by`. En `amendment.json`: `status` → `FROZEN · congelado antes de transcribir audio de en_us test y de generar máscaras`, añadir `frozen_utc`; actualizar la primera línea de `amendment.md`.
2. Si cambian las constantes de nivel (`TARGET_RMS_DBFS`, `SENSITIVITY_MIN_ORIGINAL_DBFS` en `src/largesc_mimi_lab/e03_level.py`), cambiarlas también en `amendment.json` (`level.target_rms_dbfs`, `sensitivity.min_original_rms_dbfs`) y recalcular `code_sha256` y `code.sha256`. Los scripts se niegan si no coinciden.
3. Desde la raíz del laboratorio:

```bash
python -m pytest -q -p no:cacheprovider --basetemp="$TEMP/e03-pytest" tests/test_e03*.py tests/test_e01*.py tests/test_phase2b*.py tests/test_phase2c.py
sha256sum -c work/e03-prep/amendment-01/code.sha256
(cd work/e03-prep/amendment-01 && sha256sum amendment.json amendment.md RUNBOOK.md code.sha256 > SHA256SUMS)
sha256sum -c work/e03-prep/code.sha256 && (cd work/e03-prep && sha256sum -c SHA256SUMS)
sha256sum -c work/e01-prep/code.sha256 && (cd work/e01-prep && sha256sum -c SHA256SUMS) && sha256sum -c work/e01-prep/amendment-01/code.sha256 && (cd work/e01-prep/amendment-01 && sha256sum -c SHA256SUMS)
```

El `SHA256SUMS` de `work/e03-prep/` no cambia: `amendment-01/` no figura en él.

## 0′. Código y comprobaciones

- **Paquete:** `driver/make-code-package-a01.sh` en lugar de `make-code-package.sh`. El script principal hace `cd` al laboratorio antes de escribir y falla con la ruta relativa que indica el RUNBOOK principal (`$RUN_ID/code.tgz`); con él hay que pasar una ruta absoluta. El de este anexo resuelve la ruta antes, incluye `work/e03-prep/amendment-01` y exige que el anexo esté congelado y conforme a su sello.
- **Setup:** `remote-e03a01-00-setup.sh` en lugar de `remote-e03-00-setup.sh`: lo mismo (≥ 60 GB libres, hashes de E01, del anexo de E01 y de E03) más los hashes del anexo 01 de E03, y copia a `$R/driver` el generate del anexo con el nombre de bloque `e03-20-generate`.

```bash
cd work/e03-results
RUN_ID=e03-$(date -u +%Y%m%dT%H%MZ); export RUN_ID
mkdir -p $RUN_ID && bash driver/make-code-package-a01.sh $RUN_ID/code.tgz
cd $RUN_ID && export LOGDIR=$PWD/logs && source ../driver/ssm-lib.sh
ssm_upload code.tgz /root/voiceexp-e03/$RUN_ID/code
ssm_run ../driver/remote-e03a01-00-setup.sh 300 e03-00-setup
```

Debe terminar con `SETUP_OK` y mostrar `anexo E03 OK (5 ficheros de código)`.

## 1′. Generación

```bash
ssm_start_bg ../driver/remote-e03a01-20-generate.sh e03-20-generate
ssm_start_bg ../driver/remote-e03-90-chain.sh e03-90-chain
bash ../driver/local-watch-and-stop.sh &
```

El nombre de bloque `e03-20-generate` es el que espera `remote-e03-90-chain.sh` (sin cambios). El paso 1 usa `scripts/e03-level-prepare-corpus.py --amendment work/e03-prep/amendment-01/amendment.json`; los pasos 2–7 son los del RUNBOOK principal. En `corpus/prepare_report.json` comprobar `status: passed` y `level_pool`. Según la prueba en seco: 637 grabaciones pasan el QC, 347 seleccionadas y 337 emparejadas con E01.

## 9′. Sensibilidad (local, una sola vez, después del paso 9)

```powershell
python scripts/e03-level-sensitivity.py --run-dir work/e03-results/<RUN_ID>/run --protocol work/e03-prep/protocol.json --amendment work/e03-prep/amendment-01/amendment.json
```

Escribe `eval/level_sensitivity.json` y `eval/LEVEL_SENSITIVITY.md`; no toca `SUMMARY.md`. Se niega si falta la evaluación principal o si ya existe su salida.
