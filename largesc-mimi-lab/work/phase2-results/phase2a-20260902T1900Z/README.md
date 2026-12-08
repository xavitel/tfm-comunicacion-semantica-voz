# Resultados Fase 2A · run `phase2a-20260902T1900Z`

**Prueba de transmisión adaptativa guiada por éxito semántico (canal limpio).** Informe principal:
`work/claude-runs/phase2a-adaptive-semantic-transmission.md`. Apéndice estadístico de Fase 1:
`work/claude-runs/phase1-statistical-addendum.md`.

Estado: **COMPLETE** (cerrado en dos tiempos). La parte pública (apéndice, contenedor, calibración en validación, evaluación
sellada, baselines, oracle, galería pública, verificación) se completó a las 19:33 UTC y quedó congelada
(`SHA256SUMS.partial-20260902T1933Z`, `verification/public-hashes-before-private.sha256`; ningún archivo de `public/` cambió
después). La validación externa privada se interrumpió por una parada programada de la VM (19:00:29 UTC) y se completó a las
20:48 UTC tras reencenderla el usuario, con limpieza remota verificada (`driver/remote-private-cleanup.sh` → `REMOTE_CLEAN=1`)
y S3 vacío antes y después. Los resultados privados viven exclusivamente bajo `private/`.

Nada de este directorio constituye un sistema completo de comunicación semántica ni una comparación a igual bitrate con Opus.

## Estructura

| Ruta | Contenido |
|---|---|
| `public/phase1-statistical-addendum.json` | Datos del apéndice estadístico (Wilson, Clopper-Pearson, bootstrap estratificado, McNemar, monotonicidad). |
| `public/validation-vm/` | Salida de la VM para los 85 audios de validación: `asr/validation_mimi.jsonl` (1 020 transcripciones), `variants/<id>/{state.json, mimi_codes8.npy}`, `generation_report.json`, hashes de las entradas reutilizadas de Fase 1 (`inputs/phase1-input-hashes.sha256`). Sin WAV. |
| `public/features_validation.jsonl`, `public/features_eval.jsonl` | Señales del receptor por audio × condición (probabilidades medias del clasificador, voto, p_max, margen, entropía, señales de Whisper). `features_eval` se extrajo tras congelar la política. |
| `public/policy/` | `policy.json` (regla congelada), `policy_manifest.json` (hash), `calibration_grid.{json,csv}` (2 592 reglas), `calibration_diagnostics.json`, `calibration_summary.json`, `validation_incremental_bits.json`, figuras `fig_validation_*.png`. |
| `public/eval/` | Evaluación sellada: `decisions.{jsonl,csv}` (70 audios), `summary.json`, `SUMMARY.md`, `confusion_adaptive.csv`, `per_class_accuracy.csv`, `sensitivity.csv`, `sealed_evaluation_record.json`, `container_examples.json` + `container_messages/` (mensajes `.mlv1`/`.mlf1` reales de dos audios), figuras `fig_frontier_eval.png`, `fig_k_distribution_confidence.png`. |
| `public/gallery/` | Galería pública (MInDS-14, CC BY 4.0): parada en K=2, parada en K=4, llegada a K=8, fallo residual, comparación con K=2 fijo; `GALLERY.md`. |
| `private/` | **Solo local, no publicar.** `jobs/job-*/receipt.json` (tres intentos: `…-49aa` fallido por hashes con CRLF y limpieza verificada; `…-1560` interrumpido por la parada de la VM, con `manual-cleanup-receipt.json`; `…-9c87` completado: 16 clips, 384 transcripciones, S3 y directorio remoto limpios y verificados). `vm-results/` (variantes MIMI/Opus y ASR de los 16 clips), `eval/` (`long_table_private.csv`, `per_clip_condition_private.csv`, `critical_items_private.csv`, `examples_private.{json,md}`, `summary_private.json`, `SUMMARY_PRIVATE.md`, `summary_sanitized.json` sin texto para citar en el informe), `gallery/` (etiquetada `PRIVATE – DO NOT PUBLISH`). |
| `config/` | `run_config.json` (contenedor, rejilla, criterio, objetivos a priori), copia de `policy.json` y `policy_manifest.json`. |
| `code/` | Copia de `phase2.py`, `phase1.py`, `phase0.py`, scripts `phase2-*.py` y tests. |
| `driver/` | Driver SSM (`ssm-lib.sh`), paso de validación (`remote-p2-10-validation.sh`), limpieza privada pendiente (`remote-private-cleanup.sh`). |
| `logs/` | Salidas SSM locales y registros de los trabajos privados (sin contenido privado). |
| `verification/verification.json` | Verificador final (gates públicos en verde; gates privados fallidos por el bloqueo). |
| `s3-download/` | Tarball de validación descargado de `listen/phase2a-20260902T1900Z/` con su hash verificado. |
| `SHA256SUMS` | Hashes de todo el directorio (generado al cierre). |

## Cómo escuchar la galería pública

Abrir `public/gallery/GALLERY.md`; cada carpeta contiene `original`, `mimi_k2`, `mimi_k4`, `mimi_k8` y `opus_6k` del mismo audio
(WAV reutilizados de la Fase 1) con la decisión de la política por etapa y las hipótesis ASR.

## Galería privada

`private/gallery/GALLERY_PRIVATE.md`: una carpeta por clip (`clip-NNNNNN`) con las ocho condiciones, la transcripción humana,
los elementos críticos y las hipótesis ASR. Etiquetada `PRIVATE – DO NOT PUBLISH`; nunca debe copiarse a un paquete público
ni a un prefijo S3 compartido. Los archivos llevan el sufijo `__PRIVATE.wav`.
