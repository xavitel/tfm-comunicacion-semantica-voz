# Resultados Fase 1 · run `phase1-20260902T1630Z`

**Benchmark de preservación lingüística y semántica en canal limpio.** Informe principal:
`work/claude-runs/phase1-clean-semantic-benchmark.md`. Estado: **COMPLETE** (puertas del receptor superadas; campaña 100 audios × 8 condiciones × 3 repeticiones ASR; verificador en verde).

Nada de este directorio constituye por sí solo un sistema completo de comunicación semántica: es una evaluación orientada a tarea de cuánta información lingüística y de intención queda disponible en distintos puntos de la representación jerárquica de MIMI, con Opus CBR como control clásico.

## Dónde está cada cosa

| Ruta | Contenido |
|---|---|
| `run/` | Copia íntegra del directorio remoto `/root/voiceexp-phase1/phase1-20260902T1630Z/` (tarball `-full.tgz` verificado por SHA-256 tras la descarga desde S3). |
| `run/config.json`, `run/environment.json` | Configuración consolidada (corpus, receptor, ASR, generación, bootstrap, normalización) y entorno (inventario, nvidia-smi, `pip freeze` de ambos venvs, intérpretes y `sys.path` de cada proceso, modelo ASR y checkpoint MIMI con hashes). |
| `run/corpus/` | `corpus_manifest.jsonl` (185 filas: 30 FLEURS eval, 70 MInDS eval, 85 MInDS validación), `exclusions.jsonl` (81), `split_manifest.json`, `minds14_{train,validation,eval}_text.jsonl`, `ATTRIBUTION.md`, `LICENSES/`, `prepare_report.json`; audio fuente tal cual (`*/source/`) y canónico mono 24 kHz PCM16 (`*/canonical/`). Fuente y canónico son dos archivos del mismo ítem, no dos condiciones. |
| `run/receiver/` | `model.joblib` (TF-IDF char_wb 3–5 + regresión logística), `receiver_report.json` (puerta 1), `gates_report.json` (puertas 1 y 2), matrices de confusión de validación (texto y ASR), tabla larga del ASR de validación. |
| `run/variants/<sample_id>/` | `original.wav` (copia del canónico), `mimi_k{1,2,4,8}.wav`, `opus_{6k,12k,24k}.wav`, `mimi_codes8.npy` (int64 `[8, T]`, tokens del único encode a 8), `state.json` (hashes, gates, tokens, tiempos, bytes Opus, TOC, comprobación de truncación). `generation_report.json`, `asr_jobs_campaign.jsonl`. |
| `run/asr/` | `campaign.jsonl` (2 400 filas: 800 pares × 3 repeticiones), `validation_original.jsonl` (255), sus `*.report.json` con entorno, modelo y tiempos. |
| `run/eval/` | `long_table.csv/.parquet`, `per_sample_condition.csv`, `aggregates_{fleurs,minds14}.csv`, `confusion_minds14_<cond>.csv`, `per_class_accuracy_minds14.csv`, `paired_changes_minds14.csv`, `rate_table.csv`, `examples.{json,md}`, `summary.json`, `SUMMARY.md`, figuras `fig_rate_wer.png`, `fig_rate_cer.png`, `fig_wer_distribution.png`, `fig_rate_intent.png`, `fig_confusions_minds14.png`. |
| `run/gallery/` | **Selección auditiva**: `GALLERY.md` (qué escuchar, referencias e hipótesis ASR) y cuatro carpetas con las 8 condiciones de cada audio. |
| `run/inspection/` | Láminas forma de onda + espectrograma de los 4 audios de la galería y `inspection.json` con descriptores (RMS, centroide, corte al 95 %, energía > 4 kHz). |
| `run/verification/verification.json` | Verificador final (`ok: true`, sin gates fallidos). |
| `run/tests/` | Salidas de pytest en la VM (venv-aux: 18 passed, 1 skipped; venv MIMI: 49 passed). |
| `run/smoke/` | Smoke extremo a extremo previo (2 FLEURS + 2 intenciones) con sus propios artefactos. |
| `run/logs/`, `run/driver/` | Salidas y scripts tal como se ejecutaron en la VM. |
| `run/SHA256SUMS` | 1 701 hashes generados en la VM. Verificados localmente: 1 700 OK; el único desajuste es `logs/step90-package.out`, que se seguía escribiendo tras calcular las sumas. |
| `driver/` | Driver SSM local (`ssm-lib.sh`, `remote-*.sh`, `local-fetch-s3.sh`). |
| `logs/` | Salidas SSM locales de cada paso. |
| `smoke/smoke/` | Exportación temprana del smoke usada para inspeccionar WAV y láminas antes de la campaña. |
| `s3-download/` | Tarball completo y `SHA256SUMS` descargados de `s3://largesc-lab-154281998833-20260812/listen/phase1-20260902T1630Z/`. |
| `upload-manifest.sha256` | Hash del paquete de código subido a la VM. |
| `SHA256SUMS.local` | Hashes de todo este directorio local (generado al cierre). |

## Cómo escuchar la selección auditiva

Abrir `run/gallery/GALLERY.md` y reproducir los WAV de cada carpeta en orden `original → mimi_k1 → mimi_k2 → mimi_k4 → mimi_k8 → opus_6k → opus_12k → opus_24k`:

1. `01_fleurs_representativo/` (`fleurs-01526`): inteligibilidad de K=1 a K=8 frente a Opus.
2. `02_minds_intencion_conservada/` (`minds-60265d40c7abb7f83213812a`, intención *address*): la intención se reconoce en las ocho condiciones aunque K=1 y K=2 destrocen el texto.
3. `03_minds_intencion_cambia/` (`minds-60265d3bcfa37e1cf217af39`, intención *balance*): correcta en original, K=4, K=8 y Opus; en K=1 y K=2 el ASR alucina («amén amén», «suscríbete») y el clasificador predice *high_value_payment*.
4. `04_claramente_degradado/` (`fleurs-01587`): en K=1 el ASR entra en bucle («me da cuenta de que me da cuenta…», WER 14,7).

Las láminas de `run/inspection/*.png` muestran lo mismo en espectrograma: K=1 es ruido de banda ancha, Opus 6k recorta a 4 kHz y, en MInDS (fuente 8 kHz), MIMI K≥4 «inventa» contenido por encima de 4 kHz que la fuente no tiene.

Los audios proceden de FLEURS y MInDS-14 (CC BY 4.0; véase `run/corpus/ATTRIBUTION.md`). No hay audio privado del usuario.
