# Fase 1 · Benchmark de preservación lingüística y semántica en canal limpio

- Fecha: 2026-09-02 (ejecuciones en la VM entre 16:51 y 17:31 UTC)
- Run id: `phase1-20260902T1630Z`
- Artefactos: `work/phase1-results/phase1-20260902T1630Z/` (local; `run/` es la copia íntegra verificada del remoto) y `/root/voiceexp-phase1/phase1-20260902T1630Z/` (VM). Copia en S3: `s3://largesc-lab-154281998833-20260812/listen/phase1-20260902T1630Z/` (prefijo autorizado por el usuario).
- Antecedente: `phase0-d-vm-validation.md` (mecanismo K=1,2,4,8 por truncación física validado).
- Convención: **[E]** evidencia en archivo de este run; **[S]** suposición o inferencia.

## 1. Estado: COMPLETE

Las dos puertas del receptor se superaron sobre el conjunto de validación independiente, la campaña de 100 audios × 8 condiciones × 3 repeticiones ASR se ejecutó íntegra (800 pares completos), el verificador final está en verde y los artefactos se recuperaron localmente con hashes verificados.

## 2. Resumen ejecutivo

1. **La jerarquía de MIMI es real y monótona sobre habla española.** Con un único encode a 8 codebooks y truncación física, cada codebook adicional mejora tanto la transcripción como el reconocimiento de intención. FLEURS (n=30, referencia humana): WER medio 1,73 → 0,40 → 0,127 → 0,053 para K=1, 2, 4, 8 (original 0,031). MInDS-14 (n=70): accuracy de intención 0,186 → 0,600 → 0,814 → 0,971 (original 0,986). **[E]** `run/eval/aggregates_*.csv`
2. **K=8 (1 100 bit/s de tokens teóricos) queda al nivel de Opus CBR a 6 kbit/s** en ambas tareas: WER 0,053 frente a 0,054 y accuracy 0,971 frente a 0,971, con los mismos 67 aciertos comunes y un fallo distinto cada uno. Esto **no** es una comparación a igual bitrate de transporte: la tasa MIMI excluye framing, índices, protección y cabeceras. **[E]**
3. **Con K=4 (550 bit/s teóricos) se conserva el 81 % de las intenciones (IC 95 % 0,71–0,90) con un WER de 0,127 en FLEURS.** Es el punto de operación intermedio más interesante. K=2 conserva el 60 % (0,49–0,71) con WER 0,40. K=1 conserva el 18,6 % (0,10–0,27), por encima del azar (7,1 %) pero con el ASR alucinando en dos de cada tres audios (WER ≥ 1 en el 67 %). **[E]**
4. **Hay indicios, no prueba, de que la intención es algo más robusta que el texto literal:** en MInDS el WER auxiliar frente al texto del dataset se duplica de original a K=4 (0,39 → 0,87) mientras la accuracy solo cae 17 puntos; y hay audios cuya intención sobrevive con texto destrozado (galería, carpeta 02). Pero con 5 audios por clase la resolución por clase es de 20 puntos. **[E]/[S]**
5. **El receptor es válido para esta comparación**: puerta 1 (texto de referencia → clasificador) 0,988 sobre 85 textos de validación; puerta 2 (audio original de validación → ASR → clasificador) 1,000 sobre 85 audios. El ASR fue determinista: las 3 repeticiones produjeron texto idéntico en los 800 pares y en los 85 de validación; no hubo predicciones inestables ni transcripciones vacías. **[E]** `run/receiver/gates_report.json`
6. **Corrección de premisas del encargo**: las transcripciones de MInDS-14 son Google ASR 1-best según su artículo, no humanas (las etiquetas de intención sí son de referencia); ambos datasets ya están en Parquet en las revisiones fijadas; scikit-learn 1.9.0 exige Python ≥ 3.11; el túnel SSM sigue sin funcionar y la recuperación se hizo por S3. Detalle en §4.

## 3. Pregunta e hipótesis

**Pregunta.** ¿Conserva progresivamente la representación jerárquica de MIMI (K=1, 2, 4, 8 codebooks, obtenidos por truncación de un único encode a 8) el contenido lingüístico del habla española y la información necesaria para reconocer la intención del hablante, en canal limpio y frente a un control Opus CBR?

**Hipótesis de trabajo (formulada a priori, no asumida).** Las capas iniciales podrían conservar información lingüística o de tarea útil a una tasa representacional pequeña, y los codebooks adicionales mejorarían progresivamente reconstrucción y contenido. Resultados válidos a priori incluían tanto la conservación de la intención con pocos codebooks como la degradación conjunta, la inestabilidad del receptor o la ausencia de jerarquía.

## 4. Qué se ejecutó realmente y qué premisas se corrigieron

| Paso | Ejecutado | Evidencia |
|---|---|---|
| Auditoría local/remota y lectura de documentación | Sí | conversación; `run/environment/inventory.txt` |
| Entornos aislados en la VM: `venv-aux` (corpus, receptor, evaluación) y `venv-asr` (faster-whisper), ambos Python 3.11.15 creados desde el intérprete base del venv MIMI; el venv MIMI no se modificó | Sí | `run/environment.json`, `pip-freeze-{aux,asr}.txt` |
| Tests locales (19) y en la VM (venv-aux 18 + 1 skipped; venv MIMI 49 incluidos Fase 0 y preflight) | Sí | `run/tests/tests-{aux,mimi}.txt` |
| Smoke extremo a extremo (2 FLEURS + 2 intenciones, 8 condiciones, ASR ×3, puertas, evaluación, verificación, láminas) e inspección de sus WAV/espectrogramas | Sí | `run/smoke/`, `smoke/smoke/inspection/*.png` |
| Corpus completo: 30 FLEURS + 70 MInDS eval + 85 MInDS validación + 331 textos de entrenamiento | Sí | `run/corpus/` |
| Receptor: entrenamiento, puerta 1, ASR ×3 de 85 originales de validación, puerta 2 | Sí, ambas superadas | `run/receiver/` |
| Generación de 800 variantes (MIMI un encode a 8 + truncación; Opus CBR 6/12/24) con comprobación de truncación en 8 audios | Sí, 100/100 | `run/variants/generation_report.json` |
| ASR de campaña: 2 400 transcripciones en tres pasadas completas | Sí, 0 errores | `run/asr/campaign.report.json` |
| Evaluación, figuras, galería, verificación final, empaquetado, S3, descarga y verificación local | Sí | `run/eval/`, `run/gallery/`, `run/verification/`, `s3-download/` |

Premisas corregidas con justificación:

1. **MInDS-14 no tiene transcripciones humanas.** El artículo (Gerz et al., 2021, §4) indica: «For all recordings in all languages, we run the Google ASR model for the respective language variant to obtain n-best written transcriptions». La puerta 1 se renombra «texto de referencia del dataset → clasificador» y el WER de MInDS se reporta solo como auxiliar. Las etiquetas de intención sí son de referencia porque el hablante recibía la intención antes de grabar. FLEURS sí tiene transcripción humana y sostiene WER/CER.
2. **Datasets en Parquet.** `google/fleurs@437d9e66…` (commit «Add 'es_419' config data files», 2026-01-14) y `PolyAI/minds14@40ce77cb…` («Convert dataset to Parquet», 2025-08-12). Se descargaron los shards por revisión con `huggingface_hub` y se leyeron con `pyarrow`; no hizo falta `datasets` ni `trust_remote_code`. SHA-256 de los shards verificado contra el `lfs.sha256` del Hub (FLEURS `4318ab0fdf28bc41…`, MInDS `989bf2f90676a5eb…`, este último también contra el hash calculado localmente).
3. **`scikit-learn==1.9.0` exige Python ≥ 3.11**; el Python del sistema de la VM es 3.10. Se usó el CPython 3.11.15 de uv que sirve de base al venv MIMI.
4. **Transferencia.** El túnel `AWS-StartPortForwardingSession` volvió a no abrir puerto local (dos métodos), la instancia no tiene key pair y por SSM base64 los ~400 MB habrían tardado horas. Con autorización del usuario se usó S3 en el prefijo exclusivo `listen/phase1-20260902T1630Z/` (el rol de la instancia solo permite `PutObject` en `listen/*`).
5. **Proporción de habla.** El VAD energético rechazaría por sí solo el 75 % del pool FLEURS y el 70 % de MInDS; la medición se declaró no fiable y el criterio pasó a advertencia registrada (`qc.speech_ratio_warning` en el manifiesto), como preveía el enunciado («si la medición es suficientemente fiable»).
6. **Tamaño de MInDS**: 70 audios (5 por clase) por decisión del usuario; validación 85 (6 por clase, más una fila arrastrada por cohesión de un grupo de texto duplicado).

## 5. Entorno local y remoto

| Elemento | Valor medido |
|---|---|
| VM | `i-0d42b6d90be4caf04`, g6.2xlarge, eu-south-2, NVIDIA L4 23 034 MiB, Ubuntu 22.04.5, 8 vCPU, 30 GB RAM, 52 GB libres al cierre |
| venv MIMI (sin cambios) | Python 3.11.15, torch 2.7.1+cu126, moshi 0.2.13, numpy 2.2.6; checkpoint `kyutai/moshiko-pytorch-bf16/tokenizer-e351c8d8-checkpoint125.safetensors`, sha256 `09b782f0…f50`, 384 644 900 B, resuelto sin red |
| venv-aux | Python 3.11.15; scikit-learn 1.9.0, pyarrow 24.0.0, soxr 1.1.0, pandas 3.0.5, numpy 2.2.6, scipy 1.17.1, matplotlib 3.11.1, huggingface_hub 1.29.0, boto3 |
| venv-asr | Python 3.11.15; faster-whisper 1.2.1, ctranslate2 4.8.1, nvidia-cublas-cu12 12.6.4.1, nvidia-cudnn-cu12 9.5.1.17, huggingface_hub 0.36.2, tokenizers 0.22.2, av 18.1.0, onnxruntime 1.29.0; sin ningún módulo cargado desde `/opt/largesc-web/site-packages` (comprobación registrada) |
| ASR | `large-v3-turbo` = snapshot `mobiuslabsgmbh/faster-whisper-large-v3-turbo@0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, `model.bin` 1 617 884 929 B, sha256 `e76620f83d5f5b69…`; CUDA float16; `local_files_only` |
| libopus | 1.3.1 del sistema (ctypes) |
| Local | Windows 11, Git Bash, `voice-manifold-explorer/.venv` (Python 3.11.15, sklearn 1.9.0, soxr 1.1.0) para tests y ensayo del preparador |

Cada proceso registró `sys.executable`, `sys.path`, versiones y comprobación de sombreado en su informe (`run/environment.json` los consolida).

## 6. Corpus y particiones

| Conjunto | n | Selección | Uso |
|---|---|---|---|
| FLEURS es_419, split `validation` | 30 (15 mujeres, 15 hombres) | determinista por `sha256(seed|fleurs|id_frase|uid)`, una grabación por frase, género equilibrado, QC | WER/CER frente a transcripción humana |
| MInDS-14 es-ES · evaluación (sellada) | 70 (5 × 14 intenciones) | determinista por `sha256(seed|minds14|uid)`, solo audios con texto normalizado único y QC ok | intención (y WER auxiliar) |
| MInDS-14 · validación | 85 (6 por clase; `balance` 7 por cohesión de grupo) | determinista, consciente de grupos de texto | puertas 1 y 2 |
| MInDS-14 · entrenamiento (solo texto) | 331 | resto (incluye 56 audios > 20 s, usados solo como texto) | clasificador |

Semilla 20260902. Sin solapamiento entre entrenamiento, validación y evaluación por uid, hash del audio fuente y texto normalizado (`split_manifest.json → overlap_check.ok = true`, recalculado por el verificador). Duración media 11,0 s (FLEURS) y 9,1 s (MInDS); total 968 s de audio evaluado.

Canónico: mono, 24 kHz, PCM16, remuestreo soxr VHQ, sin denoise ni normalización; solo se escala si el pico supera 1,0 (no ocurrió). MInDS-14 es 8 kHz µ-law: el remuestreo a 24 kHz no recupera contenido por encima de 4 kHz (documentado en manifiesto y atribución; visible en `run/inspection/minds-*.png`). Reproducibilidad entre máquinas: los 185 audios fuente y canónicos tienen **SHA-256 idéntico** entre la preparación de ensayo en Windows y la de la VM. **[E]**

## 7. Exclusiones y sustituciones

81 registros en `run/corpus/exclusions.jsonl`:

| Motivo | FLEURS | MInDS-14 |
|---|---|---|
| QC del pool: duración > 20 s | 15 | 56 |
| Selección: candidato rechazado por QC (duración) al recorrer el orden determinista | 3 | 6 |
| Selección: frase ya usada por otro género | 1 | — |

No hubo audio vacío, ilegible, con NaN, silencioso ni con clipping > 1 %. MInDS tiene 4 textos duplicados (10 filas): excluidos de la evaluación sellada y asignados como grupo completo a validación o entrenamiento.

## 8. Arquitectura del receptor y resultado de las puertas

ASR: faster-whisper `large-v3-turbo`, `language="es"`, `beam_size=5`, `temperature=0`, `condition_on_previous_text=False`, `vad_filter=False`, float16, 3 repeticiones en pasadas completas. Normalización de texto `phase1-es-v1`: NFC, minúsculas, puntuación → espacio, tildes y dígitos conservados, sin conversión cifra↔palabra (se documenta; «ochenta por ciento» frente a «80» cuenta como error).

Clasificador: `TfidfVectorizer(char_wb, 3–5, min_df=2, sublinear_tf)` + `LogisticRegression(max_iter=2000, class_weight="balanced", random_state=20260902)`, 14 etiquetas oficiales, vocabulario 3 975 n-gramas, sin ajuste de hiperparámetros. Voto mayoritario de 3 predicciones; tres distintas ⇒ inestable e incorrecto; transcripción vacía ⇒ incorrecta.

| Puerta | Conjunto | Valor | Umbral | Resultado |
|---|---|---|---|---|
| 1 · texto de referencia del dataset → clasificador | 85 textos de validación | **0,988** (IC 95 % 0,965–1,000; macro-F1 0,989; único error: *cash_deposit* → *balance*) | ≥ 0,80 | superada |
| 2 · audio original de validación → ASR → clasificador | 85 audios | **1,000** (macro-F1 1,000; 0 inestables; WER auxiliar medio 0,278) | ≥ 0,75 | superada |

Diagnóstico adicional: validación cruzada 5-fold sobre entrenamiento 0,973. Techo sobre las 70 muestras selladas (texto de referencia → clasificador, calculado solo al final): 0,986, macro-F1 0,986; azar 0,071.

## 9. Condiciones de códec y tasas

| Condición | Familia | Tasa nominal | Tipo de tasa | Payload medido | Modo Opus (TOC) |
|---|---|---|---|---|---|
| original | referencia | — | canónico 24 kHz sin códec | — | — |
| mimi_k1 | MIMI | 137,5 bit/s | tasa teórica bruta de tokens (12,5 Hz × 11 bit × K) | — | — |
| mimi_k2 | MIMI | 275 bit/s | ídem | — | — |
| mimi_k4 | MIMI | 550 bit/s | ídem | — | — |
| mimi_k8 | MIMI | 1 100 bit/s | ídem | — | — |
| opus_6k | Opus CBR 20 ms | 6 000 bit/s | bitrate solicitado (payload) | 6 000 bit/s (15 B/paquete, constante) | SILK NB |
| opus_12k | Opus CBR 20 ms | 12 000 bit/s | ídem | 12 000 bit/s (30 B) | SILK WB |
| opus_24k | Opus CBR 20 ms | 24 000 bit/s | ídem | 24 000 bit/s (60 B) | Hybrid SWB |

La tasa MIMI no incluye framing, índices de paquete, protección, cabeceras ni transporte; la de Opus es payload sin RTP/UDP/IP. **No son comparables como bitrate de transporte** y las figuras lo etiquetan así. MIMI: un único `encode` a 8 por audio (`mimi_codes8.npy`, int64 `[8, T]`, T = ⌈muestras/1920⌉, índices en [0, 2048)), K por `codes[:, :K]`, estado no-streaming verificado antes de cada llamada, sin relleno de ceros. Comprobación de truncación en 8 audios: recodificar con K=1, 2, 4 coincide exactamente con el prefijo del encode a 8 en los 8 casos (8/8). Opus vía libopus 1.3.1, VoIP, VBR desactivado, complejidad 10, sin pérdidas, FEC/DTX por defecto (desactivados).

## 10. Métricas completas

### 10.1 FLEURS es_419 (n=30, referencia humana; valor por audio = mediana de 3 repeticiones; IC bootstrap 95 % con 2 000 remuestreos por audio)

| Condición | WER medio [IC] | WER mediana | WER acotado a 1 [IC] | ΔWER vs original [IC] | CER medio [IC] | % WER ≥ 1 | SI-SDR diag. (dB) |
|---|---|---|---|---|---|---|---|
| original | 0,031 [0,011, 0,053] | 0,000 | 0,031 | — | 0,014 [0,003, 0,028] | 0 | — |
| mimi_k1 | 1,731 [0,967, 2,844] | 1,000 | 0,927 [0,861, 0,979] | +1,701 [+0,932, +2,820] | 1,194 [0,781, 1,776] | 67 | −45,8 |
| mimi_k2 | 0,400 [0,319, 0,484] | 0,375 | 0,400 | +0,369 [+0,285, +0,455] | 0,234 [0,160, 0,321] | 7 | −25,5 |
| mimi_k4 | 0,127 [0,088, 0,168] | 0,111 | 0,127 | +0,096 [+0,065, +0,131] | 0,058 [0,038, 0,079] | 0 | −2,7 |
| mimi_k8 | 0,053 [0,030, 0,077] | 0,030 | 0,053 | +0,022 [+0,010, +0,037] | 0,024 [0,011, 0,038] | 0 | +4,0 |
| opus_6k | 0,054 [0,033, 0,075] | 0,036 | 0,054 | +0,023 [+0,011, +0,038] | 0,023 [0,011, 0,037] | 0 | −25,5* |
| opus_12k | 0,032 [0,012, 0,054] | 0,000 | 0,032 | +0,002 [−0,003, +0,008] | 0,015 [0,004, 0,030] | 0 | −25,7* |
| opus_24k | 0,034 [0,014, 0,056] | 0,000 | 0,034 | +0,004 [+0,000, +0,010] | 0,017 [0,005, 0,031] | 0 | −25,4* |

\* El SI-SDR de Opus no compensa el retardo algorítmico del códec y no es interpretable; se conserva solo como diagnóstico. Sin diferencias apreciables por género (K=2: 0,42 mujeres / 0,38 hombres; K=4: 0,12 / 0,13; K=8: 0,06 / 0,05).

### 10.2 MInDS-14 es-ES (n=70; accuracy con voto mayoritario; IC bootstrap por audio)

| Condición | Accuracy [IC] | Δacc vs original [IC] | Macro-F1 [IC] | Cambio emparejado (ambos / solo original / solo condición / ninguno) | Inestables | Vacías | WER aux. vs texto dataset |
|---|---|---|---|---|---|---|---|
| original | 0,986 [0,957, 1,000] | — | 0,986 | 69 / 0 / 0 / 1 | 0 | 0 | 0,393 |
| mimi_k1 | 0,186 [0,100, 0,271] | −0,800 [−0,886, −0,700] | 0,177 | 13 / 56 / 0 / 1 | 0 | 0 | 1,410 |
| mimi_k2 | 0,600 [0,486, 0,714] | −0,386 [−0,500, −0,271] | 0,586 | 42 / 27 / 0 / 1 | 0 | 0 | 1,025 |
| mimi_k4 | 0,814 [0,714, 0,900] | −0,171 [−0,271, −0,086] | 0,817 | 57 / 12 / 0 / 1 | 0 | 0 | 0,867 |
| mimi_k8 | 0,971 [0,929, 1,000] | −0,014 [−0,043, +0,000] | 0,970 | 68 / 1 / 0 / 1 | 0 | 0 | 0,471 |
| opus_6k | 0,971 [0,929, 1,000] | −0,014 [−0,043, +0,000] | 0,971 | 68 / 1 / 0 / 1 | 0 | 0 | 0,433 |
| opus_12k | 0,986 [0,957, 1,000] | +0,000 | 0,986 | 69 / 0 / 0 / 1 | 0 | 0 | 0,403 |
| opus_24k | 0,986 [0,957, 1,000] | +0,000 | 0,986 | 69 / 0 / 0 / 1 | 0 | 0 | 0,394 |

Accuracy por clase (5 audios por clase, resolución de 0,2): en K=4 todas las clases ≥ 0,6 salvo *pay_bill* (0,4); en K=2 *pay_bill* cae a 0,0 y *direct_debit* a 0,2, mientras *app_error* se mantiene en 1,0; en K=1 solo *address* y *balance* alcanzan 0,6 (`run/eval/per_class_accuracy_minds14.csv`, `fig_confusions_minds14.png`). *pay_bill* es la clase más frágil también en original (0,8) y en K=8 (0,6, confundida con *freeze*).

### 10.3 Métricas auxiliares

Tiempos de archivo completo en L4, no latencia de streaming: MIMI encode mediana 0,041 s (máx. 0,70 s), decode 0,018–0,022 s, RTF encode+decode K=8 mediana 0,006 (p95 0,015); Opus RTF 0,018–0,032 (ctypes, un frame por llamada). ASR 0,273 s por transcripción de media (2 400 en 655 s). Generación completa 111 s; ASR de campaña 11 min.

## 11. Intervalos de confianza

Todos los IC son bootstrap percentil al 95 % con 2 000 remuestreos **por audio original** (nunca por repetición ASR), semilla 20260902, con los mismos índices de remuestreo para las diferencias emparejadas. Con n=30 (FLEURS) y n=70 (MInDS) los intervalos son anchos: ±0,1 en accuracy para K=2/K=4, y el IC del WER de K=1 (0,97–2,84) está dominado por audios con alucinaciones largas (máx. 14,7).

## 12. Figuras y tablas

`run/eval/fig_rate_wer.png`, `fig_rate_cer.png` (FLEURS, tasa–WER/CER con IC, original como línea de referencia), `fig_rate_intent.png` (MInDS, tasa–accuracy con techo y azar), `fig_wer_distribution.png` (cajas por condición), `fig_confusions_minds14.png` (8 matrices). Tablas: `aggregates_fleurs.csv`, `aggregates_minds14.csv`, `per_class_accuracy_minds14.csv`, `paired_changes_minds14.csv`, `rate_table.csv`, `per_sample_condition.csv`, `long_table.csv/.parquet` (2 400 filas). El eje de tasa es logarítmico y separa explícitamente «tokens teóricos» (MIMI) de «payload medido» (Opus).

## 13. Análisis de errores

- **K=1 (137,5 bit/s) produce audio de banda ancha sin estructura armónica reconocible** (láminas `run/inspection/`); Whisper alucina texto plausible sin relación con el contenido («gracias por ver el video», «amén amén», bucles «me da cuenta de que…»). El 67 % de los audios FLEURS tiene WER ≥ 1 y la relación de longitud hipótesis/referencia mediana es 0,31 con máximo 14,9. La accuracy de intención (0,186) está por encima del azar; el clasificador acierta sobre todo *address* y *balance*, posiblemente por restos de palabras frecuentes, pero el receptor no es fiable en este régimen.
- **K=2 (275 bit/s) recupera armónicos toscos**: WER 0,40, 7 % de audios con WER ≥ 1, 60 % de intenciones. Ejemplo (mediana): «vamos a seguir los países de américa central de abajo con el 80…» frente a «aun así los países de américa central gravaron con aranceles el ochenta por ciento…».
- **K=4 (550 bit/s)**: WER 0,127; 12 intenciones se pierden respecto al original, la mayoría con WER auxiliar ≥ 0,9 (texto muy alterado) y varias de audios cortos (2,9–6 s). Confusiones hacia *freeze* y *high_value_payment*.
- **K=8 (1 100 bit/s)**: WER 0,053; los peores casos coinciden con los del original y son artefactos de normalización/ASR, no del códec: «gravaron»→«grabaron», «ochenta por ciento»→«80», «e e u u»→«estados unidos», topónimos japoneses. Comparado con Opus 6k por audio: 6 mejor, 8 peor, 16 empates en FLEURS; 67 aciertos comunes en MInDS, con un fallo distinto cada uno (*pay_bill*→*freeze* en K=8; *address*→*freeze* en Opus 6k).
- **Efecto de la fuente de 8 kHz**: en MInDS, MIMI K≥4 sintetiza contenido por encima de 4 kHz ausente en la fuente (espectrogramas) y el WER auxiliar de K=8 (0,47) queda algo peor que el del original (0,39), mientras que en FLEURS a 16 kHz la diferencia es menor (0,053 frente a 0,031). Opus recorta a la banda del modo (NB/WB/SWB) sin inventar contenido. **[S]** el remuestreo 8→24 kHz podría penalizar a MIMI más que a Opus; no se ha aislado.
- **Determinismo del ASR**: 100 % de salidas idénticas en las 3 repeticiones (float16, beam 5, temperatura 0). Las repeticiones no aportaron variabilidad; sirven como comprobación de determinismo. La variabilidad de ~0,03–0,06 WER observada en Fase 0 con audio idéntico no se reprodujo aquí (allí el ASR corría dentro del venv MIMI con `sys.path` anexado).

## 14. Ejemplos auditivos localizables

`run/gallery/GALLERY.md` con cuatro carpetas de 8 WAV cada una (nombres `<sample_id>__<condición>.wav`), referencias e hipótesis ASR por condición:

1. `01_fleurs_representativo` · `fleurs-01526` (WER en K=8 más cercano a la mediana).
2. `02_minds_intencion_conservada` · `minds-60265d40c7abb7f83213812a` (*address*; correcta en las 8 condiciones aunque K=1 transcriba «así que tú me cambias de aquí»).
3. `03_minds_intencion_cambia` · `minds-60265d3bcfa37e1cf217af39` (*balance*; correcta en original, K=4, K=8 y Opus; en K=1 y K=2 → *high_value_payment*).
4. `04_claramente_degradado` · `fleurs-01587` (K=1 con WER 14,7 por bucle de alucinación).

Láminas forma de onda + espectrograma de los mismos audios en `run/inspection/`.

## 15. Qué evidencia aporta sobre conservación semántica

- La representación de MIMI conserva **progresivamente** el contenido lingüístico y la información de intención: cada duplicación de codebooks mejora ambas medidas con intervalos que no se solapan entre K=1, K=2 y K=4, y K=8 se acerca al original.
- Con 550 bit/s de tokens teóricos (K=4) un receptor ASR+clasificador estándar recupera cuatro de cada cinco intenciones bancarias en español telefónico, y con 1 100 bit/s (K=8) 68 de 70, igual que Opus a 6 kbit/s.
- La información de tarea parece degradarse **algo más despacio** que el texto literal (WER auxiliar ×2,2 frente a −17 puntos de accuracy entre original y K=4), pero la resolución por clase (0,2) y el tamaño del IC no permiten afirmarlo con fuerza.

## 16. Qué no demuestra

- No es un sistema de comunicación semántica ni una comparación a igual bitrate de transporte: la tasa MIMI excluye framing, protección y cabeceras, y Opus a 6 kbit/s transporta ~5,5 veces más payload que K=8.
- No mide canal con pérdidas, ruido, streaming, latencia conversacional ni percepción humana; el «receptor» es un ASR y un clasificador de texto, no oyentes.
- La intención de MInDS-14 son 14 clases bancarias con léxico muy discriminativo; la conservación observada no generaliza a tareas semánticas abiertas.
- La referencia textual de MInDS es ASR (Google), no humana; su WER es auxiliar. La referencia humana solo existe en FLEURS.
- K=1 «semántico» por entrenamiento no conserva contenido lingüístico utilizable por este receptor en canal limpio; nada aquí respalda llamarlo semántico en el sentido del TFM.
- El determinismo del ASR hace que las tres repeticiones no midan variabilidad real; con otro `compute_type` o hardware podría no cumplirse.

## 17. Riesgos y limitaciones

1. Tamaño: n=30 y n=70 (5 por clase) → IC anchos y accuracy por clase en pasos de 0,2.
2. Fuente MInDS a 8 kHz remuestreada: posible penalización asimétrica a MIMI (§13).
3. VAD energético no fiable para proporción de habla; el criterio quedó como advertencia.
4. Normalización sin conversión cifra↔palabra: infla ligeramente el WER de todas las condiciones por igual (visible en el original, 0,031).
5. Opus vía ctypes con un frame por llamada: sus tiempos no son representativos de una implementación real.
6. SI-SDR no interpretable para Opus (retardo no compensado) y pobre para MIMI a K bajos; se conserva solo como diagnóstico.
7. El laboratorio sigue sin control de versiones Git; la identidad del código se apoya en `upload-manifest.sha256` (`4143ab9f…`) y en los hashes del `run/code/`.
8. El único desajuste de `run/SHA256SUMS` es el log del propio paso de empaquetado, escrito después de calcular las sumas.

## 18. Siguiente experimento recomendado

Repetir el mismo protocolo con **canal con pérdidas** (IID y ráfagas con las máscaras M0–M4 ya existentes) sobre estas mismas 100 muestras y los mismos 8 brazos, añadiendo (a) un presupuesto de transporte explícito para MIMI (empaquetado de tokens con cabecera declarada) que permita comparar con Opus a igual tráfico, (b) MInDS a 5–7 por clase pero con audio de 16 kHz si existe alternativa, y (c) una evaluación humana ciega pequeña sobre la galería para anclar las métricas automáticas. Solo si K=4/K=8 mantienen la ventaja de intención bajo pérdidas tendría sentido abrir la protección desigual de codebooks.

## 19. Archivos creados o modificados

| Archivo | Tipo | Descripción |
|---|---|---|
| `src/largesc_mimi_lab/phase1.py` | **nuevo** | Utilidades puras: condiciones y tasas, datasets fijados, normalización y WER/CER, selección determinista, particiones y solapamientos, QC de audio y canónico, voto/inestabilidad, métricas, bootstrap por audio, TOC Opus, snapshot de entorno y sombreado, manifiestos |
| `scripts/phase1-prepare-corpus.py` | **nuevo** | Descarga por revisión, QC, selección, canónico, manifiestos, atribución, licencias (sustituye funcionalmente a `prepare-fleurs-corpus.py`, que se conserva sin cambios) |
| `scripts/phase1-train-receiver.py` | **nuevo** | Receptor TF-IDF+LR, puerta 1, CV, persistencia |
| `scripts/phase1-asr.py` | **nuevo** | ASR aislado, 3 pasadas, reanudable, comprobación de sombreado |
| `scripts/phase1-generate-variants.py` | **nuevo** | Original, MIMI (encode único + truncación), Opus CBR; reanudable; comprobación de truncación |
| `scripts/phase1-evaluate.py` | **nuevo** | Puertas (`--mode gates`) y campaña (`--mode campaign`): tablas, IC, figuras, ejemplos, galería, SUMMARY.md |
| `scripts/phase1-verify-run.py` | **nuevo** | Verificador final |
| `scripts/phase1-inspect-wavs.py` | **nuevo** | Láminas y descriptores de WAV |
| `tests/test_phase1.py` | **nuevo** | 19 tests CPU |
| `requirements-phase1-aux.txt`, `requirements-phase1-asr.txt` | **nuevos** | Requisitos de los venvs aislados (lock real en `run/environment/pip-freeze-*.txt`) |
| `work/phase1-results/phase1-20260902T1630Z/` | **nuevo** | Driver SSM, logs, `run/` (copia íntegra), smoke, README, SHA256SUMS.local |
| `README.md` (laboratorio), `docs/ESTADO_Y_PLAN_EXPERIMENTAL.md`, `voice-manifold-explorer/docs/DIARIO_HISTORICO_VOICEEXP.md` | editados | Sección/entrada de Fase 1 |
| `runner.py`, `phase0.py`, `opus.py`, `audio.py`, `preflight.py`, `types.py`, scripts de Fase 0 | **sin cambios** | — |

## 20. Tests ejecutados

| Dónde | Intérprete | Comando | Resultado |
|---|---|---|---|
| Local | `voice-manifold-explorer/.venv` (py 3.11.15) | `python -m pytest tests/test_phase1.py -q -p no:cacheprovider --basetemp=<tmp>` | 19 passed |
| VM venv-aux | `/root/voiceexp-phase1/envs/venv-aux/bin/python` | ídem | 18 passed, 1 skipped (test que requiere torch) |
| VM venv MIMI | `/opt/…/largesc/.venv/bin/python` | `pytest tests/test_phase1.py tests/test_phase0_smoke.py tests/test_preflight.py` | 49 passed |
| VM | ambos venvs | smoke extremo a extremo + `phase1-verify-run.py` | verificador `ok: true` |
| VM | venv-aux | `phase1-verify-run.py --expect-fleurs 30 --expect-minds 70 --require-eval --require-asr --require-variants` | `ok: true`, 0 gates fallidos |

## 21. Comandos de reproducción (sin credenciales)

Local, en `largesc-mimi-lab/`:

```bash
../voice-manifold-explorer/.venv/Scripts/python.exe -m pytest tests/test_phase1.py -q -p no:cacheprovider --basetemp="$TEMP/pt-p1"
```

Driver SSM (`RUN_ID`, `REGION` e `INSTANCE` configurables por entorno; requiere `PYTHONIOENCODING=utf-8`):

```bash
source work/phase1-results/phase1-20260902T1630Z/driver/ssm-lib.sh
```

```bash
ssm_start_bg work/phase1-results/phase1-20260902T1630Z/driver/remote-10-env.sh step10-env
```

```bash
ssm_upload /tmp/phase1-code.tgz "$REMOTE_ROOT/code"
```

```bash
ssm_run work/phase1-results/phase1-20260902T1630Z/driver/remote-20-tests.sh 600 step20-tests
```

```bash
ssm_start_bg work/phase1-results/phase1-20260902T1630Z/driver/remote-30-smoke.sh step30-smoke
```

```bash
ssm_run work/phase1-results/phase1-20260902T1630Z/driver/remote-40-corpus.sh 900 step40-corpus
```

```bash
ssm_start_bg work/phase1-results/phase1-20260902T1630Z/driver/remote-55-chain.sh step55-chain
```

```bash
ssm_start_bg work/phase1-results/phase1-20260902T1630Z/driver/remote-90-package.sh step90-package
```

```bash
bash work/phase1-results/phase1-20260902T1630Z/driver/local-fetch-s3.sh full
```

Comandos que ejecutan los pasos dentro de la VM (`R=/root/voiceexp-phase1/phase1-20260902T1630Z`, `AUX`, `ASR`, `VMIMI` = intérpretes de §5; `HF_HUB_OFFLINE=1` en todo salvo la preparación):

```bash
$AUX scripts/phase1-prepare-corpus.py --run-dir $R --hf-cache-dir /root/voiceexp-phase1/hf-datasets-cache --seed 20260902 --fleurs-per-gender 15 --minds-per-class 5 --minds-validation-per-class 6
```

```bash
$AUX scripts/phase1-train-receiver.py --run-dir $R --seed 20260902 --gate1-threshold 0.80
```

```bash
LD_LIBRARY_PATH=$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib $ASR scripts/phase1-asr.py --run-dir $R --jobs corpus/asr_jobs_validation.jsonl --output asr/validation_original.jsonl --repetitions 3
```

```bash
$AUX scripts/phase1-evaluate.py --run-dir $R --mode gates --gate2-threshold 0.75 --n-boot 2000
```

```bash
$VMIMI scripts/phase1-generate-variants.py --run-dir $R --device cuda:0 --truncation-check-count 8
```

```bash
LD_LIBRARY_PATH=$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib $ASR scripts/phase1-asr.py --run-dir $R --jobs variants/asr_jobs_campaign.jsonl --output asr/campaign.jsonl --repetitions 3
```

```bash
$AUX scripts/phase1-evaluate.py --run-dir $R --mode campaign --n-boot 2000 --seed 20260902
```

```bash
$AUX scripts/phase1-verify-run.py --run-dir $R --expect-fleurs 30 --expect-minds 70 --reps 3 --require-eval --require-asr --require-variants
```

## 22. Ubicación exacta de los artefactos

- Local: `largesc-mimi-lab/work/phase1-results/phase1-20260902T1630Z/` (índice en su `README.md`; copia íntegra del remoto en `run/`; selección auditiva en `run/gallery/GALLERY.md`).
- Informe: `largesc-mimi-lab/work/claude-runs/phase1-clean-semantic-benchmark.md` (este archivo).
- VM: `/root/voiceexp-phase1/phase1-20260902T1630Z/` (3,8 GB con venvs, caché de shards y tarballs bajo `/root/voiceexp-phase1/`).
- S3: `s3://largesc-lab-154281998833-20260812/listen/phase1-20260902T1630Z/` con `-full.tgz` (407 MB), `-core.tgz`, `-gallery.tgz`, `-smoke.tgz` y `phase1-20260902T1630Z.SHA256SUMS`. Contiene solo material derivado de FLEURS/MInDS-14 (CC BY 4.0); puede borrarse cuando el usuario quiera.

## 23. Estado final de la VM

`i-0d42b6d90be4caf04` **encendida** (`running`), GPU sin procesos ni memoria ocupada, 52 GB libres en disco, sin procesos de Fase 1 activos; uptime 2 h 44 min a las 17:33 UTC. No se detuvo ni se reconfiguró la instancia, ni se tocaron grupos de seguridad, IAM ni almacenamiento. No se hizo commit, push ni publicación externa. Coste orientativo de la sesión: ≈ 2,8 h × 1,03 USD/h ≈ 2,9 USD hasta las 17:33 UTC. **[S]** (tarifa tomada del informe de Fase 0).
