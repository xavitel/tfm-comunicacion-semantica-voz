# Fase 2A · Prueba de transmisión adaptativa guiada por éxito semántico (canal limpio)

- Fecha: 2026-09-02 (VM entre 18:45 y 19:00 UTC; evaluación local hasta 19:15 UTC)
- Run id: `phase2a-20260902T1900Z`
- Artefactos: `work/phase2-results/phase2a-20260902T1900Z/` (índice en su `README.md`); remoto público `/root/voiceexp-phase2/phase2a-20260902T1900Z/`; copia S3 pública `s3://largesc-lab-154281998833-20260812/listen/phase2a-20260902T1900Z/`.
- Apéndice estadístico de la Fase 1: [`phase1-statistical-addendum.md`](phase1-statistical-addendum.md). Fase 1: [`phase1-clean-semantic-benchmark.md`](phase1-clean-semantic-benchmark.md). Addendum metodológico posterior (baseline igualado en bytes, coste de inferencia, 2A-bis): [`phase2a-methodological-addendum.md`](phase2a-methodological-addendum.md). Sonda de decodificación con K variable: [`phase2b0-variable-k-decoding-probe.md`](phase2b0-variable-k-decoding-probe.md).
- Convención: **[E]** evidencia en archivo del run; **[S]** suposición o inferencia.

## 1. Estado: COMPLETE (cerrado en dos tiempos)

Completo: apéndice estadístico, contenedor incremental con serialización real y tests, señales del receptor, calibración exclusivamente en validación, política congelada con hash, evaluación sellada de las 70 muestras con baselines fijos, oracle, baseline no semántico «misma distribución de K» y referencia Opus, análisis de confianza, sensibilidad, galería pública, validación externa privada con 16 clips y verificador final en verde.

Incidente registrado: la VM `i-0d42b6d90be4caf04` se detuvo por una tarea programada del usuario a las 19:00:29 UTC, nueve segundos después de lanzar el trabajo AWS aislado del snapshot privado. La parte pública se cerró y congeló a las 19:33 UTC (`SHA256SUMS.partial-20260902T1933Z`, `verification/public-hashes-before-private.sha256`). Con la VM reencendida por el usuario (20:13 UTC) se verificó la limpieza remota (`REMOTE_CLEAN=1`), se repitió el trabajo privado (20:45–20:48 UTC) y se añadieron los resultados exclusivamente bajo `private/`; ningún archivo de `public/` cambió (256 hashes idénticos). Este informe corrige además dos erratas de la versión parcial (mínimo/máximo de las permutaciones y tráfico agregado, §11 y §13).

## 2. Pregunta e hipótesis

**Pregunta.** ¿Puede una política incremental guiada por la confianza semántica del receptor mantener una accuracy de intención cercana a MIMI K=8 transmitiendo, en promedio, menos capas y menos bits serializados?

| Hipótesis | Resultado en sellado |
|---|---|
| H1: la política se aproxima a K=8 fijo con menos de 8 codebooks de media | **Sí**: accuracy idéntica (0,971 = 68/70) con K medio 4,17 y −46 % de bytes. |
| H2: a igual distribución de K, la selección semántica supera a la independiente del contenido | **Sí**: 0,971 frente a media 0,779 [0,714, 0,843]; ninguna de las 2 000 permutaciones probadas la alcanzó (baseline «misma distribución de K», no igualado en bytes). |
| H3: la ventaja se mantiene en las 70 muestras selladas sin calibrar con ellas | **Sí**: política congelada con hash antes de abrir el sellado; el resultado sellado (0,971) coincide con el de validación (0,965). |
| H4: el corpus privado aporta evidencia externa de transcripción y elementos críticos sin sustituir a MInDS ni calibrar la política | **Sí, con matices**: 16 clips, 28 ítems críticos; la jerarquía de MIMI se reproduce (recall estricto 0,11 → 0,36 → 0,50 → 0,75 para K=1/2/4/8), pero en habla espontánea de WhatsApp y notas de voz K=8 queda por debajo de Opus 6 kbit/s (0,857) y del original (0,821), y pierde 2 de 6 negaciones. No se usó para calibrar ni para intención bancaria. |

## 3. Relación exacta con la Fase 1

Reutilizado con hash registrado (`public/validation-vm/inputs/phase1-input-hashes.sha256`, `public/eval/summary.json → inputs`): manifiesto de corpus y particiones (`4fdb8596…`, `e25a0445…`), modelo del receptor (`323d8147…`), ASR de los 85 originales de validación (`b62918ab…`), ASR de campaña de los 70 sellados (`4cb3aecf…`), `mimi_codes8.npy` y WAV K=2/4/8 de los 70 sellados. No se repitió ninguna inferencia sobre las 70 muestras: sus señales de receptor se recalcularon aplicando `predict_proba` a las transcripciones ya existentes. Nuevo en la VM: variantes MIMI K=1,2,4,8 (y Opus, coste despreciable) de los 85 audios de validación y su ASR ×3 (1 020 transcripciones, 0 errores, 0,28 s/transcripción). **[E]**

## 4. Especificación del contenedor incremental `MIMI-LAYERED-v1`

Procede de MIMI: 12,5 frames/s (frame_size 1920 a 24 kHz), cardinalidad 2048 → 11 bits por índice, 8 codebooks residuales cuyo prefijo es decodificable. Convención experimental (versionada, `phase2.CONTAINER_SPEC_DOC`):

| Campo | Tamaño | Contenido |
|---|---|---|
| Cabecera `>4sBBIHBBIIBBII` | 32 B | magic `MLV1`, versión 1, flags, sample_rate, frame_size, bits (11), total_codebooks (8), n_frames, segment_id, layer_first, layer_last, payload_len, CRC32 del payload |
| Payload | ⌈L·T·11/8⌉ B | índices de las capas [first, last] en orden frame-mayor, MSB-first, relleno a byte con ceros |
| Feedback `>4sBBIBBI` | 16 B | magic `MLF1`, versión, tipo (0 accept / 1 request), segment_id, capas solicitadas, CRC32 |

Etapas: K=2 → capas 1–2; K=4 → capas 3–4; K=8 → capas 5–8. Nunca se retransmite una capa. Tras cada mensaje el receptor emite un feedback (`request` de la franja siguiente o `accept` final, incluido al llegar a K=8; convención contabilizada). Política fija: un mensaje con las capas 1..K y sin feedback. Sin FEC, pérdidas ni cabeceras de transporte. El decodificador reconstruye exactamente los índices serializados (`transmit_incremental(..., verify=True)` lo comprueba en cada audio; tests con longitudes 1–100 frames no múltiplos de 8, rechazo de índices ≥ 2048 y < 0, CRC y versión). Mensajes binarios reales de dos audios en `public/eval/container_messages/`. **[E]**

## 5. Coste real de tokens, cabeceras y feedback

Contabilidad separada en cada audio (`decisions.jsonl`): bits brutos de tokens (L·T·11), bytes de payload (relleno incluido), cabeceras (32 B × mensajes), feedback (16 B × mensajes), bytes totales y bitrate efectivo = bytes·8/duración del audio.

| Política (n=70) | Mensajes | Feedback | Payload medio | Cabeceras | Feedback | Total medio | Overhead | Bitrate efectivo medio | Tasa bruta de tokens |
|---|---|---|---|---|---|---|---|---|---|
| K=2 fijo | 1 | 0 | 315 B | 32 B | 0 | 347 B | 9,2 % | 311 bit/s | 275 |
| K=4 fijo | 1 | 0 | 629 B | 32 B | 0 | 661 B | 4,8 % | 587 bit/s | 550 |
| K=8 fijo | 1 | 0 | 1 258 B | 32 B | 0 | 1 290 B | 2,5 % | 1 140 bit/s | 1 100 |
| Adaptativa | 1,89 | 1,89 | 603 B | 60 B | 30 B | 694 B (mediana 636; 169–2 059) | 13,0 % | 680 bit/s | 577 |
| Oracle | — | — | — | — | — | 574 B | 13,0 % | 560 bit/s | — |

Ejemplo auditable (`fleurs-01526`, 3,50 s, hasta K=8 en tres mensajes): payload 484 B, cabeceras 96 B, feedback 48 B → 628 B, 1 436 bit/s efectivos frente a 1 107 bit/s de tokens brutos (overhead 22,9 %). **[E]** `public/eval/container_examples.json`

## 6. Datos usados para calibración

Solo los 85 audios MInDS-14 de **validación** de Fase 1 (6 por intención, uno más por cohesión de texto), disjuntos de las 70 muestras selladas y del entrenamiento del clasificador por id, hash y texto normalizado. Señales por etapa: media de `predict_proba` de las 3 repeticiones ASR (idénticas: el ASR fue determinista), voto mayoritario, p_max, margen, entropía normalizada, longitud y repetición de la hipótesis, `avg_logprob`, `no_speech_prob`, `compression_ratio`. La etiqueta verdadera se usa para medir, nunca como entrada de la decisión (`decide()` rechaza claves prohibidas; test). K=1 se registró solo como diagnóstico (accuracy 0,141 en validación).

Resultados fijos en validación: K=2 0,576 (312 bit/s), K=4 0,835 (589 bit/s), K=8 0,965 (1 141 bit/s); oracle K medio 3,27, accuracy 0,988. **[E]** `public/policy/calibration_summary.json`

## 7. Política final fijada antes de la evaluación

`policy.json` (sha256 `a67abb6ba0480fc70ee6c56e08a1dd5bacbcb8c40a065a3c1bcc40c5a77ae25e`, congelada 19:00:36 UTC; `policy_manifest.json`). Regla `p_max_t2=0.2_t4=0.15`, versión `policy-v1`:

- Etapa K=2: aceptar si la hipótesis no está vacía y **p_max ≥ 0,20**; si no, solicitar capas 3–4.
- Etapa K=4: aceptar si **p_max ≥ 0,15**; si no, solicitar capas 5–8.
- Etapa K=8: aceptar siempre.
- Sin guarda de Whisper (las variantes con `avg_logprob ≥ −1,0/−0,7/−0,5` no mejoraron el criterio).

## 8. Umbrales y reglas exactos, criterio de selección

Criterio definido antes de abrir el sellado: entre las reglas con accuracy de validación ≥ accuracy de K=8 fijo − 0,02 y K medio ≤ 6, la de menor bitrate efectivo medio; empates → regla más sencilla (`rule_complexity`) → mayor accuracy → nombre. Objetivos a priori de utilidad (no modificados después): caída ≤ 3 pp frente a K=8, K medio ≤ 6, mejor que el baseline no semántico de presupuesto equivalente.

Rejilla: característica ∈ {p_max, margin} × umbral K=2 × umbral K=4 ∈ {0,15, 0,20, …, 1,00} × guarda ∈ {ninguna, avg_logprob ≥ −1,0, −0,7, −0,5} = 2 592 reglas, 603 elegibles. **Nota de transparencia**: la primera rejilla (0,30–1,00; 1 800 reglas) eligió `p_max 0,3/0,3` (accuracy 0,976, K medio 5,20, 838 bit/s) en su borde inferior; se amplió una sola vez a 0,15–1,00, siempre en validación, y se congeló el resultado. Ambas rejillas están en `calibration_grid.{json,csv}` (la vigente) y en este informe. **[E]**

## 9. Rejilla de calibración (extracto: las 10 elegibles más baratas)

| Regla | Accuracy | K medio | Bitrate efectivo | Complejidad |
|---|---|---|---|---|
| **p_max t2=0,20 t4=0,15** | 0,965 | 3,69 | 604 | 2 |
| p_max t2=0,20 t4=0,15 · avg_logprob ≥ −1 | 0,965 | 3,79 | 621 | 3 |
| p_max t2=0,20 t4=0,20 | 0,976 | 3,98 | 647 | 1 |
| p_max t2=0,25 t4=0,15 | 0,953 | 3,98 | 651 | 2 |
| p_max t2=0,25 t4=0,15 · avg_logprob ≥ −1 | 0,953 | 4,00 | 655 | 3 |
| p_max t2=0,20 t4=0,20 · avg_logprob ≥ −1 | 0,976 | 4,07 | 664 | 2 |
| p_max t2=0,30 t4=0,15 | 0,953 | 4,21 | 689 | 2 |
| p_max t2=0,30 t4=0,15 · avg_logprob ≥ −1 | 0,953 | 4,21 | 689 | 3 |
| p_max t2=0,25 t4=0,20 | 0,965 | 4,26 | 694 | 2 |
| p_max t2=0,20 t4=0,15 · avg_logprob ≥ −0,7 | 0,965 | 4,24 | 696 | 3 |

## 10. Resultados de validación (política elegida, n=85)

Accuracy 0,965 (= K=8 fijo), macro-F1 0,965, K medio 3,69 (43,5 % K=2, 42,4 % K=4, 14,1 % K=8), 638 B y 604 bit/s medios (−47 % frente a K=8). Paradas: K=2 37 correctas / 0 incorrectas; K=4 34 / 2; K=8 11 / 1. Escaladas innecesarias 15; paradas demasiado tempranas 2. Baseline no semántico en validación (misma distribución de K): registrado en `policy.json → calibration.validation_budget_matched_permutations`.

Calibración de p_max en validación: ECE 0,34 (K=2), 0,48 (K=4), 0,52 (K=8); Brier 0,69 / 0,51 / 0,37. Las probabilidades del clasificador (regresión logística con 14 clases y `class_weight=balanced`) están **infraconfiadas** en valor absoluto (p_max medio de los aciertos 0,32–0,46; accuracy real de esos bins ≈ 1), pero **ordenan bien**: p_max medio de los fallos 0,11–0,13, cerca del uniforme 1/14 = 0,071. Ningún fallo con p_max ≥ 0,9 en ninguna etapa. `avg_logprob` de Whisper también separa (aciertos −0,55/−0,39/−0,27 frente a fallos −0,73/−0,84/−0,50) pero no aporta ahorro adicional en la rejilla. Figuras: `fig_validation_frontier.png`, `fig_validation_reliability.png`, `fig_validation_accuracy_coverage.png`. **[E]**

## 11. Resultados sobre la evaluación sellada (n=70)

Apertura registrada en `sealed_evaluation_record.json` (hash de la política verificado; última regeneración 19:11:59 UTC para incluir figuras y galería, sin cambio de política).

| Política | Accuracy [Wilson 95 %] | Macro-F1 [IC estratificado por intención] | K medio (mediana) | % K=2 / 4 / 8 | Bytes medios | Bitrate efectivo |
|---|---|---|---|---|---|---|
| **Adaptativa K=2→4→8** | **0,971 [0,902, 0,992]** | 0,970 [0,932, 1,000] | **4,17** (4) | 31 / 49 / 20 | **694** | **680 bit/s** |
| MIMI K=8 fijo | 0,971 [0,902, 0,992] | 0,970 [0,932, 1,000] | 8 | 0 / 0 / 100 | 1 290 | 1 140 |
| MIMI K=4 fijo | 0,814 [0,708, 0,888] | 0,817 [0,719, 0,893] | 4 | 0 / 100 / 0 | 661 | 587 |
| MIMI K=2 fijo | 0,600 [0,483, 0,707] | 0,586 [0,485, 0,673] | 2 | 100 / 0 / 0 | 347 | 311 |
| Oracle (diagnóstico) | 0,971 | 0,970 | 3,43 | 60 / 24 / 16 | 574 | 560 |
| Baseline no semántico «misma distribución de K» (2 000 permutaciones de los K finales; no igualado en bytes) | media 0,779 [0,714, 0,843]; mín. 0,671, máx. 0,871 | — | 4,17 | igual | 747 | — |
| Opus CBR 6 kbit/s (Fase 1, referencia) | 0,971 [0,902, 0,992] | — | — | — | — | 6 000 (payload) |

Clopper-Pearson de la adaptativa: [0,903, 0,997]. K=1 (diagnóstico, Fase 1): 0,186. **[E]** `public/eval/summary.json`

## 12. Baselines fijos

Los tres fijos reproducen la Fase 1 (misma transcripción y voto): K=2 42/70, K=4 57/70, K=8 68/70. La adaptativa domina a K=4 fijo con casi el mismo K medio (4,17 frente a 4) y +11 puntos de accuracy, a costa de +33 B por audio (cabeceras y feedback).

## 13. Baseline no semántico ajustado a presupuesto

Baseline «misma distribución de K»: se permutan los 70 K finales de la adaptativa entre audios (mismo multiconjunto {2: 22, 4: 34, 8: 14}), 2 000 permutaciones deterministas (semilla 20260902), y se recalcula la accuracy con las predicciones que cada audio habría dado en el K asignado. Media 0,779, IC percentil [0,714, 0,843], mínimo 0,671, máximo 0,871. **Ninguna de las 2 000 permutaciones probadas alcanzó la accuracy de la adaptativa (0,971)**; no es un test exacto sobre todas las asignaciones posibles. Este baseline iguala la distribución de K, no el tráfico serializado: sus bytes medios son 747 frente a 694 de la adaptativa (las permutaciones asignan K altos a audios largos con la misma frecuencia que a cortos). Un baseline igualado en bytes (±1 %, estratificado por duración, definido sin mirar aciertos) queda para el addendum metodológico. Bitrate de la adaptativa en las dos cuentas: media por audio 680 bit/s; tráfico agregado (bytes totales × 8 / segundos totales) 609 bit/s frente a 1 133 bit/s de K=8 fijo. **[E]**

## 14. Oracle

Menor K con intención correcta (K=8 si ninguno): K medio 3,43 (60 % de los audios acertarían ya en K=2), 574 B, accuracy 0,971. La adaptativa gasta +0,74 capas y +120 B por audio de media respecto al oracle; usó más capas de las necesarias en 22 audios y nunca paró por debajo del mínimo correcto. El oracle no es implementable: conoce la etiqueta.

## 15. Análisis de confianza

- Paradas en sellado: K=2 22 correctas / 0 incorrectas (p_max mínima aceptada 0,212); K=4 34 / 0 (mínima aceptada 0,154); K=8 12 correctas / 2 incorrectas.
- Fallos de alta confianza (parada con confianza ≥ 0,9 e incorrecta): **0**. Escaladas innecesarias: 22. Paradas demasiado tempranas: 0. Incorrectas incluso en K=8: 2 (las dos con p_max 0,094–0,111).
- ECE(p_max) en sellado 0,385 / 0,472 / 0,519 y Brier 0,728 / 0,516 / 0,363 para K=2/4/8: misma infraconfianza absoluta y misma separación relativa que en validación (p_max medio aciertos 0,28 / 0,40 / 0,47; fallos 0,12 / 0,12 / 0,10).
- Curva accuracy–cobertura (validación, K=2): todos los audios con p_max ≥ 0,43 (14 % de cobertura) son correctos; aceptar hasta p_max ≥ 0,20 mantiene 100 % de aciertos con 43,5 % de cobertura; por debajo de 0,15 la accuracy de los aceptados cae hacia la de K=2 fijo. Figura `fig_k_distribution_confidence.png`.

## 16. Resultados por clase (5 audios por clase)

Adaptativa: 1,0 en las 13 clases salvo *pay_bill* 0,6, exactamente igual que K=8 fijo y que el oracle. K=4 fijo: entre 0,4 (*pay_bill*) y 1,0; K=2 fijo: de 0,0 (*pay_bill*) a 1,0 (*app_error*). La resolución por clase es de 0,2. `public/eval/per_class_accuracy.csv`, `confusion_adaptive.csv`.

## 17. Comparaciones emparejadas e intervalos

- Adaptativa − K=8: Δaccuracy 0,000 [0,000, 0,000] (bootstrap estratificado por intención; las decisiones coinciden audio a audio: 68 aciertos comunes, 2 fallos comunes, McNemar exacto p = 1). Reducción de bytes 46,2 %, de K medio 47,9 %, de bits brutos de tokens 52,1 %.
- Adaptativa − baseline no semántico: +0,192 puntos frente a la media de permutaciones; fuera del IC 95 % de la distribución.
- Proporciones con Wilson en todas las tablas; macro-F1 y diferencias emparejadas con bootstrap estratificado por intención (2 000 remuestreos). Sensibilidad sin retune (§15, `sensitivity.csv`): mover el umbral de K=2 a 0,15 baja la accuracy a 0,80–0,90; mover el de K=4 a 0,10 la baja a 0,857; subir cualquiera de los dos (0,25 / 0,20) mantiene 0,971 con 0,1–0,5 capas más; la guarda de Whisper no cambia la accuracy y añade 0,17 capas. La política está en el borde de bajo coste de una meseta de accuracy, no en un óptimo aislado.

## 18. Fallos de alta confianza

Ninguno en validación ni en sellado con umbral 0,9 (ni con 0,5). Los dos fallos del sellado (`minds-602663cf…`, `minds-60266500…`, ambos *pay_bill* → *freeze*) llegan a K=8 con p_max 0,111 y 0,094: el receptor **sabe** que no sabe, pero no tiene más capas que pedir. El primero también falla en el original de Fase 1 (transcripción muy alterada por el ASR); el segundo acierta en original y Opus pero no en ningún K de MIMI.

## 19. Resultado del corpus privado (separado; solo agregados, sin texto)

Estado verificado del curador al inicio (recalculado, distinto del descrito en el encargo): 19 clips en total, **16 `included`**, 2 `needs_review`, 1 excluido, 11 fuentes, 4 hablantes seudonimizados, 10 WhatsApp + 6 notas de voz, 99,5 s, 28 elementos críticos aceptados/editados (acción 7, negación 6, persona 6, entidad 5, fecha 1, cantidad 1, lugar 1, número 1), etiquetas `intent` inconsistentes (`explicactiva`, `explicativa`, `explicativo`, `informativa`, `plan`, `presentación`, nulos): no se usan como tarea supervisada. Ya existía el snapshot inmutable `voiceexp-whatsapp-pilot-v1` (18:28:22 UTC): `verify_snapshot` sin incidencias, 16 clips = exactamente los `included` actuales (ids y hashes), `usage_authorized: true` y `publication_allowed: false` en los 16; se reutilizó sin exportar de nuevo ni tocar la base.

Trabajo `job-20260902T204522Z-9c87` (20:45–20:48 UTC): pre-vuelo correcto, 16 clips subidos cifrados con identificadores opacos, generación en la VM (16/16, comprobación de truncación 4/4), 384 transcripciones (16 × 8 condiciones × 3 repeticiones, idénticas entre repeticiones), `results.tgz` con hash verificado, S3 limpio y directorio remoto verificado ausente. Dos intentos previos fallidos con limpieza verificada (§28). Evaluación local (`phase2-evaluate-private.py`), medidas: WER/CER frente a la transcripción humana literal normalizada; **`critical_recall_strict`** (coincidencia exacta y contigua de los tokens normalizados del ítem; principal) y `critical_recall_soft` (sin diacríticos; cifra↔palabras solo con el mismo valor; una edición de carácter solo en nombres/lugares/entidades/acciones de ≥ 6 caracteres; nunca relaja negaciones, números, fechas ni horas); éxito de enunciado = todos los ítems del clip preservados (11 clips tienen ítems).

| Condición | WER medio [IC] (mediana) | CER | % WER ≥ 1 | Recall estricto [Wilson] | Recall flexible | Éxito de enunciado (estricto / flexible) |
|---|---|---|---|---|---|---|
| original | 0,438 [0,135, 0,878] (0,157) | 0,139 | 12 | **0,821** [0,644, 0,921] | 0,857 | 7/11 · 8/11 |
| mimi_k1 | 5,69 [0,99, 14,9] (1,000) | 2,118 | 69 | 0,107 [0,037, 0,272] | 0,107 | 1/11 · 1/11 |
| mimi_k2 | 1,273 [0,795, 1,830] (0,875) | 0,709 | 50 | 0,357 [0,207, 0,542] | 0,357 | 1/11 · 1/11 |
| mimi_k4 | 0,695 [0,409, 1,118] (0,495) | 0,274 | 19 | 0,500 [0,326, 0,674] | 0,500 | 4/11 · 4/11 |
| mimi_k8 | 0,366 [0,140, 0,706] (0,222) | 0,112 | 6 | **0,750** [0,566, 0,873] | 0,786 | 6/11 · 7/11 |
| opus_6k | 0,285 [0,128, 0,497] (0,157) | 0,096 | 6 | **0,857** [0,685, 0,943] | 0,893 | 8/11 · 9/11 |
| opus_12k | 0,349 [0,088, 0,769] (0,103) | 0,081 | 6 | 0,857 [0,685, 0,943] | 0,893 | 8/11 · 9/11 |
| opus_24k | 0,400 [0,115, 0,800] (0,113) | 0,139 | 12 | 0,893 [0,728, 0,963] | 0,929 | 8/11 · 9/11 |

Recall estricto por tipo (aciertos/ítems): negación original 6/6, K=1 1/6, K=2 2/6, K=4 1/6, **K=8 4/6**, Opus 6k 6/6; persona original 5/6, K=4 4/6, K=8 5/6, Opus 6/6; entidad original 2/5, K=8 3/5, Opus 6k 2/5; acción original 7/7, K=4 6/7, K=8 7/7; número y cantidad 1/1 en original, K=8 y Opus (0 en K=1; la cantidad se pierde también en K=4); lugar 1/1 salvo K=4 y K=8 (0/1); la única fecha no coincide en ninguna condición, tampoco en el original (0/1: discrepancia de normalización entre el ítem anotado y la transcripción, a revisar en el curador).

Lecturas, todas descriptivas (n=16, 28 ítems):

- La jerarquía de MIMI se reproduce fuera del dominio bancario: cada duplicación de codebooks mejora WER y recall.
- A diferencia de FLEURS y MInDS, aquí **K=8 no iguala a Opus 6 kbit/s**: pierde 2 de 6 negaciones y 1 de 6 personas que Opus conserva, y su WER medio es un 28 % mayor. El habla espontánea de WhatsApp y las notas de voz con ruido penalizan más al códec neuronal.
- El original ya es difícil: las 6 notas de voz tienen WER medio 0,93 frente a 0,14 en WhatsApp (el ASR alucina o se pierde en grabaciones con mucho ruido), aunque sus ítems críticos se conservan (recall 1,0 en las cuatro condiciones principales); el recall estricto del original queda en 0,82 por entidades y una fecha.
- Por hablante (solo descriptivo): `spk-003` concentra las notas de voz (WER 0,79 en original) pero mantiene recall 1,0; `spk-004` es el más sensible a MIMI (recall 0,73 → 0,64 en K=8; Opus 0,82).
- Exploración fuera de dominio: la p_max del clasificador bancario sobre las hipótesis privadas es ≈ 0,11 en todas las condiciones (uniforme 1/14 = 0,071): el receptor bancario «sabe» que estos audios no son de su dominio. No se usa como resultado.
- Ejemplos auditables con texto solo en `private/eval/examples_private.md` (6 casos de texto degradado con ítems conservados, 12 pérdidas de negación, 4 alteraciones de número/cantidad, 12 pérdidas de persona/entidad, 12 alucinaciones del ASR); versión sin texto en `summary_sanitized.json`. Galería privada `private/gallery/GALLERY_PRIVATE.md` (16 carpetas, ocho condiciones, etiqueta `PRIVATE – DO NOT PUBLISH`).

## 20. Limitaciones científicas

1. Un solo dominio (14 intenciones bancarias con léxico discriminativo) y 70 audios sellados: IC de ±0,05–0,10 y resolución por clase de 0,2.
2. El ASR fue determinista: las tres repeticiones no miden variabilidad; la política no se ha probado con un ASR ruidoso.
3. Las probabilidades del clasificador están mal calibradas en absoluto; los umbrales (0,20 / 0,15) son específicos de este clasificador y su `class_weight=balanced`; con otro receptor habría que recalibrar.
4. Canal limpio sin pérdidas ni retardo de ida y vuelta: el feedback se contabiliza en bytes, no en latencia. Con pérdidas el esquema incremental cambia (una solicitud perdida detiene la sesión).
5. El ahorro en bits es del contenedor experimental (cabeceras de 32/16 B) y no incluye transporte real; Opus 6 kbit/s sigue transportando ~9 veces más payload que la adaptativa y no es una comparación a igual tráfico.
6. La fuente MInDS es telefónica a 8 kHz remuestreada; MIMI puede estar penalizado respecto a FLEURS (Fase 1 §13).
7. La rejilla se amplió una vez sobre validación tras ver que el óptimo estaba en el borde; el sellado no intervino.
8. Corpus privado: 16 clips y 28 ítems, intervalos de ±0,15 en recall; el ASR falla en las notas de voz ya en el original (WER 0,93), lo que limita lo que puede atribuirse al códec; la fecha anotada no coincide con la transcripción ni en el original.
9. Cierre en dos tiempos: la parte pública se congeló a las 19:33 UTC y la privada se añadió después sin tocarla; el verificador final valida ambas, pero el orden temporal queda documentado.

## 21. Qué permite afirmar sobre comunicación semántica

En canal limpio y para esta tarea, un transmisor MIMI que decide cuántas capas enviar a partir de la confianza del receptor (una regla de dos umbrales sobre p_max) recupera la misma accuracy de intención que enviar siempre 8 codebooks, con la mitad de capas y un 46 % menos de bytes serializados, y supera con claridad a cualquier reparto de capas que ignore el contenido. Es la primera evidencia task-oriented en VoiceExp de que **la información semántica del receptor puede gobernar la tasa** con beneficio medible, y de que la jerarquía de MIMI lo hace posible sin retransmitir.

## 22. Qué no permite afirmar

- Que exista un sistema de comunicación semántica completo: no hay canal con pérdidas, ni protección, ni latencia, ni percepción humana, ni transporte real.
- Que MIMI adaptativo sea más eficiente que Opus a igual tráfico (Opus 6 kbit/s logra la misma accuracy con mucho más payload y sin feedback; no se ha medido a tasas comparables).
- Que la regla generalice a otros dominios, idiomas, clasificadores o ASR; ni que la confianza esté calibrada (no lo está).
- Que MIMI preserve los elementos críticos del habla espontánea privada tan bien como Opus: con 16 clips ocurre lo contrario (negaciones 4/6 frente a 6/6 en K=8 frente a Opus 6k); la política adaptativa no se ha evaluado ahí por ser de otro dominio.

## 23. Próximo experimento recomendado

1. Addendum metodológico de la Fase 2A (run derivado, sin tocar el sellado): baseline igualado en bytes (±1 %, estratificado por duración, sin mirar aciertos, registrando distribución de K, correlación K–duración y tasa de rechazo), coste de inferencia y rondas, y 2A-bis con probabilidades calibradas evaluado solo por validación cruzada dentro de los 85 audios.
2. Fase 2B-0: viabilidad de decodificar con K variable en el tiempo mezclando latentes cuantizados, con la equivalencia a K constante como primera puerta y medición de artefactos en las transiciones; solo si pasa, Fase 2B-Lite con pérdidas (0/5/10 %, IID y ráfaga, paquetes de 160 ms, máscara temporal común con Opus, `application_bytes` y `wire_bytes` separados).
3. Protección desigual de capas (2C) a igual tráfico, con el denominador explícito (repetir las capas 1–2 = 25 % de los tokens de K=8, 48 % de los de la adaptativa).

## 24. Archivos creados o modificados

| Archivo | Tipo | Descripción |
|---|---|---|
| `src/largesc_mimi_lab/phase2.py` | **nuevo** | Estadística (Wilson, Clopper-Pearson, bootstrap estratificado, McNemar, signos, monotonicidad), contenedor `MIMI-LAYERED-v1`, señales del receptor, regla y simulación de la política, rejilla y criterio, confiabilidad/Brier/cobertura, oracle, permutaciones, recall de ítems críticos |
| `scripts/phase2-addendum-stats.py` | **nuevo** | Apéndice estadístico de Fase 1 desde los CSV |
| `scripts/phase2-extract-features.py` | **nuevo** | Señales del receptor por audio × condición (validación / sellado) |
| `scripts/phase2-pack-tokens.py` | **nuevo** | Serialización y contabilidad auditable de tokens |
| `scripts/phase2-calibrate-policy.py` | **nuevo** | Rejilla, criterio, política congelada con hash, diagnósticos y figuras (solo validación) |
| `scripts/phase2-evaluate-policy.py` | **nuevo** | Evaluación sellada, baselines, oracle, permutaciones, Opus, sensibilidad, figuras, galería pública |
| `scripts/phase2-private-job.py` | **nuevo** | Trabajo AWS aislado del snapshot privado con limpieza verificada |
| `scripts/phase2-evaluate-private.py` | **nuevo** | Validación externa privada (WER/CER, recall estricto/flexible, galería privada) |
| `scripts/phase2-verify-run.py` | **nuevo** | Verificador final |
| `tests/test_phase2.py`, `tests/test_phase2_scripts.py`, `tests/test_phase2_private_cleanup.py` | **nuevos** | 35 tests |
| `work/phase2-results/phase2a-20260902T1900Z/` | **nuevo** | Resultados (`public/`, `private/`, `config/`, `code/`, `driver/`, `logs/`, `verification/`), README |
| `work/claude-runs/phase1-statistical-addendum.md` | **nuevo** | Apéndice estadístico (el informe de Fase 1 no se modifica) |
| `README.md` (laboratorio), `docs/ESTADO_Y_PLAN_EXPERIMENTAL.md`, `voice-manifold-explorer/docs/DIARIO_HISTORICO_VOICEEXP.md` | editados | Sección/entrada de Fase 2A |
| Código de Fase 1, `runner.py`, `opus.py`, curador y su base de datos | **sin cambios** | Los módulos del curador solo se importan (CLI AWS y pre-vuelo) |

## 25. Tests ejecutados

| Dónde | Comando | Resultado |
|---|---|---|
| Local (`voice-manifold-explorer/.venv`, py 3.11.15, sklearn 1.9.0) | `pytest tests/test_phase2.py tests/test_phase2_scripts.py tests/test_phase2_private_cleanup.py -q` | **35 passed** (empaquetado 11 bits en 10 longitudes no múltiplos de 8, rechazo fuera de rango, cabecera/versión/CRC, bytes y bitrate exactos, secuencia K=2→4→8 sin retransmisión, feedback, política sin acceso a etiquetas, criterio de selección, permutaciones con multiconjunto de K, semilla fija, Wilson/Clopper-Pearson contra scipy, bootstrap estratificado, recall estricto/flexible con negaciones y números no relajados, manifiesto privado solo `included`/autorizado y sin texto, sanitización, hash de la política en el sellado, verificador detecta fuga privada, limpieza AWS también al fallar) |
| Local | `pytest tests/test_phase1.py -q` | 19 passed (sin regresión) |
| Verificador | `phase2-verify-run.py --results-dir … --snapshot … --expect-private-clips 16` | **todos los gates en verde** (política y hash, apertura posterior a la congelación, señales completas, 70 decisiones, comparaciones, figuras, galería pública, ausencia de ficheros privados bajo `public/`, trabajo privado `done`, S3 limpio, directorio remoto verificado, hash de resultados, recibo y resumen sanitizados, galería privada etiquetada, hashes del snapshot, `SHA256SUMS` de cierre) (`verification/verification.json`) |
| Congelación pública | `sha256sum -c verification/public-hashes-before-private.sha256` | 256/256 idénticos tras añadir lo privado |

## 26. Comandos exactos de reproducción (sin credenciales)

En `largesc-mimi-lab/`, `PY=../voice-manifold-explorer/.venv/Scripts/python.exe`, `R=work/phase1-results/phase1-20260902T1630Z/run`, `P2=work/phase2-results/phase2a-20260902T1900Z/public` (con `PYTHONUTF8=1`; para figuras, matplotlib en `PYTHONPATH`):

```bash
$PY scripts/phase2-addendum-stats.py --phase1-run $R --out-md work/claude-runs/phase1-statistical-addendum.md --out-json $P2/phase1-statistical-addendum.json
```

```bash
source work/phase2-results/phase2a-20260902T1900Z/driver/ssm-lib.sh && ssm_start_bg work/phase2-results/phase2a-20260902T1900Z/driver/remote-p2-10-validation.sh p2-step10-validation
```

```bash
$PY scripts/phase2-extract-features.py --phase1-run $R --split validation --asr $P2/validation-vm/asr/validation_mimi.jsonl --asr $R/asr/validation_original.jsonl --variants-dir $P2/validation-vm/variants --conditions mimi_k1 mimi_k2 mimi_k4 mimi_k8 original --out $P2/features_validation.jsonl
```

```bash
$PY scripts/phase2-calibrate-policy.py --features $P2/features_validation.jsonl --variants-dir $P2/validation-vm/variants --out-dir $P2/policy --thresholds 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 1.0
```

```bash
$PY scripts/phase2-extract-features.py --phase1-run $R --split eval --asr $R/asr/campaign.jsonl --out $P2/features_eval.jsonl
```

```bash
$PY scripts/phase2-evaluate-policy.py --phase1-run $R --features $P2/features_eval.jsonl --policy $P2/policy/policy.json --policy-manifest $P2/policy/policy_manifest.json --out-dir $P2/eval
```

```bash
$PY scripts/phase2-private-job.py --snapshot ../voice-manifold-explorer/private-corpus/exports/voiceexp-whatsapp-pilot-v1 --db ../voice-manifold-explorer/private-corpus/curator.sqlite3 --out-dir work/phase2-results/phase2a-20260902T1900Z/private
```

```bash
$PY scripts/phase2-evaluate-private.py --snapshot ../voice-manifold-explorer/private-corpus/exports/voiceexp-whatsapp-pilot-v1 --vm-results work/phase2-results/phase2a-20260902T1900Z/private/vm-results --out-dir work/phase2-results/phase2a-20260902T1900Z/private/eval --model $R/receiver/model.joblib
```

```bash
$PY scripts/phase2-verify-run.py --results-dir work/phase2-results/phase2a-20260902T1900Z --snapshot ../voice-manifold-explorer/private-corpus/exports/voiceexp-whatsapp-pilot-v1 --addendum-md work/claude-runs/phase1-statistical-addendum.md --expect-private-clips 16
```

## 27. Estado final de la VM

`i-0d42b6d90be4caf04` **encendida** (`running`, arrancada por el usuario a las 20:13:17 UTC tras la parada programada de las 19:00:29 UTC). No se arrancó, detuvo ni reconfiguró desde aquí; no se tocó IAM, grupos de seguridad ni almacenamiento. En su disco permanecen `/root/voiceexp-phase1/` (Fase 1, venvs, caché de shards) y `/root/voiceexp-phase2/phase2a-20260902T1900Z/` (datos públicos de validación, 288 MB); **no queda material privado** (§28). No se hizo commit, push ni publicación externa. Aviso: la tarea de apagado programado del usuario sigue vigente y conviene tenerla en cuenta para futuras ejecuciones.

## 28. Confirmación de limpieza del material privado remoto

| Elemento | Estado |
|---|---|
| S3 `inputs/spanish/curator/job-20260902T190020Z-1560/` (18 objetos cifrados: 16 clips, manifiesto sin texto, SHA256SUMS) | **Borrado y verificado vacío** a las 19:11:56 UTC (`aws s3 ls --recursive` → 0). Los prefijos completos `inputs/spanish/curator/` y `listen/curator/` están vacíos. |
| S3 `listen/curator/job-20260902T190020Z-1560/` | Nunca recibió objetos; verificado vacío. |
| S3 del primer intento `job-20260902T185814Z-49aa` | Borrado y verificado por el orquestador (recibo `s3_clean: true`, `remote_clean_verified_by_test: true`). |
| Directorio remoto `/root/voiceexp-phase2/private-jobs/job-20260902T190020Z-1560` | **Verificado ausente** al reencender (SSM `2506ad33…`, `driver/remote-private-cleanup.sh` → `STAGE=remote_dir_absent`, `REMOTE_CLEAN=1`). La parada ocurrió antes de que el guion descargara nada. |
| Efecto secundario del reencendido | SSM entregó al arrancar el comando en cola `30d742fe…`: la descarga falló porque las entradas ya estaban borradas (RC=4), no se generó ni transcribió nada, y dejó en `listen/curator/job-…-1560/` un `results.tgz` vacío (184 B) y su hash; ambos borrados y verificados a las 20:28 UTC. Sin datos privados implicados. |
| Orquestador local del trabajo interrumpido | Terminó a las 19:33:16 UTC tras agotar su espera SSM; limpieza en `finally`: S3 verificado vacío, stage local borrado; recibo sanitizado (sin rutas locales). |
| Trabajo completado `job-20260902T204522Z-9c87` | Recibo `status: done`: prefijos de entrada y salida borrados y verificados vacíos con `ls`; guion remoto `REMOTE_CLEAN=1` y verificación posterior por `test -e` → ausente; hash de `results.tgz` verificado; 0 líneas SSM inesperadas. Prefijos completos `inputs/spanish/curator/` y `listen/curator/` vacíos al cierre. |
| Local | Audio privado solo en `voice-manifold-explorer/private-corpus/` y en `work/phase2-results/…/private/` (variantes, ASR, evaluación y galería, etiquetados `PRIVATE – DO NOT PUBLISH`); recibos sin transcripciones, nombres originales ni rutas personales. `publication_allowed` sigue `false`. Nada privado en `public/`, en S3 ni en la VM. |
