# Fase 2A · Addendum metodológico (run derivado)

- Fecha: 2026-09-02 (21:05–21:20 UTC), cálculo local sobre los artefactos sellados de `phase2a-20260902T1900Z`
- Salidas: `work/phase2-results/phase2a-20260902T1900Z-addendum/` (`bytes_matched_baseline.json`, `inference_cost.json`, `cv_calibration_2a_bis.json`, `numbers_check.json`, `addendum_summary.json`, `fig_addendum_baselines.png`)
- Informe principal: [`phase2a-adaptive-semantic-transmission.md`](phase2a-adaptive-semantic-transmission.md). **Ningún archivo de `public/` se ha modificado**; los hashes de las entradas están en `addendum_summary.json → inputs_sha256`.
- Código: `scripts/phase2-addendum-methods.py`, funciones nuevas en `phase2.py` (`bytes_matched_assignments`, `evaluate_assignments`, `fit_temperature`, `apply_temperature`, `kfold_indices`), tests `tests/test_phase2_addendum.py` (4 verdes).

## 1. Baseline no semántico igualado en bytes

Definición fijada antes de mirar aciertos: se asigna K ∈ {2, 4, 8} a cada uno de los 70 audios usando **solo duración y aleatoriedad**: permutación del multiconjunto de K de la política dentro de cada cuartil de duración y, si el total de bits del contenedor incremental queda fuera de ±1 % del total de la adaptativa (388 520 bits), cambios de K de un audio hacia el objetivo hasta entrar en tolerancia. Cada asignación se evalúa después con la predicción que el audio habría dado en el K asignado (mismas transcripciones y clasificador de Fase 1). Es una **muestra de 2 000 asignaciones factibles bajo la restricción de tráfico**, no un test de permutación exacto (el muestreo no es uniforme sobre todas las asignaciones factibles).

| Baseline | Aceptadas | Cambios de K medios | Accuracy media [IC percentil 95 %] | Mín–máx | Bits medios por audio | K medio (rango) | Recuento medio de K = 2/4/8 | Corr. K–duración | Percentil de la adaptativa |
|---|---|---|---|---|---|---|---|---|---|
| Misma distribución de K (informe, §13) | 2 000 | — | 0,779 [0,714, 0,843] | 0,671–0,871 | 5 976 (747 B) | 4,17 | 22 / 34 / 14 | ≈ 0 | 100 |
| **Igualado en bytes, estratificado por cuartil de duración** | 2 000 / 2 000 | 1,4 | **0,788 [0,729, 0,843]** | 0,700–0,871 | 5 577 (697 B; objetivo 5 550) | 4,14 (4,00–4,23) | 22,7 / 33,6 / 13,7 | −0,30 | 100 |
| Igualado en bytes, sin estratos | 2 000 / 2 000 | 12,0 | 0,757 [0,700, 0,814] | 0,629–0,857 | 5 574 (697 B) | 3,89 (3,51–4,17) | 27,4 / 30,8 / 11,8 | −0,01 | 100 |
| Adaptativa (sellado) | — | — | 0,971 [Wilson 0,902, 0,992] | — | 5 550 (694 B) | 4,17 | 22 / 34 / 14 | — | — |

Sesgo de la restricción: en la variante estratificada, igualar los bytes exige bajar K a los audios largos y subirlo a los cortos, lo que introduce una correlación K–duración de −0,30 que la política no tiene; en la variante sin estratos la corrección se reparte y la correlación desaparece, pero la distribución de K se desplaza hacia K=2 (27 frente a 22). Ambas quedan igual de lejos de la adaptativa: **ninguna de las 4 000 asignaciones igualadas en bytes alcanzó 0,971**, y la mejor fue 0,871. La conclusión del informe se mantiene con el denominador correcto: a igual tráfico serializado (±1 %), asignar capas sin información semántica pierde entre 18 y 21 puntos de accuracy. Figura: `fig_addendum_baselines.png` (eje x común: tráfico agregado).

## 2. Coste de inferencia y rondas

| Magnitud (media por audio, sellado) | Adaptativa | K=8 fijo |
|---|---|---|
| Decodificaciones MIMI | 1,89 | 1 |
| Llamadas ASR (protocolo de Fase 1, 3 repeticiones) | 5,66 | 3 |
| Llamadas ASR con 1 repetición (protocolo propuesto, ASR determinista) | 1,89 | 1 |
| Llamadas al clasificador (3 repeticiones) | 5,66 | 3 |
| Mensajes / feedbacks del contenedor | 1,89 / 1,89 | 1 / 0 |
| Rondas de ida y vuelta adicionales | 0,89 (22 audios con 0, 34 con 1, 14 con 2) | 0 |

Latencia añadida por enunciado (esquema por enunciado, no streaming): rondas extra × RTT + procesamiento por etapa (decodificación 0,02 s + ASR 0,28 s con una repetición + clasificador ≈ 0,002 s, tiempos medidos en L4). Media 0,59 s con RTT 20 ms, 0,61 s con 50 ms y 0,66 s con 100 ms (máximos 0,95–1,11 s), frente a 0,30 s de K=8 fijo. El coste dominante es el ASR por etapa, no el RTT: en esta configuración la adaptativa casi duplica la latencia de decisión por enunciado. No se incluye la codificación ni el primer envío, comunes a todas las políticas.

## 3. 2A-bis · probabilidades calibradas, solo validación cruzada

Protocolo: 5 pliegues × 4 repeticiones sobre los 85 audios de validación (20 pliegues reservados de 17 audios). En cada pliegue de entrenamiento se ajusta la temperatura (NLL sobre las etapas K=2, 4 y 8 agrupadas) y se eligen los umbrales con el mismo criterio de la Fase 2A (accuracy ≥ K=8 del entrenamiento − 0,02, K medio ≤ 6, mínimo bitrate); se evalúa el pliegue reservado. La variante sin calibrar sigue el mismo protocolo con T = 1. **Las 70 muestras selladas no intervienen.**

| Variante | Temperatura ajustada | Reglas elegidas (20 pliegues) | Accuracy reservada media | Δ frente a K=8 reservado | K medio | Bitrate efectivo medio |
|---|---|---|---|---|---|---|
| Sin calibrar (política de Fase 2A) | 1 | `p_max 0,20/0,15` ×19, `0,20/0,20` ×1 | **0,965** (por pliegue 0,88–1,00) | 0,000 | 3,69 | 604 bit/s |
| Calibrada (escalado de temperatura) | 0,27 (0,255–0,279) | `p_max 0,55–0,65 / 0,30–0,60` | 0,941 (0,82–1,00) | −0,024 | 3,42 | 561 bit/s |

Lectura: el clasificador está infraconfiado (T ≈ 0,27 afila las probabilidades) y, una vez calibrado, el criterio elige reglas más agresivas que ahorran un 7 % de bitrate pero pierden 2,4 puntos de accuracy en los pliegues reservados, es decir, no generalizan tan bien dentro de la propia validación. **2A-bis no se adopta**; la política sin calibrar es estable (la misma regla en 19 de 20 pliegues). Queda como diagnóstico; una evaluación sellada de 2A-bis exigiría datos nuevos.

## 4. Cifras del informe recalculadas desde los JSON

| Cifra | Valor recalculado | Estado en el informe |
|---|---|---|
| Accuracy adaptativa / K medio / distribución | 0,9714 / 4,171 / 22-34-14 | coincide |
| Bytes por audio: media / mediana / mín–máx | 693,8 / 636,5 / 169–2 059 | coincide |
| Bitrate efectivo medio por audio (adaptativa / K=8) | 680,4 / 1 140,0 bit/s | coincide |
| Tráfico agregado (adaptativa / K=8) | 608,9 / 1 132,6 bit/s | **añadido** (antes solo la media por audio) |
| Reducción de bytes frente a K=8 | 46,2 % | coincide |
| Permutaciones «misma distribución de K»: media, IC, mín–máx | 0,779 [0,714, 0,843], 0,671–0,871 | **corregido** (antes 0,657–0,900) |
| Oracle K medio / overhead adaptativa | 3,43 / 13,0 % | coincide |

Los tests (`tests/test_phase2_addendum.py`) comprueban que el asignador igualado en bytes no recibe etiquetas ni predicciones (firma), respeta la tolerancia en todas las asignaciones aceptadas y es determinista con semilla; que el escalado de temperatura recupera T ≈ 1 en datos autogenerados y reduce la NLL en datos sobreconfiados; y que los pliegues son una partición sin solapamiento.
