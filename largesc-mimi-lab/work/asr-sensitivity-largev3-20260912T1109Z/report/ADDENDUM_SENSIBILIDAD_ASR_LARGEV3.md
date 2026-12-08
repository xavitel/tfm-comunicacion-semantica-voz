# Addendum de sensibilidad ASR: Whisper large-v3 frente a large-v3-turbo

**Run**: `asr-sensitivity-largev3-20260912T1109Z` · **fecha**: 12 de septiembre de 2026 · **estado**: COMPLETO

Este addendum es derivado y no sustituye a ningún resultado histórico. No se ha modificado ninguna
transcripción Turbo, ninguna política, ningún umbral y ningún artefacto sellado. Todo lo nuevo vive en
`work/asr-sensitivity-largev3-20260912T1109Z/`.

## 1. Pregunta

¿Cambian de forma material las conclusiones experimentales de las fases 1, 2A, 2B-Lite y 2C si el
receptor ASR pasa de `faster-whisper large-v3-turbo` a `large-v3` completo? El diseño aísla el efecto
del ASR: se reutilizan los WAV ya emitidos y no se vuelve a ejecutar MIMI, ni la simulación de red, ni
la política adaptativa.

## 2. Qué es y qué no es Whisper aquí

Whisper es el **receptor** del experimento, no la verdad terreno. Las referencias textuales son las del
dataset y no se recalculan: FLEURS es_419 aporta transcripción humana y sostiene WER/CER; MInDS-14
aporta texto de Google ASR 1-best (Gerz et al., 2021), que solo se usa como WER auxiliar, mientras que
sus etiquetas de intención sí son de referencia. La condición `original` se transcribe también con
`large-v3` porque es el control emparejado: fija el suelo de error del receptor y permite que cada
comparación sea interna a su propio ASR.

Una mejora de Whisper **no** es prueba de comprensión humana y no cancela el estudio de escucha (2H).

## 3. Configuración

| Elemento | Valor |
|---|---|
| Modelo | `Systran/faster-whisper-large-v3`, snapshot `edaa852ec7e145841d8ffdb056a99866b5f0a478` |
| `model.bin` | 3 087 284 237 B, sha256 `69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1` |
| Precisión | `float16` en GPU NVIDIA L4 (driver 595.91.07) |
| Decodificación | `language="es"`, `beam_size=5`, `temperature=0`, `condition_on_previous_text=False`, `vad_filter=False` |
| Entorno | `venv-asr` aislado (faster-whisper 1.2.1, ctranslate2 4.8.1), sin sombreado de módulos |
| Comparación | Turbo histórico: `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, snapshot `0a363e91…` |

La configuración de decodificación es idéntica a la histórica; la única variable que cambia es el modelo.

## 4. Cobertura e integridad de los insumos

Auditoría previa ejecutada en la VM: se leyeron los siete manifiestos ASR históricos, se deduplicaron
rutas y se calculó el SHA-256 de cada WAV.

| Bloque | Trabajos | Repeticiones históricas | Filas esperadas | WAV ausentes |
|---|---:|---:|---:|---:|
| Fase 1, validación | 85 | 3 | 255 | 0 |
| Fase 1, campaña limpia | 800 | 3 | 2 400 | 0 |
| 2A, validación pública | 340 | 3 | 1 020 | 0 |
| 2A, corpus privado | 128 | 3 | 384 | 0 |
| 2B-Lite, pérdidas | 8 400 | 1 | 8 400 | 0 |
| 2C, diagnóstico | 1 200 | 1 | 1 200 | 0 |
| 2C, principal | 8 400 | 1 | 8 400 | 0 |
| **Total** | **19 353** | | **22 059** | **0** |

Ejecutado: 22 113 filas (las 22 059 más 54 del sondeo de determinismo), 0 errores.

De los 19 353 WAV, 19 055 coinciden exactamente con los `SHA256SUMS` sellados de sus campañas. Los 170
restantes son las variantes K=1 y K=8 de la validación pública de 2A, que nunca tuvieron sello por
fichero (el `SHA256SUMS` de 2A cubre manifiestos y salidas ASR, no los WAV); las K=2 y K=4 de ese mismo
bloque sí coinciden con el sello creado durante la recuperación para 2H-0. Se declara como límite de
trazabilidad, sin regenerar ningún audio.

El corpus privado (`voiceexp-whatsapp-pilot-v1`, 16 clips × 8 condiciones) se subió cifrado a S3 y se
instaló en la VM tras declararlo no sensible el usuario el 12 de septiembre de 2026; sus 128 hashes se
verificaron contra `RESULTS.SHA256SUMS` antes de transcribir. Su evaluación se ejecuta **en local**, de
modo que las transcripciones humanas y los elementos críticos no salen de la máquina del usuario.

## 5. Procedimiento

1. Preflight: GPU, VRAM, disco, entorno aislado y descarga única del modelo con registro de hash.
2. Inventario con hash de los 19 353 WAV y contraste contra los sellos históricos.
3. Humo de tres WAV (original, K=1 y K=8 del mismo enunciado) para fijar tiempos y formato.
4. Piloto: Fase 1 completa a una repetición, evaluada en run sombra y comparada con Turbo.
5. Lote completo con salida reanudable, repetición 1 de todos los bloques primero y después las
   repeticiones 2 y 3 de los bloques que las tenían, con checkpoint por manifiesto.
6. Sondeo de determinismo con los mismos subconjuntos que usaron 2B-Lite y 2C.
7. Rescoring en runs sombra, respetando la cadena Fase 1 → 2A → 2B-Lite → 2C y reutilizando los
   evaluadores originales sin editarlos.
8. Verificación: `sha256sum -c` de los sellos de las cuatro campañas históricas, para demostrar que el
   proceso no escribió en ellas, más cobertura y calidad del ASR nuevo.

Los runs sombra montan los árboles históricos por enlace de solo lectura y copian los ficheros pequeños;
las escrituras van siempre al directorio de sensibilidad.

## 6. Resultados

### 6.1 Ejecución

22 113 transcripciones (las 22 059 históricas más 54 del sondeo de determinismo), **0 errores**, cobertura
completa en los nueve bloques. 3,66 h de GPU frente a 1,73 h de Turbo sobre los mismos siete bloques, es
decir un factor 2,12; 0,597 s por transcripción y RTF 0,062 sobre 58,9 h de audio.

`large-v3` es **determinista** en este montaje, igual que Turbo: en los bloques con tres repeticiones el
texto es idéntico en las tres pasadas (85/85, 800/800, 340/340, 128/128) y los sondeos de 2B-Lite y 2C
reproducen el texto del lote principal (10/10 y 8/8).

### 6.2 Fase 1, canal limpio

FLEURS, WER medio (referencia humana):

| Condición | Turbo | large-v3 | Δ |
|---|---:|---:|---:|
| original | 0,0305 | 0,0327 | +0,0022 |
| K=1 | 1,7314 | 0,9449 | −0,7865 |
| K=2 | 0,3997 | 0,2638 | −0,1359 |
| K=4 | 0,1265 | 0,1017 | −0,0248 |
| K=8 | 0,0527 | 0,0483 | −0,0044 |
| Opus 6k | 0,0538 | 0,0471 | −0,0067 |
| Opus 12k | 0,0321 | 0,0327 | +0,0006 |
| Opus 24k | 0,0341 | 0,0327 | −0,0013 |

MInDS-14, accuracy de intención: original 0,986 → 1,000; K=1 0,186 → 0,157; K=2 0,600 → 0,643;
K=4 0,814 → 0,857; K=8 0,971 → 0,986; Opus 6k 0,971 → 0,986.

El patrón es claro y tiene sentido: **el modelo grande recupera terreno justo donde la señal está más
dañada**, y apenas cambia donde el audio es limpio. La única regresión está en K=1, el régimen donde el
audio no tiene estructura armónica reconocible y el ASR alucina texto plausible: ahí un decodificador con
mejor modelo de lenguaje alucina algo distinto, no algo mejor.

Puertas del receptor: la puerta 1 no depende del ASR y se mantiene en 0,988. La puerta 2 baja de 1,000 a
0,988, un único fallo de intención sobre 85 audios originales de validación. Sigue muy por encima del
umbral de 0,75 y no invalida nada, pero conviene registrarlo: con `large-v3` el receptor no es
perfectamente limpio sobre el audio original.

### 6.3 2A, política adaptativa congelada (contrafactual)

Aplicando la regla congelada `p_max_t2=0.2_t4=0.15` (hash `a67abb6b…`, sin recalibrar) sobre el receptor
`large-v3`:

| Magnitud | Turbo | large-v3 |
|---|---:|---:|
| accuracy adaptativa | 0,9714 | 0,9714 |
| accuracy K=8 fija | 0,9714 | 0,9857 |
| K medio | 4,17 | 3,69 |
| ahorro de bytes frente a K=8 | 46,2 % | 51,5 % |
| percentil frente a permutaciones igualadas en bits | 100 | 100 |
| K medio del oráculo | 3,43 | 3,29 |

La política **mejora de eficiencia** con un receptor mejor: como la confianza sube antes, para en etapas
más bajas y ahorra más bytes con la misma accuracy. El coste es que K=8 fija ahora acierta un caso más que
la adaptativa, así que la diferencia adaptativa menos K=8 pasa de 0,000 a −0,014. Sigue cumpliendo el
criterio de calibración (no peor que K=8 menos 0,02) y todas las metas declaradas, pero el margen se ha
estrechado.

### 6.4 2B-Lite, pérdidas

Accuracy de intención media sobre semillas:

| Brazo | limpio T→L | iid10 T→L | ge10 T→L |
|---|---|---|---|
| adaptativa | 0,971 → 0,971 | 0,771 → 0,838 | 0,838 → 0,829 |
| K=8 | 0,971 → 0,986 | 0,814 → 0,852 | 0,871 → 0,867 |
| K=4 | 0,814 → 0,857 | 0,676 → 0,690 | 0,714 → 0,686 |
| Opus 6k | 0,971 → 0,986 | 0,919 → 0,948 | 0,924 → 0,952 |

**La conclusión central de 2B-Lite se mantiene y se refuerza**: MIMI sigue siendo mucho más frágil que
Opus con ocultación de pérdidas bajo la misma máscara. La brecha K=8 menos Opus 6k pasa de −0,105 a
−0,095 en iid10 y de −0,052 a −0,086 en ge10. Cambiar de ASR no salva a MIMI de las pérdidas.

### 6.5 2C, protección desigual del tier 1

| Brazo | iid10 T→L | ge10 T→L |
|---|---|---|
| F8 sin proteger | 0,814 → 0,852 | 0,871 → 0,867 |
| R8 repetición diferida | 0,910 → 0,924 | 0,905 → 0,929 |
| U8 uniforme | 0,838 → 0,862 | 0,890 → 0,895 |
| X8 paridad XOR | 0,914 → 0,924 | 0,910 → 0,929 |
| A0 adaptativa sin proteger | 0,771 → 0,838 | 0,838 → 0,829 |
| AR adaptativa protegida | 0,886 → 0,919 | 0,881 → 0,890 |
| Opus 6k | 0,919 → 0,948 | 0,924 → 0,952 |

La puerta de protección desigual: R8 menos U8 en iid10 pasa de +7,1 pp (IC +2,9 a +11,4) a +6,2 pp
(IC +2,4 a +10,5), sigue **favorable**. En ge10 pasa de +1,4 pp con IC que cruza el cero, es decir
inconcluso, a **+3,3 pp con IC de +0,5 a +6,2, que excluye el cero**.

## 7. Cambios de conclusión

De las 16 comprobaciones automáticas, **15 se mantienen idénticas y una se refuerza**. Ninguna se
invierte.

| Comprobación | Turbo | large-v3 | ¿Cambia? |
|---|---|---|---|
| WER monótono en K (FLEURS) | se sostiene | se sostiene | no |
| Accuracy monótona en K (MInDS) | se sostiene | se sostiene | no |
| K=8 equipara a Opus 6k en intención | se sostiene | se sostiene | no |
| Adaptativa no peor que K=8 en limpio | +0,000 | −0,014 | no (margen menor) |
| K medio adaptativo ≤ 6 | 4,17 | 3,69 | no |
| Adaptativa supera al presupuesto igualado | percentil 100 | percentil 100 | no |
| MIMI más frágil que Opus (iid10 y ge10) | se sostiene | se sostiene | no |
| Adaptativa a menos de 5 pp de K=8 | se sostiene | se sostiene | no |
| Proteger el tier 1 supera al uniforme | se sostiene | se sostiene | no |
| Adaptativa protegida mejora a la no protegida | se sostiene | se sostiene | no |
| Puerta UEP en iid10 | favorable | favorable | no |
| **Puerta UEP en ge10** | **inconcluso** | **favorable** | **sí, a favor** |

**Único cambio material**: el límite declarado de 2C en ráfagas. Con Turbo, la ventaja de la repetición
diferida frente a la protección uniforme en Gilbert al 10 % era inconcluso; con `large-v3` el intervalo
excluye el cero. No modifico el informe de 2C por esto, porque la selección de R ya estaba tomada por
otras razones y el cambio no altera ninguna decisión. Lo correcto es matizar la redacción del límite: la
inconclusión de ge10 dependía en parte del receptor, no solo del mecanismo.

Un cambio menor merece registro aunque no invierta nada: la puerta 2 de Fase 1 baja de 1,000 a 0,988.

### 7.1 Corpus privado

16 clips, 28 elementos críticos. Recall estricto de elementos críticos: original 0,821 → 0,893;
K=2 0,357 → 0,429; K=4 0,500 → 0,643; K=8 0,750 → 0,821; Opus 6k 0,857 → 0,857. La mejora se concentra
otra vez en las etapas intermedias. K=1 pasa de 0,107 a 0,000, coherente con la regresión de K=1 en el
corpus público. La conclusión histórica se mantiene: K=8 pierde elementos críticos que Opus 6k conserva.

## 8. Límites

- Esto mide el receptor automático. **No es prueba de comprensión humana** y no sustituye ni cancela el
  estudio de escucha 2H.
- Las 170 variantes K=1 y K=8 de la validación pública de 2A no tienen sello por fichero; su procedencia
  es el árbol de 2A en la VM, cuyo `SHA256SUMS` cubre manifiestos y salidas ASR pero no los WAV.
- Las repeticiones históricas se conservan para detectar efectos de orden y estado. Son deterministas y no
  se usan como observaciones independientes.
- El contrafactual de 2A aplica la regla congelada sobre el receptor nuevo. No es una política
  recalibrada y no autoriza reabrir la selección.
- Los intervalos de 2B-Lite y 2C siguen agrupando tres semillas no independientes, con la misma
  advertencia orientativa que en los informes originales.
- Tres transcripciones vacías en el privado y dos en 2B-Lite, todas en condiciones muy degradadas; se
  tratan como fallo del receptor, igual que en el histórico.

## 9. Integridad

- Los cuatro árboles históricos verifican su propio sello: 19 932 WAV correctos, 0 discrepancias. Ningún
  fichero de esos árboles tiene fecha de hoy.
- Los cuatro avisos de `sha256sum -c` corresponden a ficheros de log de cada campaña, escritos por sus
  propios pasos segundos después de calcularse el sello en septiembre. Son previos a este trabajo.
- Política `a67abb6b…` y protocolo de 2C `3eeff928…` sin cambios, verificados por hash en la VM.
