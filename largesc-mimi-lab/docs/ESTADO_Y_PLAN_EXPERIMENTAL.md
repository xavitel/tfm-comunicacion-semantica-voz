# LargeSC · Estado y plan experimental

Fecha de revisión inicial: 13 de agosto de 2026.

## Actualización de estado — 4 de septiembre de 2026 (cierre final de Fase 2C y preparación de 2H-0)

Esta es la actualización vigente y prevalece sobre todos los estados anteriores
cuando entren en conflicto.

- **Fase 2C, completa:** run `phase2c-20260904T1735Z`, verificador 13/13 y
  8 400/8 400 trabajos de la matriz más 1 200/1 200 del diagnóstico. Proteger
  el tier 1 mediante repetición diferida lleva K=8 de 0,814 a 0,910 en iid10;
  frente a protección uniforme al mismo coste obtiene +7,1 pp, IC 95 %
  [+2,9, +11,4]. En ge10 la ventaja es +1,4 pp y queda inconclusa.
- **Política adaptativa protegida:** AR pasa de 0,771 a 0,886 en iid10 y de
  0,838 a 0,881 en ge10. Recupera el 77 % y el 50 % de la brecha con Opus 6k
  usando aproximadamente 0,54 veces sus bytes de red. Todas las puertas de
  ingeniería congeladas se cumplen; ge10 lo hace justo en el umbral.
- **Decisión 2C:** se selecciona R, repetición diferida, para 2H-1. XOR aporta
  como máximo +0,5 pp y exige 320 ms. Opus-FEC no emitió LBRR a 6 kbit/s CBR
  en esta configuración y se declara inaplicable, no un resultado general
  sobre Opus-FEC.
- **Coste medido:** +34,7 % de bytes de aplicación y +8,4 % de bytes de red
  sobre K=8. Sustituye las estimaciones locales previas de +32,7 %/+7,9 % y
  la aproximación inicial de +17 %/+4 %.
- **Fase 2H-0, preparada para cierre de protocolo:** recuperados y verificados
  los 170 WAV de validación; construidos 126 medios con identificadores
  neutros. El intervalo principal se corrigió por multiplicidad y alcanza
  cobertura 0,947/0,953; su potencia aproximada es 31 %, por lo que el piloto
  sigue siendo exploratorio. La regla para estímulos expuestos ya está fijada.
  Solo faltan la adjudicación humana de referencias, la revisión institucional
  del consentimiento y el reclutamiento.
- **Cierre operativo:** VM apagada a las 18:46 UTC, sin trabajos remotos
  pendientes. R seleccionada para preparar 2H-1 después del piloto 2H-0.

## Actualización histórica — 4 de septiembre de 2026, mañana (pre-campaña 2C)

Esta actualización prevalece sobre las preguntas y recomendaciones históricas
que aparecen más abajo cuando entren en conflicto.

- **Fase 2A y addendum, completos:** política semántica K=2→4→8 congelada;
  accuracy 0,971 igual a K=8 con 46 % menos bytes del contenedor. El baseline
  igualado en bytes obtiene 0,788 y la calibración 2A-bis empeora, por lo que no
  se adopta ni se reabre el conjunto de 70 audios.
- **Sonda 2B-0, completa:** mezcla de latentes exacta a K constante y preferible
  al crossfade en transiciones. Para huecos se adopta repetir el último latente,
  con la limitación de que la memoria del decodificador propaga el daño.
- **Fase 2B-Lite, completa:** 100 audios públicos, 12 realizaciones de pérdidas
  IID/Gilbert. La adaptativa queda a 1,9–4,3 pp de K=8 con 35–43 % menos bytes y
  mejora 10–16 pp sobre K=4 a tráfico de aplicación comparable. El verificador
  cerró 9/9 puertas y 8 400/8 400 trabajos ASR.
- **Resultado adverso clave:** MIMI sin protección es menos robusto que Opus con
  PLC bajo la misma máscara temporal; en IID 10 %, K=8 = 0,814, adaptativa =
  0,771 y Opus 6k = 0,919. La pérdida del tier 1 (capas 1–2) es el cuello de
  botella inmediato.
- **Fase 2C, preparada pero no ejecutada:** bloque local auditado (18/18
  puertas) para repetición diferida del tier 1 y paridad XOR secundaria, frente
  a protección uniforme y Opus al mismo tráfico. La campaña GPU sigue pendiente
  de autorización; reutilizará las máscaras y la política congelada, e
  informará por separado bytes de aplicación y de red. La matriz de pérdidas
  completa queda condicionada a esa puerta.
- **Fase 2H-0, preparada pero bloqueada:** selección, asignación y herramienta
  local de recogida están preparadas y auditadas; faltan los 56 WAV de
  validación K=2/K=4, adjudicación humana e institucional, y calibrar el
  intervalo de intención antes de congelar el análisis. Una regla ciega para
  enunciados ya expuestos en la galería continúa pendiente de decisión.
- **Cierre operativo:** VM apagada; según el informe no quedaron trabajos
  remotos pendientes. Los WAV completos de 2B-Lite son públicos y permanecen
  en S3; localmente se conservan galería, métricas, código, manifiestos y hashes.

## Actualización de estado — 2 de septiembre de 2026 (Fase 2A, completada)

**Fase 2A, prueba de transmisión adaptativa guiada por éxito semántico**, ejecutada sobre los
artefactos de la Fase 1 (run `phase2a-20260902T1900Z`; informe
`work/claude-runs/phase2a-adaptive-semantic-transmission.md`).

- Contenedor experimental `MIMI-LAYERED-v1`: índices de 11 bits empaquetados, cabecera de 32 bytes,
  feedback de 16 bytes, CRC32; round-trip exacto verificado por tests.
- Política K=2→4→8 (aceptar si p_max ≥ 0,20 en K=2 o ≥ 0,15 en K=4), calibrada solo en validación y
  congelada con hash antes de la evaluación sellada.
- Sellado (70 audios MInDS-14): accuracy 0,971 = K=8 fijo, K medio 4,17, −46 % de bytes; baseline no
  semántico con la misma distribución de K: 0,779; oracle 3,43 capas. Objetivos a priori cumplidos.
- Validación externa privada (16 clips, 28 ítems críticos): la jerarquía se reproduce (recall estricto
  0,11 → 0,36 → 0,50 → 0,75 para K=1/2/4/8) pero K=8 queda por debajo de Opus 6 kbit/s (0,857) y pierde
  2 de 6 negaciones en habla espontánea; solo descriptivo, nada publicado.
- Addendum metodológico hecho (baseline igualado en bytes 0,788; 2A-bis descartada) y sonda 2B-0 hecha
  (mezcla de latentes exacta y viable; el decodificador tiene memoria). 2B-Lite hecha (adaptativa a 2–4 pp de K=8 con 35–43 % menos bytes bajo pérdidas; MIMI más frágil que Opus con PLC;
  addendum por audio: adaptativa−K8 inconclusa en iid10/ge05/ge10). Preparado en paralelo (4-sep-2026): 2C bloque local
  (`work/phase2c-prep/`, contenedor v3, coste +32,7 % app / +7,9 % red, campaña GPU sin autorizar), 2H-0 selección,
  protocolo y herramienta (`work/phase2h0-prep/`, `tools/humanstudy/`; faltan 56 WAV de validación y calibrar el intervalo
  del análisis). Acta: `work/claude-runs/2026-09-04-auditoria-delegaciones-T1-T5.md`.

## Actualización de estado — 2 de septiembre de 2026 (Fase 1)

La **Fase 1, benchmark de preservación lingüística y semántica en canal limpio**, se
ejecutó y verificó en la VM GPU (run `phase1-20260902T1630Z`). Evidencia:
`work/claude-runs/phase1-clean-semantic-benchmark.md` y
`work/phase1-results/phase1-20260902T1630Z/`.

- Corpus público determinista: 30 FLEURS es_419 (referencia humana) y 70 MInDS-14 es-ES
  (5 por intención, evaluación sellada) más 85 de validación y 331 textos de entrenamiento;
  sin solapamiento por id, hash ni texto normalizado.
- Receptor ASR (faster-whisper large-v3-turbo, entorno aislado) + TF-IDF/regresión logística;
  puertas sobre validación: 0,988 y 1,000.
- Resultado: jerarquía monótona de MIMI. FLEURS WER 1,73 / 0,40 / 0,127 / 0,053 (K=1/2/4/8;
  original 0,031); MInDS accuracy de intención 0,186 / 0,600 / 0,814 / 0,971 (original 0,986).
  K=8 (1 100 bit/s de tokens teóricos) iguala a Opus CBR 6 kbit/s en ambas tareas; no es una
  comparación a igual bitrate de transporte.
- Las transcripciones de MInDS-14 proceden de Google ASR según su artículo; su WER es auxiliar.
- **Sensibilidad ASR (12-sep-2026, run `asr-sensitivity-largev3-20260912T1109Z`, COMPLETO)**: las 22 059 transcripciones históricas repetidas con `faster-whisper large-v3` (fp16, misma configuración). 15 de 16 conclusiones se mantienen y ninguna se invierte; `large-v3` mejora sobre todo las condiciones degradadas (FLEURS K=1 WER 1,73→0,94; K=2 0,40→0,26) y la política congelada gana eficiencia (K medio 4,17→3,69, ahorro 46→52 %). Único cambio material: la puerta UEP de 2C en ge10 pasa de inconcluso a favorable (+3,3 pp, IC +0,5 a +6,2). Menor: la puerta 2 de Fase 1 baja de 1,000 a 0,988. Addendum en `work/asr-sensitivity-largev3-20260912T1109Z/report/ADDENDUM_SENSIBILIDAD_ASR_LARGEV3.md`; no se modificó ningún artefacto sellado (19 932 WAV verifican su hash).
- Siguiente paso recomendado: mismo protocolo con pérdidas IID/ráfaga y presupuesto de
  transporte explícito para MIMI, antes de cualquier protección desigual.

La formulación sigue siendo: laboratorio reproducible de códec neuronal MIMI y base para evaluar
una hipótesis de comunicación semántica. Esta fase no demuestra un sistema completo.

## Actualización de estado — 1 de septiembre de 2026

Esta actualización prevalece sobre las afirmaciones anteriores de fase 0 que
entren en conflicto.

### Resultado verificable

La Fase 0-D de MIMI se ejecutó y verificó en una VM GPU con moshi 0.2.13. El
harness actual es independiente de `MimiRunner`, ECAPA, ASR e identidad, y
ejecuta preflight offline, generación sintética determinista, encode/decode,
validación y registro de hashes. Los tests pertinentes y tres ejecuciones
sintéticas repetidas finalizaron correctamente. Evidencia local:
`work/claude-runs/phase0-d-vm-validation.md` y
`work/phase0-results/phase0d-20260901T2015Z/`.

La mecánica de reducción quedó comprobada para K=1,2,4,8: se codifica una vez
con 8 codebooks y se deriva cada K mediante truncado físico `codes[:, :K]`
antes de decodificar. En esta versión de moshi, `set_num_codebooks` afecta al
encode y la decodificación toma K de la forma de los tokens. El índice 0 es un
índice válido; rellenar filas con cero no simula una reducción de codebooks.

También se comprobó la propiedad de prefijo sobre una pequeña muestra de habla
española autorizada. La matriz de escucha y el WER asociado son exploratorios:
las referencias proceden de ASR y no constituyen verdad terreno ni evidencia de
comunicación semántica.

### Decisión de alcance

El próximo experimento no es Moshi, MeanVC2, pérdidas ni streaming. Es una
Fase 1 limpia y orientada a tarea: corpus español con transcripciones humanas,
tokens lingüísticos críticos y comparación MIMI K=1,2,4,8 frente a Opus a
presupuesto comparable. Solo si esa tarea demuestra una diferencia defendible
se evaluará priorización/protección desigual bajo pérdidas.

La formulación correcta hasta entonces es: **laboratorio reproducible de códec
neuronal MIMI y base para evaluar una hipótesis de comunicación semántica**.
No se debe afirmar que el códec por sí solo sea un sistema de comunicación
semántica.

> Nota de alcance: este documento evalúa principalmente la aplicación Streamlit
> `largesc-mimi-lab`. El experimento batch canónico M0--M4, versionado en
> `semantic-voice-communication/experiments/network_robustness/largesc`, ya
> implementó packetización, pérdidas IID/Gilbert--Elliott, ocultación causal y
> evaluación ECAPA. Esas capacidades todavía no están integradas en esta web.

## 1. Decisión ejecutiva

El laboratorio ha completado la **fase 0: round-trip limpio con MIMI**. Ya permite demostrar, de forma didáctica y con datos medidos, cómo una grabación se normaliza, se convierte en tokens MIMI y se reconstruye. La aplicación está operativa en la VM GPU y es adecuada para exploración y demostraciones.

La aplicación todavía **no evalúa LargeSC como sistema de comunicación completo**. Ya aporta un baseline Opus y pérdidas/ocultación simple, pero siguen faltando Moshi/LoRA, UEP, el controlador adaptativo, la sobrecarga real de red y un protocolo reproducible de escucha. Los resultados no permiten afirmar aún que LargeSC sea superior a un códec convencional ni que esté listo para comunicación en tiempo real.

La siguiente inversión correcta no es integrar Moshi directamente. Primero hay que consolidar el protocolo M0--M4 e integrar los bundles del canal en la evaluación común. Sin esas piezas no podremos atribuir una mejora a Moshi ni cuantificar su coste.

## 2. Qué pregunta responde hoy el laboratorio

Pregunta actual:

> Si todos los tokens llegan, ¿qué conserva y qué modifica MIMI al comprimir audio mono de 24 kHz con ocho codebooks y un payload aproximado de 1,1 kbps?

Preguntas que todavía no responde:

- ¿Cuánto reduce la UEP del tier 1 la fragilidad observada frente a Opus a igual tráfico?
- ¿Cuánto recupera Moshi y cuánto inventa?
- ¿Es preferible repetición diferida, paridad XOR o protección uniforme para el tier 1?
- ¿Cuál es el bitrate total al incluir cabeceras, cifrado y redundancia?
- ¿Puede codificarse y decodificarse de forma sostenida en tiempo real?
- ¿Supera a Opus a igualdad de calidad, latencia o tráfico total?

## 3. Inventario de capacidades actuales

| Área | Estado | Evidencia actual | Límite principal |
|---|---|---|---|
| Entrada de audio | Operativa | Biblioteca VoiceExp y carga WAV/OGG/M4A; normalización mono/24 kHz | Máximo 60 s; no hay manifiesto experimental |
| Round-trip MIMI | Operativo en VM | 8 codebooks, 12,5 frames/s, tokens guardados y reconstrucción WAV | Procesamiento de archivo completo, no streaming real |
| Proceso didáctico | Operativo | Traza por etapas, duración y detalles técnicos; nueva vista de benchmark | Ficha común MIMI/Opus todavía limitada |
| Escucha | Operativa | A/B y versión con volumen igualado | Sin prueba ciega, aleatorización ni puntuación humana |
| Contenido | Parcial | Whisper entrada/salida, alineación y WER pseudorreferencia | No es verdad terreno; WER no es apropiado para silencio o vocalizaciones |
| Revisión humana | Operativa | Edición manual de ambas transcripciones y WER revisado | La referencia corregida no forma aún parte de un corpus versionado |
| Señal acústica | Operativa | Forma de onda, espectrograma, energía y centroide acústico | No separa voz, silencio y ruido; puede mezclar fenómenos distintos |
| Representación vocal | Exploratoria | ECAPA, PCA compartida, trayectorias y elipsoides | ECAPA no debe interpretarse en audio sin habla; PCA no certifica identidad |
| Persistencia | Operativa con consentimiento | Guarda audio, tokens y `result.json` | Falta versión de código, modelo, hardware y dependencias en el resultado |
| Pruebas automáticas | Parcial | 14 tests locales en verde; AppTest sin excepciones | Sin GPU/MIMI real, sin navegador remoto automatizado y sin regresión acústica de referencia |
| Despliegue | Operativo | VM accesible por túnel; HTTP 200 en esta revisión | El reinicio y el túnel dependen de scripts locales/SSM |
| Canal de red | Batch M0--M4 y primera vista web operativos | Pérdidas reproducibles, packetización lógica de 80 ms, Opus vía libopus y ocultación MIMI simple | Sin jitter, reordenación, FEC real ni streaming |
| Moshi/LoRA | No iniciado | — | Sin checkpoint adaptado ni inferencia de recuperación |
| UEP/control adaptativo | No iniciado | — | Sin política de protección o selección de bitrate |

La primera entrega de Fase 1/Fase 2 ya está implementada en esta aplicación: manifiesto local reproducible, VAD energético con reglas de aplicabilidad, baseline Opus, cálculo de tráfico estimado y máscaras de pérdidas deterministas. FLEURS queda como fuente pública opcional pendiente de descarga en este entorno porque la sandbox no permite conexiones salientes desde Python.

## 4. Evidencia obtenida

### 4.1 Casos preparados

Los cuatro casos españoles preparados permiten reabrir resultados y comparar escucha, energía, WER ASR y ECAPA.

| Caso | Coseno ECAPA | Correlación de energía | WER ASR |
|---|---:|---:|---:|
| Jorge | 0,888 | 0,976 | 14,3 % |
| Luis | 0,820 | 0,965 | 6,3 % |
| Sara | 0,835 | 0,987 | 12,7 % |
| Javier | 0,737 | 0,678 | 0,0 % |

Son observaciones útiles, pero cuatro grabaciones no constituyen una muestra estadística y el WER usa como referencia otra transcripción automática.

### 4.2 Prueba en vivo · Grabación 8

La grabación contiene principalmente vocalizaciones «na» y ruido de fondo. La ejecución completa en la VM produjo:

| Medida | Resultado | Interpretación responsable |
|---|---:|---|
| Duración | 6,08 s | Caso corto; no representa conversación natural |
| Tokens | 608 | 8 codebooks × 76 frames |
| Payload estimado | 1.100 bit/s | Excluye cabeceras, cifrado, FEC y señalización |
| Codificación | 6,64 s | En esta ejecución no alcanzó tiempo real |
| Decodificación | 0,11 s | Muy por debajo de la duración del audio |
| RTF códec | 1,11× | Medición única; faltan calentamiento y percentiles |
| Correlación de energía | 0,983 | La envolvente global se conserva bien |
| Centroide mediano | 512 → 268 Hz | Hay una pérdida notable de brillo espectral |
| Coseno ECAPA | 0,775 | No es fiable como identidad porque no hay habla natural suficiente |
| WER ASR | 50 % | Mide estabilidad de «na», no contenido semántico |

Este caso demuestra dos necesidades del protocolo: clasificar previamente el tipo de contenido y analizar por separado regiones con voz y sin voz.

## 5. Riesgos de interpretación actuales

1. **Payload no equivale a tráfico real.** Los 1,1 kbps describen los índices MIMI. El resultado debe distinguir payload, cabeceras, cifrado, FEC y bitrate efectivo.
2. **RTF de archivo no equivale a latencia streaming.** Una única llamada a `encode`/`decode` no mide calentamiento, tamaño de bloque, cola, jitter ni percentiles.
3. **WER automático no es verdad terreno.** Puede premiar dos errores iguales de Whisper o penalizar puntuación y segmentación. En vocalizaciones puede no representar ninguna pregunta semántica útil.
4. **ECAPA necesita habla.** Un resultado sobre silencio, ruido o sílabas aisladas no debe mostrarse como conservación de identidad sin una advertencia o una compuerta VAD.
5. **El centroide mezcla voz y ruido.** Un valor global puede cambiar por el ruido de fondo aunque el habla se conserve, o viceversa.
6. **La PCA es una visualización local.** Sus ejes se recalculan con las series seleccionadas; las distancias visuales de dos ejecuciones independientes no son directamente comparables.
7. **Falta un control convencional.** Sin Opus no sabemos cuánto valor práctico añade MIMI frente a una solución optimizada para CPU, batería y redes reales.
8. **Falta procedencia reproducible.** Cada resultado debería registrar versión de modelo, número de codebooks, commit o hash del código, dispositivo, GPU, versiones, semilla y configuración ASR.
9. **Moshi puede ocultar o alucinar.** Recuperar tokens perdidos de forma plausible no garantiza fidelidad factual; nombres, números y negaciones requieren análisis separado.

## 6. Protocolo objetivo

La comparación mínima debe contener cuatro brazos sobre exactamente el mismo audio y patrón de pérdidas:

| Brazo | Propósito |
|---|---|
| Original | Referencia de escucha y transcripción humana |
| Opus | Control industrial a varios bitrates |
| MIMI limpio / MIMI degradado | Separar el efecto del códec y del canal |
| MIMI degradado + Moshi | Medir recuperación generativa y riesgo de invención |

Cada resultado debe conservar el audio, configuración, tokens antes y después del canal, máscara exacta de pérdidas, semilla, tiempos, métricas y revisión humana.

### Tipos de contenido

- Habla española limpia con transcripción humana.
- Habla con ruido a varios SNR.
- Nombres propios, números, direcciones, fechas y negaciones.
- Habla rápida, pausas, susurro, emoción e interrupciones.
- Vocalizaciones sin semántica, como «na-na».
- Silencio, ruido ambiente y sonidos no verbales.
- Dos hablantes y solapamiento, en una fase posterior.

### Métricas por capa

| Capa | Métricas propuestas |
|---|---|
| Red | Payload, bitrate efectivo, cabeceras, FEC, pérdida, ráfaga, jitter y latencia |
| Rendimiento | Codificación/decodificación p50 y p95, RTF sostenido, VRAM, CPU y calentamiento |
| Señal | SI-SDR o SDR, correlación de energía, espectro y centroide por voz/silencio |
| Contenido | WER/CER contra texto humano y errores críticos en nombres/números/negaciones |
| Voz | ECAPA solo en segmentos con habla válida; estabilidad por ventana |
| Percepción | Escucha A/B ciega, preferencia y puntuación de inteligibilidad/calidad |
| Recuperación Moshi | Exactitud de tokens ocultos, ganancia frente a concealment simple y tasa de invención |

## 7. Plan por fases y puertas de salida

### Fase 1 · Congelar el benchmark limpio

Trabajo:

- Crear un manifiesto versionado del corpus con categoría, idioma, hablante, duración, permiso y transcripción humana.
- Añadir VAD y etiquetar cada caso como habla, vocalización, silencio o ruido.
- Añadir Opus a 6, 12 y 24 kbps.
- Ejecutar calentamiento y al menos 20 repeticiones de rendimiento por configuración; registrar p50/p95.
- Calcular tráfico estimado con diferentes agrupaciones de frames.
- Exportar una ficha JSON/CSV reproducible por ejecución.
- Convertir la prueba GPU y el recorrido principal de interfaz en regresiones automatizadas o semiautomatizadas.

Puerta de salida:

- El mismo comando reproduce todos los brazos y genera un informe comparable.
- No se muestra WER ni ECAPA cuando el contenido no cumple sus condiciones.
- MIMI y Opus se comparan con el mismo audio y protocolo de volumen.

### Fase 2 · Consolidar el canal y ampliar los baselines de ocultación

Trabajo:

- Reutilizar la packetización M0--M4 de dos frames/160 ms y documentarla como supuesto experimental.
- Reutilizar las pérdidas independientes y en ráfagas con semilla reproducible ya implementadas.
- Barrer 0, 1, 3, 5, 10 y 20 % de pérdida.
- Añadir jitter y reordenación después de validar pérdidas.
- Comparar ocultación por cero, repetición del último frame e interpolación contra no ocultar.
- Mostrar visualmente qué tokens se perdieron y qué llegó al decodificador.

Puerta de salida:

- Cada degradación puede repetirse bit a bit con la misma semilla.
- Existe una curva calidad–pérdida para Opus, MIMI y los concealments simples.
- Se identifica en qué régimen MIMI deja de ser inteligible.

### Fase 3 · Integrar Moshi/LoRA para recuperación

Trabajo:

- Integrar el checkpoint/adaptación de LargeSC sin mezclarlo con el camino limpio.
- Dar a Moshi la máscara de pérdidas y el contexto permitido por una comunicación causal.
- Medir tokens recuperados contra los tokens originales que se ocultaron para la prueba.
- Comparar contra el mejor concealment simple de la fase 2.
- Medir latencia, memoria y coste incremental.
- Crear una batería crítica de nombres, números y negaciones para detectar recuperaciones plausibles pero falsas.

Puerta de salida:

- Moshi mejora de forma consistente la inteligibilidad bajo pérdidas frente al baseline simple.
- La ganancia se informa junto con latencia, coste y tasa de alteración factual.
- La interfaz distingue claramente «recibido», «recuperado» e «inventado/incorrecto».

### Fase 4 · UEP y controlador adaptativo LargeSC

Trabajo:

- Proteger de forma diferente el codebook semántico y los acústicos.
- Incluir el coste real de redundancia y señalización.
- Adaptar número de codebooks/protección a pérdida y presupuesto de red.
- Comparar políticas fijas contra el controlador adaptativo.
- Construir curvas calidad–bitrate–latencia y seleccionar puntos operativos.

Puerta de salida:

- El controlador supera políticas fijas bajo el mismo presupuesto total.
- Se documenta un punto operativo para red buena, media y mala.

### Fase 5 · Demostración streaming

Trabajo:

- Entrada de micrófono por bloques, buffer de jitter y reproducción continua.
- Telemetría en directo de cola, pérdidas, bitrate efectivo y latencia.
- Conmutador A/B entre Opus, MIMI y MIMI+Moshi.
- Ensayo sostenido, interrupciones y recuperación de errores.

Puerta de salida:

- Conversación sostenida sin crecimiento de cola.
- Latencia y RTF permanecen dentro del presupuesto definido en percentil 95.
- El usuario puede oír y explicar el coste de cada mejora.

## 8. Próximo incremento recomendado

El próximo incremento debe ser **Fase 1 + consolidación de Fase 2**, en este orden:

1. Esquema reproducible de experimento y manifiesto de corpus.
2. VAD y reglas de aplicabilidad de WER/ECAPA.
3. Baseline Opus y cálculo de tráfico total.
4. Benchmark repetido de latencia/RTF.
5. Integrar en la web los bundles, packetizador y máscaras M0--M4 sin duplicar el simulador.

No se recomienda comenzar por la interfaz streaming ni por Moshi. Primero necesitamos una línea base que permita demostrar cuánto mejora y a qué coste.

## 9. Criterio de éxito global

## Nota de seguimiento · prueba aislada de identidad

Antes de extraer conclusiones sobre el cambio de locutor, ejecutar un control
sin degradación de transporte. En la pestaña **Identidad vocal**:

1. Seleccionar **Convertir a voz autorizada** y cargar una referencia explícitamente autorizada.
2. Usar **Entrada al conversor: Audio original** y **Pérdida: 0 %**. La semilla y el patrón de ráfaga no afectan en esta configuración.
3. Escuchar en A/B la fuente, la referencia y la salida; registrar por separado contenido/inteligibilidad, prosodia y similitud con la voz objetivo.
4. Repetir tanto con hablantes distintos como con una referencia del mismo hablante. El segundo caso mide la degradación de una resíntesis identidad-a-identidad; el primero mide el cambio de locutor.

La captura de la sesión del 14 de agosto tenía **Audio original**, pero aún
mostraba **5 %** de pérdida. No es un control puro de identidad: para aislar
sólo el cambio de locutor debe repetirse con 0 %.

LargeSC será prometedor para un prototipo de comunicación cuando, bajo un presupuesto total de red y una latencia definidos, MIMI+Moshi/UEP supere de manera repetible a Opus y a los concealments simples en inteligibilidad o calidad percibida, sin una tasa inaceptable de alteraciones factuales y con RTF p95 inferior a 1 en el hardware objetivo.

Hasta alcanzar ese criterio, la formulación correcta es: **laboratorio funcional de MIMI y plataforma preparada para evaluar LargeSC**, no demostración completa de LargeSC.

## Nota de estado · 4-sep-2026 (tarde)

- Fase 2C COMPLETE (`work/claude-runs/phase2c-tier1-protection.md`, run `phase2c-20260904T1735Z`): proteger el tier 1 con repetición diferida
  lleva K=8 de 0,814 a 0,910 y la adaptativa de 0,771 a 0,886 en iid10; la protección uniforme con los mismos bytes apenas ayuda (0,838).
  Puertas cumplidas; R seleccionada para 2H-1; límite en ráfagas Gilbert (primer slot sin copia). Opus-FEC inaplicable a 6 kbit/s.
- 2H-0: estímulos completos (170 WAV de validación verificados, 126 medios neutros en `work/phase2h0-prep/stimuli/`), regla ciega para
  enunciados expuestos en `work/phase2h0-prep/DECISION_galeria_expuestos.md`; intervalo del análisis calibrado (cobertura ≈ 0,95, `docs/PHASE2H0_CI_CALIBRATION.md`); pendiente la adjudicación humana y el consentimiento.
- VM apagada (18:46 UTC). Siguiente: 2H-0 recogida (personas), 2H-1 preparación con R.
