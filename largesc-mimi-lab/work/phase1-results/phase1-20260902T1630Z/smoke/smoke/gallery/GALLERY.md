# Galería auditiva · Fase 1

Evaluación orientada a tarea de cuánta información lingüística y de intención queda disponible en distintos puntos de la representación jerárquica de MIMI, con Opus CBR como control clásico y canal limpio. No constituye por sí sola un sistema completo de comunicación semántica.

Cada carpeta contiene el mismo audio en las ocho condiciones (`original` es el canónico a 24 kHz). Los nombres siguen el patrón `<sample_id>__<condición>.wav`. Las tasas MIMI son tasas teóricas brutas de tokens; las de Opus, bitrates CBR solicitados (payload).

## 01_fleurs_representativo · `fleurs-01566` (fleurs)

**Qué escuchar:** Audio FLEURS cuyo WER en MIMI K=8 es el más cercano a la mediana: escuchar cómo cambia la inteligibilidad de K=1 a K=8 y frente a Opus.

- Referencia (human_transcription): «aun así los países de américa central gravaron con aranceles el ochenta por ciento de los productos que nosotros elaboramos los tratamos a ustedes»

| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |
|---|---|---|---|---|
| original | `gallery/01_fleurs_representativo/fleurs-01566__original.wav` | 0.208 | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| mimi_k1 | `gallery/01_fleurs_representativo/fleurs-01566__mimi_k1.wav` | 1.000 | — | gracias |
| mimi_k2 | `gallery/01_fleurs_representativo/fleurs-01566__mimi_k2.wav` | 0.375 | — | vamos a seguir los países de américa central de abajo con el 80 de los productos que nosotros elabor |
| mimi_k4 | `gallery/01_fleurs_representativo/fleurs-01566__mimi_k4.wav` | 0.208 | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| mimi_k8 | `gallery/01_fleurs_representativo/fleurs-01566__mimi_k8.wav` | 0.208 | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| opus_6k | `gallery/01_fleurs_representativo/fleurs-01566__opus_6k.wav` | 0.208 | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| opus_12k | `gallery/01_fleurs_representativo/fleurs-01566__opus_12k.wav` | 0.208 | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| opus_24k | `gallery/01_fleurs_representativo/fleurs-01566__opus_24k.wav` | 0.208 | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |

## 02_minds_intencion_conservada · `minds-60266095dc3604f481bcb342` (minds14)

**Qué escuchar:** Audio MInDS-14 cuya intención se reconoce correctamente en todas las condiciones (o en el mayor número posible).

- Referencia (dataset_transcription_google_asr_1best): «necesito mi tarjeta en extranjero puedo pagar cosas cuando estoy en estados unidos»
- Intención de referencia: **abroad**

| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |
|---|---|---|---|---|
| original | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__original.wav` | 1.308 | abroad | necesito mi tarjeta en el extranjero puedo pagar cosas cuando estoy en estados unidos hola sí me voy |
| mimi_k1 | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__mimi_k1.wav` | 1.000 | balance | gracias por ver el video |
| mimi_k2 | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__mimi_k2.wav` | 1.615 | abroad | no es de su mitad general de tarjeta puedo parar cosas cuando estoy en estados unidos hola sí me voy |
| mimi_k4 | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__mimi_k4.wav` | 1.846 | abroad | no yo necesito mi tarjeta de tarjeta puedo pagar cosas cuando estoy en el estado de unión hola sí me |
| mimi_k8 | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__mimi_k8.wav` | 1.615 | abroad | nadie esto es mi tarjeta de extranjero puedo pagar cosas cuando estoy en estados unidos hola sí me v |
| opus_6k | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__opus_6k.wav` | 1.769 | abroad | sí yo me traje en el extranjero puedo pagar cosas cuando estoy en el extranjero hola sí me voy a vac |
| opus_12k | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__opus_12k.wav` | 1.385 | abroad | necesito mi tarjeta en extranjero puedo pagar cosas cuando estoy en estado unido hola sí me voy de v |
| opus_24k | `gallery/02_minds_intencion_conservada/minds-60266095dc3604f481bcb342__opus_24k.wav` | 1.308 | abroad | necesito mi tarjeta en el extranjero puedo pagar cosas cuando estoy en estados unidos hola sí me voy |

## 03_minds_intencion_cambia · `minds-60265d3bcfa37e1cf217af39` (minds14)

**Qué escuchar:** Audio MInDS-14 cuya intención se reconoce en original y K=8 pero cambia en códecs más agresivos.

- Referencia (dataset_transcription_google_asr_1best): «buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor»
- Intención de referencia: **balance**

| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |
|---|---|---|---|---|
| original | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__original.wav` | 0.000 | balance | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| mimi_k1 | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__mimi_k1.wav` | 1.000 | high_value_payment | amén amén |
| mimi_k2 | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__mimi_k2.wav` | 1.000 | high_value_payment | suscríbete |
| mimi_k4 | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__mimi_k4.wav` | 0.357 | balance | me gustaría tal vez el saldo de mi cuenta por favor |
| mimi_k8 | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__mimi_k8.wav` | 0.143 | balance | qué más me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_6k | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__opus_6k.wav` | 0.071 | balance | me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_12k | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__opus_12k.wav` | 0.000 | balance | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_24k | `gallery/03_minds_intencion_cambia/minds-60265d3bcfa37e1cf217af39__opus_24k.wav` | 0.000 | balance | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |

## 04_claramente_degradado · `fleurs-01659` (fleurs)

**Qué escuchar:** Audio FLEURS con el WER más alto en MIMI K=1: caso claramente degradado.

- Referencia (human_transcription): «según los expertos la explosión que generó la colisión fue masiva»

| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |
|---|---|---|---|---|
| original | `gallery/04_claramente_degradado/fleurs-01659__original.wav` | 0.000 | — | según los expertos la explosión que generó la colisión fue masiva |
| mimi_k1 | `gallery/04_claramente_degradado/fleurs-01659__mimi_k1.wav` | 6.000 | — | saludos a los expertos de la ciudad de la comisión de la comisión de la comisión de la comisión de l |
| mimi_k2 | `gallery/04_claramente_degradado/fleurs-01659__mimi_k2.wav` | 0.364 | — | según los expertos la exclusión que genera la colisión fue en vacío |
| mimi_k4 | `gallery/04_claramente_degradado/fleurs-01659__mimi_k4.wav` | 0.000 | — | según los expertos la explosión que generó la colisión fue masiva |
| mimi_k8 | `gallery/04_claramente_degradado/fleurs-01659__mimi_k8.wav` | 0.000 | — | según los expertos la explosión que generó la colisión fue masiva |
| opus_6k | `gallery/04_claramente_degradado/fleurs-01659__opus_6k.wav` | 0.000 | — | según los expertos la explosión que generó la colisión fue masiva |
| opus_12k | `gallery/04_claramente_degradado/fleurs-01659__opus_12k.wav` | 0.000 | — | según los expertos la explosión que generó la colisión fue masiva |
| opus_24k | `gallery/04_claramente_degradado/fleurs-01659__opus_24k.wav` | 0.000 | — | según los expertos la explosión que generó la colisión fue masiva |

