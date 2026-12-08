# Galería auditiva · Fase 1

Evaluación orientada a tarea de cuánta información lingüística y de intención queda disponible en distintos puntos de la representación jerárquica de MIMI, con Opus CBR como control clásico y canal limpio. No constituye por sí sola un sistema completo de comunicación semántica.

Cada carpeta contiene el mismo audio en las ocho condiciones (`original` es el canónico a 24 kHz). Los nombres siguen el patrón `<sample_id>__<condición>.wav`. Las tasas MIMI son tasas teóricas brutas de tokens; las de Opus, bitrates CBR solicitados (payload).

## 01_fleurs_representativo · `fleurs-01526` (fleurs)

**Qué escuchar:** Audio FLEURS cuyo WER en MIMI K=8 es el más cercano a la mediana: escuchar cómo cambia la inteligibilidad de K=1 a K=8 y frente a Opus.

- Referencia (human_transcription): «si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche polar que significa que el sol no se alza por encima del horizonte»

| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |
|---|---|---|---|---|
| original | `gallery/01_fleurs_representativo/fleurs-01526__original.wav` | 0.000 | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |
| mimi_k1 | `gallery/01_fleurs_representativo/fleurs-01526__mimi_k1.wav` | 0.967 | — | gracias por ver el video |
| mimi_k2 | `gallery/01_fleurs_representativo/fleurs-01526__mimi_k2.wav` | 1.000 | — | sí sí sí sí sí sí sí sí sí sí sí sí |
| mimi_k4 | `gallery/01_fleurs_representativo/fleurs-01526__mimi_k4.wav` | 0.167 | — | si viajan a regiones árticas o antárticas en jocain bernal vivirán la experiencia de la noche polar  |
| mimi_k8 | `gallery/01_fleurs_representativo/fleurs-01526__mimi_k8.wav` | 0.033 | — | si viaja a las regiones árticas o antárticas en época interna vivirá la experiencia de la noche pola |
| opus_6k | `gallery/01_fleurs_representativo/fleurs-01526__opus_6k.wav` | 0.000 | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |
| opus_12k | `gallery/01_fleurs_representativo/fleurs-01526__opus_12k.wav` | 0.000 | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |
| opus_24k | `gallery/01_fleurs_representativo/fleurs-01526__opus_24k.wav` | 0.000 | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |

## 02_minds_intencion_conservada · `minds-60265d40c7abb7f83213812a` (minds14)

**Qué escuchar:** Audio MInDS-14 cuya intención se reconoce correctamente en todas las condiciones (o en el mayor número posible).

- Referencia (dataset_transcription_google_asr_1best): «solicitud de cambio de dirección»
- Intención de referencia: **address**

| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |
|---|---|---|---|---|
| original | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__original.wav` | 0.000 | address | solicitud de cambio de dirección |
| mimi_k1 | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__mimi_k1.wav` | 1.200 | address | así que tú me cambias de aquí |
| mimi_k2 | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__mimi_k2.wav` | 0.800 | address | su letitud de cambiada dirección |
| mimi_k4 | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__mimi_k4.wav` | 0.400 | address | solicitud de cambio en la dirección |
| mimi_k8 | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__mimi_k8.wav` | 0.000 | address | solicitud de cambio de dirección |
| opus_6k | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__opus_6k.wav` | 0.000 | address | solicitud de cambio de dirección |
| opus_12k | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__opus_12k.wav` | 0.000 | address | solicitud de cambio de dirección |
| opus_24k | `gallery/02_minds_intencion_conservada/minds-60265d40c7abb7f83213812a__opus_24k.wav` | 0.000 | address | solicitud de cambio de dirección |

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

## 04_claramente_degradado · `fleurs-01587` (fleurs)

**Qué escuchar:** Audio FLEURS con el WER más alto en MIMI K=1: caso claramente degradado.

- Referencia (human_transcription): «los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio»

| Condición | Archivo | WER | Intención predicha | Hipótesis ASR (rep. 1) |
|---|---|---|---|---|
| original | `gallery/04_claramente_degradado/fleurs-01587__original.wav` | 0.000 | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |
| mimi_k1 | `gallery/04_claramente_degradado/fleurs-01587__mimi_k1.wav` | 14.733 | — | y lo que me da cuenta es que me da cuenta de que me da cuenta de que me da cuenta de que me da cuent |
| mimi_k2 | `gallery/04_claramente_degradado/fleurs-01587__mimi_k2.wav` | 0.333 | — | las primeras casas de la enfermedad durante esta temporada se registran hasta fines de julio |
| mimi_k4 | `gallery/04_claramente_degradado/fleurs-01587__mimi_k4.wav` | 0.067 | — | los primeros casos de la enfermedad durante esta temporada se registran hacia fines de julio |
| mimi_k8 | `gallery/04_claramente_degradado/fleurs-01587__mimi_k8.wav` | 0.067 | — | los primeros casos de la enfermedad durante esta temporada se registrarán hacia fines de julio |
| opus_6k | `gallery/04_claramente_degradado/fleurs-01587__opus_6k.wav` | 0.000 | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |
| opus_12k | `gallery/04_claramente_degradado/fleurs-01587__opus_12k.wav` | 0.000 | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |
| opus_24k | `gallery/04_claramente_degradado/fleurs-01587__opus_24k.wav` | 0.000 | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |

