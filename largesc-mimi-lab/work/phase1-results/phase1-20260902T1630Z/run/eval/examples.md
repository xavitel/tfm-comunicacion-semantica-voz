# Ejemplos representativos y fallos claros

## fleurs_representative · `fleurs-01526`

Audio FLEURS cuyo WER en MIMI K=8 es el más cercano a la mediana: escuchar cómo cambia la inteligibilidad de K=1 a K=8 y frente a Opus.

- Referencia (human_transcription): si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche polar que significa que el sol no se alza por encima del horizonte

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.000 | — | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |
| mimi_k1 | 137.5 | 0.967 | — | — | gracias por ver el video |
| mimi_k2 | 275.0 | 1.000 | — | — | sí sí sí sí sí sí sí sí sí sí sí sí |
| mimi_k4 | 550.0 | 0.167 | — | — | si viajan a regiones árticas o antárticas en jocain bernal vivirán la experiencia de la noche polar  |
| mimi_k8 | 1100.0 | 0.033 | — | — | si viaja a las regiones árticas o antárticas en época interna vivirá la experiencia de la noche pola |
| opus_6k | 6000.0 | 0.000 | — | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |
| opus_12k | 12000.0 | 0.000 | — | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |
| opus_24k | 24000.0 | 0.000 | — | — | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la noche pol |

## clearly_degraded · `fleurs-01587`

Audio FLEURS con el WER más alto en MIMI K=1: caso claramente degradado.

- Referencia (human_transcription): los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.000 | — | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |
| mimi_k1 | 137.5 | 14.733 | — | — | y lo que me da cuenta es que me da cuenta de que me da cuenta de que me da cuenta de que me da cuent |
| mimi_k2 | 275.0 | 0.333 | — | — | las primeras casas de la enfermedad durante esta temporada se registran hasta fines de julio |
| mimi_k4 | 550.0 | 0.067 | — | — | los primeros casos de la enfermedad durante esta temporada se registran hacia fines de julio |
| mimi_k8 | 1100.0 | 0.067 | — | — | los primeros casos de la enfermedad durante esta temporada se registrarán hacia fines de julio |
| opus_6k | 6000.0 | 0.000 | — | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |
| opus_12k | 12000.0 | 0.000 | — | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |
| opus_24k | 24000.0 | 0.000 | — | — | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de julio |

## Peor WER por condición (FLEURS)

| Condición | Audio | WER (mediana) | Referencia | Hipótesis (rep. 1) |
|---|---|---|---|---|
| original | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| mimi_k1 | fleurs-01587 | 14.733 | los primeros casos de la enfermedad durante esta temporada se registraron hacia fines de j | y lo que me da cuenta es que me da cuenta de que me da cuenta de que me da cuenta de que m |
| mimi_k2 | fleurs-01526 | 1.000 | si viaja a las regiones árticas o antárticas en época invernal vivirá la experiencia de la | sí sí sí sí sí sí sí sí sí sí sí sí |
| mimi_k4 | fleurs-01538 | 0.433 | en la autopista de búfalo pittsburgh el tramo entre point marion y fairmont es el de las c | en la autopista de buffalo cripsburg sandramund repoit mayom y fermont es el de las condic |
| mimi_k8 | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_6k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_12k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_24k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |

## minds_preserved · `minds-60265d40c7abb7f83213812a`

Audio MInDS-14 cuya intención se reconoce correctamente en todas las condiciones (o en el mayor número posible).

- Referencia (dataset_transcription_google_asr_1best): solicitud de cambio de dirección
- Intención de referencia: **address**

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.000 | address | True | solicitud de cambio de dirección |
| mimi_k1 | 137.5 | 1.200 | address | True | así que tú me cambias de aquí |
| mimi_k2 | 275.0 | 0.800 | address | True | su letitud de cambiada dirección |
| mimi_k4 | 550.0 | 0.400 | address | True | solicitud de cambio en la dirección |
| mimi_k8 | 1100.0 | 0.000 | address | True | solicitud de cambio de dirección |
| opus_6k | 6000.0 | 0.000 | address | True | solicitud de cambio de dirección |
| opus_12k | 12000.0 | 0.000 | address | True | solicitud de cambio de dirección |
| opus_24k | 24000.0 | 0.000 | address | True | solicitud de cambio de dirección |

## minds_intent_changes · `minds-60265d3bcfa37e1cf217af39`

Audio MInDS-14 cuya intención se reconoce en original y K=8 pero cambia en códecs más agresivos.

- Referencia (dataset_transcription_google_asr_1best): buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor
- Intención de referencia: **balance**

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.000 | balance | True | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| mimi_k1 | 137.5 | 1.000 | high_value_payment | False | amén amén |
| mimi_k2 | 275.0 | 1.000 | high_value_payment | False | suscríbete |
| mimi_k4 | 550.0 | 0.357 | balance | True | me gustaría tal vez el saldo de mi cuenta por favor |
| mimi_k8 | 1100.0 | 0.143 | balance | True | qué más me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_6k | 6000.0 | 0.071 | balance | True | me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_12k | 12000.0 | 0.000 | balance | True | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_24k | 24000.0 | 0.000 | balance | True | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |

