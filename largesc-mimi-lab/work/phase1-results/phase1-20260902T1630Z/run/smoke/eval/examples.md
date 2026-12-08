# Ejemplos representativos y fallos claros

## fleurs_representative · `fleurs-01566`

Audio FLEURS cuyo WER en MIMI K=8 es el más cercano a la mediana: escuchar cómo cambia la inteligibilidad de K=1 a K=8 y frente a Opus.

- Referencia (human_transcription): aun así los países de américa central gravaron con aranceles el ochenta por ciento de los productos que nosotros elaboramos los tratamos a ustedes

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.208 | — | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| mimi_k1 | 137.5 | 1.000 | — | — | gracias |
| mimi_k2 | 275.0 | 0.375 | — | — | vamos a seguir los países de américa central de abajo con el 80 de los productos que nosotros elabor |
| mimi_k4 | 550.0 | 0.208 | — | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| mimi_k8 | 1100.0 | 0.208 | — | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| opus_6k | 6000.0 | 0.208 | — | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| opus_12k | 12000.0 | 0.208 | — | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |
| opus_24k | 24000.0 | 0.208 | — | — | aún así los países de américa central grabaron con aranceles el 80 de los productos que nosotros ela |

## clearly_degraded · `fleurs-01659`

Audio FLEURS con el WER más alto en MIMI K=1: caso claramente degradado.

- Referencia (human_transcription): según los expertos la explosión que generó la colisión fue masiva

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.000 | — | — | según los expertos la explosión que generó la colisión fue masiva |
| mimi_k1 | 137.5 | 6.000 | — | — | saludos a los expertos de la ciudad de la comisión de la comisión de la comisión de la comisión de l |
| mimi_k2 | 275.0 | 0.364 | — | — | según los expertos la exclusión que genera la colisión fue en vacío |
| mimi_k4 | 550.0 | 0.000 | — | — | según los expertos la explosión que generó la colisión fue masiva |
| mimi_k8 | 1100.0 | 0.000 | — | — | según los expertos la explosión que generó la colisión fue masiva |
| opus_6k | 6000.0 | 0.000 | — | — | según los expertos la explosión que generó la colisión fue masiva |
| opus_12k | 12000.0 | 0.000 | — | — | según los expertos la explosión que generó la colisión fue masiva |
| opus_24k | 24000.0 | 0.000 | — | — | según los expertos la explosión que generó la colisión fue masiva |

## Peor WER por condición (FLEURS)

| Condición | Audio | WER (mediana) | Referencia | Hipótesis (rep. 1) |
|---|---|---|---|---|
| original | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| mimi_k1 | fleurs-01659 | 6.000 | según los expertos la explosión que generó la colisión fue masiva | saludos a los expertos de la ciudad de la comisión de la comisión de la comisión de la com |
| mimi_k2 | fleurs-01566 | 0.375 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | vamos a seguir los países de américa central de abajo con el 80 de los productos que nosot |
| mimi_k4 | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| mimi_k8 | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_6k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_12k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_24k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |

## minds_preserved · `minds-60266095dc3604f481bcb342`

Audio MInDS-14 cuya intención se reconoce correctamente en todas las condiciones (o en el mayor número posible).

- Referencia (dataset_transcription_google_asr_1best): necesito mi tarjeta en extranjero puedo pagar cosas cuando estoy en estados unidos
- Intención de referencia: **abroad**

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 1.308 | abroad | True | necesito mi tarjeta en el extranjero puedo pagar cosas cuando estoy en estados unidos hola sí me voy |
| mimi_k1 | 137.5 | 1.000 | balance | False | gracias por ver el video |
| mimi_k2 | 275.0 | 1.615 | abroad | True | no es de su mitad general de tarjeta puedo parar cosas cuando estoy en estados unidos hola sí me voy |
| mimi_k4 | 550.0 | 1.846 | abroad | True | no yo necesito mi tarjeta de tarjeta puedo pagar cosas cuando estoy en el estado de unión hola sí me |
| mimi_k8 | 1100.0 | 1.615 | abroad | True | nadie esto es mi tarjeta de extranjero puedo pagar cosas cuando estoy en estados unidos hola sí me v |
| opus_6k | 6000.0 | 1.769 | abroad | True | sí yo me traje en el extranjero puedo pagar cosas cuando estoy en el extranjero hola sí me voy a vac |
| opus_12k | 12000.0 | 1.385 | abroad | True | necesito mi tarjeta en extranjero puedo pagar cosas cuando estoy en estado unido hola sí me voy de v |
| opus_24k | 24000.0 | 1.308 | abroad | True | necesito mi tarjeta en el extranjero puedo pagar cosas cuando estoy en estados unidos hola sí me voy |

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

