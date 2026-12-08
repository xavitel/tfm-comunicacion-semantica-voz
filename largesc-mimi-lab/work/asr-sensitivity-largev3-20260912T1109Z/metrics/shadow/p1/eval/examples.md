# Ejemplos representativos y fallos claros

## fleurs_representative · `fleurs-01521`

Audio FLEURS cuyo WER en MIMI K=8 es el más cercano a la mediana: escuchar cómo cambia la inteligibilidad de K=1 a K=8 y frente a Opus.

- Referencia (human_transcription): el satélite en el espacio recibe la llamada y luego la refleja de vuelta casi de forma instantánea

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.000 | — | — | el satélite en el espacio recibe la llamada y luego la refleja de vuelta casi de forma instantánea |
| mimi_k1 | 137.5 | 0.944 | — | — | gracias por ver el video |
| mimi_k2 | 275.0 | 0.333 | — | — | incertidumbre en el espacio recibe la llamada y luego la refleja de cuenta casi por no entenderla |
| mimi_k4 | 550.0 | 0.056 | — | — | el satélite en el espacio recibe la llamada y luego la refleja de vuelta casi en forma instantánea |
| mimi_k8 | 1100.0 | 0.000 | — | — | el satélite en el espacio recibe la llamada y luego la refleja de vuelta casi de forma instantánea |
| opus_6k | 6000.0 | 0.056 | — | — | el satélite en el espacio recibe la llamada i luego la refleja de vuelta casi de forma instantánea |
| opus_12k | 12000.0 | 0.000 | — | — | el satélite en el espacio recibe la llamada y luego la refleja de vuelta casi de forma instantánea |
| opus_24k | 24000.0 | 0.000 | — | — | el satélite en el espacio recibe la llamada y luego la refleja de vuelta casi de forma instantánea |

## clearly_degraded · `fleurs-01520`

Audio FLEURS con el WER más alto en MIMI K=1: caso claramente degradado.

- Referencia (human_transcription): desde 2008 entre los 1400 encuestados en forma previa a las elecciones federales de 2010 hubo un crecimiento del 8 de quienes se oponen a que australia se convierta en república

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.065 | — | — | desde 2008 entre los 1 400 encuestados en forma previa a las elecciones federales de 2010 hubo un cr |
| mimi_k1 | 137.5 | 1.000 | — | — | gracias por ver el video |
| mimi_k2 | 275.0 | 0.129 | — | — | desde 2008 entre los 1 405 estados en forma previa a las elecciones federales de 2018 hubo un crecim |
| mimi_k4 | 550.0 | 0.065 | — | — | desde 2008 entre los 1 400 encuestados en forma previa a las elecciones federales de 2010 hubo un cr |
| mimi_k8 | 1100.0 | 0.065 | — | — | desde 2008 entre los 1 400 encuestados en forma previa a las elecciones federales de 2010 hubo un cr |
| opus_6k | 6000.0 | 0.065 | — | — | desde 2008 entre los 1 400 encuestados en forma previa a las elecciones federales de 2010 hubo un cr |
| opus_12k | 12000.0 | 0.065 | — | — | desde 2008 entre los 1 400 encuestados en forma previa a las elecciones federales de 2010 hubo un cr |
| opus_24k | 24000.0 | 0.065 | — | — | desde 2008 entre los 1 400 encuestados en forma previa a las elecciones federales de 2010 hubo un cr |

## Peor WER por condición (FLEURS)

| Condición | Audio | WER (mediana) | Referencia | Hipótesis (rep. 1) |
|---|---|---|---|---|
| original | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| mimi_k1 | fleurs-01520 | 1.000 | desde 2008 entre los 1400 encuestados en forma previa a las elecciones federales de 2010 h | gracias por ver el video |
| mimi_k2 | fleurs-01651 | 0.737 | combinar viaje y aprendizaje se ha vuelto una opción muy popular entre aquellos que planea | comunicación y aprendizaje seguro es una opción muy popular en la que se comprende más o m |
| mimi_k4 | fleurs-01556 | 0.385 | incluido en el libro guinness de los récords mundiales su milésimo sello fue el formidable | incluida en el libro witness de los récords mundiales su muy lindísimo sello fue el formid |
| mimi_k8 | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_6k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_12k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |
| opus_24k | fleurs-01566 | 0.208 | aun así los países de américa central gravaron con aranceles el ochenta por ciento de los  | aún así los países de américa central grabaron con aranceles el 80 de los productos que no |

## minds_preserved · `minds-60265d3bcfa37e1cf217af39`

Audio MInDS-14 cuya intención se reconoce correctamente en todas las condiciones (o en el mayor número posible).

- Referencia (dataset_transcription_google_asr_1best): buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor
- Intención de referencia: **balance**

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.000 | balance | True | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| mimi_k1 | 137.5 | 0.929 | balance | True | gracias por ver el video |
| mimi_k2 | 275.0 | 0.357 | balance | True | a ver me gustaría saber cuál es el nombre de mi cuenta para venir por favor |
| mimi_k4 | 550.0 | 0.143 | balance | True | me gustaría saber cuál es el saldo de mi cuenta por favor |
| mimi_k8 | 1100.0 | 0.143 | balance | True | qué haces me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_6k | 6000.0 | 0.071 | balance | True | hola me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_12k | 12000.0 | 0.000 | balance | True | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |
| opus_24k | 24000.0 | 0.000 | balance | True | buenas me gustaría saber cuál es el saldo de mi cuenta corriente por favor |

## minds_intent_changes · `minds-60265d7cc7abb7f832138131`

Audio MInDS-14 cuya intención se reconoce en original y K=8 pero cambia en códecs más agresivos.

- Referencia (dataset_transcription_google_asr_1best): hola buenas tardes mira me gustaría depositar dinero en mi cuenta de banco
- Intención de referencia: **cash_deposit**

| Condición | Tasa nominal (bit/s) | WER | Intención predicha | Correcta | Hipótesis (rep. 1) |
|---|---|---|---|---|---|
| original | — | 0.077 | cash_deposit | True | hola buenas tardes miren me gustaría depositar dinero en mi cuenta de banco |
| mimi_k1 | 137.5 | 1.000 | balance | False | gracias por ver el video |
| mimi_k2 | 275.0 | 0.846 | joint_account | False | ahora una cita de cipriano esta cita de cipriano ni cuenta de algo |
| mimi_k4 | 550.0 | 0.077 | cash_deposit | True | hola buenas tardes me gustaría depositar dinero en mi cuenta de banco |
| mimi_k8 | 1100.0 | 0.077 | cash_deposit | True | hola buenas tardes me gustaría depositar dinero en mi cuenta de banco |
| opus_6k | 6000.0 | 0.077 | cash_deposit | True | hola buenas tardes mire me gustaría depositar dinero en mi cuenta de banco |
| opus_12k | 12000.0 | 0.077 | cash_deposit | True | hola buenas tardes miren me gustaría depositar dinero en mi cuenta de banco |
| opus_24k | 24000.0 | 0.077 | cash_deposit | True | hola buenas tardes mire me gustaría depositar dinero en mi cuenta de banco |

