# Galería pública · Fase 2A (MInDS-14, CC BY 4.0)

Prueba task-oriented: un transmisor MIMI que decide cuántas capas enviar según la confianza del receptor ASR+clasificador en canal limpio. No es un sistema completo de comunicación semántica ni una comparación a igual bitrate de transporte con Opus.

Cada carpeta contiene el mismo audio en `original`, `mimi_k2`, `mimi_k4`, `mimi_k8` y `opus_6k` (WAV reutilizados de la Fase 1). Se indica la decisión de la política por etapa.

## 01_parada_k2_correcta · `minds-60265d40c7abb7f83213812a` · intención de referencia **address**

Decisión: K final = 2 (p_max>=0.2); predicción `address` → correcta. Bytes transmitidos 169 (386 bit/s efectivos).

| Etapa | p_max | Predicción | Correcta | Hipótesis ASR (rep. 1) | Archivo |
|---|---|---|---|---|---|
| K=2 | 0.752 | address | True | su letitud de cambiada dirección | `01_parada_k2_correcta/minds-60265d40c7abb7f83213812a__mimi_k2.wav` |
| K=4 | 0.545 | address | True | solicitud de cambio en la dirección | `01_parada_k2_correcta/minds-60265d40c7abb7f83213812a__mimi_k4.wav` |
| K=8 | 0.547 | address | True | solicitud de cambio de dirección | `01_parada_k2_correcta/minds-60265d40c7abb7f83213812a__mimi_k8.wav` |
| original | — | — | — | — | `01_parada_k2_correcta/minds-60265d40c7abb7f83213812a__original.wav` |
| opus_6k | — | — | — | — | `01_parada_k2_correcta/minds-60265d40c7abb7f83213812a__opus_6k.wav` |

## 02_parada_k4_correcta · `minds-60266537dc3604f481bcb4dc` · intención de referencia **latest_transactions**

Decisión: K final = 4 (p_max>=0.15); predicción `latest_transactions` → correcta. Bytes transmitidos 658 (649 bit/s efectivos).

| Etapa | p_max | Predicción | Correcta | Hipótesis ASR (rep. 1) | Archivo |
|---|---|---|---|---|---|
| K=2 | 0.105 | latest_transactions | True | ahora me parece que hay un pavo que no se acuerda | `02_parada_k4_correcta/minds-60266537dc3604f481bcb4dc__mimi_k2.wav` |
| K=4 | 0.694 | latest_transactions | True | hola me pedí mostrar mis últimas transacciones es que hay un pago que no sé cuál es | `02_parada_k4_correcta/minds-60266537dc3604f481bcb4dc__mimi_k4.wav` |
| K=8 | 0.689 | latest_transactions | True | hola me podría mostrar mis últimas transacciones es que hay un pago que no sé cuál es | `02_parada_k4_correcta/minds-60266537dc3604f481bcb4dc__mimi_k8.wav` |
| original | — | — | — | — | `02_parada_k4_correcta/minds-60266537dc3604f481bcb4dc__original.wav` |
| opus_6k | — | — | — | — | `02_parada_k4_correcta/minds-60266537dc3604f481bcb4dc__opus_6k.wav` |

## 03_llega_k8 · `minds-60266693c7abb7f8321384df` · intención de referencia **pay_bill**

Decisión: K final = 8 (final_stage); predicción `pay_bill` → correcta. Bytes transmitidos 883 (1335 bit/s efectivos).

| Etapa | p_max | Predicción | Correcta | Hipótesis ASR (rep. 1) | Archivo |
|---|---|---|---|---|---|
| K=2 | 0.121 | freeze | False | gracias | `03_llega_k8/minds-60266693c7abb7f8321384df__mimi_k2.wav` |
| K=4 | 0.121 | freeze | False | gracias | `03_llega_k8/minds-60266693c7abb7f8321384df__mimi_k4.wav` |
| K=8 | 0.806 | pay_bill | True | tengo que pagar la factura del gas | `03_llega_k8/minds-60266693c7abb7f8321384df__mimi_k8.wav` |
| original | — | — | — | — | `03_llega_k8/minds-60266693c7abb7f8321384df__original.wav` |
| opus_6k | — | — | — | — | `03_llega_k8/minds-60266693c7abb7f8321384df__opus_6k.wav` |

## 04_fallo_residual_en_k8_sin_fallos_de_alta_confianza · `minds-602663cfdc3604f481bcb3c8` · intención de referencia **pay_bill**

Decisión: K final = 8 (final_stage); predicción `freeze` → INCORRECTA. Bytes transmitidos 783 (1359 bit/s efectivos).

| Etapa | p_max | Predicción | Correcta | Hipótesis ASR (rep. 1) | Archivo |
|---|---|---|---|---|---|
| K=2 | 0.110 | high_value_payment | False | un día de maravilloso | `04_fallo_residual_en_k8_sin_fallos_de_alta_confianza/minds-602663cfdc3604f481bcb3c8__mimi_k2.wav` |
| K=4 | 0.138 | high_value_payment | False | buen día de más para realizar el paulo | `04_fallo_residual_en_k8_sin_fallos_de_alta_confianza/minds-602663cfdc3604f481bcb3c8__mimi_k4.wav` |
| K=8 | 0.111 | freeze | False | buenos días ya no vamos a regresar por favor | `04_fallo_residual_en_k8_sin_fallos_de_alta_confianza/minds-602663cfdc3604f481bcb3c8__mimi_k8.wav` |
| original | — | — | — | — | `04_fallo_residual_en_k8_sin_fallos_de_alta_confianza/minds-602663cfdc3604f481bcb3c8__original.wav` |
| opus_6k | — | — | — | — | `04_fallo_residual_en_k8_sin_fallos_de_alta_confianza/minds-602663cfdc3604f481bcb3c8__opus_6k.wav` |

## 05_comparacion_baseline_fijo_k2 · `minds-602666e1dc3604f481bcb5a4` · intención de referencia **pay_bill**

Decisión: K final = 4 (p_max>=0.15); predicción `pay_bill` → correcta. Bytes transmitidos 768 (632 bit/s efectivos).

| Etapa | p_max | Predicción | Correcta | Hipótesis ASR (rep. 1) | Archivo |
|---|---|---|---|---|---|
| K=2 | 0.177 | card_issues | False | hola bueno gracias juan por favor se puede pedir pagar y me gustaría realizar el pago cómo | `05_comparacion_baseline_fijo_k2/minds-602666e1dc3604f481bcb5a4__mimi_k2.wav` |
| K=4 | 0.461 | pay_bill | True | hola buenos días tengo una factura pendiente de pagar y me gustaría realizar el pago cómo  | `05_comparacion_baseline_fijo_k2/minds-602666e1dc3604f481bcb5a4__mimi_k4.wav` |
| K=8 | 0.412 | pay_bill | True | hola buenos días tengo una factura pendiente de pagar y me gustaría realizar el pago cómo  | `05_comparacion_baseline_fijo_k2/minds-602666e1dc3604f481bcb5a4__mimi_k8.wav` |
| original | — | — | — | — | `05_comparacion_baseline_fijo_k2/minds-602666e1dc3604f481bcb5a4__original.wav` |
| opus_6k | — | — | — | — | `05_comparacion_baseline_fijo_k2/minds-602666e1dc3604f481bcb5a4__opus_6k.wav` |

