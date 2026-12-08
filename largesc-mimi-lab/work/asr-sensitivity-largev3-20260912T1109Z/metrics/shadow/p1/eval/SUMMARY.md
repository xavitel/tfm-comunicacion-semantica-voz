# Benchmark de preservación lingüística y semántica en canal limpio (Fase 1) · resumen de la campaña

Evaluación orientada a tarea de cuánta información lingüística y de intención queda disponible en distintos puntos de la representación jerárquica de MIMI, con Opus CBR como control clásico y canal limpio. No constituye por sí sola un sistema completo de comunicación semántica.

- Estado: **complete** · creado 2026-09-12T15:00:15Z
- Audios evaluados: 100 (FLEURS 30, MInDS-14 70); pares audio×condición: 800 (completos con 3 repeticiones: 800)

## Puertas del receptor (calculadas sobre validación, no sobre las muestras selladas)

- Puerta 1 (texto de referencia → clasificador ≥ 0.80): **0.988** → superada
- Puerta 2 (audio original de validación → ASR → clasificador ≥ 0.75): **0.988** → superada

## FLEURS es_419 · WER/CER (n=30)

WER/CER frente a la transcripción humana normalizada de FLEURS; valor por audio = mediana de 3 repeticiones ASR; IC bootstrap remuestreando audios (2000).

| Condición | Tasa nominal | Payload medido | WER medio [IC 95 %] | WER mediana | WER acotado a 1, medio [IC] | ΔWER vs original [IC] | CER medio [IC 95 %] | % WER ≥ 1 | ASR idéntico ×3 |
|---|---|---|---|---|---|---|---|---|---|
| original | — | — | 0.033 [0.012, 0.057] | 0.000 | 0.033 [0.012, 0.057] | +0.000 [+0.000, +0.000] | 0.015 [0.003, 0.030] | 0 % | 100 % |
| mimi_k1 | 137.5 bit/s (tokens teóricos) | — | 0.945 [0.902, 0.978] | 1.000 | 0.945 [0.902, 0.978] | +0.912 [+0.862, +0.952] | 0.802 [0.740, 0.851] | 53 % | 100 % |
| mimi_k2 | 275.0 bit/s (tokens teóricos) | — | 0.264 [0.203, 0.329] | 0.237 | 0.264 [0.203, 0.329] | +0.231 [+0.172, +0.297] | 0.138 [0.100, 0.178] | 0 % | 100 % |
| mimi_k4 | 550.0 bit/s (tokens teóricos) | — | 0.102 [0.061, 0.144] | 0.059 | 0.102 [0.061, 0.144] | +0.069 [+0.037, +0.105] | 0.052 [0.029, 0.075] | 0 % | 100 % |
| mimi_k8 | 1100.0 bit/s (tokens teóricos) | — | 0.048 [0.026, 0.073] | 0.000 | 0.048 [0.026, 0.073] | +0.016 [+0.006, +0.027] | 0.025 [0.012, 0.040] | 0 % | 100 % |
| opus_6k | 6000 bit/s (CBR solicitado) | 6000 | 0.047 [0.026, 0.071] | 0.000 | 0.047 [0.026, 0.071] | +0.014 [+0.005, +0.025] | 0.020 [0.008, 0.034] | 0 % | 100 % |
| opus_12k | 12000 bit/s (CBR solicitado) | 12000 | 0.033 [0.012, 0.057] | 0.000 | 0.033 [0.012, 0.057] | +0.000 [+0.000, +0.000] | 0.014 [0.003, 0.030] | 0 % | 100 % |
| opus_24k | 24000 bit/s (CBR solicitado) | 24000 | 0.033 [0.012, 0.057] | 0.000 | 0.033 [0.012, 0.057] | +0.000 [+0.000, +0.000] | 0.014 [0.003, 0.030] | 0 % | 100 % |

## MInDS-14 es-ES · intención (n=70)

Accuracy con voto mayoritario de 3 repeticiones ASR (inestable o vacío ⇒ incorrecto); IC bootstrap remuestreando audios (2000), nunca las repeticiones.

- Techo diagnóstico (texto de referencia del dataset → clasificador, muestras selladas): accuracy 0.986, macro-F1 0.986 · azar 0.071

| Condición | Tasa nominal | Accuracy [IC 95 %] | Δacc vs original [IC] | Macro-F1 [IC] | Inestables | Vacías | ASR idéntico ×3 | WER aux. vs texto dataset |
|---|---|---|---|---|---|---|---|---|
| original | — | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.393 |
| mimi_k1 | 137.5 bit/s (tokens teóricos) | 0.157 [0.086, 0.243] | -0.843 [-0.914, -0.757] | 0.144 [0.060, 0.208] | 0 (0 %) | 0 | 100 % | 1.032 |
| mimi_k2 | 275.0 bit/s (tokens teóricos) | 0.643 [0.529, 0.757] | -0.357 [-0.471, -0.243] | 0.618 [0.473, 0.708] | 0 (0 %) | 0 | 100 % | 1.063 |
| mimi_k4 | 550.0 bit/s (tokens teóricos) | 0.857 [0.771, 0.943] | -0.143 [-0.229, -0.057] | 0.854 [0.738, 0.925] | 0 (0 %) | 0 | 100 % | 0.654 |
| mimi_k8 | 1100.0 bit/s (tokens teóricos) | 0.986 [0.957, 1.000] | -0.014 [-0.043, +0.000] | 0.986 [0.943, 1.000] | 0 (0 %) | 0 | 100 % | 0.443 |
| opus_6k | 6000 bit/s (CBR solicitado) | 0.986 [0.957, 1.000] | -0.014 [-0.043, +0.000] | 0.986 [0.944, 1.000] | 0 (0 %) | 0 | 100 % | 0.392 |
| opus_12k | 12000 bit/s (CBR solicitado) | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.397 |
| opus_24k | 24000 bit/s (CBR solicitado) | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.396 |

## Tasas: tokens teóricos frente a payload medido

| Condición | Familia | Tasa nominal (bit/s) | Tipo de tasa | Payload medido (bit/s) | Comparable como bitrate de transporte |
|---|---|---|---|---|---|
| original | reference | — | — | — | no |
| mimi_k1 | mimi | 137.5 | tasa teórica bruta de tokens MIMI (12,5 Hz × 11 bit × K); no es bitrate efectivo de transmisión | — | no |
| mimi_k2 | mimi | 275.0 | tasa teórica bruta de tokens MIMI (12,5 Hz × 11 bit × K); no es bitrate efectivo de transmisión | — | no |
| mimi_k4 | mimi | 550.0 | tasa teórica bruta de tokens MIMI (12,5 Hz × 11 bit × K); no es bitrate efectivo de transmisión | — | no |
| mimi_k8 | mimi | 1100.0 | tasa teórica bruta de tokens MIMI (12,5 Hz × 11 bit × K); no es bitrate efectivo de transmisión | — | no |
| opus_6k | opus | 6000.0 | bitrate CBR solicitado a libopus (payload; sin cabeceras RTP/UDP/IP) | 6000 | sí |
| opus_12k | opus | 12000.0 | bitrate CBR solicitado a libopus (payload; sin cabeceras RTP/UDP/IP) | 12000 | sí |
| opus_24k | opus | 24000.0 | bitrate CBR solicitado a libopus (payload; sin cabeceras RTP/UDP/IP) | 24000 | sí |

## Figuras

- `eval/fig_rate_wer.png`
- `eval/fig_rate_cer.png`
- `eval/fig_wer_distribution.png`
- `eval/fig_rate_intent.png`
- `eval/fig_confusions_minds14.png`

Bootstrap: {"n_boot": 2000, "seed": 20260902, "unit": "audio original (no las repeticiones ASR)"}

