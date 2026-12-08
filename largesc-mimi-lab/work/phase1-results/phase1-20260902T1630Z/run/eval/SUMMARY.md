# Benchmark de preservación lingüística y semántica en canal limpio (Fase 1) · resumen de la campaña

Evaluación orientada a tarea de cuánta información lingüística y de intención queda disponible en distintos puntos de la representación jerárquica de MIMI, con Opus CBR como control clásico y canal limpio. No constituye por sí sola un sistema completo de comunicación semántica.

- Estado: **complete** · creado 2026-09-02T17:28:30Z
- Audios evaluados: 100 (FLEURS 30, MInDS-14 70); pares audio×condición: 800 (completos con 3 repeticiones: 800)

## Puertas del receptor (calculadas sobre validación, no sobre las muestras selladas)

- Puerta 1 (texto de referencia → clasificador ≥ 0.80): **0.988** → superada
- Puerta 2 (audio original de validación → ASR → clasificador ≥ 0.75): **1.000** → superada

## FLEURS es_419 · WER/CER (n=30)

WER/CER frente a la transcripción humana normalizada de FLEURS; valor por audio = mediana de 3 repeticiones ASR; IC bootstrap remuestreando audios (2000).

| Condición | Tasa nominal | Payload medido | WER medio [IC 95 %] | WER mediana | WER acotado a 1, medio [IC] | ΔWER vs original [IC] | CER medio [IC 95 %] | % WER ≥ 1 | ASR idéntico ×3 |
|---|---|---|---|---|---|---|---|---|---|
| original | — | — | 0.031 [0.011, 0.053] | 0.000 | 0.031 [0.011, 0.053] | +0.000 [+0.000, +0.000] | 0.014 [0.003, 0.028] | 0 % | 100 % |
| mimi_k1 | 137.5 bit/s (tokens teóricos) | — | 1.731 [0.967, 2.844] | 1.000 | 0.927 [0.861, 0.979] | +1.701 [+0.932, +2.820] | 1.194 [0.781, 1.776] | 67 % | 100 % |
| mimi_k2 | 275.0 bit/s (tokens teóricos) | — | 0.400 [0.319, 0.484] | 0.375 | 0.400 [0.319, 0.484] | +0.369 [+0.285, +0.455] | 0.234 [0.160, 0.321] | 7 % | 100 % |
| mimi_k4 | 550.0 bit/s (tokens teóricos) | — | 0.127 [0.088, 0.168] | 0.111 | 0.127 [0.088, 0.168] | +0.096 [+0.065, +0.131] | 0.058 [0.038, 0.079] | 0 % | 100 % |
| mimi_k8 | 1100.0 bit/s (tokens teóricos) | — | 0.053 [0.030, 0.077] | 0.030 | 0.053 [0.030, 0.077] | +0.022 [+0.010, +0.037] | 0.024 [0.011, 0.038] | 0 % | 100 % |
| opus_6k | 6000 bit/s (CBR solicitado) | 6000 | 0.054 [0.033, 0.075] | 0.036 | 0.054 [0.033, 0.075] | +0.023 [+0.011, +0.038] | 0.023 [0.011, 0.037] | 0 % | 100 % |
| opus_12k | 12000 bit/s (CBR solicitado) | 12000 | 0.032 [0.012, 0.054] | 0.000 | 0.032 [0.012, 0.054] | +0.002 [-0.003, +0.008] | 0.015 [0.004, 0.030] | 0 % | 100 % |
| opus_24k | 24000 bit/s (CBR solicitado) | 24000 | 0.034 [0.014, 0.056] | 0.000 | 0.034 [0.014, 0.056] | +0.004 [+0.000, +0.010] | 0.017 [0.005, 0.031] | 0 % | 100 % |

## MInDS-14 es-ES · intención (n=70)

Accuracy con voto mayoritario de 3 repeticiones ASR (inestable o vacío ⇒ incorrecto); IC bootstrap remuestreando audios (2000), nunca las repeticiones.

- Techo diagnóstico (texto de referencia del dataset → clasificador, muestras selladas): accuracy 0.986, macro-F1 0.986 · azar 0.071

| Condición | Tasa nominal | Accuracy [IC 95 %] | Δacc vs original [IC] | Macro-F1 [IC] | Inestables | Vacías | ASR idéntico ×3 | WER aux. vs texto dataset |
|---|---|---|---|---|---|---|---|---|
| original | — | 0.986 [0.957, 1.000] | +0.000 [+0.000, +0.000] | 0.986 [0.943, 1.000] | 0 (0 %) | 0 | 100 % | 0.393 |
| mimi_k1 | 137.5 bit/s (tokens teóricos) | 0.186 [0.100, 0.271] | -0.800 [-0.886, -0.700] | 0.177 [0.088, 0.241] | 0 (0 %) | 0 | 100 % | 1.410 |
| mimi_k2 | 275.0 bit/s (tokens teóricos) | 0.600 [0.486, 0.714] | -0.386 [-0.500, -0.271] | 0.586 [0.450, 0.672] | 0 (0 %) | 0 | 100 % | 1.025 |
| mimi_k4 | 550.0 bit/s (tokens teóricos) | 0.814 [0.714, 0.900] | -0.171 [-0.271, -0.086] | 0.817 [0.691, 0.900] | 0 (0 %) | 0 | 100 % | 0.867 |
| mimi_k8 | 1100.0 bit/s (tokens teóricos) | 0.971 [0.929, 1.000] | -0.014 [-0.043, +0.000] | 0.970 [0.914, 1.000] | 0 (0 %) | 0 | 100 % | 0.471 |
| opus_6k | 6000 bit/s (CBR solicitado) | 0.971 [0.929, 1.000] | -0.014 [-0.043, +0.000] | 0.971 [0.912, 1.000] | 0 (0 %) | 0 | 100 % | 0.433 |
| opus_12k | 12000 bit/s (CBR solicitado) | 0.986 [0.957, 1.000] | +0.000 [+0.000, +0.000] | 0.986 [0.943, 1.000] | 0 (0 %) | 0 | 100 % | 0.403 |
| opus_24k | 24000 bit/s (CBR solicitado) | 0.986 [0.957, 1.000] | +0.000 [+0.000, +0.000] | 0.986 [0.943, 1.000] | 0 (0 %) | 0 | 100 % | 0.394 |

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

## Galería auditiva

Índice: `gallery/GALLERY.md`


Bootstrap: {"n_boot": 2000, "seed": 20260902, "unit": "audio original (no las repeticiones ASR)"}

