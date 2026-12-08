# Benchmark de preservación lingüística y semántica en canal limpio (Fase 1) · resumen de la campaña

Evaluación orientada a tarea de cuánta información lingüística y de intención queda disponible en distintos puntos de la representación jerárquica de MIMI, con Opus CBR como control clásico y canal limpio. No constituye por sí sola un sistema completo de comunicación semántica.

- Estado: **complete** · creado 2026-09-02T17:00:51Z
- Audios evaluados: 4 (FLEURS 2, MInDS-14 2); pares audio×condición: 32 (completos con 3 repeticiones: 32)

## Puertas del receptor (calculadas sobre validación, no sobre las muestras selladas)

- Puerta 1 (texto de referencia → clasificador ≥ 0.80): **1.000** → superada
- Puerta 2 (audio original de validación → ASR → clasificador ≥ 0.75): **1.000** → superada

## FLEURS es_419 · WER/CER (n=2)

WER/CER frente a la transcripción humana normalizada de FLEURS; valor por audio = mediana de 3 repeticiones ASR; IC bootstrap remuestreando audios (2000).

| Condición | Tasa nominal | Payload medido | WER medio [IC 95 %] | WER mediana | ΔWER vs original [IC] | CER medio [IC 95 %] | % WER ≥ 1 | ASR idéntico ×3 |
|---|---|---|---|---|---|---|---|---|
| original | — | — | 0.104 [0.000, 0.208] | 0.104 | +0.000 [+0.000, +0.000] | 0.073 [0.000, 0.146] | 0 % | 100 % |
| mimi_k1 | 137.5 bit/s (tokens teóricos) | — | 3.500 [1.000, 6.000] | 3.500 | +3.396 [+0.792, +6.000] | 2.644 [0.943, 4.345] | 100 % | 100 % |
| mimi_k2 | 275.0 bit/s (tokens teóricos) | — | 0.369 [0.364, 0.375] | 0.369 | +0.265 [+0.167, +0.364] | 0.249 [0.182, 0.317] | 0 % | 100 % |
| mimi_k4 | 550.0 bit/s (tokens teóricos) | — | 0.104 [0.000, 0.208] | 0.104 | +0.000 [+0.000, +0.000] | 0.073 [0.000, 0.146] | 0 % | 100 % |
| mimi_k8 | 1100.0 bit/s (tokens teóricos) | — | 0.104 [0.000, 0.208] | 0.104 | +0.000 [+0.000, +0.000] | 0.073 [0.000, 0.146] | 0 % | 100 % |
| opus_6k | 6000 bit/s (CBR solicitado) | 6000 | 0.104 [0.000, 0.208] | 0.104 | +0.000 [+0.000, +0.000] | 0.073 [0.000, 0.146] | 0 % | 100 % |
| opus_12k | 12000 bit/s (CBR solicitado) | 12000 | 0.104 [0.000, 0.208] | 0.104 | +0.000 [+0.000, +0.000] | 0.073 [0.000, 0.146] | 0 % | 100 % |
| opus_24k | 24000 bit/s (CBR solicitado) | 24000 | 0.104 [0.000, 0.208] | 0.104 | +0.000 [+0.000, +0.000] | 0.073 [0.000, 0.146] | 0 % | 100 % |

## MInDS-14 es-ES · intención (n=2)

Accuracy con voto mayoritario de 3 repeticiones ASR (inestable o vacío ⇒ incorrecto); IC bootstrap remuestreando audios (2000), nunca las repeticiones.

- Techo diagnóstico (texto de referencia del dataset → clasificador, muestras selladas): accuracy 1.000, macro-F1 1.000 · azar 0.071

| Condición | Tasa nominal | Accuracy [IC 95 %] | Δacc vs original [IC] | Macro-F1 [IC] | Inestables | Vacías | ASR idéntico ×3 | WER aux. vs texto dataset |
|---|---|---|---|---|---|---|---|---|
| original | — | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.654 |
| mimi_k1 | 137.5 bit/s (tokens teóricos) | 0.000 [0.000, 0.000] | -1.000 [-1.000, -1.000] | 0.000 [0.000, 0.000] | 0 (0 %) | 0 | 100 % | 1.000 |
| mimi_k2 | 275.0 bit/s (tokens teóricos) | 0.500 [0.000, 1.000] | -0.500 [-1.000, +0.000] | 0.500 [0.000, 1.000] | 0 (0 %) | 0 | 100 % | 1.308 |
| mimi_k4 | 550.0 bit/s (tokens teóricos) | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 1.102 |
| mimi_k8 | 1100.0 bit/s (tokens teóricos) | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.879 |
| opus_6k | 6000 bit/s (CBR solicitado) | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.920 |
| opus_12k | 12000 bit/s (CBR solicitado) | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.692 |
| opus_24k | 24000 bit/s (CBR solicitado) | 1.000 [1.000, 1.000] | +0.000 [+0.000, +0.000] | 1.000 [1.000, 1.000] | 0 (0 %) | 0 | 100 % | 0.654 |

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


Bootstrap: {"n_boot": 500, "seed": 20260902, "unit": "audio original (no las repeticiones ASR)"}

