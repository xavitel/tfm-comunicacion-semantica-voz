# Fase 2A · Prueba de transmisión adaptativa guiada por éxito semántico (canal limpio) · evaluación sellada (n=70)

Prueba task-oriented: un transmisor MIMI que decide cuántas capas enviar según la confianza del receptor ASR+clasificador en canal limpio. No es un sistema completo de comunicación semántica ni una comparación a igual bitrate de transporte con Opus.

- Política: `p_max_t2=0.2_t4=0.15` (característica `p_max`, umbrales {'2': 0.2, '4': 0.15}, guarda None). Hash de policy.json verificado contra el manifiesto congelado el 2026-09-02T19:00:36Z.

## Políticas comparadas

| Política | Accuracy [Wilson 95 %] | Macro-F1 [IC estrat.] | K medio | % K=2 / 4 / 8 | Bytes medios | Bitrate efectivo medio (bit/s) | Overhead |
|---|---|---|---|---|---|---|---|
| MIMI K=2 fijo | 0.600 [0.483, 0.707] | 0.586 [0.485, 0.673] | 2.00 | 100 / 0 / 0 | 347 | 311 | 9.2 % |
| MIMI K=4 fijo | 0.814 [0.708, 0.888] | 0.817 [0.719, 0.893] | 4.00 | 0 / 100 / 0 | 661 | 587 | 4.8 % |
| MIMI K=8 fijo | 0.971 [0.902, 0.992] | 0.970 [0.932, 1.000] | 8.00 | 0 / 0 / 100 | 1290 | 1140 | 2.5 % |
| Adaptativa K=2→4→8 | 0.971 [0.902, 0.992] | 0.970 [0.932, 1.000] | 4.17 | 31 / 49 / 20 | 694 | 680 | 13.0 % |
| Oracle (diagnóstico) | 0.971 [0.902, 0.992] | 0.970 [0.932, 1.000] | 3.43 | 60 / 24 / 16 | 574 | 560 | 13.0 % |
| Baseline no semántico (misma distribución de K, 2000 permutaciones) | media 0.779 [0.714, 0.843] | — | 4.17 | igual que adaptativa | 747 | — | — |
| Opus CBR 6 kbit/s (Fase 1, referencia) | 0.971 [0.902, 0.992] | — | — | — | — | 6000 (payload) | — |

## Adaptativa frente a K=8 fijo

- Δaccuracy (adaptativa − K8) = +0.000 [+0.000, +0.000] (bootstrap estratificado); McNemar exacto p = 1.000 (solo adaptativa 0, solo K8 0, ambas 68, ninguna 2).
- Reducción de bytes frente a K=8: 46.2 %; reducción de K medio: 47.9 %; reducción de bits brutos de tokens: 52.1 %.
- Distancia al oracle: K medio +0.74, bytes +120, accuracy +0.000; la política usó más K que el oracle en 22 audios y paró por debajo en 0.
- Baseline no semántico: la adaptativa queda en el percentil 100.0 de la distribución de permutaciones (0.0 % de permutaciones igualan o superan su accuracy).

## Confianza y paradas

- Paradas en K=2: 22 correctas / 0 incorrectas; en K=4: 34 / 0; llegan a K=8: 12 / 2.
- Escaladas innecesarias (el oracle acertaba antes): 22; paradas demasiado tempranas (una capa posterior habría acertado): 0; incorrectas incluso en K=8: 2.
- Fallos de alta confianza (parada con confianza ≥ 0.9 e incorrecta): 0 → [].

- K=2: accuracy 0.600, ECE(p_max) 0.385, Brier 0.728, p_max medio aciertos 0.278 / fallos 0.12.
- K=4: accuracy 0.814, ECE(p_max) 0.472, Brier 0.516, p_max medio aciertos 0.401 / fallos 0.115.
- K=8: accuracy 0.971, ECE(p_max) 0.519, Brier 0.363, p_max medio aciertos 0.465 / fallos 0.103.

## Sensibilidad a umbrales vecinos (sin retune; la política no cambia)

| Variante | Regla | Accuracy | K medio | Bitrate efectivo |
|---|---|---|---|---|
| elegida | p_max_t2=0.2_t4=0.15 | 0.971 | 4.17 | 680 |
| t2-0.05 t4-0.05 | sens_t2=0.15_t4=0.10 | 0.800 | 3.09 | 511 |
| t2-0.05 t4+0.00 | sens_t2=0.15_t4=0.15 | 0.900 | 3.71 | 609 |
| t2-0.05 t4+0.05 | sens_t2=0.15_t4=0.20 | 0.900 | 3.94 | 643 |
| t2+0.00 t4-0.05 | sens_t2=0.20_t4=0.10 | 0.857 | 3.49 | 573 |
| t2+0.00 t4+0.05 | sens_t2=0.20_t4=0.20 | 0.971 | 4.63 | 748 |
| t2+0.05 t4-0.05 | sens_t2=0.25_t4=0.10 | 0.857 | 3.57 | 587 |
| t2+0.05 t4+0.00 | sens_t2=0.25_t4=0.15 | 0.971 | 4.26 | 694 |
| t2+0.05 t4+0.05 | sens_t2=0.25_t4=0.20 | 0.971 | 4.71 | 761 |
| guarda avg_logprob≥-0.7 | sens_guard | 0.971 | 4.34 | 706 |

## Objetivos fijados a priori

- Caída de accuracy frente a K=8: 0.0 pp (máximo 3.0 pp) → cumple.
- K medio 4.17 (máximo 6.0) → cumple.
- Mejor que el baseline no semántico medio → sí (por encima del límite superior de su IC: sí).
- **Veredicto: objetivos cumplidos.**

## Figuras

- `fig_frontier_eval.png`
- `fig_k_distribution_confidence.png`
