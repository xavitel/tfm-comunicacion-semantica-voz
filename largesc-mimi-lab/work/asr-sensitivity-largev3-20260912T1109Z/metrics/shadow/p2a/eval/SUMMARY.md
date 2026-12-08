# Fase 2A · Prueba de transmisión adaptativa guiada por éxito semántico (canal limpio) · evaluación sellada (n=70)

Prueba task-oriented: un transmisor MIMI que decide cuántas capas enviar según la confianza del receptor ASR+clasificador en canal limpio. No es un sistema completo de comunicación semántica ni una comparación a igual bitrate de transporte con Opus.

- Política: `p_max_t2=0.2_t4=0.15` (característica `p_max`, umbrales {'2': 0.2, '4': 0.15}, guarda None). Hash de policy.json verificado contra el manifiesto congelado el 2026-09-02T19:00:36Z.

## Políticas comparadas

| Política | Accuracy [Wilson 95 %] | Macro-F1 [IC estrat.] | K medio | % K=2 / 4 / 8 | Bytes medios | Bitrate efectivo medio (bit/s) | Overhead |
|---|---|---|---|---|---|---|---|
| MIMI K=2 fijo | 0.643 [0.526, 0.745] | 0.618 [0.505, 0.707] | 2.00 | 100 / 0 / 0 | 347 | 311 | 9.2 % |
| MIMI K=4 fijo | 0.857 [0.757, 0.921] | 0.854 [0.765, 0.920] | 4.00 | 0 / 100 / 0 | 661 | 587 | 4.8 % |
| MIMI K=8 fijo | 0.986 [0.923, 0.997] | 0.986 [0.953, 1.000] | 8.00 | 0 / 0 / 100 | 1290 | 1140 | 2.5 % |
| Adaptativa K=2→4→8 | 0.971 [0.902, 0.992] | 0.971 [0.923, 1.000] | 3.69 | 41 / 46 / 13 | 626 | 604 | 13.2 % |
| Oracle (diagnóstico) | 0.986 [0.923, 0.997] | 0.986 [0.953, 1.000] | 3.29 | 64 / 21 / 14 | 544 | 539 | 13.2 % |
| Baseline no semántico (misma distribución de K, 2000 permutaciones) | media 0.786 [0.743, 0.843] | — | 3.69 | igual que adaptativa | 662 | — | — |
| Opus CBR 6 kbit/s (Fase 1, referencia) | 0.986 [0.923, 0.997] | — | — | — | — | 6000 (payload) | — |

## Adaptativa frente a K=8 fijo

- Δaccuracy (adaptativa − K8) = -0.014 [-0.043, +0.000] (bootstrap estratificado); McNemar exacto p = 1.000 (solo adaptativa 0, solo K8 1, ambas 68, ninguna 1).
- Reducción de bytes frente a K=8: 51.5 %; reducción de K medio: 53.9 %; reducción de bits brutos de tokens: 56.9 %.
- Distancia al oracle: K medio +0.40, bytes +82, accuracy -0.014; la política usó más K que el oracle en 16 audios y paró por debajo en 2.
- Baseline no semántico: la adaptativa queda en el percentil 100.0 de la distribución de permutaciones (0.0 % de permutaciones igualan o superan su accuracy).

## Confianza y paradas

- Paradas en K=2: 29 correctas / 0 incorrectas; en K=4: 30 / 2; llegan a K=8: 9 / 0.
- Escaladas innecesarias (el oracle acertaba antes): 16; paradas demasiado tempranas (una capa posterior habría acertado): 1; incorrectas incluso en K=8: 1.
- Fallos de alta confianza (parada con confianza ≥ 0.9 e incorrecta): 0 → [].

- K=2: accuracy 0.643, ECE(p_max) 0.414, Brier 0.679, p_max medio aciertos 0.313 / fallos 0.115.
- K=4: accuracy 0.857, ECE(p_max) 0.485, Brier 0.473, p_max medio aciertos 0.42 / fallos 0.125.
- K=8: accuracy 0.986, ECE(p_max) 0.519, Brier 0.343, p_max medio aciertos 0.471 / fallos 0.11.

## Sensibilidad a umbrales vecinos (sin retune; la política no cambia)

| Variante | Regla | Accuracy | K medio | Bitrate efectivo |
|---|---|---|---|---|
| elegida | p_max_t2=0.2_t4=0.15 | 0.971 | 3.69 | 604 |
| t2-0.05 t4-0.05 | sens_t2=0.15_t4=0.10 | 0.857 | 2.94 | 487 |
| t2-0.05 t4+0.00 | sens_t2=0.15_t4=0.15 | 0.943 | 3.34 | 550 |
| t2-0.05 t4+0.05 | sens_t2=0.15_t4=0.20 | 0.957 | 3.51 | 576 |
| t2+0.00 t4-0.05 | sens_t2=0.20_t4=0.10 | 0.886 | 3.29 | 541 |
| t2+0.00 t4+0.05 | sens_t2=0.20_t4=0.20 | 0.986 | 4.09 | 663 |
| t2+0.05 t4-0.05 | sens_t2=0.25_t4=0.10 | 0.886 | 3.49 | 573 |
| t2+0.05 t4+0.00 | sens_t2=0.25_t4=0.15 | 0.971 | 3.94 | 644 |
| t2+0.05 t4+0.05 | sens_t2=0.25_t4=0.20 | 0.986 | 4.40 | 712 |
| guarda avg_logprob≥-0.7 | sens_guard | 0.971 | 3.71 | 609 |

## Objetivos fijados a priori

- Caída de accuracy frente a K=8: 1.4 pp (máximo 3.0 pp) → cumple.
- K medio 3.69 (máximo 6.0) → cumple.
- Mejor que el baseline no semántico medio → sí (por encima del límite superior de su IC: sí).
- **Veredicto: objetivos cumplidos.**

## Figuras

- `fig_frontier_eval.png`
- `fig_k_distribution_confidence.png`
