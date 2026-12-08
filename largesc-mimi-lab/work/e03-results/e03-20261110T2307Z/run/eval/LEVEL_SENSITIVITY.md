# E03 · Anexo 01 · Sensibilidad al nivel original del inglés (e03-fleurs-enus-test-v1-amendment-01)

Subconjunto: frases cuya grabación inglesa tenía una RMS original ≥ -32.9 dBFS (84 de 347 audios ingleses). Bootstrap por frase, 2000 réplicas; sin Holm ni veredicto.

## whisper

| Contraste | Δ WER es − en (subconjunto) | IC 95 % | n | Δ WER (todas) | Δ CER es − en (subconjunto) | IC 95 % | n |
|---|---|---|---|---|---|---|---|
| L1 | -0.0090 | [-0.0244, +0.0050] | 84 | -0.0146 | -0.0116 | [-0.0217, -0.0026] | 84 |
| L2@iid10 | +0.0374 | [-0.0680, +0.1452] | 84 | -0.0086 | +0.0270 | [-0.0056, +0.0624] | 84 |
| L2@ge10 | -0.0467 | [-0.1570, +0.0394] | 84 | -0.0909 | +0.0572 | [-0.0141, +0.1420] | 84 |
| L3@iid10 | +0.0126 | [-0.0284, +0.0447] | 84 | -0.0330 | +0.0413 | [+0.0024, +0.0956] | 84 |
| L3@ge10 | -0.1680 | [-0.3616, -0.0333] | 84 | -0.0843 | -0.1198 | [-0.2202, -0.0387] | 84 |

## w2v

| Contraste | Δ WER es − en (subconjunto) | IC 95 % | n | Δ WER (todas) | Δ CER es − en (subconjunto) | IC 95 % | n |
|---|---|---|---|---|---|---|---|
| L1 | +0.0031 | [-0.0264, +0.0334] | 84 | -0.0075 | -0.0120 | [-0.0244, +0.0006] | 84 |
| L2@iid10 | +0.0616 | [+0.0298, +0.0923] | 84 | +0.0473 | +0.0107 | [-0.0069, +0.0277] | 84 |
| L2@ge10 | +0.0512 | [+0.0241, +0.0783] | 84 | +0.0433 | +0.0064 | [-0.0101, +0.0233] | 84 |
| L3@iid10 | +0.0166 | [-0.0050, +0.0373] | 84 | +0.0139 | -0.0016 | [-0.0145, +0.0113] | 84 |
| L3@ge10 | -0.0052 | [-0.0182, +0.0084] | 84 | -0.0022 | -0.0054 | [-0.0137, +0.0033] | 84 |

Lectura: sensibilidad descriptiva del anexo 01: familia primaria del análisis B en las frases cuya grabación inglesa ya estaba en el rango de nivel del español antes de la ganancia; sin Holm ni veredicto; no sustituye al análisis principal.
