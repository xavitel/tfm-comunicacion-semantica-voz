# Apéndice estadístico de la Fase 1 (recalculado desde los CSV)

- Generado: 2026-09-02T18:47:41Z · fuente: `C:\Users\Javier Espejo\Downloads\VoiceExp\largesc-mimi-lab\work\phase1-results\phase1-20260902T1630Z\run` · bootstrap 2000 remuestreos, semilla 20260902.
- Este apéndice complementa, sin modificarlo, `phase1-clean-semantic-benchmark.md`. Hashes de las entradas en el JSON adjunto.

## 1. Proporciones con intervalos no degenerados

| Proporción | k/n | Wilson 95 % | Clopper-Pearson 95 % | Bootstrap de Fase 1 |
|---|---|---|---|---|
| gate1_reference_text_to_classifier | 84/85 | [0.936, 0.998] | [0.936, 1.000] | [0.965, 1.000] |
| gate2_validation_audio_asr_to_classifier | 85/85 | [0.957, 1.000] | [0.958, 1.000] | [1.000, 1.000] |

La puerta 2 (85/85) no es una certeza: el límite inferior de Wilson es 0,957 y el exacto 0,958.

## 2. MInDS-14 · accuracy por condición (Wilson y exacto) y macro-F1 con bootstrap estratificado por intención

| Condición | k/n | Accuracy | Wilson | Clopper-Pearson | Macro-F1 [IC estratificado] | Δacc vs original [IC estratificado] |
|---|---|---|---|---|---|---|
| original | 69/70 | 0.986 | [0.923, 0.997] | [0.923, 1.000] | 0.986 [0.953, 1.000] | — |
| mimi_k1 | 13/70 | 0.186 | [0.112, 0.292] | [0.103, 0.297] | 0.177 [0.096, 0.239] | -0.800 [-0.871, -0.714] |
| mimi_k2 | 42/70 | 0.600 | [0.483, 0.707] | [0.476, 0.715] | 0.586 [0.485, 0.673] | -0.386 [-0.486, -0.286] |
| mimi_k4 | 57/70 | 0.814 | [0.708, 0.888] | [0.703, 0.897] | 0.817 [0.719, 0.893] | -0.171 [-0.257, -0.086] |
| mimi_k8 | 68/70 | 0.971 | [0.902, 0.992] | [0.901, 0.997] | 0.970 [0.932, 1.000] | -0.014 [-0.043, 0.000] |
| opus_6k | 68/70 | 0.971 | [0.902, 0.992] | [0.901, 0.997] | 0.971 [0.923, 1.000] | -0.014 [-0.043, 0.000] |
| opus_12k | 69/70 | 0.986 | [0.923, 0.997] | [0.923, 1.000] | 0.986 [0.953, 1.000] | +0.000 [0.000, 0.000] |
| opus_24k | 69/70 | 0.986 | [0.923, 0.997] | [0.923, 1.000] | 0.986 [0.953, 1.000] | +0.000 [0.000, 0.000] |

## 3. Comparación emparejada directa · MIMI K=8 frente a Opus 6 kbit/s

A = MIMI K=8, B = Opus 6 kbit/s; diferencia A − B (negativa favorece a MIMI). Bootstrap estratificado por género. No es una comparación a igual bitrate de transporte.

| Corpus · métrica | Diferencia media (K8 − Opus6k) | IC 95 % | K8 mejor | Opus mejor | Empates | Test de signos p |
|---|---|---|---|---|---|---|
| FLEURS · WER | -0.0011 | [-0.0199, 0.0160] | 6 | 8 | 16 | 0.791 |
| FLEURS · CER | +0.0006 | [-0.0081, 0.0083] | 6 | 8 | 16 | 0.791 |

MInDS-14 · intención: ambos aciertan 67, solo K=8 1, solo Opus 6k 1, ninguno 1. McNemar exacto p = 1.000. Diferencia de accuracy K8 − Opus6k = +0.000 [-0.029, 0.029] (bootstrap estratificado por intención).
Audios: solo K=8 acierta ['minds-602662c7c7abb7f83213822f']; solo Opus 6k acierta ['minds-60266500c7abb7f83213833a'].

## 4. Monotonicidad individual K=1→2→4→8

- FLEURS: el WER por audio no aumenta en 27/30 audios. Violaciones: fleurs-01526 ['0.967', '1.000', '0.167', '0.033'], fleurs-01584 ['1.000', '0.045', '0.091', '0.045'], fleurs-01649 ['1.000', '0.154', '0.038', '0.077'].
- MInDS-14: la corrección de la intención no empeora al aumentar K en 65/70 audios. Violaciones: minds-602660a5c421a821df7c16e4 [0, 1, 0, 1], minds-60266133cfa37e1cf217af54 [1, 0, 1, 1], minds-6026626ec421a821df7c1708 [1, 0, 1, 1], minds-602666b7cfa37e1cf217afca [1, 0, 0, 1], minds-602666dfc7abb7f832138542 [0, 1, 0, 1].

## 5. FLEURS · fracción de audios con WER ≥ 1 (Wilson)

| Condición | k/n | Wilson 95 % |
|---|---|---|
| original | 0/30 | [0.000, 0.114] |
| mimi_k1 | 20/30 | [0.488, 0.808] |
| mimi_k2 | 2/30 | [0.018, 0.213] |
| mimi_k4 | 0/30 | [0.000, 0.114] |
| mimi_k8 | 0/30 | [0.000, 0.114] |
| opus_6k | 0/30 | [0.000, 0.114] |
| opus_12k | 0/30 | [0.000, 0.114] |
| opus_24k | 0/30 | [0.000, 0.114] |

Nota: los valores previamente citados en el encargo (−0,0011; 6/8/16; 67/1/1/1; 27/30; 65/70) se han recalculado aquí desde los CSV y se comparan en el informe de la Fase 2A.
