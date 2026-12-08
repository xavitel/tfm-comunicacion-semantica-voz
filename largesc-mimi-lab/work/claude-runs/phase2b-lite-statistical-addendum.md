# Fase 2B-Lite · Addendum estadístico por audio (bootstrap, sustituye §3.1)

- Run evaluado: `phase2b-lite-20260902T2150Z` (no modificado; `eval/rows.csv` sha256 `eb0bf0bc2f69e35c…`)
- Método: audio: cada remuestreo elige 70 (MInDS) o 30 (FLEURS) audios con reemplazo y arrastra las filas de sus 3 semillas (la diferencia por audio ya las promedia); 2000 remuestreos, semilla 20260902, IC percentil 95 % (2,5/97,5).
- **Nota**: este es un addendum derivado de desarrollo; no altera las accuracies/WER observados ni ningún artefacto de `phase2b-lite-20260902T2150Z/`. Sustituye el McNemar sobre 210 filas audio×semilla (no independientes) de `phase2b-lite-loss-resilience.md` §3.1 por bootstrap por audio, conservando juntas las 3 semillas.

## MInDS-14 (70 audios, intención) — diferencia = métrica(A) − métrica(B)

| Cond. | Contraste | n audio | Δ media (3 semillas) | IC 95 % percentil | fracción ≤ 0 | por semilla (Δ) |
|---|---|---|---|---|---|---|
| iid05 | adaptive-k8 | 70 | -0.0333 | [-0.0619, -0.0048] | 0.994 | s1:-0.014 / s2:-0.071 / s3:-0.014 |
| iid05 | adaptive-k4 | 70 | +0.1095 | [+0.0524, +0.1714] | 0.000 | s1:+0.114 / s2:+0.114 / s3:+0.100 |
| iid05 | adaptive-opus_6k | 70 | -0.0476 | [-0.1000, +0.0048] | 0.972 | s1:-0.043 / s2:-0.071 / s3:-0.029 |
| iid05 | k8-k8wp | 70 | +0.0095 | [-0.0286, +0.0476] | 0.340 | s1:+0.029 / s2:+0.000 / s3:+0.000 |
| iid10 | adaptive-k8 | 70 | -0.0429 | [-0.0905, +0.0000] | 0.967 | s1:+0.000 / s2:-0.086 / s3:-0.043 |
| iid10 | adaptive-k4 | 70 | +0.0952 | [+0.0381, +0.1571] | 0.000 | s1:+0.100 / s2:+0.086 / s3:+0.100 |
| iid10 | adaptive-opus_6k | 70 | -0.1476 | [-0.2238, -0.0714] | 1.000 | s1:-0.114 / s2:-0.200 / s3:-0.129 |
| iid10 | k8-k8wp | 70 | +0.0286 | [-0.0048, +0.0619] | 0.055 | s1:+0.014 / s2:+0.000 / s3:+0.071 |
| ge05 | adaptive-k8 | 70 | -0.0190 | [-0.0476, +0.0048] | 0.962 | s1:+0.014 / s2:-0.057 / s3:-0.014 |
| ge05 | adaptive-k4 | 70 | +0.1143 | [+0.0524, +0.1857] | 0.000 | s1:+0.143 / s2:+0.086 / s3:+0.114 |
| ge05 | adaptive-opus_6k | 70 | -0.0524 | [-0.1000, -0.0000] | 0.979 | s1:+0.000 / s2:-0.129 / s3:-0.029 |
| ge05 | k8-k8wp | 70 | +0.0286 | [+0.0048, +0.0573] | 0.010 | s1:+0.029 / s2:+0.014 / s3:+0.043 |
| ge10 | adaptive-k8 | 70 | -0.0333 | [-0.0714, +0.0000] | 0.966 | s1:-0.043 / s2:-0.014 / s3:-0.043 |
| ge10 | adaptive-k4 | 70 | +0.1238 | [+0.0619, +0.1905] | 0.000 | s1:+0.171 / s2:+0.129 / s3:+0.071 |
| ge10 | adaptive-opus_6k | 70 | -0.0857 | [-0.1524, -0.0190] | 0.995 | s1:-0.086 / s2:-0.086 / s3:-0.086 |
| ge10 | k8-k8wp | 70 | +0.0333 | [-0.0000, +0.0667] | 0.028 | s1:+0.043 / s2:+0.029 / s3:+0.029 |

## FLEURS (30 audios, WER) — diferencia = WER(A) − WER(B), negativo favorece a A

| Cond. | Contraste | n audio | Δ media (3 semillas) | IC 95 % percentil | fracción ≤ 0 | por semilla (Δ) |
|---|---|---|---|---|---|---|
| iid05 | k8-k8wp | 30 | -0.0129 | [-0.0263, -0.0019] | 0.992 | s1:-0.0117 / s2:-0.0272 / s3:+0.0001 |
| iid05 | k8-opus_6k | 30 | +0.0423 | [+0.0220, +0.0608] | 0.000 | s1:+0.0211 / s2:+0.0421 / s3:+0.0636 |
| iid10 | k8-k8wp | 30 | -0.0159 | [-0.0374, +0.0078] | 0.912 | s1:-0.0261 / s2:-0.0139 / s3:-0.0077 |
| iid10 | k8-opus_6k | 30 | +0.1188 | [+0.0946, +0.1433] | 0.000 | s1:+0.1154 / s2:+0.1241 / s3:+0.1168 |
| ge05 | k8-k8wp | 30 | -0.0066 | [-0.0162, +0.0020] | 0.930 | s1:-0.0065 / s2:-0.0083 / s3:-0.0051 |
| ge05 | k8-opus_6k | 30 | +0.0227 | [+0.0024, +0.0419] | 0.015 | s1:+0.0209 / s2:+0.0183 / s3:+0.0290 |
| ge10 | k8-k8wp | 30 | -0.0159 | [-0.0298, -0.0023] | 0.987 | s1:-0.0216 / s2:+0.0007 / s3:-0.0268 |
| ge10 | k8-opus_6k | 30 | +0.0300 | [-0.0577, +0.0793] | 0.215 | s1:+0.0525 / s2:-0.0241 / s3:+0.0615 |

Lectura: un IC que no incluye 0 respalda una diferencia sistemática en la dirección de su signo; un IC que incluye 0, o una fracción de remuestreos ≤ 0 alejada de 0/1, se etiqueta inconcluso (§10 del plan 2C), aunque la media puntual favorezca a un brazo. `fracción ≤ 0` es la proporción de los remuestreos cuya diferencia A−B no fue positiva.

Reproducción: `../voice-manifold-explorer/.venv/Scripts/python.exe scripts/phase2b-stats-addendum.py --rows-csv work/phase2-results/phase2b-lite-20260902T2150Z/eval/rows.csv --out-dir work/phase2-results/phase2b-lite-20260902T2150Z-addendum`
