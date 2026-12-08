# E01 · FLEURS es_419 test (e01-fleurs-es419-test-v1)

Protocolo `2de8f15f55b8…` · máscaras `2f5d1c201a16…` · 337 audios ({'female': 103, 'male': 234}) · filas 29319 · faltantes 0

## Puertas de validez

- lossy_G0: superada
- protect_diagnostic_identities: superada
- protect_main_generation: superada
- r8_u8_same_bytes_and_schedule: superada
- asr_coverage_complete: superada
- asr_determinism_spot: superada
- Brazos invalidados: ninguno

## H1 · WER(U8) − WER(R8), Holm sobre iid10 y ge10

| Cond. | Δ media | IC 95 % | p bootstrap | p Holm | n | Veredicto |
|---|---|---|---|---|---|---|
| iid10 | +0.1183 | [+0.1034, +0.1418] | 0.0000 | 0.0000 | 337 | confirmada |
| ge10 | +0.0262 | [-0.0325, +0.0782] | 0.3390 | 0.3390 | 337 | inconclusa |

## WER por condición y brazo (media sobre audios y semillas)

| Cond. | Brazo | WER | CER | WER por semilla | Bytes app / red por audio | bit/s red agregado | Huecos tras protección |
|---|---|---|---|---|---|---|---|
| clean | original | 0.032 | 0.010 | — | — / — | — | — |
| clean | K8_clean | 0.049 | 0.019 | — | — / — | — | — |
| clean | O6_clean | 0.041 | 0.015 | — | — / — | — | — |
| iid05 | F8 | 0.151 | 0.082 | 0.137 / 0.166 / 0.149 | 2698 / 11868 | 7808 | — |
| iid05 | K2 | 0.519 | 0.318 | 0.560 / 0.525 / 0.473 | 792 / 3848 | 2532 | — |
| iid05 | K4 | 0.244 | 0.134 | 0.240 / 0.215 / 0.278 | 1554 / 7668 | 5045 | — |
| iid05 | O6 | 0.077 | 0.034 | 0.075 / 0.077 / 0.078 | 9119 / 15213 | 10009 | — |
| iid05 | T1P | 0.061 | 0.025 | 0.060 / 0.062 / 0.060 | 2698 / 11868 | 7808 | — |
| iid05 | R8 | 0.064 | 0.027 | 0.064 / 0.066 / 0.063 | 3631 / 12841 | 8449 | 0.19 |
| iid05 | U8 | 0.126 | 0.060 | 0.120 / 0.149 / 0.110 | 3631 / 12841 | 8449 | 2.90 |
| iid10 | F8 | 0.281 | 0.178 | 0.258 / 0.279 / 0.307 | 2698 / 11868 | 7808 | — |
| iid10 | K2 | 0.703 | 0.449 | 0.694 / 0.733 / 0.681 | 792 / 3848 | 2532 | — |
| iid10 | K4 | 0.385 | 0.238 | 0.362 / 0.384 / 0.407 | 1554 / 7668 | 5045 | — |
| iid10 | O6 | 0.116 | 0.059 | 0.116 / 0.116 / 0.117 | 9119 / 15213 | 10009 | — |
| iid10 | T1P | 0.071 | 0.030 | 0.070 / 0.069 / 0.074 | 2698 / 11868 | 7808 | — |
| iid10 | R8 | 0.086 | 0.039 | 0.084 / 0.086 / 0.087 | 3631 / 12841 | 8449 | 0.76 |
| iid10 | U8 | 0.204 | 0.120 | 0.193 / 0.230 / 0.188 | 3631 / 12841 | 8449 | 5.94 |
| ge05 | F8 | 0.152 | 0.117 | 0.149 / 0.144 / 0.162 | 2698 / 11868 | 7808 | — |
| ge05 | K2 | 0.487 | 0.307 | 0.528 / 0.499 / 0.434 | 792 / 3848 | 2532 | — |
| ge05 | K4 | 0.228 | 0.145 | 0.219 / 0.231 / 0.234 | 1554 / 7668 | 5045 | — |
| ge05 | O6 | 0.088 | 0.049 | 0.087 / 0.088 / 0.091 | 9119 / 15213 | 10009 | — |
| ge05 | T1P | 0.062 | 0.026 | 0.062 / 0.064 / 0.060 | 2698 / 11868 | 7808 | — |
| ge05 | R8 | 0.101 | 0.070 | 0.098 / 0.100 / 0.104 | 3631 / 12841 | 8449 | 1.86 |
| ge05 | U8 | 0.127 | 0.100 | 0.124 / 0.133 / 0.122 | 3631 / 12841 | 8449 | 3.26 |
| ge10 | F8 | 0.259 | 0.248 | 0.234 / 0.267 / 0.275 | 2698 / 11868 | 7808 | — |
| ge10 | K2 | 0.686 | 0.478 | 0.707 / 0.673 / 0.679 | 792 / 3848 | 2532 | — |
| ge10 | K4 | 0.379 | 0.296 | 0.380 / 0.322 / 0.435 | 1554 / 7668 | 5045 | — |
| ge10 | O6 | 0.144 | 0.089 | 0.156 / 0.135 / 0.142 | 9119 / 15213 | 10009 | — |
| ge10 | T1P | 0.072 | 0.031 | 0.073 / 0.074 / 0.070 | 2698 / 11868 | 7808 | — |
| ge10 | R8 | 0.189 | 0.135 | 0.239 / 0.148 / 0.179 | 3631 / 12841 | 8449 | 3.87 |
| ge10 | U8 | 0.215 | 0.203 | 0.205 / 0.194 / 0.247 | 3631 / 12841 | 8449 | 6.70 |

## Contrastes (a − b en WER; bootstrap por audio, 3 semillas promediadas)

| Cond. | Contraste | Papel | Δ media | IC 95 % | p | bytes red a/b | válido |
|---|---|---|---|---|---|---|---|
| iid05 | U8-R8 | secundaria | +0.0622 | [+0.0486, +0.0853] | 0.0000 | 1.00 | sí |
| iid05 | F8-R8 | secundaria | +0.0868 | [+0.0688, +0.1135] | 0.0000 | 0.92 | sí |
| iid05 | F8-T1P | secundaria | +0.0901 | [+0.0719, +0.1162] | 0.0000 | 1.00 | sí |
| iid05 | R8-T1P | secundaria | +0.0033 | [+0.0023, +0.0045] | 0.0000 | 1.08 | sí |
| iid05 | F8-O6 | exploratoria | +0.0743 | [+0.0563, +0.1018] | 0.0000 | 0.78 | sí |
| iid05 | R8-O6 | exploratoria | -0.0125 | [-0.0185, -0.0067] | 0.0000 | 0.84 | sí |
| iid10 | U8-R8 | primaria | +0.1183 | [+0.1034, +0.1418] | 0.0000 | 1.00 | sí |
| iid10 | F8-R8 | secundaria | +0.1956 | [+0.1658, +0.2311] | 0.0000 | 0.92 | sí |
| iid10 | F8-T1P | secundaria | +0.2102 | [+0.1807, +0.2472] | 0.0000 | 1.00 | sí |
| iid10 | R8-T1P | secundaria | +0.0146 | [+0.0122, +0.0170] | 0.0000 | 1.08 | sí |
| iid10 | F8-O6 | exploratoria | +0.1648 | [+0.1352, +0.2036] | 0.0000 | 0.78 | sí |
| iid10 | R8-O6 | exploratoria | -0.0308 | [-0.0377, -0.0240] | 0.0000 | 0.84 | sí |
| ge05 | U8-R8 | secundaria | +0.0258 | [+0.0191, +0.0330] | 0.0000 | 1.00 | sí |
| ge05 | F8-R8 | secundaria | +0.0510 | [+0.0347, +0.0741] | 0.0000 | 0.92 | sí |
| ge05 | F8-T1P | secundaria | +0.0900 | [+0.0725, +0.1137] | 0.0000 | 1.00 | sí |
| ge05 | R8-T1P | secundaria | +0.0390 | [+0.0339, +0.0450] | 0.0000 | 1.08 | sí |
| ge05 | F8-O6 | exploratoria | +0.0634 | [+0.0471, +0.0862] | 0.0000 | 0.78 | sí |
| ge05 | R8-O6 | exploratoria | +0.0124 | [+0.0062, +0.0183] | 0.0000 | 0.84 | sí |
| ge10 | U8-R8 | primaria | +0.0262 | [-0.0325, +0.0782] | 0.3390 | 1.00 | sí |
| ge10 | F8-R8 | secundaria | +0.0700 | [+0.0151, +0.1163] | 0.0090 | 0.92 | sí |
| ge10 | F8-T1P | secundaria | +0.1865 | [+0.1570, +0.2267] | 0.0000 | 1.00 | sí |
| ge10 | R8-T1P | secundaria | +0.1165 | [+0.0790, +0.1679] | 0.0000 | 1.08 | sí |
| ge10 | F8-O6 | exploratoria | +0.1144 | [+0.0801, +0.1542] | 0.0000 | 0.78 | sí |
| ge10 | R8-O6 | exploratoria | +0.0444 | [+0.0038, +0.0974] | 0.0300 | 0.84 | sí |

Lectura: evaluación automática independiente de desarrollo sobre FLEURS es_419 test; solo WER en brazos fijos; sin política adaptativa ni intención; unidad de análisis el audio (sin identificador de hablante). Un IC que incluye cero es inconcluso y no indica equivalencia; la comparación con Opus es exploratoria y sin margen de no inferioridad.
