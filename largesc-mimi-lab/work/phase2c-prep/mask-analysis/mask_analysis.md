# Fase 2C · L4 · Recuperación antes del plazo sobre las máscaras reales de 2B-Lite

- Generado: 2026-09-04T15:31:10Z · contenedor `MIMI-LAYERED-v3` · script `scripts/phase2c-mask-analysis.py`
- Máscaras: `C:\Users\Javier Espejo\Downloads\VoiceExp\largesc-mimi-lab\work\phase2-results\phase2b-lite-20260902T2150Z\plan\masks.jsonl` sha256 `48e1c066f173efce…` (coincide con `plan.json`)
- expectativa preregistrada de ENTREGA (recuperación, huecos, retardo, K desbloqueado). No es expectativa de accuracy.
- Tokens: sintéticos deterministas por sample_id (solo para verificar igualdad exacta de bytes). Sin GPU, sin ASR, sin S3, sin VM.

## 0. Puertas de consistencia

| Puerta | Resultado |
|---|---|
| Máscaras congeladas reproducidas desde el generador de 2B-Lite | 1300/1300 |
| Continuación determinista para el cierre conserva el prefijo base | 1300/1300 |
| Recuperación con igualdad **exacta** de bytes en todo slot utilizable | 10400/10400 |
| Slots en hueco sin ningún token (sin fuga de la verdad) | 10400/10400 |
| F8 reproduce la regla de prefijo de 2B-Lite (`received_k_per_frame`) | 1300/1300 |
| Canal limpio sin huecos y bit a bit exacto (4 brazos × 2 plazos) | 800/800 |

## 1. Plazo main_320ms (320 ms)

| Cond. | Brazo | Slots base perdidos | Recuperados a tiempo | Tardíos (no usados) | Sin recuperar | Huecos residuales (slots) | Reducción de huecos | Frames en hueco | Retardo medio/máx de recuperación | K al vencer el plazo (0/2/4/8) |
|---|---|---|---|---|---|---|---|---|---|---|
| iid05 | F8 | 871 | 0 (0.0 %) | 0 (0.0 %) | 871 (100.0 %) | 871 (4.8 % de slots) | 0.0 % | 1736 | — | 871 / 861 / 868 / 15685 |
| iid05 | R8 | 871 | 832 (95.5 %) | 0 (0.0 %) | 39 (4.5 %) | 39 (0.2 % de slots) | 95.5 % | 78 | 160 / 160 ms | 39 / 916 / 913 / 16417 |
| iid05 | U8 | 871 | 194 (22.3 %) | 0 (0.0 %) | 677 (77.7 %) | 677 (3.7 % de slots) | 22.3 % | 1350 | 160 / 160 ms | 677 / 678 / 888 / 16042 |
| iid05 | X8 | 871 | 828 (95.1 %) | 35 (4.0 %) | 8 (0.9 %) | 43 (0.2 % de slots) | 95.1 % | 86 | 171 / 320 ms | 43 / 915 / 913 / 16414 |
| iid10 | F8 | 1827 | 0 (0.0 %) | 0 (0.0 %) | 1827 (100.0 %) | 1827 (10.0 % de slots) | 0.0 % | 3646 | — | 1827 / 1647 / 1542 / 13269 |
| iid10 | R8 | 1827 | 1648 (90.2 %) | 0 (0.0 %) | 179 (9.8 %) | 179 (1.0 % de slots) | 90.2 % | 358 | 160 / 160 ms | 179 / 1851 / 1698 / 14557 |
| iid10 | U8 | 1827 | 402 (22.0 %) | 0 (0.0 %) | 1425 (78.0 %) | 1425 (7.8 % de slots) | 22.0 % | 2845 | 160 / 160 ms | 1425 / 1311 / 1628 / 13921 |
| iid10 | X8 | 1827 | 1629 (89.2 %) | 148 (8.1 %) | 50 (2.7 %) | 198 (1.1 % de slots) | 89.2 % | 396 | 179 / 320 ms | 198 / 1847 / 1696 / 14544 |
| ge05 | F8 | 924 | 0 (0.0 %) | 0 (0.0 %) | 924 (100.0 %) | 924 (5.1 % de slots) | 0.0 % | 1840 | — | 924 / 902 / 836 / 15623 |
| ge05 | R8 | 924 | 456 (49.4 %) | 0 (0.0 %) | 468 (50.6 %) | 468 (2.6 % de slots) | 49.4 % | 932 | 160 / 160 ms | 468 / 921 / 852 / 16044 |
| ge05 | U8 | 924 | 100 (10.8 %) | 0 (0.0 %) | 824 (89.2 %) | 824 (4.5 % de slots) | 10.8 % | 1641 | 160 / 160 ms | 824 / 699 / 848 / 15914 |
| ge05 | X8 | 924 | 441 (47.7 %) | 220 (23.8 %) | 263 (28.5 %) | 483 (2.6 % de slots) | 47.7 % | 960 | 244 / 320 ms | 483 / 920 / 851 / 16031 |
| ge10 | F8 | 1745 | 0 (0.0 %) | 0 (0.0 %) | 1745 (100.0 %) | 1745 (9.5 % de slots) | 0.0 % | 3478 | — | 1745 / 1676 / 1530 / 13334 |
| ge10 | R8 | 1745 | 892 (51.1 %) | 0 (0.0 %) | 853 (48.9 %) | 853 (4.7 % de slots) | 51.1 % | 1700 | 160 / 160 ms | 853 / 1754 / 1612 / 14066 |
| ge10 | U8 | 1745 | 227 (13.0 %) | 0 (0.0 %) | 1518 (87.0 %) | 1518 (8.3 % de slots) | 13.0 % | 3026 | 160 / 160 ms | 1518 / 1307 / 1591 / 13869 |
| ge10 | X8 | 1745 | 858 (49.2 %) | 406 (23.3 %) | 481 (27.6 %) | 887 (4.9 % de slots) | 49.2 % | 1765 | 239 / 320 ms | 887 / 1749 / 1609 / 14040 |

## 1. Plazo sensitivity_160ms (160 ms)

| Cond. | Brazo | Slots base perdidos | Recuperados a tiempo | Tardíos (no usados) | Sin recuperar | Huecos residuales (slots) | Reducción de huecos | Frames en hueco | Retardo medio/máx de recuperación | K al vencer el plazo (0/2/4/8) |
|---|---|---|---|---|---|---|---|---|---|---|
| iid05 | F8 | 871 | 0 (0.0 %) | 0 (0.0 %) | 871 (100.0 %) | 871 (4.8 % de slots) | 0.0 % | 1736 | — | 871 / 861 / 868 / 15685 |
| iid05 | R8 | 871 | 832 (95.5 %) | 0 (0.0 %) | 39 (4.5 %) | 39 (0.2 % de slots) | 95.5 % | 78 | 160 / 160 ms | 39 / 916 / 913 / 16417 |
| iid05 | U8 | 871 | 194 (22.3 %) | 0 (0.0 %) | 677 (77.7 %) | 677 (3.7 % de slots) | 22.3 % | 1350 | 160 / 160 ms | 677 / 678 / 888 / 16042 |
| iid05 | X8 | 871 | 773 (88.7 %) | 90 (10.3 %) | 8 (0.9 %) | 98 (0.5 % de slots) | 88.7 % | 196 | 160 / 160 ms | 98 / 910 / 910 / 16367 |
| iid10 | F8 | 1827 | 0 (0.0 %) | 0 (0.0 %) | 1827 (100.0 %) | 1827 (10.0 % de slots) | 0.0 % | 3646 | — | 1827 / 1647 / 1542 / 13269 |
| iid10 | R8 | 1827 | 1648 (90.2 %) | 0 (0.0 %) | 179 (9.8 %) | 179 (1.0 % de slots) | 90.2 % | 358 | 160 / 160 ms | 179 / 1851 / 1698 / 14557 |
| iid10 | U8 | 1827 | 402 (22.0 %) | 0 (0.0 %) | 1425 (78.0 %) | 1425 (7.8 % de slots) | 22.0 % | 2845 | 160 / 160 ms | 1425 / 1311 / 1628 / 13921 |
| iid10 | X8 | 1827 | 1434 (78.5 %) | 343 (18.8 %) | 50 (2.7 %) | 393 (2.1 % de slots) | 78.5 % | 786 | 160 / 160 ms | 393 / 1828 / 1674 / 14390 |
| ge05 | F8 | 924 | 0 (0.0 %) | 0 (0.0 %) | 924 (100.0 %) | 924 (5.1 % de slots) | 0.0 % | 1840 | — | 924 / 902 / 836 / 15623 |
| ge05 | R8 | 924 | 456 (49.4 %) | 0 (0.0 %) | 468 (50.6 %) | 468 (2.6 % de slots) | 49.4 % | 932 | 160 / 160 ms | 468 / 921 / 852 / 16044 |
| ge05 | U8 | 924 | 100 (10.8 %) | 0 (0.0 %) | 824 (89.2 %) | 824 (4.5 % de slots) | 10.8 % | 1641 | 160 / 160 ms | 824 / 699 / 848 / 15914 |
| ge05 | X8 | 924 | 209 (22.6 %) | 452 (48.9 %) | 263 (28.5 %) | 715 (3.9 % de slots) | 22.6 % | 1424 | 160 / 160 ms | 715 / 913 / 842 / 15815 |
| ge10 | F8 | 1745 | 0 (0.0 %) | 0 (0.0 %) | 1745 (100.0 %) | 1745 (9.5 % de slots) | 0.0 % | 3478 | — | 1745 / 1676 / 1530 / 13334 |
| ge10 | R8 | 1745 | 892 (51.1 %) | 0 (0.0 %) | 853 (48.9 %) | 853 (4.7 % de slots) | 51.1 % | 1700 | 160 / 160 ms | 853 / 1754 / 1612 / 14066 |
| ge10 | U8 | 1745 | 227 (13.0 %) | 0 (0.0 %) | 1518 (87.0 %) | 1518 (8.3 % de slots) | 13.0 % | 3026 | 160 / 160 ms | 1518 / 1307 / 1591 / 13869 |
| ge10 | X8 | 1745 | 435 (24.9 %) | 829 (47.5 %) | 481 (27.6 %) | 1310 (7.2 % de slots) | 24.9 % | 2611 | 160 / 160 ms | 1310 / 1719 / 1569 / 13687 |

## 2. Longitud de los huecos residuales (frames, plazo principal)

| Cond. | Brazo | Histograma de longitud de hueco (frames: nº) | Media |
|---|---|---|---|
| iid05 | F8 | 1: 6, 2: 789, 4: 35, 6: 2 | 2.09 |
| iid05 | R8 | 2: 35, 4: 2 | 2.11 |
| iid05 | U8 | 1: 4, 2: 612, 4: 29, 6: 1 | 2.09 |
| iid05 | X8 | 2: 35, 4: 4 | 2.21 |
| iid10 | F8 | 1: 8, 2: 1476, 4: 151, 6: 11, 8: 2 | 2.21 |
| iid10 | R8 | 2: 151, 4: 11, 6: 2 | 2.18 |
| iid10 | U8 | 1: 5, 2: 1162, 4: 116, 6: 6, 8: 2 | 2.20 |
| iid10 | X8 | 2: 139, 4: 25, 6: 3 | 2.37 |
| ge05 | F8 | 1: 4, 2: 220, 3: 2, 4: 115, 6: 69, 7: 2, 8: 27, 10: 9, 12: 8, 14: 1, 16: 3, 18: 1, 20: 1 | 3.98 |
| ge05 | R8 | 1: 2, 2: 117, 3: 1, 4: 69, 6: 27, 7: 1, 8: 10, 10: 8, 12: 1, 14: 3, 16: 1, 18: 1 | 3.87 |
| ge05 | U8 | 1: 3, 2: 204, 3: 2, 4: 102, 6: 58, 7: 2, 8: 25, 10: 6, 12: 8, 14: 2, 16: 2, 18: 1, 20: 1 | 3.94 |
| ge05 | X8 | 1: 2, 2: 110, 3: 2, 4: 70, 6: 30, 7: 2, 8: 10, 10: 9, 12: 1, 14: 3, 16: 1, 18: 1 | 3.98 |
| ge10 | F8 | 1: 6, 2: 455, 3: 3, 4: 228, 5: 1, 6: 120, 7: 2, 8: 40, 10: 24, 12: 18, 14: 1, 16: 3, 18: 1, 20: 1, 26: 1 | 3.85 |
| ge10 | R8 | 1: 3, 2: 234, 3: 1, 4: 120, 5: 1, 6: 40, 7: 1, 8: 24, 10: 19, 12: 1, 14: 3, 16: 1, 18: 1, 24: 1 | 3.78 |
| ge10 | U8 | 1: 5, 2: 416, 3: 2, 4: 194, 5: 1, 6: 98, 7: 2, 8: 35, 10: 24, 12: 13, 14: 2, 16: 2, 18: 1, 20: 1, 26: 1 | 3.80 |
| ge10 | X8 | 1: 3, 2: 218, 3: 3, 4: 129, 5: 1, 6: 43, 7: 2, 8: 25, 10: 21, 12: 1, 14: 3, 16: 1, 18: 1, 26: 1 | 3.90 |

## 3. K desbloqueado en los slots recuperados a tiempo (plazo principal)

| Cond. | Brazo | K desbloqueado (2 / 4 / 8) | Nota |
|---|---|---|---|
| iid05 | F8 | 0 / 0 / 0 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| iid05 | R8 | 55 / 45 / 732 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| iid05 | U8 | 16 / 11 / 167 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| iid05 | X8 | 54 / 45 / 729 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| iid10 | F8 | 0 / 0 / 0 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| iid10 | R8 | 204 / 156 / 1288 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| iid10 | U8 | 44 / 48 / 310 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| iid10 | X8 | 200 / 154 / 1275 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge05 | F8 | 0 / 0 / 0 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge05 | R8 | 19 / 16 / 421 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge05 | U8 | 5 / 4 / 91 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge05 | X8 | 18 / 15 / 408 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge10 | F8 | 0 / 0 / 0 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge10 | R8 | 78 / 82 / 732 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge10 | U8 | 20 / 27 / 180 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |
| ge10 | X8 | 73 / 79 / 706 | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |

## 4. Expectativa Opus-FEC (LBRR) sobre la misma máscara base

Predicción condicional del plan §7, pendiente del smoke R5 (modo SILK/LBRR, agrupamiento, `decode_fec`, estado del decoder y plazo). 
Cada hueco de la máscara base son 8 frames Opus de 20 ms; si el primer paquete recibido tras el hueco lleva LBRR del frame inmediatamente anterior, recupera 20 ms.

| Cond. | Huecos | Con paquete posterior | ms perdidos | ms recuperables por FEC | Fracción | ms con PLC |
|---|---|---|---|---|---|---|
| ge05 | 462 | 449 | 147840 | 8980 | 6.1 % | 138860 |
| ge10 | 904 | 884 | 279200 | 17680 | 6.3 % | 261520 |
| iid05 | 832 | 823 | 139360 | 16460 | 11.8 % | 122900 |
| iid10 | 1648 | 1630 | 292320 | 32600 | 11.2 % | 259720 |

## 5. Límites de este análisis

- Mide **entrega** (bytes recuperados a tiempo, huecos, retardo, K), no accuracy ni WER: nada aquí predice el resultado del receptor.
- Tokens sintéticos: la igualdad exacta de bytes es independiente del contenido, pero ninguna cifra de calidad puede derivarse de aquí.
- Las máscaras de tiers 2 y 3 son las congeladas; R8 y X8 no protegen esas franjas, así que su K al vencer el plazo sigue limitado por ellas.
- La pérdida del paquete de cierre proviene de la continuación determinista del generador base, no de un cierre infalible.
- La cobertura Opus-FEC es una expectativa de diseño calculada sobre máscaras; no se ha ejecutado libopus.
