# E03 · FLEURS en_us test, control de lengua (e03-fleurs-enus-test-v1)

Protocolo `fbb2b4bacfee…` · máscaras `1e53af4c7152…` · 347 audios ({'female': 227, 'male': 120}) · filas 30883 · faltantes 0

## Puertas de validez (Whisper, run inglés)

- lossy_G0: superada
- protect_diagnostic_identities: superada
- protect_main_generation: superada
- r8_u8_same_bytes_and_schedule: superada
- asr_coverage_complete: superada
- asr_determinism_spot: superada
- asr_language_en: superada
- Ficheros congelados de E01 y del anexo sin cambios: sí; evaluación de E01 conforme a su sello: sí
- Brazos invalidados: ninguno

## A · H1-en · WER(U8) − WER(R8), Holm sobre iid10 y ge10

| Cond. | Δ media | IC 95 % | p bootstrap | p Holm | n | Veredicto |
|---|---|---|---|---|---|---|
| iid10 | +0.1497 | [+0.1203, +0.1827] | 0.0000 | 0.0000 | 347 | confirmada |
| ge10 | +0.1088 | [+0.0623, +0.1584] | 0.0000 | 0.0000 | 347 | confirmada |

## A · WER por condición y brazo (media sobre audios y semillas)

| Cond. | Brazo | WER | CER | WER por semilla | Bytes app / red por audio | bit/s red agregado | Huecos tras protección |
|---|---|---|---|---|---|---|---|
| clean | original | 0.050 | 0.023 | — | — / — | — | — |
| clean | K8_clean | 0.082 | 0.042 | — | — / — | — | — |
| clean | O6_clean | 0.079 | 0.039 | — | — / — | — | — |
| clean | K2_clean | 0.188 | 0.104 | — | — / — | — | — |
| clean | K4_clean | 0.132 | 0.071 | — | — / — | — | — |
| iid05 | F8 | 0.173 | 0.103 | 0.190 / 0.161 / 0.168 | 2163 / 9498 | 7822 | — |
| iid05 | K2 | 0.311 | 0.175 | 0.273 / 0.312 / 0.346 | 639 / 3084 | 2540 | — |
| iid05 | K4 | 0.215 | 0.138 | 0.213 / 0.213 / 0.218 | 1249 / 6138 | 5055 | — |
| iid05 | O6 | 0.114 | 0.063 | 0.115 / 0.114 / 0.113 | 7286 / 12157 | 10012 | — |
| iid05 | T1P | 0.088 | 0.046 | 0.089 / 0.089 / 0.086 | 2163 / 9498 | 7822 | — |
| iid05 | R8 | 0.093 | 0.048 | 0.093 / 0.095 / 0.091 | 2913 / 10287 | 8472 | 0.17 |
| iid05 | U8 | 0.144 | 0.088 | 0.144 / 0.143 / 0.145 | 2913 / 10287 | 8472 | 2.37 |
| iid10 | F8 | 0.321 | 0.195 | 0.379 / 0.297 / 0.286 | 2163 / 9498 | 7822 | — |
| iid10 | K2 | 0.415 | 0.264 | 0.402 / 0.420 / 0.422 | 639 / 3084 | 2540 | — |
| iid10 | K4 | 0.378 | 0.216 | 0.360 / 0.369 / 0.406 | 1249 / 6138 | 5055 | — |
| iid10 | O6 | 0.157 | 0.094 | 0.154 / 0.159 / 0.158 | 7286 / 12157 | 10012 | — |
| iid10 | T1P | 0.099 | 0.053 | 0.100 / 0.097 / 0.099 | 2163 / 9498 | 7822 | — |
| iid10 | R8 | 0.114 | 0.063 | 0.113 / 0.115 / 0.113 | 2913 / 10287 | 8472 | 0.64 |
| iid10 | U8 | 0.263 | 0.152 | 0.239 / 0.283 / 0.268 | 2913 / 10287 | 8472 | 4.72 |
| ge05 | F8 | 0.206 | 0.136 | 0.241 / 0.173 / 0.203 | 2163 / 9498 | 7822 | — |
| ge05 | K2 | 0.347 | 0.211 | 0.284 / 0.349 / 0.408 | 639 / 3084 | 2540 | — |
| ge05 | K4 | 0.257 | 0.154 | 0.289 / 0.220 / 0.262 | 1249 / 6138 | 5055 | — |
| ge05 | O6 | 0.128 | 0.078 | 0.127 / 0.128 / 0.128 | 7286 / 12157 | 10012 | — |
| ge05 | T1P | 0.091 | 0.048 | 0.089 / 0.090 / 0.095 | 2163 / 9498 | 7822 | — |
| ge05 | R8 | 0.138 | 0.079 | 0.136 / 0.152 / 0.126 | 2913 / 10287 | 8472 | 1.55 |
| ge05 | U8 | 0.179 | 0.127 | 0.178 / 0.160 / 0.199 | 2913 / 10287 | 8472 | 2.74 |
| ge10 | F8 | 0.379 | 0.230 | 0.374 / 0.442 / 0.322 | 2163 / 9498 | 7822 | — |
| ge10 | K2 | 0.497 | 0.291 | 0.502 / 0.478 / 0.512 | 639 / 3084 | 2540 | — |
| ge10 | K4 | 0.395 | 0.269 | 0.417 / 0.367 / 0.400 | 1249 / 6138 | 5055 | — |
| ge10 | O6 | 0.178 | 0.115 | 0.173 / 0.174 / 0.188 | 7286 / 12157 | 10012 | — |
| ge10 | T1P | 0.102 | 0.054 | 0.102 / 0.099 / 0.104 | 2163 / 9498 | 7822 | — |
| ge10 | R8 | 0.220 | 0.149 | 0.211 / 0.232 / 0.218 | 2913 / 10287 | 8472 | 3.02 |
| ge10 | U8 | 0.329 | 0.207 | 0.362 / 0.320 / 0.305 | 2913 / 10287 | 8472 | 5.36 |

## A · Contrastes (a − b en WER; bootstrap por audio, 3 semillas promediadas)

| Cond. | Contraste | Papel | Δ media | IC 95 % | p | bytes red a/b | válido |
|---|---|---|---|---|---|---|---|
| iid05 | U8-R8 | secundaria | +0.0511 | [+0.0443, +0.0580] | 0.0000 | 1.00 | sí |
| iid05 | F8-R8 | secundaria | +0.0803 | [+0.0648, +0.1044] | 0.0000 | 0.92 | sí |
| iid05 | F8-T1P | secundaria | +0.0847 | [+0.0688, +0.1097] | 0.0000 | 1.00 | sí |
| iid05 | R8-T1P | secundaria | +0.0044 | [+0.0020, +0.0074] | 0.0000 | 1.08 | sí |
| iid05 | F8-O6 | exploratoria | +0.0590 | [+0.0421, +0.0857] | 0.0000 | 0.78 | sí |
| iid05 | R8-O6 | exploratoria | -0.0212 | [-0.0295, -0.0128] | 0.0000 | 0.85 | sí |
| iid10 | U8-R8 | primaria | +0.1497 | [+0.1203, +0.1827] | 0.0000 | 1.00 | sí |
| iid10 | F8-R8 | secundaria | +0.2071 | [+0.1688, +0.2538] | 0.0000 | 0.92 | sí |
| iid10 | F8-T1P | secundaria | +0.2219 | [+0.1832, +0.2649] | 0.0000 | 1.00 | sí |
| iid10 | R8-T1P | secundaria | +0.0149 | [+0.0112, +0.0187] | 0.0000 | 1.08 | sí |
| iid10 | F8-O6 | exploratoria | +0.1636 | [+0.1258, +0.2058] | 0.0000 | 0.78 | sí |
| iid10 | R8-O6 | exploratoria | -0.0435 | [-0.0520, -0.0345] | 0.0000 | 0.85 | sí |
| ge05 | U8-R8 | secundaria | +0.0410 | [+0.0119, +0.0753] | 0.0030 | 1.00 | sí |
| ge05 | F8-R8 | secundaria | +0.0674 | [+0.0297, +0.1092] | 0.0010 | 0.92 | sí |
| ge05 | F8-T1P | secundaria | +0.1143 | [+0.0827, +0.1552] | 0.0000 | 1.00 | sí |
| ge05 | R8-T1P | secundaria | +0.0469 | [+0.0306, +0.0676] | 0.0000 | 1.08 | sí |
| ge05 | F8-O6 | exploratoria | +0.0782 | [+0.0458, +0.1180] | 0.0000 | 0.78 | sí |
| ge05 | R8-O6 | exploratoria | +0.0108 | [-0.0060, +0.0325] | 0.2480 | 0.85 | sí |
| ge10 | U8-R8 | primaria | +0.1088 | [+0.0623, +0.1584] | 0.0000 | 1.00 | sí |
| ge10 | F8-R8 | secundaria | +0.1586 | [+0.1008, +0.2194] | 0.0000 | 0.92 | sí |
| ge10 | F8-T1P | secundaria | +0.2772 | [+0.2179, +0.3406] | 0.0000 | 1.00 | sí |
| ge10 | R8-T1P | secundaria | +0.1186 | [+0.0847, +0.1569] | 0.0000 | 1.08 | sí |
| ge10 | F8-O6 | exploratoria | +0.2006 | [+0.1438, +0.2605] | 0.0000 | 0.78 | sí |
| ge10 | R8-O6 | exploratoria | +0.0420 | [+0.0064, +0.0838] | 0.0230 | 0.85 | sí |
| clean | K8_clean-original | descriptiva | +0.0316 | [+0.0233, +0.0399] | 0.0000 | — | sí |
| clean | K2_clean-K8_clean | descriptiva | +0.1067 | [+0.0921, +0.1211] | 0.0000 | — | sí |
| clean | K4_clean-K8_clean | descriptiva | +0.0506 | [+0.0401, +0.0620] | 0.0000 | — | sí |
| clean | K8_clean-O6_clean | descriptiva | +0.0026 | [-0.0056, +0.0108] | 0.5700 | — | sí |

## A · Segundo receptor inglés (descriptivo, sin Holm)

- asr_coverage_complete: superada
- asr_determinism_spot: superada
- receiver_identity: superada
- receiver_fitness_original_wer: superada
- Aptitud: WER media del original limpio 0.150 (umbral 0.30; n 347 de 347): apto
- Brazos invalidados: ninguno

| Cond. | Contraste | Δ w2v | IC 95 % | Δ Whisper | IC 95 % Whisper | Concordancia |
|---|---|---|---|---|---|---|
| iid05 | U8-R8 | +0.0629 | [+0.0573, +0.0682] | +0.0511 | [+0.0443, +0.0580] | concordante |
| iid05 | F8-R8 | +0.0906 | [+0.0844, +0.0969] | +0.0803 | [+0.0648, +0.1044] | concordante |
| iid05 | F8-O6 | +0.0621 | [+0.0520, +0.0730] | +0.0590 | [+0.0421, +0.0857] | concordante |
| iid05 | R8-O6 | -0.0285 | [-0.0401, -0.0170] | -0.0212 | [-0.0295, -0.0128] | concordante |
| iid10 | U8-R8 | +0.1202 | [+0.1130, +0.1280] | +0.1497 | [+0.1203, +0.1827] | concordante |
| iid10 | F8-R8 | +0.1656 | [+0.1573, +0.1738] | +0.2071 | [+0.1688, +0.2538] | concordante |
| iid10 | F8-O6 | +0.1061 | [+0.0949, +0.1177] | +0.1636 | [+0.1258, +0.2058] | concordante |
| iid10 | R8-O6 | -0.0595 | [-0.0711, -0.0479] | -0.0435 | [-0.0520, -0.0345] | concordante |
| ge05 | U8-R8 | +0.0237 | [+0.0196, +0.0278] | +0.0410 | [+0.0119, +0.0753] | concordante |
| ge05 | F8-R8 | +0.0361 | [+0.0317, +0.0407] | +0.0674 | [+0.0297, +0.1092] | concordante |
| ge05 | F8-O6 | +0.0433 | [+0.0323, +0.0538] | +0.0782 | [+0.0458, +0.1180] | concordante |
| ge05 | R8-O6 | +0.0072 | [-0.0040, +0.0184] | +0.0108 | [-0.0060, +0.0325] | ambos_inconclusos |
| ge10 | U8-R8 | +0.0506 | [+0.0455, +0.0562] | +0.1088 | [+0.0623, +0.1584] | concordante |
| ge10 | F8-R8 | +0.0743 | [+0.0679, +0.0808] | +0.1586 | [+0.1008, +0.2194] | concordante |
| ge10 | F8-O6 | +0.0752 | [+0.0644, +0.0864] | +0.2006 | [+0.1438, +0.2605] | concordante |
| ge10 | R8-O6 | +0.0009 | [-0.0105, +0.0121] | +0.0420 | [+0.0064, +0.0838] | solo_whisper |

Recuento: concordante 14 · discordante 0 · solo_whisper 1 · solo_wav2vec2 0 · ambos_inconclusos 1 · no_valido 0 · sin_clasificar 0

## Capas en limpio en español (paso condicional)

Disponible.

## B · Contraste entre lenguas (español − inglés del contraste dentro del audio; bootstrap por frase)

Frases: 337 en E01, 347 en E03, 337 emparejadas (0 solo en español, 10 solo en inglés).

### Familia primaria (Whisper, WER; Holm sobre cinco)

| Contraste | Δ es − en | IC 95 % | p | p Holm | n frases | dentro es | dentro en | Veredicto |
|---|---|---|---|---|---|---|---|---|
| L1 | -0.0146 | [-0.0231, -0.0058] | 0.0020 | 0.0100 | 337 | +0.0165 | +0.0311 | diferencia entre lenguas |
| L2@iid10 | -0.0086 | [-0.0630, +0.0452] | 0.7610 | 0.7610 | 337 | +0.2324 | +0.2410 | inconclusa |
| L2@ge10 | -0.0909 | [-0.1667, -0.0193] | 0.0190 | 0.0760 | 337 | +0.2100 | +0.3009 | inconclusa |
| L3@iid10 | -0.0330 | [-0.0723, +0.0039] | 0.0770 | 0.1540 | 337 | +0.1183 | +0.1512 | inconclusa |
| L3@ge10 | -0.0843 | [-0.1563, -0.0115] | 0.0240 | 0.0760 | 337 | +0.0262 | +0.1105 | inconclusa |

### Todos los contrastes · whisper (descriptivos salvo la familia primaria)

| Contraste | Papel | Δ WER es − en | IC 95 % | Δ CER es − en | IC 95 % | n | válido | Concordancia WER/CER |
|---|---|---|---|---|---|---|---|---|
| L1 | primaria | -0.0146 | [-0.0231, -0.0058] | -0.0103 | [-0.0151, -0.0056] | 337 | sí | — |
| L2@iid05 | secundaria | +0.0102 | [-0.0189, +0.0416] | +0.0019 | [-0.0155, +0.0207] | 337 | sí | — |
| L2@iid10 | primaria | -0.0086 | [-0.0630, +0.0452] | +0.0042 | [-0.0257, +0.0390] | 337 | sí | — |
| L2@ge05 | secundaria | -0.0227 | [-0.0663, +0.0169] | +0.0028 | [-0.0257, +0.0328] | 337 | sí | — |
| L2@ge10 | primaria | -0.0909 | [-0.1667, -0.0193] | +0.0398 | [-0.0074, +0.0885] | 337 | sí | — |
| L3@iid05 | secundaria | +0.0107 | [-0.0060, +0.0360] | -0.0068 | [-0.0190, +0.0048] | 337 | sí | — |
| L3@iid10 | primaria | -0.0330 | [-0.0723, +0.0039] | -0.0089 | [-0.0301, +0.0115] | 337 | sí | — |
| L3@ge05 | secundaria | -0.0161 | [-0.0537, +0.0146] | -0.0187 | [-0.0467, +0.0070] | 337 | sí | — |
| L3@ge10 | primaria | -0.0843 | [-0.1563, -0.0115] | +0.0050 | [-0.0430, +0.0558] | 337 | sí | — |
| OPUS_clean | secundaria | +0.0055 | [-0.0041, +0.0156] | +0.0019 | [-0.0037, +0.0072] | 337 | sí | — |
| F8-O6@iid05 | secundaria | +0.0152 | [-0.0193, +0.0466] | +0.0085 | [-0.0086, +0.0264] | 337 | sí | — |
| R8-O6@iid05 | secundaria | +0.0093 | [-0.0014, +0.0199] | +0.0081 | [+0.0020, +0.0140] | 337 | sí | — |
| F8-O6@iid10 | secundaria | -0.0006 | [-0.0548, +0.0500] | +0.0160 | [-0.0149, +0.0489] | 337 | sí | — |
| R8-O6@iid10 | secundaria | +0.0125 | [+0.0004, +0.0238] | +0.0107 | [+0.0040, +0.0173] | 337 | sí | — |
| F8-O6@ge05 | secundaria | -0.0160 | [-0.0592, +0.0228] | +0.0091 | [-0.0204, +0.0365] | 337 | sí | — |
| R8-O6@ge05 | secundaria | +0.0016 | [-0.0238, +0.0206] | +0.0201 | [+0.0025, +0.0397] | 337 | sí | — |
| F8-O6@ge10 | secundaria | -0.0894 | [-0.1636, -0.0111] | +0.0436 | [-0.0048, +0.0911] | 337 | sí | — |
| R8-O6@ge10 | secundaria | +0.0013 | [-0.0600, +0.0692] | +0.0167 | [-0.0231, +0.0555] | 337 | sí | — |
| K2-K8_clean | secundaria_condicional | +0.1722 | [+0.1294, +0.2274] | +0.0959 | [+0.0735, +0.1208] | 337 | sí | — |
| K4-K8_clean | secundaria_condicional | +0.0126 | [-0.0012, +0.0257] | +0.0015 | [-0.0057, +0.0090] | 337 | sí | — |

### Todos los contrastes · w2v (descriptivos salvo la familia primaria)

| Contraste | Papel | Δ WER es − en | IC 95 % | Δ CER es − en | IC 95 % | n | válido | Concordancia WER/CER |
|---|---|---|---|---|---|---|---|---|
| L1 | primaria | -0.0075 | [-0.0226, +0.0075] | -0.0199 | [-0.0273, -0.0132] | 337 | sí | solo_whisper / concordante |
| L2@iid05 | secundaria | +0.0256 | [+0.0139, +0.0375] | -0.0015 | [-0.0073, +0.0043] | 337 | sí | solo_wav2vec2 / ambos_inconclusos |
| L2@iid10 | primaria | +0.0473 | [+0.0315, +0.0623] | +0.0076 | [-0.0014, +0.0166] | 337 | sí | solo_wav2vec2 / ambos_inconclusos |
| L2@ge05 | secundaria | +0.0237 | [+0.0131, +0.0341] | +0.0020 | [-0.0043, +0.0085] | 337 | sí | solo_wav2vec2 / ambos_inconclusos |
| L2@ge10 | primaria | +0.0433 | [+0.0292, +0.0576] | +0.0077 | [-0.0016, +0.0167] | 337 | sí | discordante / ambos_inconclusos |
| L3@iid05 | secundaria | +0.0114 | [+0.0033, +0.0194] | -0.0004 | [-0.0047, +0.0039] | 337 | sí | solo_wav2vec2 / ambos_inconclusos |
| L3@iid10 | primaria | +0.0139 | [+0.0034, +0.0250] | +0.0003 | [-0.0057, +0.0067] | 337 | sí | solo_wav2vec2 / ambos_inconclusos |
| L3@ge05 | secundaria | +0.0018 | [-0.0036, +0.0073] | -0.0005 | [-0.0034, +0.0026] | 337 | sí | ambos_inconclusos / ambos_inconclusos |
| L3@ge10 | primaria | -0.0022 | [-0.0105, +0.0056] | -0.0018 | [-0.0062, +0.0024] | 337 | sí | solo_whisper / ambos_inconclusos |
| OPUS_clean | secundaria | +0.0257 | [+0.0103, +0.0414] | +0.0043 | [-0.0024, +0.0111] | 337 | sí | solo_wav2vec2 / ambos_inconclusos |
| F8-O6@iid05 | secundaria | +0.0538 | [+0.0396, +0.0672] | +0.0172 | [+0.0098, +0.0241] | 337 | sí | solo_wav2vec2 / solo_wav2vec2 |
| R8-O6@iid05 | secundaria | +0.0379 | [+0.0219, +0.0528] | +0.0168 | [+0.0092, +0.0240] | 337 | sí | solo_wav2vec2 / concordante |
| F8-O6@iid10 | secundaria | +0.0716 | [+0.0570, +0.0866] | +0.0365 | [+0.0284, +0.0445] | 337 | sí | solo_wav2vec2 / solo_wav2vec2 |
| R8-O6@iid10 | secundaria | +0.0481 | [+0.0337, +0.0635] | +0.0291 | [+0.0210, +0.0376] | 337 | sí | concordante / concordante |
| F8-O6@ge05 | secundaria | +0.0471 | [+0.0327, +0.0615] | +0.0135 | [+0.0066, +0.0204] | 337 | sí | solo_wav2vec2 / solo_wav2vec2 |
| R8-O6@ge05 | secundaria | +0.0407 | [+0.0240, +0.0571] | +0.0117 | [+0.0044, +0.0187] | 337 | sí | solo_wav2vec2 / concordante |
| F8-O6@ge10 | secundaria | +0.0573 | [+0.0426, +0.0722] | +0.0230 | [+0.0152, +0.0310] | 337 | sí | discordante / solo_wav2vec2 |
| R8-O6@ge10 | secundaria | +0.0545 | [+0.0380, +0.0709] | +0.0220 | [+0.0143, +0.0299] | 337 | sí | solo_wav2vec2 / solo_wav2vec2 |

Lectura: E03, control de lengua: réplica de E01 sobre FLEURS en_us test y contraste entre lenguas emparejado por frase; diseñado después de conocer los resultados de E01 (solo los datos de inglés son nuevos); se comparan diferencias dentro de cada lengua, no la WER absoluta; hablantes distintos en cada lengua; unidad de análisis el audio en A y la frase en B. Un IC que incluye cero es inconcluso y no indica igualdad ni equivalencia (no hay margen fijado); la comparación con Opus es un control, no una prueba de no inferioridad.
