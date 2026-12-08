# E01 · Anexo 01 · Segundo receptor ASR (e01-fleurs-es419-test-v1-amendment-01)

Receptor `jonatasgrosman/wav2vec2-xls-r-1b-spanish` @ `c5a0ece512e3…` (CTC voraz, sin modelo de lenguaje) · anexo `4e2912e11515…` · protocolo `2de8f15f55b8…` · máscaras `2f5d1c201a16…` · 337 audios ({'female': 103, 'male': 234}) · filas 17187 de 17187 · faltantes 0

Evaluador de sensibilidad, secundario y descriptivo. H1, Holm, veredicto, puertas y brazos de E01 se juzgan con Whisper en `eval/`; aquí no hay Holm ni veredicto.

## Puertas

- same_run_as_main_e01: superada
- asr_coverage_complete: superada
- asr_determinism_spot: superada
- receiver_fitness_original_wer: superada
- Aptitud: WER media del original limpio 0.091 (umbral 0.30; n 337 de 337): apto
- Determinismo: 24 de 24 trabajos de la muestra con 3 repeticiones; fallos 0
- Brazos invalidados (wav2vec2): ninguno · en E01 (Whisper): ninguno

## WER por condición y brazo (wav2vec2; media sobre audios y semillas; no comparable en absoluto con Whisper)

| Cond. | Brazo | WER | CER | WER por semilla | Hipótesis vacías |
|---|---|---|---|---|---|
| clean | original | 0.091 | 0.046 | — | 0.000 |
| clean | K8_clean | 0.177 | 0.076 | — | 0.000 |
| clean | O6_clean | 0.138 | 0.062 | — | 0.000 |
| iid05 | F8 | 0.318 | 0.146 | 0.322 / 0.319 / 0.315 | 0.000 |
| iid05 | R8 | 0.212 | 0.090 | 0.213 / 0.213 / 0.211 | 0.000 |
| iid05 | U8 | 0.287 | 0.127 | 0.286 / 0.291 / 0.283 | 0.000 |
| iid05 | O6 | 0.204 | 0.091 | 0.203 / 0.206 / 0.202 | 0.000 |
| iid10 | F8 | 0.451 | 0.226 | 0.451 / 0.462 / 0.440 | 0.000 |
| iid10 | R8 | 0.262 | 0.113 | 0.261 / 0.265 / 0.262 | 0.000 |
| iid10 | U8 | 0.397 | 0.189 | 0.394 / 0.407 / 0.389 | 0.000 |
| iid10 | O6 | 0.274 | 0.125 | 0.269 / 0.281 / 0.271 | 0.000 |
| ge05 | F8 | 0.292 | 0.143 | 0.286 / 0.297 / 0.292 | 0.000 |
| ge05 | R8 | 0.249 | 0.115 | 0.247 / 0.252 / 0.247 | 0.000 |
| ge05 | U8 | 0.275 | 0.132 | 0.271 / 0.280 / 0.273 | 0.000 |
| ge05 | O6 | 0.202 | 0.101 | 0.201 / 0.203 / 0.202 | 0.000 |
| ge10 | F8 | 0.404 | 0.213 | 0.404 / 0.407 / 0.402 | 0.000 |
| ge10 | R8 | 0.327 | 0.158 | 0.330 / 0.326 / 0.324 | 0.000 |
| ge10 | U8 | 0.376 | 0.194 | 0.378 / 0.374 / 0.375 | 0.000 |
| ge10 | O6 | 0.273 | 0.142 | 0.275 / 0.269 / 0.273 | 0.000 |

## Contrastes (a − b en WER; bootstrap por audio, 3 semillas promediadas) y concordancia con Whisper

| Cond. | Contraste | Δ wav2vec2 | IC 95 % | p | Δ Whisper | IC 95 % Whisper | Concordancia |
|---|---|---|---|---|---|---|---|
| iid05 | U8-R8 | +0.0742 | [+0.0682, +0.0801] | 0.0000 | +0.0622 | [+0.0486, +0.0853] | concordante |
| iid05 | F8-R8 | +0.1059 | [+0.0987, +0.1134] | 0.0000 | +0.0868 | [+0.0688, +0.1135] | concordante |
| iid05 | F8-O6 | +0.1148 | [+0.1062, +0.1241] | 0.0000 | +0.0743 | [+0.0563, +0.1018] | concordante |
| iid05 | R8-O6 | +0.0089 | [-0.0019, +0.0196] | 0.0960 | -0.0125 | [-0.0185, -0.0067] | solo_whisper |
| iid10 | U8-R8 | +0.1342 | [+0.1266, +0.1416] | 0.0000 | +0.1183 | [+0.1034, +0.1418] | concordante |
| iid10 | F8-R8 | +0.1886 | [+0.1802, +0.1967] | 0.0000 | +0.1956 | [+0.1658, +0.2311] | concordante |
| iid10 | F8-O6 | +0.1771 | [+0.1674, +0.1865] | 0.0000 | +0.1648 | [+0.1352, +0.2036] | concordante |
| iid10 | R8-O6 | -0.0116 | [-0.0217, -0.0007] | 0.0340 | -0.0308 | [-0.0377, -0.0240] | concordante |
| ge05 | U8-R8 | +0.0259 | [+0.0219, +0.0302] | 0.0000 | +0.0258 | [+0.0191, +0.0330] | concordante |
| ge05 | F8-R8 | +0.0429 | [+0.0382, +0.0477] | 0.0000 | +0.0510 | [+0.0347, +0.0741] | concordante |
| ge05 | F8-O6 | +0.0895 | [+0.0806, +0.0986] | 0.0000 | +0.0634 | [+0.0471, +0.0862] | concordante |
| ge05 | R8-O6 | +0.0467 | [+0.0369, +0.0571] | 0.0000 | +0.0124 | [+0.0062, +0.0183] | concordante |
| ge10 | U8-R8 | +0.0490 | [+0.0432, +0.0546] | 0.0000 | +0.0262 | [-0.0325, +0.0782] | solo_wav2vec2 |
| ge10 | F8-R8 | +0.0776 | [+0.0718, +0.0835] | 0.0000 | +0.0700 | [+0.0151, +0.1163] | concordante |
| ge10 | F8-O6 | +0.1315 | [+0.1228, +0.1416] | 0.0000 | +0.1144 | [+0.0801, +0.1542] | concordante |
| ge10 | R8-O6 | +0.0539 | [+0.0436, +0.0643] | 0.0000 | +0.0444 | [+0.0038, +0.0974] | concordante |

Recuento: concordante 14 · discordante 0 · solo_whisper 1 · solo_wav2vec2 1 · ambos_inconclusos 0 · no_valido 0 · sin_clasificar 0

Lectura: anexo secundario y descriptivo: segundo receptor de otra familia (codificador autosupervisado + CTC, sin modelo de lenguaje) como evaluador de sensibilidad; no cambia H1, Holm, veredicto, puertas ni brazos de E01, que se juzgan con Whisper; la WER absoluta no es comparable con la de Whisper y no se compara. «concordante»: ambos IC excluyen 0 con el mismo signo; «discordante»: con signo opuesto; «solo_…»: solo uno lo excluye; un IC que incluye 0 es inconcluso y no indica equivalencia.
