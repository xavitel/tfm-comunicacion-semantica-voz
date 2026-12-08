# E01 · run `e01-20261015T1504Z` (FLEURS es_419 test, con anexo 01)

Ejecutado el 15/10/2026 por encargo de Javier («lanza E01 cuando quieras»), siguiendo `work/e01-prep/RUNBOOK.md` y `work/e01-prep/amendment-01/RUNBOOK.md`. Protocolo `2de8f15f…`, anexo `4e2912e1…`, máscaras `2f5d1c20…`. VM `i-0d42b6d90be4caf04` (g6.2xlarge, NVIDIA L4, eu-south-2), encendida de 15:04 a 20:04 UTC; remoto en `/root/voiceexp-e01/e01-20261015T1504Z/`.

| Carpeta | Contenido |
|---|---|
| `driver/` | `ssm-lib.sh` (copia de la de 2C), guiones remotos `remote-e01-{00,10,20,30,40,50,90}-*.sh` y de sondeo |
| `logs/` | Salidas locales de SSM y de la evaluación local (`eval_local.*`, `eval_w2v_local.*`) |
| `s3-download/` | Paquete de resultados y hashes descargados de S3 |
| `run/` | Copia del run sin WAV (código, corpus, máscaras, informes de generación, ASR, logs remotos, `SHA256SUMS`), con `eval/` (paso 9) y `eval_w2v/` (A4) |
| `code.tgz`, `code.tgz.sha256` | Paquete de código subido a la VM (`eba0e245…`) |

## Cronología (UTC)

| Hora | Paso |
|---|---|
| 14:38–15:04 | `InsufficientInstanceCapacity` al arrancar; arranque al séptimo intento |
| 15:05–15:11 | Paso 0: código por trozos SSM (método de 2C; el rol de la VM no lee `listen/` de S3), hashes del protocolo (21 + 4) y del anexo (8 + 4) OK en la VM |
| 15:11–15:12 | Paso 1: 908 grabaciones de 348 frases; 879 pasan el QC; 0 frases excluidas por uso previo; 11 sin grabación elegible; **337 seleccionadas (103 mujeres, 234 hombres)** |
| 15:12–15:59 | Pasos 2–7: variantes limpias, máscaras (pérdida base realizada 5,0 / 10,1 / 4,9 / 10,1 %), ruta sin protección (G0 superada, 28 308 WAV), diagnóstico (identidades 12 132/12 132), principal (12 132 trabajos) y 29 319 trabajos ASR (= esperados) |
| 16:00–18:30 | Paso 8: ASR Whisper, 29 319 transcripciones (0,31 s de media) y muestra de determinismo (72) superada. En paralelo, A0–A1: venv-w2v (torch 2.6.0+cu124, transformers 4.49.0) y modelo verificado |
| ~18:27 | Volumen ampliado de 150 a 300 GB en caliente (Javier) |
| 18:30–19:36 | A2–A3: 17 187 trabajos (= esperados) y transcripciones del segundo receptor (0,23 s de media) y determinismo (72) superado |
| 19:36–19:56 | Cierre del paso 8: `SHA256SUMS` (33 810 entradas), paquete sin WAV (9,1 MB, `0ed5ebf3…`) y WAV (33 026, 14,6 GB, `c6643d7d…`) en `s3://largesc-lab-154281998833-20260812/listen/e01-20261015T1504Z/` |
| 20:04 | VM apagada |
| 20:05 | Paso 9 (local, una vez) y A4 (local, una vez), con Python 3.13.5 y numpy 2.3.5 |

## Incidencias operativas (sin efecto en el análisis)

1. **Transferencia del código.** Por trozos SSM en lugar de S3, porque el rol `LargeSCLabInstanceRole` solo lee `inputs/spanish/*`. Hash del paquete verificado en la VM antes de extraerlo.
2. **WAV no analizados retirados por disco.** Con 35 GB libres no cabían los ~49 000 WAV que generan los scripts existentes más el entorno del anexo. Tras el paso 4 se retiraron los 12 806 WAV de k8wp y Opus 12/24k, y tras el paso 6 los 4 044 de X8. El protocolo no los transcribe ni analiza y ningún paso posterior los lee (2C solo lee k2/k4/k8). Sus nombres y SHA-256 están en `run/logs/unanalysed_{lossy,x8}_wavs.{txt,sha256}`, y los informes de generación conservan su registro. Las puertas se calcularon antes de retirarlos.
3. **Orden de A0–A1.** Se ejecutaron después de la generación, en paralelo con el paso 8, para no agotar el disco. El RUNBOOK del anexo lo admite («como tarde, antes de A2»).
4. **Apagado programado.** Se saltó el apagado diario del 15/10 cambiando la fecha de inicio de `LargeSCLabDailyStop` al 16/10 01:00 Madrid (vuelve a actuar la noche del 16 al 17), con una red de seguridad única para el 16/10 08:00, que se borró al apagar la VM.
5. **Sello del log de empaquetado.** `logs/e01-50-package.out` no coincide con `SHA256SUMS` porque siguió escribiéndose después de calcular el sello, igual que en las campañas anteriores. Las demás 783 entradas sin WAV coinciden.

## Resultados (paso 9 y A4)

Puertas de E01 superadas y ningún brazo invalidado. **H1:** WER(U8) − WER(R8) = +0,118 [+0,103; +0,142] en iid10 (p de Holm < 0,001, **confirmada**) y +0,026 [−0,033; +0,078] en ge10 (p de Holm = 0,34, **inconclusa**). Detalle en `run/eval/SUMMARY.md`.

Anexo 01: receptor apto (WER del original 0,091 ≤ 0,30), cobertura y determinismo superados; 14 de 16 contrastes concordantes con Whisper, ninguno discordante, uno resuelto solo por Whisper (iid05 R8−O6) y otro solo por el segundo receptor (ge10 U8−R8, +0,049 [+0,043; +0,055]). Detalle en `run/eval_w2v/SUMMARY.md`. El anexo es descriptivo: no cambia el veredicto de H1 en ge10.

Coste orientativo: unas 5 h de VM (≈ 5 USD a la tarifa de 1,03 USD/h del informe de fase 0) y 14,6 GB de WAV en S3.
