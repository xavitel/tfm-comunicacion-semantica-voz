# E03 · run `e03-20261110T2307Z` (FLEURS en_us test, control de lengua, con anexo 01)

Ejecutado la noche del 10 al 11/11/2026 por encargo de Javier, siguiendo `work/e03-prep/RUNBOOK.md` y `work/e03-prep/amendment-01/RUNBOOK.md`. Protocolo `fbb2b4ba…` (congelado el 10/11 a las 22:13:56 UTC), anexo 01 `64f4b88c…` (congelado el 10/11 a las 23:05:08 UTC), máscaras `1e53af4c…`. VM `i-0d42b6d90be4caf04` (g6.2xlarge, NVIDIA L4, eu-south-2), encendida de 23:08 a 03:25 UTC; remoto en `/root/voiceexp-e03/e03-20261110T2307Z/`.

| Carpeta | Contenido |
|---|---|
| `code.tgz`, `code.tgz.sha256` | Paquete de código subido a la VM (`45be7e26…`) |
| `logs/` | Salidas locales de SSM, del vigilante y de la evaluación local (`eval_local.*`, `level_sensitivity_local.*`) |
| `s3-download/` | Paquete de resultados (`37c5463f…`) y hashes descargados de S3 |
| `run/` | Copia del run sin WAV, con `eval/` (evaluación congelada y sensibilidad del anexo) |

## Run anterior, detenido

`../e03-20261110T2214Z/` es el primer intento con el protocolo sin anexo. Se detuvo en el paso 2 (variantes limpias) sin transcripciones ni máscaras: 71 de los 249 audios seleccionados no superaron las puertas de la generación, porque las grabaciones de FLEURS en_us test son WAV en coma flotante con una ganancia muy baja (mujeres: RMS mediana de −61,9 dBFS) y el banco convierte a PCM de 16 bits sin normalizar. Sus diagnósticos están en `logs/incidencia-paso2__*.out` y cuatro grabaciones originales, con tres copias amplificadas, en `escucha/`. No se analiza. El anexo 01 iguala el nivel de cada grabación inglesa a −24,2 dBFS de RMS antes del control de calidad.

## Cronología (UTC)

| Hora | Paso |
|---|---|
| 21:54–22:25 | VM encendida para el primer run; detenido en el paso 2 y VM apagada por el vigilante |
| 22:34–22:44 | VM encendida para leer el error y medir los niveles del shard; apagada a la espera de decisión |
| 23:05 | Anexo 01 congelado, tras la aprobación de Javier |
| 23:08–23:11 | Arranque (tercer intento por falta de capacidad), código por trozos SSM y paso 0: 151 GB libres, hashes de E01 (21 + 4), de su anexo (8 + 4), de E03 (28 + 4) y del anexo de E03 (5 + 4) correctos |
| 23:11 | Paso 1 con igualación de nivel: 637 de 647 grabaciones pasan el control de calidad; 347 seleccionadas (227 mujeres, 120 hombres); 337 frases compartidas con E01 y 10 solo en inglés; 2 audios con alguna muestra limitada y 3 reescalados por pico tras el remuestreo |
| 23:11–23:52 | Pasos 2–7: variantes limpias (347 de 347), máscaras, ruta sin protección (G0), protección y 30 883 trabajos ASR; retirados con nombre y SHA-256 registrados 13 186 WAV de k8wp y Opus 12/24k y 4 164 de X8 |
| 23:53–02:14 | Paso 8: Whisper en inglés, 30 883 transcripciones (0,27 s de media) y muestra de determinismo superada; en paralelo, entorno y modelo del segundo receptor |
| 02:14–02:17 | Paso condicional: 674 WAV K2 y K4 limpios de E01, presentes y conformes a su sello, transcritos en español |
| 02:17–03:09 | Segundo receptor inglés: 17 697 transcripciones (0,17 s de media) y determinismo superado |
| 03:09–03:24 | `SHA256SUMS` (34 804 entradas), paquete sin WAV (9,2 MB) y WAV (12,6 GB, `33e5d867…`) en `s3://largesc-lab-154281998833-20260812/listen/e03-20261110T2307Z/` |
| 03:25–03:31 | VM apagada por el vigilante; estado «stopped» comprobado |
| 03:32 | Evaluación local, una sola vez, y sensibilidad del anexo, una sola vez (Python 3.13.5, numpy 2.3.5) |

## Incidencias operativas (sin efecto en el análisis)

1. **Empaquetado del primer intento.** `make-code-package.sh` no admite la ruta relativa que indica el RUNBOOK principal; falló en local sin llegar a la VM y se relanzó con ruta absoluta. El anexo usa `make-code-package-a01.sh`, que la resuelve.
2. **Apagado programado.** Se saltó el apagado diario de la noche del 10 al 11/11 con la fecha de inicio de `LargeSCLabDailyStop` al 11/11 00:30 de Madrid (vuelve a actuar la noche del 11 al 12), por autorización de Javier. Sin red de seguridad adicional ni cambios en el volumen.
3. **Sello del log de empaquetado.** `logs/e03-50-package.out` no coincide con `SHA256SUMS` porque siguió escribiéndose después de calcular el sello, como en E01. Las otras 797 entradas sin WAV coinciden.

## Resultados

Todas las puertas superadas y ningún brazo invalidado; segundo receptor apto (WER del original 0,150). Detalle en `run/eval/SUMMARY.md` y `run/eval/LEVEL_SENSITIVITY.md`.

- **A, réplica en inglés.** H1-en confirmada en las dos condiciones: WER(U8) − WER(R8) = +0,150 [+0,120; +0,183] en iid10 y +0,109 [+0,062; +0,158] en ge10 (p de Holm < 0,001 en ambas). Segundo receptor: 14 de 16 contrastes concordantes y ninguno discordante.
- **B, contraste entre lenguas (337 frases).** De la familia primaria solo L1 da diferencia tras Holm: el coste del códec en limpio es menor en español (+0,017) que en inglés (+0,031), con −0,015 [−0,023; −0,006] y p de Holm 0,010; el control con Opus no distingue las lenguas (+0,006 [−0,004; +0,016]). L2 y L3 quedan inconclusas en iid10 y ge10 (p de Holm entre 0,076 y 0,761).
- **Capas en limpio (descriptivo, solo Whisper).** Con dos capas el español pierde mucho más que el inglés respecto a ocho: +0,280 frente a +0,108, diferencia +0,172 [+0,129; +0,227]. Con cuatro, +0,013 [−0,001; +0,026].

Coste orientativo: unas 5 h de VM en total entre los tres encendidos (≈ 5 USD a 1,03 USD/h) y 12,6 GB de WAV en S3.
