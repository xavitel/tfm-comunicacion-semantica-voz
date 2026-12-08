# Código y resultados del TFM: instantánea sin audio ni corpus privado

Material de apoyo del Trabajo Fin de Máster «Hacia la comunicación semántica: transmisión
progresiva de voz y protección selectiva en condiciones de red adversas» (Javier Espejo
Garrido, Máster Universitario en Inteligencia Artificial, UNIR). Es la copia que el Anexo A
de la memoria pone a disposición del tribunal: contiene el código del banco experimental,
los protocolos congelados y, para cada ejecución, los manifiestos, las máscaras de pérdidas,
las transcripciones del reconocedor, las tablas por audio y agregadas, los registros y los
sellos de integridad.

No contiene audio, ni tokens a partir de los cuales pueda reconstruirse, ni grabaciones o
transcripciones privadas. Tampoco contiene credenciales.

## Estructura

- `largesc-mimi-lab/src`, `scripts` y `tests`: biblioteca, guiones de cada fase y pruebas
  automáticas.
- `largesc-mimi-lab/work/claude-runs`: informes de las fases de desarrollo, con los comandos
  que regeneran sus tablas.
- `largesc-mimi-lab/work/e01-prep` y `e03-prep`: protocolos congelados de la evaluación
  independiente y del control de lengua, con sus anexos y guiones de ejecución.
- `largesc-mimi-lab/work/*-results` y `asr-sensitivity-…`: un directorio por ejecución, con
  la copia del código que se ejecutó.
- `INSTANTANEA/`: manifiesto de esta copia, lista de lo excluido y herramientas para
  reconstruirla y comprobarla.

## Correspondencia con el Anexo A

| Ejecución de la memoria | Directorio bajo `largesc-mimi-lab/work/` | Informe |
|---|---|---|
| Fase 0 | `phase0-results/phase0d-20260901T2015Z` | `claude-runs/phase0-d-vm-validation.md` |
| Fase 1 | `phase1-results/phase1-20260902T1630Z` | `claude-runs/phase1-clean-semantic-benchmark.md` y `phase1-statistical-addendum.md` |
| Fase 2 | `phase2-results/phase2a-20260902T1900Z` y `…-addendum` | `claude-runs/phase2a-adaptive-semantic-transmission.md` y `phase2a-methodological-addendum.md` |
| Fase 3 | `phase2-results/phase2b0-20260902T2115Z` | `claude-runs/phase2b0-variable-k-decoding-probe.md` |
| Fase 4 | `phase2-results/phase2b-lite-20260902T2150Z` y `…-addendum` | `claude-runs/phase2b-lite-loss-resilience.md` y `phase2b-lite-statistical-addendum.md` |
| Fase 5 | `phase2c-prep` y `phase2-results/phase2c-20260904T1735Z` | `claude-runs/phase2c-tier1-protection.md` |
| Sensibilidad del receptor | `asr-sensitivity-largev3-20260912T1109Z` | `report/ADDENDUM_SENSIBILIDAD_ASR_LARGEV3.md` en ese directorio |
| Evaluación independiente | `e01-prep` y `e01-results/e01-20261015T1504Z` | `README.md` y `run/eval/SUMMARY.md` en ese directorio |
| Control de lengua, primer intento | `e03-results/e03-20261110T2214Z` | Solo registros; no se analiza |
| Control de lengua | `e03-prep` y `e03-results/e03-20261110T2307Z` | `README.md` y `run/eval/SUMMARY.md` en ese directorio |

## Qué se ha excluido

`INSTANTANEA/EXCLUSIONES.csv` lista cada fichero excluido de los directorios anteriores, con
su tamaño, su SHA-256 y el motivo. Los motivos son seis:

- **Audio.** Los WAV generados y los canónicos de los corpus. Ocupan varios gigabytes por
  campaña, se archivan aparte y se identifican por su hash en el sello de cada ejecución.
- **Tokens y pesos.** Los índices de MIMI de cada audio y los mensajes del contenedor que
  los transportan, porque decodificados devuelven la voz.
- **Paquetes.** Archivos comprimidos y contenido codificado en base64 de las descargas del
  almacenamiento, que duplican lo anterior.
- **Corpus privado.** Durante el desarrollo, las fases 0 y 2 incluyeron además comprobaciones
  con un pequeño conjunto de grabaciones privadas autorizadas. Esos datos y sus resultados no
  forman parte del TFM, que se apoya solo en MInDS-14 y FLEURS, y no están en esta copia. Los
  informes y los sellos de esas fases conservan su mención y los nombres de los ficheros
  retirados, sin transcripciones ni resultados por grabación.
- **Material fuera del alcance.** El estudio con oyentes, que la memoria deja como trabajo
  futuro, y exploraciones ajenas a la comparativa.
- **Registros de sesión y temporales.**

Tras aplicar esas reglas, el constructor busca en todo lo seleccionado secuencias de seis
palabras procedentes de las transcripciones y de las hipótesis del reconocedor del material
privado, y descarta cualquier fichero que contenga alguna. En esta copia no hubo ninguno.

## Integridad

`INSTANTANEA/MANIFEST.sha256` recoge el SHA-256 de todos los ficheros de esta copia, en el
formato de `sha256sum`. Todos son idénticos byte a byte a los del laboratorio, con una
excepción: las tablas por audio de la evaluación independiente y del control de lengua
(`run/eval/rows.csv`) superan el tamaño por fichero que admite el alojamiento y se guardan
en gzip. Para restaurarlas y comprobar que coinciden con su sello:

```
python INSTANTANEA/restaurar_comprimidos.py
```

Los sellos de cada ejecución (`SHA256SUMS`) no se han modificado. Siguen listando los WAV,
los tokens y los paquetes que aquí faltan, de modo que quien disponga del archivo de audio
puede comprobarlo contra ellos. Unos pocos registros se escribieron segundos después de
calcular el sello de su campaña y no coinciden con él, como indica el Anexo A.

## Pruebas

Las pruebas de la evaluación independiente y del control de lengua comprueban, entre otras
cosas, que el código y los ficheros congelados coinciden con los hashes de sus protocolos.
Con las tablas restauradas:

```
cd largesc-mimi-lab
python -m pytest tests/test_e01.py tests/test_e01_scripts.py tests/test_e01a1.py tests/test_e01a1_scripts.py tests/test_e03.py tests/test_e03_level.py tests/test_e03_level_scripts.py tests/test_e03_protocol.py tests/test_e03_scripts.py
```

El resto del conjunto necesita las dependencias de `requirements.txt` (entre ellas torch,
torchaudio y streamlit). La prueba del manifiesto de identidad, de una exploración ajena a
la comparativa, lee un fichero del material privado y no puede pasar en esta copia.

## Datos públicos y atribución

Los resultados proceden de dos corpus públicos con licencia Creative Commons de atribución
4.0: MInDS-14 (`PolyAI/minds14`, revisión `40ce77cb…`) y FLEURS (`google/fleurs`, revisión
`437d9e66…`). Esta copia incluye sus identificadores, los textos de referencia y las
transcripciones automáticas, no el audio. Las particiones se reconstruyen desde los
manifiestos con la semilla registrada.

## Identificadores de infraestructura

Los registros y algunos guiones de lanzamiento nombran el depósito de almacenamiento y la
máquina virtual que se usaron. Son identificadores, no credenciales, y se conservan para no
alterar ficheros sellados.

## Cómo se construyó

`INSTANTANEA/construir_instantanea.py` selecciona por lista de inclusión, aplica las reglas
anteriores y escribe el manifiesto. Lee el laboratorio sin modificarlo.
