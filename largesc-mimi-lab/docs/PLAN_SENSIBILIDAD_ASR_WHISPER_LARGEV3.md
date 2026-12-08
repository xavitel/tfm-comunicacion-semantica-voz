# Plan de sensibilidad ASR: Whisper large-v3

> Versión 1.1 (2026-09-12). Revisado conjuntamente tras verificar el estado real de la VM y de los artefactos. Los cambios respecto a la v1.0 están en las secciones nuevas y en el resto del texto marcados con **[v1.1]**.

## Propósito

Comprobar si las conclusiones experimentales cambian de forma material al sustituir la transcripción histórica con `faster-whisper large-v3-turbo` por `large-v3` completo. El análisis aísla el efecto del ASR: reutiliza los WAV ya emitidos y no vuelve a ejecutar MIMI, la simulación de red ni la política adaptativa.

## Qué se transcribe y por qué **[v1.1]**

Whisper no genera la verdad terreno: es el **receptor** del experimento. Las referencias textuales vienen del propio dataset y no se recalculan:

- FLEURS es_419: transcripción humana (sostiene WER/CER).
- MInDS-14: texto de Google ASR 1-best según Gerz et al. (2021), no humano; su WER es auxiliar. Las etiquetas de intención sí son de referencia. Ambos datasets están fijados por revisión Parquet y hash de shards (informe de Fase 1, §4).

Lo que se pasa por Whisper es el audio **después** del canal (MIMI K=1/2/4/8, Opus 6k/12k/24k, pérdidas, protección) y se compara con esa referencia fija. La condición `original` (audio canónico sin códec) también se transcribe porque es el control emparejado: mide el suelo de error del propio ASR (Turbo: WER 0,031 en FLEURS, accuracy 0,986 en MInDS) y permite expresar cada condición como Δ frente al original. Los trabajos `original` son unos 600 de los 22 059 (≈ 2,7 %); el resto son salidas del experimento. En la sensibilidad hay que repetir también los originales con `large-v3`, porque el suelo cambia con el modelo y las Δ deben ser internas a cada ASR.

## Decisiones ya tomadas

- Alcance: todos los resultados históricos principales, incluidos canal limpio, evaluación sellada, pérdidas y protección.
- Ejecución: máquina con GPU, en `float16`.
- Modelo nuevo: Whisper `large-v3` completo.
- Comparación: contra los resultados históricos de `large-v3-turbo`; no se sobrescriben ni se recalibran.
- Configuración emparejada: español, `beam_size=5`, temperatura 0, VAD desactivado y sin contexto de texto previo.
- Repeticiones: se conserva el número histórico de cada conjunto; tres pasadas donde el histórico tenía tres, una donde tenía una.
- Entrega: informe de sensibilidad independiente. Las conclusiones históricas solo se modifican si la comparación demuestra un cambio material.
- **[v1.1]** Orden de ejecución: primero la repetición 1 de todos los bloques (19 353 trabajos), después las repeticiones 2 y 3 de los bloques que las tenían (2 706 trabajos). Así la comparación principal queda completa aunque se agote la ventana.
- **[v1.1]** Prueba piloto obligatoria antes del lote (fase 3b).
- **[v1.1]** Reparto de roles: ejecuta Claude Opus; Claude Fable verifica el resultado a posteriori (hashes, cobertura, rescoring, informe).
- **[v1.1]** Corpus privado de 2A: el usuario lo declara no sensible; se sube una vez a S3 y a la VM y se conserva (ver «Estado verificado de los insumos»).
- **[v1.1]** El usuario autoriza instalar en la VM lo que haga falta, incluida la descarga única de `Systran/faster-whisper-large-v3` a la caché HF de root. Sigue prohibido tocar el venv de MIMI, los scripts `publish-*.ps1` y el estado de la instancia (start/stop/reboot, SG).

## Inventario de alcance

| Bloque | Trabajos ASR históricos | Repeticiones históricas |
|---|---:|---:|
| Fase 1, campaña limpia | 800 | 3 |
| Fase 1, validación | 85 | 3 |
| Fase 2A, privada | 128 | 3 |
| Fase 2A, validación pública | 340 | 3 |
| Fase 2B-Lite, pérdidas | 8.400 | 1 |
| Fase 2C, diagnóstico | 1.200 | 1 |
| Fase 2C, principal | 8.400 | 1 |

El historial suma aproximadamente 22.000 transcripciones. No son 22.000 fuentes de audio independientes: muchas son variantes de una misma frase bajo condiciones de capa, pérdida, semilla o protección diferentes.

## Fases de ejecución

1. **Auditoría previa de insumos.** Leer los manifiestos ASR históricos, deduplicar rutas y comprobar existencia, tamaño y hash de cada WAV **en la VM**, contrastando con los `SHA256SUMS` locales de cada campaña (`run/SHA256SUMS` de Fase 1, 2B-Lite y 2C; `RESULTS.SHA256SUMS` del privado; `inputs/phase1-input-hashes.sha256` y el `SHA256SUMS` remoto para la validación de 2A). No regenerar automáticamente los que falten. **[v1.1]**
2. **Recuperación verificable.** Solo si la auditoría encuentra huecos (a 12-sep no se esperan salvo el bloque privado). Si faltan WAV, localizarlos en artefactos o copias existentes y registrar origen y hash. Si un subconjunto no puede recuperarse, detener ese bloque y declararlo explícitamente; no sustituirlo por audios regenerados sin una decisión metodológica documentada.
3. **Prueba de humo.** Ejecutar tres WAV representativos con `large-v3` completo para verificar GPU, idioma, formato de salida y compatibilidad del script. Guardar el tiempo real y actualizar la estimación de duración.
3b. **Prueba piloto [v1.1].** Ejecutar la Fase 1 completa a una repetición (validación 85 + campaña 800 = 885 trabajos, ≈ 6,45 h de audio) con `large-v3`, montar el run sombra, pasar `phase1-evaluate.py --mode gates` y `--mode campaign`, y comparar con Turbo (WER por K, accuracy de intención, puertas 1 y 2). Registrar segundos por trabajo y extrapolar a los 22 059. Criterio de continuación: puertas superadas con `large-v3`, evaluadores funcionando sobre el run sombra sin editar código histórico, y tiempo extrapolado dentro de la ventana. Si algo falla, parar y revisar conjuntamente antes del lote.
4. **Lote completo.** Ejecutar cada manifiesto con sus repeticiones históricas. Guardar JSONL reanudable, informe de entorno, versión y hash del modelo en un directorio nuevo de sensibilidad; nunca dentro de ejecuciones históricas.
5. **Rescoring primario.** Recalcular las métricas históricas de transcripción, intención, acierto y tráfico sobre las salidas nuevas, sin cambiar la política ni sus umbrales. **[v1.1]** Los evaluadores escriben dentro del run (`phase1-evaluate.py` en `--run-dir`; `phase2b-evaluate.py` y `phase2c-evaluate.py` leen `asr/` bajo `--run`): construir **runs sombra** en la carpeta de sensibilidad (enlaces o copias de manifiestos, corpus y planes; `asr/` con las salidas `large-v3`) y evaluar allí. Respetar la cadena de dependencias: Fase 1 → 2A → 2B-Lite (produce `eval/rows.csv`) → 2C.
6. **Análisis contrafactual secundario.** Solo si se conservan todos los estados necesarios por etapa, aplicar la regla congelada de Fase 2A usando el receptor `large-v3`. No ajustar umbrales ni elegir una política nueva.
7. **Comparación y trazabilidad.** Comparar Turbo y large-v3 por bloque, condición, semilla y confianza; cuantificar cambios de conclusión y señalar diferencias deterministas o no deterministas. **[v1.1]** Incluir una comprobación puntual de determinismo de `large-v3` (repetir un subconjunto pequeño de 2B-Lite y 2C, como hicieron `lossy_spot3` y `main_spot3`).
8. **Informe.** Crear un addendum con tabla de cobertura, configuración, tiempos GPU, métricas pareadas, cambios de decisión y límites. Actualizar la documentación de estado solamente con resultados ya auditados.

## Criterios de aceptación

- Cada WAV utilizado está asociado a un manifiesto, hash y procedencia verificable.
- Las salidas nuevas están separadas de los resultados Turbo y permiten reanudar sin duplicar filas.
- La cobertura coincide con el manifiesto histórico o enumera de forma precisa las exclusiones.
- El informe deja claro si `large-v3` mejora transcripción, intención o las conclusiones de eficiencia/protección.
- No se modifica la política histórica, no se reentrena ningún componente y no se inicia el estudio humano.

## Estado verificado de los insumos (12-sep-2026) **[v1.1]**

Sustituye al «riesgo actual conocido» de la v1.0. La comprobación por SSM de las 10:02 UTC muestra que los WAV históricos siguen íntegros en la VM, por lo que **no hace falta recuperar ni regenerar** nada para los bloques públicos:

| Bloque | WAV en la VM | Hashes disponibles en local | Copia adicional |
|---|---:|---|---|
| Fase 1 (`/root/voiceexp-phase1/phase1-20260902T1630Z`) | 1 328 | `run/SHA256SUMS` (1 278 WAV) | S3 `listen/phase1-…-full.tgz` |
| 2A validación pública (`/root/voiceexp-phase2/phase2a-20260902T1900Z`) | 680 | `SHA256SUMS.validation-k2k4` (170) + `SHA256SUMS` remoto | — |
| 2B-Lite (`/root/voiceexp-phase2/phase2b-lite-20260902T2150Z`) | 9 000 | `run/SHA256SUMS` (9 000 WAV) | S3 `listen/phase2b-lite-…-wavs.tgz` (2,95 GB) |
| 2C (`/root/voiceexp-phase2/phase2c-20260904T1735Z`) | 9 654 | `run/SHA256SUMS` (9 654 WAV) | S3 `listen/phase2c-…-wavs.tgz` (3,18 GB) |
| 2A privado | 0 (limpiado tras 2A; se vuelve a subir y se conserva, ver abajo) | `RESULTS.SHA256SUMS` (128 WAV, en local) | se creará en S3 `inputs/spanish/private-variants/` |

Localmente solo están los WAV de Fase 1 (1 342) y del privado (128); 2A validación, 2B-Lite y 2C no tienen WAV locales, lo cual es irrelevante porque el ASR se ejecuta en la VM.

**Bloque privado de 2A (128 clips, 384 transcripciones): decisión del usuario (12-sep-2026).** El usuario declara que el corpus privado (`voiceexp-whatsapp-pilot-v1`, 16 clips × 8 condiciones, 38 MB en `work/phase2-results/phase2a-20260902T1900Z/private/vm-results/variants/`) **no contiene material sensible** y autoriza subirlo una vez a la VM y **dejarlo allí**, sin el ciclo de borrado del trabajo privado de 2A. Procedimiento: subir cifrado (`--sse AES256`) a `s3://largesc-lab-154281998833-20260812/inputs/spanish/private-variants/phase2a-20260902T1900Z/`, descargar en la VM a `/root/voiceexp-phase2/phase2a-20260902T1900Z-private/variants/`, verificar los 128 SHA-256 contra `RESULTS.SHA256SUMS` local antes de transcribir, y conservar copia en S3 y en la VM. El manifiesto de trabajos es `private/vm-results/variants/asr_jobs_campaign.jsonl` (128 filas, 3 repeticiones históricas). No hace falta el script `phase2-private-job.py` ni un envoltorio: el ASR se lanza con `phase1-asr.py` como en el resto de bloques. Este cambio de política queda registrado aquí y en la memoria del proyecto; las reglas del curador (nada privado por SSM) siguen vigentes para cualquier corpus privado futuro que no haya recibido esta declaración.

Otros hechos verificados: GPU L4 con 23 GB libres, driver 595.91; 38 GB libres en disco; `venv-asr` con faster-whisper 1.2.1 y ctranslate2 4.8.1; `large-v3` resuelve a `Systran/faster-whisper-large-v3` y **no está en la caché** (solo `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, snapshot `0a363e91…`); Hugging Face es accesible desde la VM. El script fuerza `HF_HUB_OFFLINE=1`, así que la descarga es un paso explícito previo con la variable desactivada, una sola vez, registrando revisión y SHA-256 de `model.bin`.

## Estimación **[v1.1]**

El histórico son 22 059 transcripciones (19 353 a repetición 1 más 2 706 de repeticiones 2 y 3) sobre 58,7 h de audio; a Turbo le costaron 1,73 h de GPU (≈ 0,27–0,29 s por trabajo, RTF ≈ 0,03). `large-v3` comparte el codificador pero tiene 32 capas de decodificador frente a 4, así que con `beam_size=5` se espera un factor 4–6: unas 7–10 h de GPU. La ventana operativa llega hasta el lunes 14-sep a las 00:00 Europe/Madrid (parada única programada; la parada diaria de las 21:00 está desactivada y debe reactivarse al terminar). El tiempo definitivo se fija con el piloto medido.

## Perfil de ejecución **[v1.1]**

Ejecuta Claude Opus tras la validación conjunta del plan; Claude Fable verifica el resultado (cobertura contra manifiestos, hashes, rescoring independiente e informe). El ejecutor trabaja sobre GPU, resultados sellados y artefactos históricos, priorizando trazabilidad sobre velocidad. Operativa remota: solo `aws ssm send-command` (script en base64, ver `driver/ssm-lib.sh` de Fase 1), pasos largos con `ssm_start_bg`/`ssm_poll`, salida a fichero y checkpoint por manifiesto. Retorno de resultados por S3 en `s3://largesc-lab-154281998833-20260812/listen/<run-id-sensibilidad>/` con `SHA256SUMS`, siguiendo el patrón autorizado en fases anteriores.

## Mapa de trabajo para quien lo ejecute

Todas las rutas siguientes son relativas a la raíz `C:\Users\Javier Espejo\Downloads\VoiceExp\largesc-mimi-lab`.

| Recurso | Ruta | Uso obligatorio |
|---|---|---|
| Script ASR reanudable | `scripts/phase1-asr.py` | Ejecuta el lote; acepta varios `--jobs`, omite los pares `job_id`/repetición ya terminados y conserva el informe de entorno. |
| Dependencias ASR | `requirements-phase1-asr.txt` | Crear o recuperar un entorno ASR aislado. No modificar el entorno de MIMI. |
| Resultados limpios | `work/phase1-results/phase1-20260902T1630Z/` | Manifiestos, WAV disponibles y ASR histórico de campaña y validación. |
| Resultados adaptativos | `work/phase2-results/phase2a-20260902T1900Z/` | Política congelada, evaluación sellada, variantes y verificación. |
| Resultados de pérdidas | `work/phase2-results/phase2b-lite-20260902T2150Z/` | Manifiestos y resultados 2B-Lite. |
| Resultados de protección | `work/phase2-results/phase2c-20260904T1735Z/` | Manifiestos y resultados 2C. |
| Evaluadores y verificadores | `scripts/phase1-evaluate.py`, `scripts/phase1-verify-run.py`, `scripts/phase2-evaluate-policy.py`, `scripts/phase2b-evaluate.py`, `scripts/phase2c-evaluate.py` | Reutilizar para recalcular y comprobar resultados, sin editar los originales. |
| Relatos metodológicos | `work/claude-runs/phase1-clean-semantic-benchmark.md`, `work/claude-runs/phase2a-adaptive-semantic-transmission.md`, `docs/ESTADO_Y_PLAN_EXPERIMENTAL.md` | Leer antes de ejecutar; contienen decisiones, límites e incidencias verificadas. |

Crear una única carpeta nueva, por ejemplo `work/asr-sensitivity-largev3-AAAAmmddTHHMMZ/`, con estos subdirectorios: `inventory/`, `smoke/`, `asr/`, `metrics/`, `verification/`, `logs/` y `report/`. No escribir dentro de las carpetas de resultados históricos.

El ejecutor debe localizar los JSONL bajo los directorios `run/asr/` de cada campaña y generar en `inventory/` una tabla con: manifiesto, número de filas, repetición histórica, ruta WAV, existencia, tamaño, SHA-256 y origen de recuperación. Esa tabla es la entrada efectiva del lote.

## Lecciones de ejecuciones anteriores

| Incidencia observada | Qué se hizo entonces | Regla para esta sensibilidad |
|---|---|---|
| Los experimentos reutilizan variantes ya emitidas, y no siempre todas permanecen en el árbol local. | Se conservaron manifiestos y verificadores; los resultados de cada fase documentan sus artefactos. | Inventariar y recuperar primero. Nunca regenerar un WAV ausente silenciosamente, porque cambiaría el objeto de la comparación. |
| La tarea privada se interrumpió por un apagado programado de la máquina remota. | Se comprobó limpieza remota, se reanudó solo la parte privada y se validó que la parte pública no había cambiado mediante hashes. | Antes de un lote largo, revisar la programación de la GPU, usar salida reanudable y registrar un checkpoint al finalizar cada manifiesto. |
| Ejecutar modelos o dependencias en el entorno equivocado puede contaminar MIMI o cargar módulos incompatibles. | Fase 1 usó entornos aislados para ASR y auxiliares; el script registra intérprete, versiones, `sys.path` y comprueba sombreado. | Mantener un entorno ASR separado y ejecutar el preflight del script antes de gastar GPU. |
| El script histórico se ejecuta con `HF_HUB_OFFLINE=1`. | Funcionó con un snapshot de modelo ya disponible en caché. | Comprobar y documentar el snapshot de `large-v3` antes del smoke; si hay que descargarlo, hacerlo una sola vez de forma explícita y registrar hash/versión. |
| Algunas métricas automáticas no son verdad terreno: el ASR puede fallar ya sobre el original. | Se mantuvieron WER y clasificación como señales automáticas y se dejó la escucha humana como validación posterior. | No interpretar una mejora de Whisper como prueba de comprensión humana ni usarla para cancelar el estudio humano. |
| La política adaptativa está congelada y el sellado debe permanecer intacto. | En 2A se recalcularon señales sobre transcripciones existentes sin repetir inferencia ni ajustar umbrales; los hashes verificaron integridad. | El análisis large-v3 debe ser derivado y separado: no sobrescribe transcripciones Turbo, no retoca umbrales y no presenta resultados contrafactuales como una nueva política entrenada. |
| La repetición sirve para detectar efectos de orden o estado, no para multiplicar artificialmente muestras. | Los lotes con tres repeticiones hicieron pasadas completas por todos los audios y resultaron deterministas. | Mantener exactamente las repeticiones históricas y compararlas; no convertirlas en observaciones independientes. |

## Preflight mínimo antes de consumir GPU

1. Comprobar GPU, VRAM libre, versión CUDA y espacio local para resultados y caché.
2. Descargar una sola vez `Systran/faster-whisper-large-v3` a la caché HF de root (autorizado el 12-sep-2026) con `HF_HUB_OFFLINE` desactivado solo en ese paso; anotar revisión del snapshot, tamaño y SHA-256 de `model.bin` en `inventory/`. Verificar después que el snapshot es accesible desde `venv-asr` con `local_files_only=True`.
3. Ejecutar `phase1-asr.py --help` y revisar el informe de preflight para confirmar configuración española emparejada.
4. Construir y revisar el inventario de WAV. La cobertura no puede ser una cifra estimada: debe salir de hashes y rutas existentes.
5. Ejecutar tres archivos representativos y comprobar que el JSONL es reanudable, que el informe incluye modelo/entorno y que el texto se puede pasar a los evaluadores existentes.
6. Ejecutar el piloto de la fase 3b y revisarlo conjuntamente.
7. Solo con esos siete puntos verificados, iniciar los manifiestos completos por bloques (orden: Fase 1 → 2A validación → 2A privado → 2B-Lite → 2C diagnóstico → 2C principal, todo a repetición 1; después repeticiones 2 y 3 de Fase 1 y 2A) y conservar un estado de progreso legible.
