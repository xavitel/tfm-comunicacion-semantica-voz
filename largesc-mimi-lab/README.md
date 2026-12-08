# LargeSC · Laboratorio MIMI

Aplicación Streamlit local para ejecutar y explicar el round-trip limpio:

`audio → mono/24 kHz → MIMI (8 codebooks) → tokens → reconstrucción`

Incluye el round-trip limpio, Opus PLC, pérdidas reproducibles, una política adaptativa guiada por el receptor y una UEP mínima ya evaluada mediante repetición diferida del tier 1. RE-USE permanece como restaurador posterior de la salida MIMI degradada y Seed-VC V2 como baseline local de identidad, sin entrenamiento LoRA. Moshi/LoRA, el transporte en tiempo real y un controlador LargeSC completo quedan para fases posteriores.

La interfaz de laboratorio muestra el proceso por etapas con tiempos y datos medidos,
el mapa de tokens por codebook, forma de onda A/B, centroide acústico, transcripciones
con WER pseudorreferencia y un retrato ECAPA con PCA compartida, trayectorias, centros,
elipsoides de covarianza y candidatos atípicos. La pestaña **Comparar retratos** permite
superponer hasta cuatro audios de casos preparados, pruebas actuales o cargas nuevas.

Los elipsoides representan dos desviaciones estándar de la dispersión en la proyección
3D; no son intervalos de confianza ni una certificación biométrica.

## Arranque en la GPU

La forma operativa recomendada es usar la VM GPU existente mediante SSM:

```powershell
cd "C:\Users\Javier Espejo\Downloads\VoiceExp\largesc-mimi-lab"
.\iniciar-largesc-lab.bat
```

La aplicación queda disponible en `http://localhost:8502` mientras la terminal
del túnel permanezca abierta. Al terminar, cierra el túnel y ejecuta
`.\parar-largesc-lab.bat` para detener la GPU.

Para publicar cambios antes de arrancar:

```powershell
.\scripts\publish-largesc-lab.ps1
```

La estructura completa del workspace, rutas de entrada y salida, pruebas y
operación de Azure/AWS se documentan en
`..\voice-manifold-explorer\docs\GUIA_OPERATIVA.md`.

### Ejecución directa en un entorno GPU preparado

```bash
python -m pip install -r requirements.txt
streamlit run app.py --server.port 8502 --server.address 127.0.0.1
```

Variables opcionales: `LARGESC_DEVICE`, `VOICEEXP_AUDIO_DIR`, `LARGESC_WEB_RUNS_DIR`, `LARGESC_WEB_LIBRARY_DIR` y `LARGESC_PREPARED_DIR`.

Los resultados se eliminan al acabar la sesión salvo que el usuario pulse **Guardar esta prueba en mi biblioteca**.

## Smoke limpio de Fase 0 (reproducible, seguro por defecto)

`scripts/mimi-clean-smoke.py` es un **harness MIMI independiente**: carga el
códec directamente con `moshi.models.loaders.get_mimi` (no pasa por
`MimiRunner`, ECAPA, ASR ni las capas de identidad) y ejecuta un round-trip
encode/decode sobre audio sintético de 1–2 s generado localmente:

```bash
python scripts/mimi-clean-smoke.py
```

Garantías por defecto: nunca descarga pesos (un preflight explícito
comprueba antes de cargar MIMI que existan localmente, ya sea en la caché de
Hugging Face con `local_files_only=True` o en un checkpoint indicado con
`--checkpoint-path`; si no están, el comando falla sin tocar la red), nunca
lee audio privado (la señal es sintética y determinista), y no activa ni
modifica MeanVC2, Seed-VC, Moshi/LoRA, RE-USE ni ningún camino de streaming.

Para una ejecución posterior en una instancia con GPU (p. ej. AWS) que ya
tenga el checkpoint de MIMI preposicionado en disco:

```bash
python scripts/mimi-clean-smoke.py --device cuda:0 \
    --checkpoint-path /ruta/local/al/checkpoint/mimi.safetensors
```

Cada ejecución escribe un `report.json` (`schema_version` 2) bajo
`.runs/mimi-clean-smoke/run-<run-id>/` con huella del código (hash SHA-256
de las fuentes relevantes, y el commit de git cuando exista), hash/tamaño del
archivo de modelo usado, hechos del modelo (frame rate, cardinalidad,
codebooks activos), versiones de Python/Torch/CUDA, gates de validación
(sin NaN/Inf, salida no vacía ni silenciosa, duración coherente), SHA-256 de
`input.wav`/`mimi.wav`/`tokens.npy` y un `SHA256SUMS`. Exit codes: 0 `passed`,
1 `failed`, 3 `blocked_preflight`, 4 `failed_validation`.

`--codebooks N` fija los codebooks activos con `set_num_codebooks(N)` **antes de
codificar** (re-codificación). No trunca tokens ya codificados. La magnitud
`frame_rate × bits_por_token × K` (12,5 × 11 × K bit/s) se denomina *tasa
teórica bruta de tokens MIMI*; no es un bitrate efectivo de transmisión.

Scripts de la Fase 0 relacionados (mismas garantías: preflight sin red,
`HF_HUB_OFFLINE=1`, sin `MimiRunner`):

- `scripts/mimi-codebook-probe.py`: validación empírica de la jerarquía y
  reducción de codebooks. Compara, para K=1,2,4,8, (A) `set_num_codebooks(K)`
  antes de `encode` frente a (B) un único `encode` a 8 y truncado físico
  `codes[:, :K]` antes de `decode`, verificando el estado no-streaming antes
  de cada llamada. Nunca rellena con tokens cero (el índice 0 es válido).
- `scripts/phase0-verify-run.py`: verificador sin torch de una o varias
  ejecuciones (gates, diagnósticos, repetibilidad, hashes).
- `scripts/mimi-speech-codebook-matrix.py`: matriz de escucha exploratoria
  K=1,2,4,8 sobre audios autorizados, con WER/CER solo si hay un ASR local ya
  instalado. Nada de esto se presenta como evidencia de comunicación semántica.

## Estado y siguientes pasos

La evaluación del alcance actual, sus límites científicos y el plan por fases están documentados en [`docs/ESTADO_Y_PLAN_EXPERIMENTAL.md`](docs/ESTADO_Y_PLAN_EXPERIMENTAL.md).

## Benchmark y pérdidas

La primera entrega del benchmark se prepara y ejecuta así:

```powershell
.\scripts\prepare-corpus.ps1
.\scripts\run-opus-benchmark.ps1 -Case grabacion-8 -Bitrate 12000 -LossRate 0.1 -BurstLength 2
.\scripts\run-opus-performance.ps1 -Case grabacion-8 -Repeats 20
# Opcional, en un entorno con salida a Hugging Face:
python .\scripts\prepare-fleurs-corpus.py --count 24
```

La matriz de identidad y sus puertas de salida están versionadas en [`corpus/identity-benchmark-manifest.json`](corpus/identity-benchmark-manifest.json). Las transcripciones actuales siguen marcadas como ASR-only hasta completar la revisión humana.

La pestaña **Benchmark y pérdidas** permite escuchar tres rutas explícitas con una configuración reproducible:

1. **Ejecutar Opus PLC**: usa la ocultación nativa de Opus.
2. **Ejecutar MIMI + pérdida**: aplica ceros o repetición del último frame sobre tokens perdidos.
3. **Ejecutar MIMI + RE-USE**: genera primero la salida MIMI degradada y después ejecuta el restaurador oficial RE-USE, mostrando SI-SDR, energía, tiempo y RTF antes/después.

La pestaña **Identidad vocal** ejecuta Seed-VC V2 en un entorno aislado de la aplicación. La referencia autorizada se conserva en almacenamiento privado y no se envía a ningún servicio externo; cada salida se etiqueta como identidad transformada.

RE-USE no altera el bitrate transmitido porque opera después de decodificar MIMI. El tráfico estimado añade 50 bytes por paquete lógico y debe interpretarse como una aproximación, no como una medición WebRTC completa.

La publicación prepara Seed-VC en `/opt/largesc-web/models/seed-vc` y `/opt/largesc-web/seed-vc-venv`; se mantiene separado porque sus dependencias oficiales fijan una pila distinta de la web MIMI/RE-USE.

## Fase 1 · Benchmark de preservación lingüística y semántica en canal limpio

Campaña reproducible ejecutada el 2-sep-2026 (run `phase1-20260902T1630Z`): 100 audios públicos
(FLEURS es_419 + MInDS-14 es-ES, CC BY 4.0) × 8 condiciones (original, MIMI K=1,2,4,8 por truncación
de un único encode a 8, Opus CBR 6/12/24 kbit/s) × 3 repeticiones de ASR local. Informe:
`work/claude-runs/phase1-clean-semantic-benchmark.md`; artefactos y galería auditiva:
`work/phase1-results/phase1-20260902T1630Z/README.md`.

Código: `src/largesc_mimi_lab/phase1.py` (utilidades puras) y `scripts/phase1-*.py`
(`prepare-corpus`, `train-receiver`, `asr`, `generate-variants`, `evaluate`, `verify-run`,
`inspect-wavs`). Entornos aislados: `requirements-phase1-aux.txt` (corpus, receptor, evaluación) y
`requirements-phase1-asr.txt` (faster-whisper); el venv MIMI no se modifica. Tests: `tests/test_phase1.py`.

Terminología: la tasa MIMI es la **tasa teórica bruta de tokens** (12,5 Hz × 11 bit × K) y no un
bitrate de transporte; Opus se reporta como payload CBR medido. Esta fase no constituye por sí sola
un sistema completo de comunicación semántica.

## Fase 2A · Transmisión adaptativa guiada por éxito semántico

Prueba (2-sep-2026, run `phase2a-20260902T1900Z`) de una política incremental K=2→4→8 sobre MIMI: el receptor
(ASR + clasificador de Fase 1) pide más capas solo si su confianza es baja. Contenedor experimental
`MIMI-LAYERED-v1` (`src/largesc_mimi_lab/phase2.py`) con serialización real de índices de 11 bits y feedback
contabilizado. Scripts `scripts/phase2-*.py` (`addendum-stats`, `extract-features`, `pack-tokens`,
`calibrate-policy`, `evaluate-policy`, `private-job`, `evaluate-private`, `verify-run`); tests
`tests/test_phase2*.py`. Informe: `work/claude-runs/phase2a-adaptive-semantic-transmission.md`; apéndice
estadístico de Fase 1: `work/claude-runs/phase1-statistical-addendum.md`.

Addendum metodológico de la Fase 2A (`scripts/phase2-addendum-methods.py`, informe
`work/claude-runs/phase2a-methodological-addendum.md`) y sonda 2B-0 de decodificación con K variable
(`scripts/phase2b0-latent-mix-probe.py`, `scripts/phase2b0-analyze-probe.py`, informe
`work/claude-runs/phase2b0-variable-k-decoding-probe.md`).

Fase 2B-Lite bajo pérdidas (`src/largesc_mimi_lab/phase2b.py`, `scripts/phase2b-plan.py`, `phase2b-generate-lossy.py`,
`phase2b-evaluate.py`, `phase2b-verify-run.py`, `phase2b-gallery.py`; informe `work/claude-runs/phase2b-lite-loss-resilience.md`).
El addendum estadístico por audio (`scripts/phase2b-stats-addendum.py`,
`work/claude-runs/phase2b-lite-statistical-addendum.md`) sustituye la lectura
inferencial de §3.1 del informe original, sin modificar sus puntos estimados ni
el run cerrado.

Preparación 2026-09-04 (delegada, auditada en `work/claude-runs/2026-09-04-auditoria-delegaciones-T1-T5.md`):
Fase 2C bloque local (`src/largesc_mimi_lab/phase2c.py`, `scripts/phase2c-mask-analysis.py`, `work/phase2c-prep/`),
addendum estadístico de 2B-Lite (`scripts/phase2b-stats-addendum.py`, `work/claude-runs/phase2b-lite-statistical-addendum.md`),
Fase 2H-0 (`work/phase2h0-prep/`, `tools/humanstudy/`, `src/largesc_mimi_lab/textnorm.py`, `src/largesc_mimi_lab/humanstats.py`,
`scripts/phase2h0-analyze.py`, `docs/TEXTNORM_NUMERICA.md`). Planes de referencia (v1.2) en
`Documents/Codex/2026-09-03/realtime-voice-chat/outputs/planes-voiceexp/`.

Fase 2C ejecutada (`scripts/phase2c-generate.py` en la VM, `scripts/phase2c-evaluate.py`, `scripts/phase2c-verify-run.py`; informe
`work/claude-runs/phase2c-tier1-protection.md`; run `work/phase2-results/phase2c-20260904T1735Z/`). Estímulos 2H-0:
`scripts/phase2h0-build-media.py` → `work/phase2h0-prep/stimuli/`.

Resultado 2C: la repetición diferida del tier 1 lleva K=8 de 0,814 a 0,910 en iid10 y supera a la protección uniforme
al mismo coste en +7,1 pp, IC 95 % [+2,9, +11,4]. La adaptativa protegida alcanza 0,886 en iid10 y 0,881 en ge10,
recuperando el 77 % y el 50 % de la brecha con Opus 6k con ≈0,54 veces sus bytes de red. Coste medido: +34,7 % de
bytes de aplicación y +8,4 % de red sobre K=8. R (repetición) queda seleccionada para 2H-1; la superioridad frente a
protección uniforme bajo ge10 es inconclusa. Opus-FEC no emitió LBRR a 6 kbit/s CBR en esta configuración.

Para 2H-0 están recuperados los 170 WAV de validación y construidos los 126 medios neutros. El intervalo principal de
intención se corrigió y calibró (`docs/PHASE2H0_CI_CALIBRATION.md`): cobertura 0,947/0,953 y potencia ≈31 % ante
+15 pp, por lo que el piloto se declara exploratorio. Quedan la adjudicación humana, la revisión institucional del
consentimiento y el reclutamiento.
