# Fase 0-D · Validación en VM y semántica real de la reducción de codebooks MIMI

- Fecha: 2026-09-01 (ejecuciones en la VM entre 20:25 y 20:35 UTC)
- Run id: `phase0d-20260901T2015Z`
- Artefactos: `work/phase0-results/phase0d-20260901T2015Z/` (local) y `/root/voiceexp-phase0/phase0d-20260901T2015Z/` (VM, directorio aislado; no se tocó `/opt`)
- Antecedentes: `phase0-a-mimi-audit.md`, `phase0-b-repro-vm-audit.md`, `phase0-c-harness-design.md`
- Convención: **[E]** evidencia en archivo de este run (ruta indicada); **[S]** suposición o inferencia no verificada.

---

## 1. Resumen ejecutivo

1. **La infraestructura de Fase 0 queda verificada de extremo a extremo en la VM real**: tests aprobados en el venv MIMI (34/34), preflight sin red que resuelve el checkpoint local, tres smokes MIMI limpios en GPU con salidas idénticas bit a bit, y verificador programático en verde. **[E]**
2. **El smoke se rehizo como harness MIMI independiente** (`loaders.get_mimi` directo). No pasa por `MimiRunner`, ECAPA, ASR ni identidad. El smoke anterior, aunque declaraba «nunca descarga», ejecutaba ECAPA sin bandera dentro de `MimiRunner.run()` y podía intentar red en silencio; ese riesgo desaparece por construcción. `runner.py` **no se modificó**.
3. **Semántica real de la reducción de codebooks en moshi 0.2.13, verificada por lectura de la fuente instalada y por ejecución**: `set_num_codebooks(n)` solo cambia `rvq_rest.n_q` y **afecta únicamente al encode**; `decode` deriva K de `codes.shape[1]` e **ignora `n_q`**. El cuantizador es `SplitResidualVectorQuantizer` con `n_q_semantic = 1`; el checkpoint tiene **32 codebooks en total** y `get_mimi` activa 8 por defecto. **[E]** `vm/moshi-api-source.txt`, `probe/run-P2/probe.json`
4. **Método recomendado para K = 1, 2, 4, 8: un único encode a 8 y truncado físico `codes[:, :K]` (método B).** Para los cuatro K, los tokens del método A (re-codificar con K) son exactamente el prefijo del encode a 8, y el audio decodificado es idéntico bit a bit entre A, B y B' (|Δ| máx. = 0,0). Sin dependencia del orden, encode determinista, estado no-streaming verificado antes de cada llamada. El control negativo de tokens cero difiere del truncado (|Δ| máx. 0,17–0,34) y confirma que rellenar con 0 **no** es una ablación. **[E]** `probe/run-P2/probe.json`
5. **Validación exploratoria con 4 audios españoles autorizados**: la jerarquía se confirma también sobre habla real (las 8 primeras filas del encode a 32 coinciden con el encode a 8 en los 4 casos), y el WER exploratorio frente a la pseudo-referencia cae con K (mediana aprox. 0,96 → 0,66 → 0,14 → 0,06 para K = 1, 2, 4, 8). **Nada de esto es evidencia de comunicación semántica**: prepara y justifica el experimento lingüístico de la Fase 1. **[E]** `speech/run-S2/listening-matrix.md`
6. **Estado final: COMPLETADA** según los nueve criterios (§3). Quedan limitaciones operativas (§11): el túnel de puerto SSM no abrió el listener desde esta sesión, así que los artefactos se descargaron por trozos base64 vía SSM; los WAV de habla salvo dos casos y los WAV de la sonda complementaria P1 permanecen en la VM con hashes registrados.

---

## 2. Estado final

**COMPLETADA.** Ningún criterio 1–9 queda sin cumplir. La VM sigue encendida por decisión del usuario (no se detuvo).

## 3. Tabla de criterios de éxito

| # | Criterio | Estado | Evidencia |
|---|---|---|---|
| 1 | Tests pertinentes aprobados en entorno identificado | ✅ | VM: `34 passed in 2.20s`, venv `/opt/…/largesc/.venv` (py 3.11.15, torch 2.7.1+cu126, moshi 0.2.13, pytest 9.1.1) — `tests/tests-vm.txt`. Local: `68 passed` (52 base + 16 nuevos), `voice-manifold-explorer/.venv` |
| 2 | Preflight offline aprobado | ✅ | `preflight.json`: `ready: true`, `source: local_hf_cache`, con `HF_HUB_OFFLINE=1`; control negativo con checkpoint inexistente → `ready: false` sin red |
| 3 | Checkpoint local identificado sin descargarlo | ✅ | `kyutai/moshiko-pytorch-bf16/tokenizer-e351c8d8-checkpoint125.safetensors`, 384 644 900 B, sha256 `09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50`, resuelto con `local_files_only=True` |
| 4 | Smoke MIMI limpio con audio sintético | ✅ | 3 ejecuciones `status: passed`, exit 0, gates OK — `smoke/run-{A,B,C}/report.json` |
| 5 | Artefactos y metadatos reproducibles | ✅ | `input.wav`, `mimi.wav`, `tokens.npy` idénticos (sha256) en A/B/C; `SHA256SUMS` por directorio; `verification.json` `ok: true` |
| 6 | Semántica real de reducción de codebooks comprobada contra la versión instalada | ✅ | Fuente de moshi 0.2.13 archivada + sonda P2 (ref. 8) y P1 (ref. 32) |
| 7 | Método recomendado K=1,2,4,8 respaldado por ejecución | ✅ | Método B; A≡B≡B' en tokens y audio para los 4 K; `recommended_method_for_phase1: "B"` |
| 8 | Sin audio privado en el smoke, sin pérdidas, MeanVC2 ni generativos | ✅ | `safety` en todos los reportes; la validación exploratoria usa solo 4 audios **autorizados** (consentimiento registrado) y se declara como tal |
| 9 | Nada presentado como comunicación semántica | ✅ | Notas explícitas en scripts, JSON, matriz de escucha y este informe |

---

## 4. Revisión crítica de los tres informes anteriores

### 4.1 Qué estaba respaldado por código (confirmado)

- Preflight offline con `local_files_only=True` y fallo de caché reportado como `not ready` (`preflight.py:69-87`); tests con *downloader* espía. ✔
- Audio sintético determinista por semilla (`np.random.default_rng(seed)`), 1,0–2,0 s, pico 0,2, mono 24 kHz. ✔
- El smoke se detiene si el preflight falla **antes** de cargar nada (exit 3). ✔ (se conserva en el nuevo harness)
- `--codebooks N` → `set_num_codebooks(N)` en carga = re-codificación (método A del informe 0-A). ✔ Se ha aclarado en la ayuda del flag y en el README.
- Registro de versión/dispositivo/checkpoint/huella. ✔ Parcial: faltaban cuDNN, torchaudio, numpy, hashes de salida y timestamps; el nuevo `report.json` (`schema_version` 2) los añade.

### 4.2 Hipótesis de 0-A resueltas

| Hipótesis 0-A | Resultado |
|---|---|
| H1: split-residual, 1 semántico + 7 acústicos, fila 0 = semántico | **Confirmada** (`n_q_semantic = 1`, `SplitResidualVectorQuantizer`), con matiz: el checkpoint tiene **32** codebooks en total (`max_n_q = 32`, `rvq_rest.n_q_acoustic = 31`); 8 es el valor activo por defecto de `get_mimi(num_codebooks=8)` |
| H2: `set_num_codebooks(k)` admite 1..8 y hace que `decode` sume solo k | **Mitad**: admite `1 ≤ k ≤ 32` (assert `n >= n_q_semantic and n <= total_codebooks`), pero `decode` **no** depende de `n_q`; suma tantas filas como tenga el tensor |
| H3: `decode(codes[:, :k])` con modelo a k funciona y da la misma longitud | **Confirmada**, y además funciona con el modelo a 8 o a 32 (B ≡ B'); longitud 36 480 muestras en todos los K |
| H4: cardinalidad 2048 (11 bits/token) | **Confirmada** (`cardinality = 2048`, leído del modelo) |
| H5: degradación monótona en SI-SDR con K sobre la señal sintética | **Refutada** para la señal sintética: SI-SDR K=1: −43,9 dB; K=2: −50,8; K=4: −1,1; K=8: +9,2 dB. Los picos tonales sí están presentes en todos los K (≥ 24 dB sobre la mediana). SI-SDR es sensible a fase y no es una métrica adecuada para tonos a estas tasas |

### 4.3 Sobre 0-B (reproducibilidad y VM)

- La pila real del venv MIMI **no coincidía** con la documentada para MeanVC2 (3.10.12 / cu124): es **Python 3.11.15, torch 2.7.1+cu126, cuDNN 92000, moshi 0.2.13**. La advertencia de 0-B («fijar por medición») era pertinente.
- `moshi` sigue sin techo en `requirements.txt`; la versión observada queda clavada en todos los JSON de este run (`runtime.moshi: 0.2.13`) y en `vm/pip-freeze.txt`.
- El patrón «`send-command` con `file://json`» fue necesario: un parámetro en línea con barras invertidas falló al primer intento (`Invalid \escape`). Se adoptó base64 + `json.dumps`.
- El túnel `AWS-StartPortForwardingSession` **no abrió el puerto local** en dos intentos (Git Bash en segundo plano y PowerShell `Start-Process`), coherente con la fragilidad ya documentada. La descarga se hizo por trozos base64 vía SSM.

### 4.4 Sobre 0-C (diseño del harness)

- **No estaba implementado**: los archivos seguían en `schema_version 1`.
- H1 de 0-C (ECAPA sin bandera en `run()`, excepción tragada) **era real**. En vez del kwarg `include_portrait`, el usuario decidió rehacer el smoke como harness independiente sin `MimiRunner`; `runner.py` queda intacto.
- H2 de 0-C («`energy_correlation` será `null` con tonos estacionarios») **no se cumplió**: vale 0,4227 en las tres ejecuciones (el ruido gaussiano da variación de envolvente). Sigue siendo una métrica pobre para esta señal; los gates no dependen de ella.
- El margen de padding [S] de 0-C se calibra: `length_delta = 480` muestras (= 19·1920 − 36 000), exactamente el relleno hasta múltiplo de frame.

### 4.5 Inconsistencias detectadas en los informes

- Recuento de `test_preflight.py`: 0-A dice 13, 0-C dice 15; **son 14** (13 funciones, una parametrizada ×2).
- 0-A/0-B afirman que la pila de MIMI «no está registrada»; ahora lo está (§5).

---

## 5. Inventario sanitizado de la VM

| Elemento | Valor medido |
|---|---|
| Instancia | `i-0d42b6d90be4caf04`, `g6.2xlarge`, `eu-south-2a`, lanzada 2026-09-01 19:27:06 UTC (IMDS confirma id y tipo) |
| SSM | agente 3.3.4793.0, `PingStatus: Online`; ejecución como `root`, `HOME` vacío |
| SO | Ubuntu 22.04.5 LTS, kernel 6.8.0-1061-aws, 8 vCPU, 30 GB RAM, disco 146 GB (57 GB libres) |
| GPU | NVIDIA L4, 23 034 MiB, driver 595.91.07, capability 8.9; 0 procesos GPU y sin Streamlit en marcha durante el run |
| Venv MIMI | `/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv` · Python 3.11.15 · torch/torchaudio 2.7.1+cu126 · CUDA 12.6 · cuDNN 92000 · moshi 0.2.13 · huggingface_hub 0.36.2 · numpy 2.2.6 · soundfile 0.14.0 · speechbrain 1.1.0 · pytest 9.1.1 · safetensors 0.7.0 · sentencepiece 0.2.2 |
| ASR local | `faster-whisper 1.2.1` **solo** en `/opt/largesc-web/site-packages` (no en el venv); modelo `large-v3-turbo` en caché HF (`models--mobiuslabsgmbh--faster-whisper-large-v3-turbo`), cargable con `local_files_only=True` |
| Checkpoint MIMI | `/root/.cache/huggingface/hub/models--kyutai--moshiko-pytorch-bf16/…/tokenizer-e351c8d8-checkpoint125.safetensors` → blob `09b782f0…f50`, 384 644 900 B |
| Código remoto | `/opt/semantic-voice-communication` en commit `824079d`, árbol limpio (repositorio origen de `largesc`; **no** se usó, el código de Fase 0 se ejecutó desde el directorio aislado) |
| ffmpeg | 4.4.2-0ubuntu0.22.04.1 |
| Audios autorizados | ya presentes en la VM con sha256 idéntico al local (`/opt/largesc-web/reuse-pilot/corpus/reuse-pilot/source/s0{1..4}`); no se subió audio |

**Advertencia de entorno (nueva):** anteponer `PYTHONPATH=/opt/largesc-web/site-packages` (como hace la app Streamlit) **sombrea** `numpy` (2.4.6) y `huggingface_hub` (1.27.0) del venv. El script de habla anexa esa ruta **al final** de `sys.path` (`--extra-sys-path`) y registra que en proceso siguen `numpy 2.2.6` y `huggingface_hub 0.36.2`.

Archivos: `vm/inventory.txt`, `vm/env.json`, `vm/env-with-asr-sitepackages-appended.json`, `vm/nvidia-smi.txt`, `vm/pip-freeze.txt`, `vm/moshi-api-source.txt`.

---

## 6. Tests ejecutados y resultados

| Dónde | Intérprete | Comando | Resultado |
|---|---|---|---|
| Local (línea base, antes de cambios) | `voice-manifold-explorer/.venv` (py 3.11, pytest 9.1.1, sin moshi) | `python -m pytest tests -q -p no:cacheprovider --basetemp=<tmp>` | `52 passed` |
| Local (tras cambios) | ídem | ídem | `68 passed in 8.02s` (52 + 16 nuevos) |
| VM (venv MIMI real) | `/opt/…/largesc/.venv/bin/python` 3.11.15, torch 2.7.1+cu126, moshi 0.2.13 | ver `tests/tests-vm.txt` (`--basetemp` y `cache_dir` dentro del directorio aislado) | `34 passed, 1 warning in 2.20s` (14 preflight + 16 phase0 + 3 portrait_runner + 1 loss_variant); exit 0 |

Nota: el `--basetemp=.pytest-tmp` de `pytest.ini` produce `PermissionError` en el directorio local (permisos del directorio, no del código); hay que sobrescribirlo con `--basetemp`. Reproducido en la línea base con 21 errores por ese motivo.

---

## 7. Preflight y smoke

### 7.1 Preflight (`preflight.json`)
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`; `check_mimi_local_weights(None)` → `ready: true`, `source: local_hf_cache`, `repo/filename` = `loaders.DEFAULT_REPO/MIMI_NAME`; `model_file.sha256 = 09b782f0…f50`. Control negativo: checkpoint explícito inexistente → `ready: false`, `source: explicit_checkpoint`.

### 7.2 Smoke (harness independiente, `cuda:0`, 1,5 s, semilla 0, 8 codebooks)

| Run | Preflight | encode (s) | decode (s) | RTF | status |
|---|---|---|---|---|---|
| A | `local_hf_cache` | 2,863 | 0,0369 | 1,93 | passed |
| B | `local_hf_cache` | 2,329 | 0,0367 | 1,58 | passed |
| C | `explicit_checkpoint` | 2,352 | 0,0363 | 1,59 | passed |

- Tokens: `int64 [1, 8, 19]`, índices 8…2044, `token_count = 152 = 8 × 19`; tasa teórica bruta de tokens MIMI = 12,5 × 11 × 8 = **1100 bit/s** (no es bitrate efectivo de transmisión).
- Salida: 36 480 muestras (= ⌈36 000/1920⌉·1920), 1,52 s; RMS entrada −22,73 dBFS, salida −23,22 dBFS; SI-SDR 9,18 dB (diagnóstico); picos 110/220/440 Hz a 59,6/59,7/58,2 dB sobre la mediana; `energy_correlation` 0,4227.
- Gates: `finite`, `non_empty`, `not_silent`, `duration_coherent` → todos `true`.
- Reproducibilidad: sha256 idénticos en A, B y C — `input.wav a5f2f888…bce8`, `mimi.wav 6b6be569…7f3a`, `tokens.npy 249aa053…43f9`; |Δ| máx. de `mimi.wav` entre runs = 0,0 (GPU determinista en esta configuración). El hash int64 de los tokens del smoke (`94e0eb70…2936`) coincide con el del encode de referencia de la sonda P2: **harness y sonda producen la misma cadena de tokens**.
- Tiempo: el encode del smoke incluye la primera llamada (inicialización CUDA/kernels). En la sonda, ya caliente, K=8: encode 0,014 s, decode 0,011 s (RTF ≈ 0,017). El RTF del smoke no debe usarse como medida de rendimiento.
- `safety`: `download_attempted false`, `private_audio_used false`, `mimi_runner_used false`, `ecapa/asr/identity/meanvc2/seedvc/moshi_lora/reuse/streaming false`, `hf_hub_offline_env "1"`.
- Verificador (`verification/verification.json`): `ok: true`, `gates_failed: []`, incluida la sonda P2.

---

## 8. Validación empírica de la jerarquía y reducción de codebooks MIMI

### 8.1 Fuente instalada (moshi 0.2.13, `vm/moshi-api-source.txt`)

- `MimiModel.set_num_codebooks(n)` → `SplitRVQ.set_num_codebooks(n)`: `assert n_q_semantic ≤ n ≤ total_codebooks`; `rvq_rest.set_num_codebooks(n − 1)` → `rvq_rest.n_q = n − 1`.
- `SplitRVQ.encode`: `rvq_first.encode(x)` (semántico) y, si `n_q > n_q_semantic`, `rvq_rest.encode(x)` (usa `self.n_q`); `core_vq.encode` recorre `layers[:n_q]` con residuo.
- `SplitRVQ.decode(codes)`: `rvq_first.decode(codes[:, :1])` `+ rvq_rest.decode(codes[:, 1:])` **si `codes.shape[1] > 1`**; `core_vq.decode` itera sobre la dimensión K del tensor. **No lee `n_q`.**
- `RVQ.decode` (docstring): los índices deben estar en `[0, cardinality)`; el 0 es válido.
- Estado: fuera de `streaming()`, `_streaming_state is None` y el encoder rellena por llamada (`pad_for_conv1d`); `reset_streaming()` **lanza** si no se está en streaming. Política aplicada: antes de cada encode/decode se verifica que ningún submódulo tiene `_streaming_state` (`ensure_stateless`, que llamaría a `_stop_streaming()` si lo hubiera). En este run nunca hubo estado que limpiar (`streaming_modules_before: []` en todas las llamadas).

### 8.2 Sonda P2 (referencia K_ref = 8, `probe/run-P2/probe.json`)

Modelo: `frame_rate 12.5`, `frame_size 1920`, `cardinality 2048` (11 bits), `num_codebooks_active 8`, **`total_codebooks 32`**, `n_q_semantic 1`. Encode de referencia `[1, 8, 19]`, determinista (dos encodes idénticos).

| K | A ok | B ok | B' ok | tokens A = prefijo(ref) | \|Δ\| A–B | \|Δ\| B–B' | índices | muestras dec. | tasa bruta (bit/s) | SI-SDR (dB, diag.) | picos 110/220/440 (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ✔ | ✔ | ✔ | ✔ | 0,0 | 0,0 | 319…1685 | 36 480 | 137,5 | −43,9 | 45,6 / 46,1 / 32,6 |
| 2 | ✔ | ✔ | ✔ | ✔ | 0,0 | 0,0 | 36…1947 | 36 480 | 275,0 | −50,8 | 61,4 / 37,6 / 24,5 |
| 4 | ✔ | ✔ | ✔ | ✔ | 0,0 | 0,0 | 36…1947 | 36 480 | 550,0 | −1,1 | 60,2 / 45,2 / 60,7 |
| 8 | ✔ | ✔ | ✔ | ✔ | 0,0 | 0,0 | 8…2044 | 36 480 | 1100,0 | +9,2 | 59,6 / 59,7 / 58,2 |

- Independencia del orden (1,2,4,8 vs 8,4,2,1): tokens y audio idénticos (|Δ| = 0,0) en los 4 K.
- Estado final: `num_codebooks_active = 8`, `restored_to_reference: true`, `stateless: true`.
- **Control negativo (opt-in, etiquetado, NO método)** — filas K..8 a 0 sobre el encode de referencia: difiere del truncado en todos los K (|Δ| máx. 0,17 / 0,34 / 0,17 para K = 1 / 2 / 4; SI-SDR −54,9 / −44,4 / −2,7 dB frente a −43,9 / −50,8 / −1,1 del método B). Rellenar con ceros suma vectores aprendidos; no es «menos información».

### 8.3 Sonda P1 (referencia K_ref = 32, `probe/run-P1/probe.json`, complementaria)

Mismas conclusiones con el encode de referencia a los 32 codebooks del checkpoint (`[1, 32, 19]`, 608 tokens): los tokens de A para K = 1, 2, 4, 8 son el prefijo exacto del encode a 32 y el audio es idéntico. La jerarquía residual queda verificada hasta 32 en la señal sintética.

### 8.4 Respuestas a las ocho preguntas del encargo

1. `set_num_codebooks(n)`: fija cuántos cuantizadores acústicos usa el **encoder** (`rvq_rest.n_q = n − 1`); rango válido 1…32 en este checkpoint.
2. `encode` → `int64 [B, K, T]` con K = codebooks activos, T = ⌈muestras/1920⌉ (12,5 Hz).
3. `decode` espera `int64 [B, K', T]` con `1 ≤ K' ≤ 32` en el mismo dispositivo; K' se toma de la forma del tensor.
4. **Sí**: decodificar `codes[:, :K']` funciona y es idéntico a re-codificar con K'.
5. **No** hace falta modificar `n_q` antes de decodificar (B ≡ B'); B' es inocuo pero innecesario.
6. **No** requiere re-codificar: puede hacerse sobre la representación ya codificada.
7. **Sí**, jerárquicos/residuales: el prefijo del encode a K_ref coincide con el encode a K < K_ref (sintético hasta 32; habla real hasta 8, §9).
8. Comparaciones válidas K = 1, 2, 4, 8: **sobre la misma cadena de tokens** (método B), con tasa teórica bruta 137,5 / 275 / 550 / 1100 bit/s. Comparar audio entre K solo con métricas declaradas como diagnósticas o con la tarea lingüística de la Fase 1; el primer codebook «semántico» lo es por entrenamiento, no por demostración en este run.

---

## 9. Validación exploratoria con habla autorizada (`speech/run-S2/`)

- 4 audios del proyecto con consentimiento registrado (`corpus/reuse-pilot-manifest.json`: `voice_origin authorized_private_user`, `consent_recorded true`, `reference_status asr_only`); usados **en la VM** (ya presentes, sha256 verificado antes de leerlos). Manifiesto sanitizado en `listening-matrix.json → manifest_sanitized` (id, sha256, procedencia, duración, sr, canales, contenedor; sin rutas).

| id | sha256 (prefijo) | contenedor | dur. (s) | frames | jerarquía (prefijo 32 == encode 8) |
|---|---|---|---|---|---|
| s01 | `e46edeb4…` | m4a | 5,27 | 66 | ✔ |
| s02 | `f4795447…` | ogg | 28,19 | 353 | ✔ |
| s03 | `d7502871…` | ogg | 6,91 | 87 | ✔ |
| s04 | `45c8777f…` | ogg | 20,13 | 252 | ✔ |

- Reducción: un único encode a 8 + truncado físico (método B). ASR **local**: faster-whisper 1.2.1, `large-v3-turbo`, `cuda/float16`, `local_files_only=True`; en proceso `numpy 2.2.6`, `huggingface_hub 0.36.2` (sin sombreado).

Matriz de escucha (WER frente a la pseudo-referencia del manifiesto; CER entre paréntesis; SI-SDR diagnóstico):

| id | K=1 | K=2 | K=4 | K=8 | orig. vs pseudo-ref |
|---|---|---|---|---|---|
| s01 | 0,750 (0,594) · −42,6 dB | 0,500 (0,344) · −24,0 dB | 0,000 (0,000) · −4,7 dB | 0,000 (0,000) · +1,2 dB | 0,000 |
| s02 | 0,987 (0,941) · −45,1 dB | 0,766 (0,566) · −34,5 dB | 0,338 (0,273) · −8,3 dB | 0,143 (0,098) · −0,5 dB | 0,013 |
| s03 | 0,938 (0,838) · −35,4 dB | 1,312 (0,743) · −29,1 dB | 0,000 (0,000) · −3,7 dB | 0,000 (0,000) · +2,9 dB | 0,000 |
| s04 | 1,000 (0,922) · −47,8 dB | 0,556 (0,353) · −18,2 dB | 0,286 (0,165) · −0,4 dB | 0,127 (0,069) · +5,8 dB | 0,032 |

Observaciones (exploratorias, no semánticas):
- Todos los gates pasan en las 16 reconstrucciones.
- S1 (referencia 32) y S2 (referencia 8) producen **WAV idénticos** (sha256) para todos los K y casos: la jerarquía se cumple sobre habla real.
- Con audio idéntico, el ASR devolvió WER distinto en K=2 para s02 (0,740 vs 0,766) y s03 (1,250 vs 1,312): **variabilidad del propio ASR** (~0,03–0,06 WER) que la Fase 1 debe controlar (repeticiones, `beam_size`, precisión).
- WER > 1 en s03/K=2 refleja inserciones del ASR sobre audio ininteligible; la pseudo-referencia es ASR, no verdad terreno.

Ubicación de los WAV: `speech/run-S2/s0X/{original-24k,K1,K2,K4,K8}.wav` en la VM; localmente se descargaron solo `s01/K*.wav` y `s03/K*.wav` (§10). Los audios no se publican.

---

## 10. Cambios locales realizados, archivo por archivo

| Archivo | Tipo | Cambio |
|---|---|---|
| `scripts/mimi-clean-smoke.py` | **reescrito** | Harness MIMI independiente (`loaders.get_mimi`), sin `MimiRunner`/ECAPA/ASR. Mismos flags + `--run-id`, `--strict-offline/--no-strict-offline`. `report.json` `schema_version 2` (timestamps, hechos del modelo, gates, hashes, `streaming_state`, `raw_token_rate_bps` etiquetada). Exit 0/1/3/**4** (`failed_validation`). Copia del original en `work/phase0-results/…/baseline/mimi-clean-smoke.v1.py` |
| `src/largesc_mimi_lab/phase0.py` | **nuevo** | Utilidades puras (sin torch a nivel de módulo): hashes, `SHA256SUMS`, SI-SDR, picos tonales, `reconstruction_gates` (gates + diagnósticos), `raw_token_rate_bps`, WER/CER, `ensure_stateless`, `model_facts`, `truncate_codebooks`, `load_mimi` |
| `scripts/mimi-codebook-probe.py` | **nuevo** | Sonda A/B/B' con `--reference-codebooks`, orden ascendente/descendente, determinismo, control negativo opt-in |
| `scripts/phase0-verify-run.py` | **nuevo** | Verificador sin torch (gates, diagnósticos, repetibilidad, hashes) |
| `scripts/mimi-speech-codebook-matrix.py` | **nuevo** | Matriz de escucha K=1,2,4,8 sobre audios autorizados, comprobación de jerarquía, ASR local opcional, manifiesto sanitizado |
| `tests/test_phase0_smoke.py` | **nuevo** | 16 tests CPU sin modelo (utilidades, gates, WER/CER, truncado sin alterar índices, harness con modelo falso: exit 3/0/4, invariantes `safety`) |
| `README.md` | editado | Sección del smoke: harness independiente, semántica de `--codebooks`, exit codes, terminología «tasa teórica bruta de tokens MIMI», scripts nuevos |
| `runner.py`, `preflight.py`, `types.py`, `audio.py`, `test_preflight.py`, `.ps1/.bat`, `requirements*` | **sin cambios** | — |

Corrección de tests durante el desarrollo: umbral de prominencia tonal 6 → 12 dB (el máximo de ~30 bins de ruido blanco supera la mediana en 7–10 dB) y expectativa de WER con referencia vacía (1,0).

---

## 11. Artefactos generados con hashes

Raíz local: `work/phase0-results/phase0d-20260901T2015Z/`

| Ruta | Contenido |
|---|---|
| `vm-artifacts/vm/` | `inventory.txt`, `env.json`, `env-with-asr-sitepackages-appended.json`, `nvidia-smi.txt`, `pip-freeze.txt`, `moshi-api-source.txt` |
| `vm-artifacts/tests/tests-vm.txt` | comando, intérprete, versiones y salida de pytest en la VM |
| `vm-artifacts/preflight.json` | preflight offline + control negativo |
| `vm-artifacts/smoke/run-{A,B,C}/` | `report.json`, `input.wav`, `mimi.wav`, `tokens.npy`, `SHA256SUMS` (+ `stdout-*.json`, `stderr-*.log` vacíos) |
| `vm-artifacts/probe/run-P2/` | `probe.json`, `input.wav`, `codes_total.npy`, `K{1,2,4,8}-{A,B,Bprime}.wav`, `K{1,2,4}-ZEROFILL-negative-control.wav`, `SHA256SUMS` |
| `vm-artifacts/probe/run-P1/` | `probe.json`, `codes_total.npy`, `SHA256SUMS` (WAV en la VM) |
| `vm-artifacts/verification/` | `verification.json`, `SHA256SUMS` |
| `vm-artifacts/speech/run-S2/` | `listening-matrix.{json,md}`, `s0X/codes_reference.npy`, `SHA256SUMS`, `s01/K*.wav`, `s03/K*.wav` (resto de WAV en la VM) |
| `vm-artifacts/speech/run-S1/` | ídem con referencia 32 (complementario; WAV en la VM) |
| `vm-artifacts/logs/`, `vm-artifacts/driver/` | salidas de cada paso y scripts remotos tal como se ejecutaron |
| `driver/` | `ssm-lib.sh` y `remote-*.sh` (mecanismo de subida/ejecución/descarga por SSM) |
| `logs/` | salidas SSM locales de cada paso |
| `baseline/mimi-clean-smoke.v1.py` | smoke original para rollback |
| `speech/manifest-input.json` | manifiesto de entrada (rutas de la VM, sha256, transcripciones pseudo-referencia) |
| `upload-manifest.sha256` | hashes de los archivos subidos a la VM |
| `SHA256SUMS.local` | hashes de todo el directorio local de resultados (generado al cierre) |

Hashes clave (sha256):

| Objeto | sha256 |
|---|---|
| Checkpoint MIMI | `09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50` |
| `input.wav` (smoke A=B=C; semilla 0, 1,5 s) | `a5f2f888219e7f219832805eebd89841c67c47d26faf2e9af868a24ea584bce8` |
| `mimi.wav` (smoke A=B=C) | `6b6be5696a9f68f372a3a6351b445978f7eef20ee897ec9838af30acd5917f3a` |
| `tokens.npy` (smoke A=B=C) | `249aa053740b90f365d6dcccd7ce7afcc7e6193abe2154ebe9e08afaf40943f9` |
| tokens int64 K=8 (smoke = sonda P2 ref.) | `94e0eb70ae3d3a34f63edfd76303beb768eca997ab3ecd8b0dccfd307b662936` |
| `source_sha256` (runner/preflight/types/audio) | `d800d64d8f1dd24608ee5fabe3fd0a79542fb138b215ae0d56f670f02528485f` |
| `scripts/mimi-clean-smoke.py` (ejecutado) | `7ea2b0d689073b4d51285ddf059ed905524679a6c587ca757b6128a1ccbe57d1` |
| `src/largesc_mimi_lab/phase0.py` (ejecutado) | `c4511e1573a8c5f737a320d1d58d5ca41d5a5f5a6375063abd717a89f5c5f966` |

Los hashes de cada WAV/JSON están en los `SHA256SUMS` de cada directorio (generados en la VM) y en `SHA256SUMS.local` (200 entradas). Verificación local tras la descarga por trozos (`sha256sum -c` contra los `SHA256SUMS` remotos): `smoke/run-A,B,C` 4/4 OK cada uno, `probe/run-P2` 18/18 OK, `speech/run-S2` `s01/K*.wav` y `s03/K*.wav` 8/8 OK; tarballs `essentials` (`5f68b2e2…`), `synthetic-wavs` (`67158e68…`) y `speech-s01-s03` (`205996f0…`) con sha256 remoto = local. Total descargado: 137 archivos, 4,6 MB.

---

## 12. Problemas y limitaciones

1. **Señal sintética ≠ habla**: el smoke y la sonda validan el mecanismo, no inteligibilidad ni semántica. SI-SDR no es monótono en K sobre tonos (sensible a fase); usar solo como diagnóstico.
2. **`total_codebooks = 32`**: la primera sonda (P1) usó por error de diseño el total del checkpoint como referencia; se añadió `--reference-codebooks` (defecto 8) y se repitió (P2). P1 se conserva como evidencia complementaria. Lo mismo en la matriz de habla (S1 → S2); S1 y S2 producen WAV idénticos.
3. **Túnel SSM de puerto** (`AWS-StartPortForwardingSession`) no abrió el listener local en esta sesión; se usó descarga por trozos base64 (≈17,9 KB por llamada). Por volumen, quedan en la VM: WAV de habla salvo `s01`/`s03`, WAV de P1 y S1. Sus hashes están en `SHA256SUMS`.
4. **WER exploratorio**: referencia = pseudo-transcripción ASR (`asr_only`), 4 clips/4 hablantes, variabilidad del ASR de ~0,03–0,06 WER con audio idéntico. No hay verdad terreno humana.
5. **RTF del smoke** incluye la primera llamada CUDA; no es medida de rendimiento sostenido.
6. `energy_correlation` (0,42) es una métrica pobre para esta señal; se conserva por compatibilidad, no como gate.
7. Sombreado de paquetes con `PYTHONPATH=/opt/largesc-web/site-packages` (así corre la app): riesgo latente para cualquier medición hecha desde la app; documentado en `vm/env-with-asr-sitepackages-appended.json`.
8. `pytest.ini` local con `--basetemp=.pytest-tmp` da `PermissionError` (directorio con permisos rotos, fuera del alcance de este run).
9. **La VM sigue encendida** (decisión del usuario). Tope de coste: 1,03008 USD/h desde 19:27 UTC; a las 20:55 UTC ≈ 1,5 h ≈ 1,5 USD.
10. El repositorio local no es un checkout git: la identidad del código se apoya en `source_sha256` + `extra_files_sha256` + `upload-manifest.sha256`.

---

## 13. Recomendación concreta para la Fase 1

1. **Mecanismo**: un único `encode` a 8 codebooks por enunciado, guardar `codes8` (`int64 [8, T]`), y derivar K = 1, 2, 4, 8 por truncado `codes8[:, :K]` antes de `decode` (método B). No tocar `set_num_codebooks` para decodificar; no rellenar con ceros. Registrar la tasa teórica bruta 137,5·K bit/s y, aparte, el coste real de transmisión que defina el experimento (empaquetado, cabeceras, FEC).
2. **Tarea lingüística**: definir qué contenido «relevante» debe preservarse (p. ej. tokens críticos del manifiesto: nombres, cifras, negaciones) y medirlo con **referencia humana**, no pseudo-ASR. WER/CER solo como métrica secundaria; controlar la variabilidad del ASR (repeticiones, semilla/`beam_size`, `compute_type`).
3. **Corpus**: ampliar a ≥ 10 hablantes y frases con tokens críticos balanceados; mantener manifiesto sanitizado (id, sha256, procedencia, consentimiento).
4. **Controles**: (a) K = 8 como techo del códec; (b) control de ceros como negativo etiquetado; (c) Opus a tasas comparables como línea de base clásica (ya hay `opus.py`); (d) repetición del mismo encode para fijar determinismo.
5. **Hipótesis a formular (no a asumir)**: «con presupuesto ≤ 275 bit/s (K ≤ 2) la preservación de tokens críticos cae por debajo de X, mientras que…». El codebook 0 se llama «semántico» por su entrenamiento (destilación WavLM); si la Fase 1 quiere afirmar algo semántico debe demostrarlo con la tarea, no con SI-SDR ni con la jerarquía aquí verificada.
6. **Operativa**: ejecutar siempre desde un directorio aislado con `HF_HUB_OFFLINE=1`, con el venv MIMI sin `PYTHONPATH` antepuesto; descargar resultados por trozos SSM si el túnel falla; apagar la VM al terminar.

---

## 14. Comandos exactos para reproducir (sin credenciales)

Local (Windows, Git Bash), en `largesc-mimi-lab/`:

```bash
../voice-manifold-explorer/.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider --basetemp="$TEMP/pt"
```

```bash
../voice-manifold-explorer/.venv/Scripts/python.exe scripts/mimi-clean-smoke.py --output-dir "$TEMP/smoke-local"   # esperado: exit 3, blocked_preflight, sin red
```

VM (vía SSM; `RUN_ID=phase0d-20260901T2015Z`, `R=/root/voiceexp-phase0/$RUN_ID`, `V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python`, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`; scripts en `work/phase0-results/$RUN_ID/driver/`):

```bash
source work/phase0-results/phase0d-20260901T2015Z/driver/ssm-lib.sh   # REGION/INSTANCE/RUN_ID configurables por entorno
```

```bash
ssm_upload /tmp/phase0-pkg.tgz "$REMOTE_ROOT"   # tar.gz con code/{src,scripts,tests,pytest.ini} y speech/manifest-input.json
```

```bash
ssm_run work/phase0-results/phase0d-20260901T2015Z/driver/remote-10-env.sh 300 step10-env
```

```bash
ssm_run work/phase0-results/phase0d-20260901T2015Z/driver/remote-20-tests.sh 600 step20-tests
```

```bash
ssm_run work/phase0-results/phase0d-20260901T2015Z/driver/remote-30-preflight.sh 300 step30-preflight
```

```bash
ssm_run work/phase0-results/phase0d-20260901T2015Z/driver/remote-40-smoke.sh 900 step40-smoke
```

```bash
ssm_run work/phase0-results/phase0d-20260901T2015Z/driver/remote-60-probe.sh 900 step60-probe-P2
```

```bash
ssm_run work/phase0-results/phase0d-20260901T2015Z/driver/remote-50-verify.sh 300 step50-verify
```

```bash
ssm_run work/phase0-results/phase0d-20260901T2015Z/driver/remote-70-speech.sh 1500 step70-speech-S2
```

Comandos que ejecutan esos scripts dentro de la VM (desde `$R/code`):

```bash
$V -m pytest tests -q -p no:cacheprovider --basetemp=$R/.pytest-tmp
```

```bash
$V scripts/mimi-clean-smoke.py --device cuda:0 --duration-seconds 1.5 --seed 0 --output-dir $R/smoke --run-id A
```

```bash
$V scripts/mimi-codebook-probe.py --device cuda:0 --duration-seconds 1.5 --seed 0 --codebooks 1 2 4 8 --reference-codebooks 8 --include-zero-fill-control --output-dir $R/probe --run-id P2
```

```bash
$V scripts/phase0-verify-run.py --run-dir $R/smoke/run-A --run-dir $R/smoke/run-B --run-dir $R/smoke/run-C --probe-dir $R/probe/run-P2 --out-dir $R/verification
```

```bash
$V scripts/mimi-speech-codebook-matrix.py --manifest $R/speech/manifest-input.json --device cuda:0 --codebooks 1 2 4 8 --reference-codebooks 8 --max-cases 4 --asr large-v3-turbo --extra-sys-path /opt/largesc-web/site-packages --output-dir $R/speech --run-id S2
```

Descarga de artefactos sin túnel ni S3: `ssm_run … remote-82-export-split.sh` y `ssm_fetch_fast "$REMOTE_ROOT/export/<nombre>.tgz" <destino>` (verificación sha256 incluida).

No se hizo commit, push ni PR. No se detuvo ni reconfiguró la VM. No se descargó ningún modelo.
