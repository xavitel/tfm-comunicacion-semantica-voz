# Fase 0-B · Especificación de reproducibilidad y auditoría del entorno VM

- Fecha: 2026-09-01
- Alcance: **solo lectura**. No se ha modificado código fuente, no se ha arrancado AWS, no se ha
  abierto ningún túnel SSM, no se ha descargado nada, no se ha usado GPU ni audio privado.
  Único archivo escrito: este informe.
- Raíz auditada: `C:\Users\Javier Espejo\Downloads\VoiceExp\largesc-mimi-lab`
- Antecedente: `work/claude-runs/phase0-a-mimi-audit.md` (auditoría de la API de Mimi y de la
  ablación de codebooks). Este informe cubre la otra mitad: **qué hay que fijar y registrar para
  que una ejecución de Fase 0 sea reproducible**, y qué exige un preflight real en AWS.
- Convención de este documento: **[E]** = evidencia leída en un archivo del repo (con ruta y
  línea o clave); **[S]** = suposición o inferencia, explícitamente no verificada aquí.

---

## 1. Resumen ejecutivo

1. **La pila de la VM ya está documentada con precisión… pero para el entorno equivocado.** Los
   artefactos `meanvc2-lab/*.json` fijan Python 3.10.12 / Torch 2.5.1+cu124 / CUDA 12.4 /
   cuDNN 90100 en `/opt/largesc-web/meanvc2-venv` **[E]**. Ese venv es el de MeanVC2, creado
   explícitamente *aislado* del de MIMI. **La versión de Torch/CUDA del venv que realmente ejecuta
   MIMI (`/opt/.../largesc/.venv`) no está registrada en ningún archivo de este repo** — es el
   principal hueco de reproducibilidad y solo se cierra con un preflight en la VM (§6, P1).
2. **`moshi` no tiene versión fijada en ninguna parte**: `requirements.txt` dice `moshi>=0.2.10`
   sin techo **[E]**, y `requirements-web.txt` (lo que realmente se instala en la VM) **ni siquiera
   incluye `moshi` ni `torch`** **[E]**. La pila de MIMI en la VM es preexistente y no reproducible
   desde este repo.
3. **Los scripts de arranque/túnel/apagado están completos y son deterministas** en cuanto a
   región e instancia (`eu-south-2`, `i-0d42b6d90be4caf04`) **[E]**, con dos modos de fallo ya
   observados en los logs: `InsufficientInstanceCapacity` al arrancar y caída del túnel SSM
   (`wsasend: connection forcibly closed`) **[E]**. Ambos deben aparecer como fallos esperados en
   la checklist, no como sorpresas.
4. **El registro por ejecución ya existe al 80 %**: `scripts/mimi-clean-smoke.py` +
   `preflight.py` cubren fingerprint de código, sha256 del checkpoint, versiones y métricas
   **[E]**. Faltan cuatro bloques para cerrar la exigencia del propio plan
   (`ESTADO_Y_PLAN_EXPERIMENTAL.md` §5.8: «versión de modelo, número de codebooks, commit o hash
   del código, dispositivo, GPU, versiones, semilla y configuración ASR») **[E]**: **hardware/VM**,
   **entorno de dependencias congelado**, **sha256 de los artefactos de salida** y **coste/tiempo
   de VM**. Esquema propuesto completo en §7.
5. **El repo no es un checkout git** (`git log` vacío) **[E]** → `code_fingerprint()` devolverá
   `git_commit: null` y la identidad del código dependerá de `source_sha256`, que solo cubre
   4 archivos. Ver riesgo R2 y mitigación en §5.4.

---

## 2. Entorno que debe fijarse

### 2.1 Lo declarado en el repo (evidencia)

| Fuente | Contenido | Nota |
|---|---|---|
| `requirements.txt` **[E]** | `streamlit==1.60.0`, `numpy>=2.2,<3`, `pandas>=2.2,<4`, `plotly>=6.0,<7`, `soundfile>=0.13,<1`, `torch>=2.4,<2.8`, `torchaudio>=2.4,<2.8`, `speechbrain>=1.0,<2`, `moshi>=0.2.10`, `faster-whisper>=1.1,<2` | Solo `streamlit` está clavado. **`moshi` sin techo de versión** |
| `requirements-web.txt` **[E]** | `streamlit==1.60.0`, `numpy`, `pandas`, `plotly`, `soundfile`, `faster-whisper` | **Sin `torch`, sin `torchaudio`, sin `moshi`, sin `speechbrain`** |
| `publish-largesc-lab.ps1` **[E]** | Instala `requirements-web.txt` en `/opt/largesc-web/site-packages` **solo si** el intérprete de `largesc/.venv` no puede importar `streamlit` | La pila pesada (torch/moshi) se asume **preexistente** en `largesc/.venv` |
| `pytest.ini` **[E]** | `pythonpath=src`, `testpaths=tests`, `--basetemp=.pytest-tmp` | Reproducible tal cual |

**Conclusión [S→E]:** el entorno de MIMI en la VM **no se crea ni se versiona desde este
repositorio**. Se hereda de
`/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv` **[E]**. Por tanto
la reproducibilidad de Fase 0 **depende de capturar ese entorno**, no de reinstalarlo.

### 2.2 Lo medido en la VM (evidencia, pero de otro venv)

De `meanvc2-lab/vm-run-20260820.json` y `meanvc2-lab/ecapa-gpu-run-20260820.json` **[E]**:

| Clave | Valor | Venv |
|---|---|---|
| `python` | 3.10.12 | `/opt/largesc-web/meanvc2-venv` |
| `torch` / `torchaudio` | 2.5.1+cu124 | ídem |
| `cuda` | 12.4 | ídem |
| `cudnn` | 90100 | ídem |
| `ffmpeg` | 4.4.2-0ubuntu0.22.04.1 | sistema (→ Ubuntu 22.04 **[S]**) |
| `vram_bytes` | 23 661 248 512 (≈23 034 MiB observados) | GPU física |
| `existing_seed_mimi_environment_touched` | `false` | **declaración explícita de aislamiento** |

`docs/MEANVC2_INTEGRATION.md` §"Puerta para una futura validación" pide para MeanVC2
«Python 3.11, PyTorch/Torchaudio 2.5.1 CUDA 12.1, separado de Seed-VC/MIMI/RE-USE» **[E]** — es
decir, la intención documentada y la pila realmente creada (3.10.12 / cu124) **no coinciden**.
Lección aplicable a Fase 0: **fijar por medición, no por documento**.

**Importante [E]:** por la clave `existing_seed_mimi_environment_touched: false`, esos números
describen el venv de MeanVC2 y **no pueden atribuirse al de MIMI**. Tratarlos como la pila de MIMI
sería un error de auditoría.

### 2.3 Hardware de la VM (evidencia)

| Clave | Valor | Fuente |
|---|---|---|
| Proveedor / instancia | AWS EC2 `i-0d42b6d90be4caf04` | `parar-largesc-lab.bat`, `start-largesc-lab.ps1`, `vm-run-20260820.json` **[E]** |
| Región / AZ | `eu-south-2` / `eu-south-2a` | ídem **[E]** |
| Tipo | `g6.2xlarge` | `vm-run-20260820.json` **[E]** |
| GPU | NVIDIA L4, ~23 GiB VRAM | ídem **[E]** |
| Precio | 1.03008 USD/h (AWS Price List API, publicación 20260819165843, vigente 2026-08-01) | ídem **[E]** |
| Bucket de staging | `largesc-lab-154281998833-20260812` | `publish-largesc-lab.ps1` **[E]** |
| Driver NVIDIA | — | **no registrado en ningún archivo [S]**: hay que medirlo (§6, P1) |

### 2.4 Entorno local (verificado hoy)

| Comprobación | Resultado |
|---|---|
| `python` del sistema | `C:\Python313\python.exe` **[E]** |
| `torch`, `moshi`, `huggingface_hub`, `speechbrain` | **no instalados** **[E]** |
| `numpy` / `soundfile` | 2.3.5 / 0.14.0 **[E]** |
| Caché HF (`~/.cache/huggingface/hub`) | solo `models--speechbrain--spkrec-ecapa-voxceleb`; **sin pesos de MIMI** **[E]** |
| `voice-manifold-explorer/.venv` | `torch 2.11.0+cpu`, `torchaudio 2.11.0+cpu`, `huggingface_hub 1.25.1`, **sin `moshi`** **[E]** |
| `meanvc2-lab/venv` | solo `pip`/`setuptools` **[E]** |
| `.runs/` | solo `benchmark-opus.wav`; **ninguna ejecución previa de `mimi-clean-smoke`** **[E]** |
| Repo git | `git log` vacío / no es repositorio **[E]** |

Nota de compatibilidad **[E]**: el único venv local con Torch trae **2.11**, fuera del rango
`>=2.4,<2.8` de `requirements.txt`, y no tiene `moshi`. **No es un entorno válido** para el smoke.
Línea base de tests conocida: `37 passed in 4.49s` con el Python de
`voice-manifold-explorer/.venv` (`meanvc2-lab/baseline.json`, 2026-08-19) **[E]**.

### 2.5 Matriz de lo que debe quedar fijado

| Componente | Cómo fijarlo | Estado |
|---|---|---|
| Python | versión exacta `X.Y.Z` del intérprete de `largesc/.venv` | pendiente de medir **[S]** |
| Torch / Torchaudio | `torch.__version__` con sufijo `+cuXXX` | pendiente de medir **[S]** |
| CUDA / cuDNN / driver | `torch.version.cuda`, `torch.backends.cudnn.version()`, `nvidia-smi` | pendiente de medir; driver no registrado **[S]** |
| `moshi` | **clavar `moshi==X.Y.Z`** en el registro (no en `requirements.txt`: eso sería modificar código) | sin techo hoy **[E]** |
| Pesos de MIMI | `loaders.DEFAULT_REPO` + `loaders.MIMI_NAME` + **sha256 y bytes del archivo** | mecanismo ya implementado (`model_file_provenance`) **[E]** |
| Nombre esperado del checkpoint | `kyutai/moshiko-pytorch-bf16` / `tokenizer-e351c8d8-checkpoint125.safetensors` | aparece **solo como fixture de test** (`tests/test_preflight.py`) → **[S]**, hay que confirmarlo contra el `moshi` instalado |
| numpy / soundfile / speechbrain | versión exacta instalada | medible en el mismo preflight |
| ffmpeg | `ffmpeg -version` | 4.4.2 en la VM **[E]** |
| Congelado completo | `pip freeze` del venv de MIMI, guardado como artefacto | no existe **[S]** |

---

## 3. Scripts de arranque, túnel y apagado

### 3.1 Cadena verificada

| Paso | Archivo | Qué hace **[E]** |
|---|---|---|
| Lanzador | `iniciar-largesc-lab.bat` | Añade `C:\Program Files\Amazon\SessionManagerPlugin\bin` al PATH y llama a `scripts\start-largesc-lab.ps1` con `-NoProfile -ExecutionPolicy Bypass`. Solo arranca la VM si está detenida |
| Arranque + túnel | `scripts/start-largesc-lab.ps1` | `aws sts get-caller-identity` → `describe-instances` → `switch` por estado (`running` reutiliza; `pending`/`stopping` esperan; `stopped` arranca; **cualquier otro estado lanza excepción**) → espera SSM `Online` hasta `SsmWaitSeconds=600` → `ssm send-command` que arranca Streamlit → `ssm start-session` con `AWS-StartPortForwardingSession` 8502→8502 |
| Publicación | `scripts/publish-largesc-lab.ps1` | Empaqueta `app.py`, `src/`, `requirements-web.txt`, `config/meanvc2-artifacts.json`, biblioteca y transcripciones → ZIP → S3 → SSM descomprime en `/opt/largesc-web/app`, `rm -rf /opt/largesc-web/app/*` previo. Clona Seed-VC, prepara `seed-vc-site`, copia 4 casos preparados. Recuerda borrar el staging S3 |
| Reinicio | `scripts/restart-largesc-lab.ps1` | Import check, purga `__pycache__`, `pgrep`/`kill` del Streamlit anterior, relanza y hace `tail -n 30 /opt/largesc-web/streamlit.log` |
| Apagado | `parar-largesc-lab.bat` | `aws ec2 stop-instances` + `aws ec2 wait instance-stopped` en `eu-south-2` |
| Solo código | `scripts/publish-largesc-code-only.ps1`, `stage-reuse-pilot.ps1`, `publish-reuse-pilot.ps1` | Variantes de publicación/staging |

Variables de entorno inyectadas en la VM **[E]**: `PYTHONPATH=/opt/largesc-web/app/src:/opt/largesc-web/site-packages`,
`LARGESC_PREPARED_DIR`, `VOICEEXP_AUDIO_DIR`, `LARGESC_WEB_RUNS_DIR`, `LARGESC_WEB_LIBRARY_DIR`,
`LARGESC_ECAPA_CACHE`. Además `LARGESC_DEVICE` (por defecto `cuda:0`, `app.py:211`) y
`LARGESC_ENABLE_MEANVC2=0` como flag de bloqueo **[E]**.

### 3.2 Modos de fallo ya observados (evidencia en logs)

| Log | Fallo | Implicación para el preflight |
|---|---|---|
| `qa-bat.err.log` **[E]** | `An error occurred (InsufficientInstanceCapacity) when calling the StartInstances operation (reached max retries: 2)` + `Waiter InstanceRunning failed: Max attempts exceeded` | **La VM puede no arrancar por falta de capacidad en `eu-south-2`.** El plan de Fase 0 debe tolerar reintento diferido; no es un fallo del código |
| `qa-bat.err.log` **[E]** | `Error parsing parameter '--parameters': Expected: ',' received: ']'` | Los comandos multilínea pasados en línea a `ssm send-command` se rompen. `restart-largesc-lab.ps1` y `publish-largesc-lab.ps1` ya lo evitan usando `file://…json`; `start-largesc-lab.ps1` **sigue pasándolo en línea** → riesgo latente R5 |
| `ssm-tunnel.out.log` **[E]** | `Cannot perform start session: write tcp …: wsasend: An existing connection was forcibly closed by the remote host` | El túnel se cae; el smoke **no debe depender del túnel** (debe ejecutarse por `send-command`, no por la UI) |
| `qa-launcher.err.log` **[E]** | `Error al procesar -File 'C:\Users\Javier'…` | Rutas con espacios sin comillas en un lanzador; recordatorio de citar siempre las rutas |
| `ssm-tunnel-live.out.log` **[E]** | Sesión abierta y cerrada limpiamente | Caso de éxito de referencia |

### 3.3 Consecuencia de diseño para Fase 0

El smoke sintético **no necesita la app Streamlit ni el túnel**: `scripts/mimi-clean-smoke.py` es
un ejecutable autónomo **[E]**. La ruta reproducible correcta es **`ssm send-command` con
parámetros en `file://…json`** (patrón de `restart-largesc-lab.ps1` **[E]**) y recogida del
`report.json` como artefacto. Esto elimina de la cadena de reproducibilidad el túnel, Streamlit y
el navegador — tres de los cuatro modos de fallo observados.

---

## 4. Información que debe registrar cada ejecución

### 4.1 Lo que ya se registra (evidencia)

`scripts/mimi-clean-smoke.py` + `preflight.py` producen hoy **[E]**:

- `schema_version`, `kind`
- `code_fingerprint`: `git_commit`, `git_dirty`, `source_sha256` (sobre `runner.py`,
  `preflight.py`, `types.py`, `audio.py`), `fingerprinted_files`
- `runtime`: `python`, `platform`, `torch`, `cuda_available`, `cuda_version`, `cuda_device_name`,
  `moshi`
- `config`: `device`, `sample_rate`, `codebooks`, `frame_duration_ms`,
  `duration_seconds_requested`, `seed`
- `safety`: `download_attempted`, `private_audio_used`, `audio_source`, `meanvc2`, `seedvc`,
  `moshi_lora`, `reuse`, `streaming` — todos declarativos y en `false`
- `preflight`: `ready`, `reason`, `source`, `repo`, `filename`
- `model_file`: `path`, `size_bytes`, `sha256`
- `metrics`: `encode_seconds`, `decode_seconds`, `rtf`, `token_count`, `bitrate_bps`,
  `energy_correlation`
- `outputs`: `input_path`, `reconstruction_path`, `codes_path`, `report_path`
- `status` ∈ {`not_started`, `blocked_preflight`, `failed`, `passed`}; `errors[]`
- Exit codes: `0` passed, `1` fallo, `3` `blocked_preflight` **[E]**

Precedentes de buen registro en el repo, reutilizables como plantilla **[E]**:
`meanvc2-lab/vm-run-20260820.json` (bloque `vm` con horas, precio y coste tope, `isolation` con
la pila, hashes de artefactos con licencia declarada) y `meanvc2-lab/ecapa-gpu-run-20260820.json`
(bloque `preflight` con SSM/CUDA/VRAM/ffmpeg, `*_smoke` con `output_sha256` y `rtf`).

### 4.2 Lo que falta (huecos)

| Hueco | Por qué importa | Precedente que lo resuelve |
|---|---|---|
| **Hardware / VM** | `runtime` captura `cuda_device_name`, pero no `instance_id`, `instance_type`, región, AZ, VRAM total, driver NVIDIA | bloque `vm` de `vm-run-20260820.json` **[E]** |
| **Entorno congelado** | Sin `pip freeze` no se puede reconstruir la ejecución; `moshi` no tiene techo de versión | — (nuevo) |
| **sha256 de las salidas** | Sin hash del WAV y de `tokens.npy` no se puede probar que dos ejecuciones son idénticas | `output_sha256` de `ecapa-gpu-run` **[E]** |
| **Coste y ventana temporal de VM** | Exigencia operativa ya establecida en la práctica del laboratorio | `runtime_hours_upper_bound`, `hourly_price_usd`, `compute_cost_usd_upper_bound` **[E]** |
| **Timestamps UTC** | Hoy solo hay el `int(time.time())` del nombre de carpeta | `started_utc` / `stopped_confirmed_utc` **[E]** |
| **cuDNN, ffmpeg, VRAM libre** | Ya se registraron para MeanVC2; deberían registrarse igual aquí | bloque `preflight` de `ecapa-gpu-run` **[E]** |
| **Cobertura del fingerprint** | `source_sha256` cubre 4 archivos; `benchmark.py`/`network.py` quedan fuera y **sí** afectan a los brazos con pérdidas | `protected_files` de `baseline.json` **[E]** |
| **Warm-up y percentiles** | Un único `encode`/`decode` no mide RTF sostenido; ya está señalado como riesgo en el plan (§5.2) **[E]** y `opus_performance()` ya implementa p50/p95 para Opus **[E]** | `benchmark.opus_performance` |
| **Resultado de los tests** | La provenance de código sin «tests verdes» no dice si el código funcionaba | `baseline.json`: `test_command` + `test_result` **[E]** |

---

## 5. Confirmado localmente vs. requiere preflight real en AWS

### 5.1 Confirmado localmente, sin GPU y sin red (verificado hoy)

- La lógica de preflight nunca toca la red: `local_files_only=True` y el fallo se reporta como
  `not ready`; hay un test con *downloader* espía que lo demuestra
  (`tests/test_preflight.py`) **[E]**.
- El generador de audio sintético es determinista, mono 24 kHz, pico ≤0.2, y **rechaza duraciones
  fuera de [1.0, 2.0] s** con `ValueError` **[E]**.
- `model_file_provenance` y `code_fingerprint` son estables y reproducibles **[E]**.
- `runtime_versions()` es import-safe: sin torch devuelve `torch: None`, `cuda_available: False`
  **[E]**.
- La lógica de máscara de pérdidas y su propagación al decodificador se validan con un doble del
  runner, sin modelo (`tests/test_mimi_loss_variant.py`) **[E]**.
- **En esta máquina el smoke termina en `blocked_preflight` (exit 3) sin tocar la red**, porque
  faltan `torch`, `moshi`, `huggingface_hub` y los pesos **[E]**. Es el comportamiento correcto.

### 5.2 Requiere preflight real en AWS (no verificable aquí)

- Versión exacta de Python/Torch/CUDA/cuDNN/driver y de `moshi` en el venv de MIMI **[S]**.
- Existencia y ruta del checkpoint de MIMI en la VM; su sha256 y tamaño reales **[S]**.
- Que `loaders.DEFAULT_REPO`/`MIMI_NAME` resuelvan a los nombres que asume el test **[S]**.
- Que `device="cuda:0"` cargue y que haya VRAM suficiente; L4 con 23 GiB es holgado para Mimi
  **[S]**, pero puede estar ocupada por Streamlit/Seed-VC ya en marcha.
- RTF real en L4 y su estabilidad (el único dato de RTF de MIMI en el repo, 1,11×, es de una
  medición única sobre 6,08 s de audio real y **sin warm-up**, `ESTADO_Y_PLAN_EXPERIMENTAL.md`
  §4.2 **[E]** — no sirve como referencia).
- Que la instancia arranque (ver `InsufficientInstanceCapacity` **[E]**).
- Salida de `nvidia-smi` y `ffmpeg -version` en la sesión concreta.

### 5.3 Explícitamente fuera de alcance de Fase 0

Audio privado o de corpus; ASR/Whisper; ECAPA; RE-USE; MeanVC2/Seed-VC; Moshi/LoRA; streaming;
UEP. El bloque `safety` del `report.json` ya declara los cinco últimos en `false` **[E]** y debe
mantenerse así.

### 5.4 Riesgos

- **R1 · Pila de MIMI no versionada.** `requirements-web.txt` no instala torch ni moshi **[E]**;
  la pila es heredada y podría cambiar sin dejar rastro. *Mitigación:* guardar `pip freeze` +
  `moshi.__version__` como artefacto de cada ejecución.
- **R2 · Identidad de código débil.** Sin git **[E]**, `source_sha256` cubre 4 archivos.
  *Mitigación:* registrar además hashes de `benchmark.py`, `network.py`, del script ejecutado y el
  resultado de `pytest`, al estilo `baseline.json`.
- **R3 · `moshi>=0.2.10` sin techo.** Una actualización puede cambiar la semántica de
  `set_num_codebooks`/`decode` (dependencia crítica identificada en el informe Fase 0-A).
  *Mitigación:* clavar la versión observada en el registro y comparar entre ejecuciones.
- **R4 · Coste de VM olvidado.** La L4 cuesta 1,03 USD/h **[E]** y hay precedente de dejarla
  encendida a petición (`status: passed_keep_vm_running` **[E]**). *Mitigación:* `parar-largesc-lab.bat`
  como último paso obligatorio y `stopped_confirmed_utc` en el registro.
- **R5 · `send-command` en línea en `start-largesc-lab.ps1`.** Mismo patrón que ya falló en
  `qa-bat.err.log` **[E]**. *Mitigación:* para el smoke usar siempre `file://…json`.
- **R6 · `publish` hace `rm -rf /opt/largesc-web/app/*`** **[E]**. Publicar en mitad de una
  campaña destruye el estado del app remoto. *Mitigación:* no publicar entre las dos ejecuciones
  de reproducibilidad.
- **R7 · Staging S3 sin borrar.** El propio script lo advierte **[E]**; hay precedente de
  `deleted_after_transfer: true, verified_empty: true` **[E]**. *Mitigación:* verificar vacío y
  registrarlo.
- **R8 · RTF de archivo ≠ latencia streaming**, y una única medición sin warm-up no es una
  medida (riesgos 1 y 2 del plan **[E]**). *Mitigación:* `warmup>=3`, `repeats>=10`, p50/p95, y
  no comparar RTF entre ejecuciones como criterio de igualdad.

---

## 6. Procedimiento de preflight en AWS (propuesta, no ejecutada)

Los tres pasos se lanzan con `aws ssm send-command … --parameters "file://<json>"` (patrón de
`restart-largesc-lab.ps1` **[E]**), **sin túnel y sin tocar Streamlit**.

**P0 · Local, sin red ni GPU.** `python -m pytest tests -q` con un intérprete que cumpla
`requirements.txt`; guardar comando y resultado tal cual (`test_command` / `test_result`, patrón
`baseline.json` **[E]**). Referencia previa conocida: `37 passed in 4.49s` **[E]**.

**P1 · Preflight de entorno en la VM (sin cargar modelo, sin red).** Recoge exactamente lo que
falta de §2.5:

```bash
V=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
$V - <<'PY'
import json, platform, sys
info = {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable}
try:
    import torch
    info |= {"torch": torch.__version__, "cuda": torch.version.cuda,
             "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info |= {"gpu": p.name, "vram_bytes": p.total_memory}
except Exception as e:
    info["torch_error"] = repr(e)
for m in ("moshi", "numpy", "soundfile", "huggingface_hub", "speechbrain", "torchaudio"):
    try:
        info[m] = __import__(m).__version__
    except Exception as e:
        info[m] = f"ERROR: {e!r}"
print(json.dumps(info, indent=2))
PY
$V -m pip freeze
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
ffmpeg -version | head -n 1
```

Cierra los **[S]** de §2.5. Evidencia a archivar: salida literal en
`work/claude-runs/phase0-b-vm-preflight.txt` y el `pip freeze` como artefacto aparte.

**P2 · Preflight de pesos (sin red, sin GPU).** Confirma que
`check_mimi_local_weights()` resuelve un checkpoint local y devuelve `ready: true`, y registra
`repo`/`filename` reales frente a los del fixture **[S]**. Si devuelve `ready: false`, la Fase 0
queda **bloqueada** ahí y no debe intentarse nada más — es el comportamiento correcto del código.

**P3 · Smoke sintético.**

```bash
$V scripts/mimi-clean-smoke.py --device cuda:0 --duration-seconds 1.5 --seed 0 \
    --checkpoint-path <ruta resuelta en P2>
```

Esperado: `status: passed`, `safety.download_attempted: false`,
`safety.private_audio_used: false`, exit 0. Recuperar `report.json` y los artefactos.
Repetir una segunda vez para el criterio de reproducibilidad de §7.3. **Apagar la VM al terminar.**

---

## 7. Esquema JSON propuesto para el resultado del smoke sintético

`schema_version: 2` — **superconjunto compatible** del `schema_version: 1` actual: mantiene todas
las claves existentes **[E]** y añade los bloques del hueco §4.2. Los campos nuevos van marcados
con `# NUEVO`. Es una propuesta de especificación; **no se ha aplicado ningún cambio de código**.

```jsonc
{
  "schema_version": 2,
  "kind": "mimi-clean-smoke-phase0",
  "run_id": "phase0b-20260901T101500Z-0",     // NUEVO: id estable, no el int(time.time()) del path
  "started_utc":  "2026-09-01T10:15:00Z",     // NUEVO
  "finished_utc": "2026-09-01T10:15:07Z",     // NUEVO

  "code_fingerprint": {
    "git_commit": null,                        // null esperado: el repo no es un checkout git
    "git_dirty": null,
    "source_sha256": "<64 hex>",
    "fingerprinted_files": ["audio.py", "preflight.py", "runner.py", "types.py"],
    "extra_files_sha256": {                    // NUEVO: cierra R2
      "src/largesc_mimi_lab/benchmark.py": "<64 hex>",
      "src/largesc_mimi_lab/network.py": "<64 hex>",
      "scripts/mimi-clean-smoke.py": "<64 hex>"
    },
    "tests": {                                 // NUEVO: patrón baseline.json
      "command": "python -m pytest tests -q",
      "result": "N passed in X.XXs",
      "when_utc": "2026-09-01T10:05:00Z"
    }
  },

  "runtime": {
    "python": "3.10.12",
    "platform": "Linux-…-x86_64-with-glibc2.35",
    "torch": "2.5.1+cu124",
    "cuda_available": true,
    "cuda_version": "12.4",
    "cuda_device_name": "NVIDIA L4",
    "moshi": "0.2.x",                          // debe quedar CLAVADO, hoy es >=0.2.10 sin techo
    "cudnn": 90100,                            // NUEVO
    "torchaudio": "2.5.1+cu124",                // NUEVO
    "numpy": "2.x.y",                           // NUEVO
    "soundfile": "0.13.x",                      // NUEVO
    "ffmpeg": "4.4.2-0ubuntu0.22.04.1",         // NUEVO
    "venv_path": "/opt/…/largesc/.venv",        // NUEVO: qué entorno, exactamente
    "pip_freeze_sha256": "<64 hex>",            // NUEVO
    "pip_freeze_path": "env/pip-freeze.txt"     // NUEVO: artefacto adjunto
  },

  "hardware": {                                 // NUEVO: bloque completo, patrón vm-run-20260820
    "provider": "AWS EC2",
    "instance_id": "i-0d42b6d90be4caf04",
    "instance_type": "g6.2xlarge",
    "region": "eu-south-2",
    "availability_zone": "eu-south-2a",
    "gpu": "NVIDIA L4",
    "nvidia_driver": "<de nvidia-smi>",
    "vram_total_bytes": 23661248512,
    "vram_used_bytes_before": 0,
    "cpu_count": null,
    "hourly_price_usd": 1.03008,
    "pricing_source": "AWS Price List API, publicación 20260819165843, vigente 2026-08-01",
    "vm_started_utc": "…",
    "vm_stopped_confirmed_utc": "…",
    "runtime_hours_upper_bound": 0.0,
    "compute_cost_usd_upper_bound": 0.0
  },

  "config": {
    "device": "cuda:0",
    "sample_rate": 24000,
    "codebooks": 8,
    "frame_duration_ms": 80,
    "duration_seconds_requested": 1.5,
    "seed": 0,
    "include_asr": false,                       // NUEVO: explícito, no implícito
    "warmup": 3,                                // NUEVO
    "repeats": 10                               // NUEVO
  },

  "safety": {
    "download_attempted": false,
    "private_audio_used": false,
    "audio_source": "synthetic-local",
    "meanvc2": false, "seedvc": false, "moshi_lora": false,
    "reuse": false, "streaming": false,
    "tunnel_used": false,                       // NUEVO: el smoke no depende del túnel
    "s3_staging_used": false,                   // NUEVO
    "s3_staging_deleted": null                  // NUEVO: null si no se usó
  },

  "preflight": {
    "ready": true,
    "reason": "Pesos MIMI encontrados en caché local: …",
    "source": "explicit_checkpoint",            // o "local_hf_cache"
    "repo": "kyutai/…",                         // confirmar contra el moshi instalado
    "filename": "…safetensors",
    "ssm_ping": "Online"                        // NUEVO: patrón ecapa-gpu-run
  },

  "model_file": { "path": "…", "size_bytes": 0, "sha256": "<64 hex>" },

  "audio": {
    "duration_seconds_actual": 1.5,
    "sample_rate": 24000,
    "channels": 1,                              // NUEVO
    "input_sha256": "<64 hex>",                 // NUEVO: fija la entrada sintética
    "peak_abs": 0.2                             // NUEVO
  },

  "metrics": {
    "encode_seconds": 0.0, "decode_seconds": 0.0, "rtf": 0.0,
    "token_count": 0, "bitrate_bps": 0.0, "energy_correlation": 0.0,
    "bits_per_token_assumed": 11,               // NUEVO: hoy es un supuesto implícito del código
    "frames": 0,                                // NUEVO: T
    "codes_shape": [8, 19],                     // NUEVO
    "si_sdr_db": null,                          // NUEVO
    "rms_input_dbfs": null, "rms_output_dbfs": null,   // NUEVO
    "timing": {                                 // NUEVO: cierra R8 (patrón opus_performance)
      "encode_p50": 0.0, "encode_p95": 0.0,
      "decode_p50": 0.0, "decode_p95": 0.0,
      "rtf_p50": 0.0, "rtf_p95": 0.0
    }
  },

  "outputs": {
    "input_path": "…/input.wav",
    "reconstruction_path": "…/mimi.wav",
    "codes_path": "…/tokens.npy",
    "report_path": "…/report.json",
    "sha256": {                                 // NUEVO: criterio objetivo de reproducibilidad
      "input.wav": "<64 hex>",
      "mimi.wav": "<64 hex>",
      "tokens.npy": "<64 hex>"
    }
  },

  "status": "passed",                           // not_started | blocked_preflight | failed | passed
  "exit_code": 0,                               // NUEVO: 0 passed · 1 failed · 3 blocked_preflight
  "errors": [],
  "notes": [                                    // NUEVO
    "Señal sintética armónica: no autoriza ninguna conclusión semántica ni de identidad.",
    "RTF de archivo; no es latencia de streaming."
  ]
}
```

### 7.1 Invariantes que el registro debe cumplir

- `status == "passed"` ⟺ `exit_code == 0` y `errors == []`.
- `safety.download_attempted == false` y `safety.private_audio_used == false` **siempre**, en
  cualquier `status`.
- `preflight.ready == false` ⟹ `status == "blocked_preflight"` y `exit_code == 3`.
- `metrics.token_count == config.codebooks * metrics.frames`.
- `1.0 <= audio.duration_seconds_actual <= 2.0` (garantizado por `synthetic_clean_audio` **[E]**).

### 7.2 Compatibilidad

Todas las claves de `schema_version: 1` **[E]** se conservan con el mismo nombre y tipo, así que
un lector de v1 sigue funcionando sobre un informe v2. Los nuevos campos son aditivos; `null` es
el valor válido cuando algo no se midió (patrón ya usado en el repo, p. ej.
`codebooks: null` en `benchmarks/*/experiment.json` **[E]**).

### 7.3 Criterio de reproducibilidad entre dos ejecuciones

**Deben coincidir bit a bit:** `code_fingerprint.source_sha256`, `extra_files_sha256`,
`model_file.sha256`, `runtime.pip_freeze_sha256`, `runtime.moshi`, `audio.input_sha256`,
`metrics.token_count`, `metrics.codes_shape`, `outputs.sha256["tokens.npy"]` y
`outputs.sha256["mimi.wav"]`.
**No deben usarse como criterio de igualdad:** todos los tiempos, `rtf`, `timing.*`, y
`hardware.vram_used_bytes_before`.
*Advertencia [S]:* la igualdad bit a bit del WAV en GPU depende del determinismo de cuDNN/TF32; si
falla, el criterio correcto es igualdad exacta de `tokens.npy` **más** tolerancia numérica estrecha
en el audio, y hay que registrar esa decisión en `notes`.

---

## 8. Checklist de preflight

Orden estricto; parar en el primer `NO`.

- [ ] **1. Local, sin red** · `python -m pytest tests -q` en verde con un intérprete que cumpla
      `requirements.txt`; comando y resultado anotados.
- [ ] **2. Credenciales** · `aws sts get-caller-identity` responde y el ARN es el esperado.
- [ ] **3. Estado de la VM** · `describe-instances` devuelve `stopped` o `running`. Cualquier otro
      estado: **no arrancar** (el propio script lanza excepción **[E]**).
- [ ] **4. Arranque tolerante a fallo** · si aparece `InsufficientInstanceCapacity` **[E]**,
      reintentar más tarde; no forzar ni cambiar de tipo de instancia sin decisión del usuario.
- [ ] **5. SSM `Online`** · `describe-instance-information` → `PingStatus: Online` (hasta 600 s **[E]**).
      Registrar en `preflight.ssm_ping`.
- [ ] **6. Preflight de entorno (P1)** · Python/Torch/CUDA/cuDNN/driver/`moshi`/`pip freeze`/
      `nvidia-smi`/`ffmpeg` capturados y archivados. **Sin esto no hay reproducibilidad.**
- [ ] **7. Preflight de pesos (P2)** · `check_mimi_local_weights()` → `ready: true`; `repo`,
      `filename`, `path`, `size_bytes`, `sha256` registrados. Si `false`: **STOP, bloqueo
      legítimo**, no intentar red.
- [ ] **8. VRAM libre** · `nvidia-smi` muestra margen suficiente frente a lo que ya corra en la L4.
- [ ] **9. Smoke (P3)** · `mimi-clean-smoke.py --device cuda:0 --duration-seconds 1.5 --seed 0
      --checkpoint-path <…>` vía `send-command` con `file://…json`; **sin túnel, sin publicar**.
      Esperado `status: passed`, `exit_code: 0`.
- [ ] **10. Segunda ejecución** · repetir el paso 9 y comprobar los invariantes de §7.3.
- [ ] **11. Higiene de red/almacenamiento** · `safety.download_attempted: false` y
      `private_audio_used: false` en ambos informes; si se usó staging S3, borrado y verificado
      vacío **[E]**.
- [ ] **12. Apagado** · `parar-largesc-lab.bat` y confirmar `instance-stopped`; registrar
      `vm_stopped_confirmed_utc`, horas y coste tope (1,03008 USD/h **[E]**).
