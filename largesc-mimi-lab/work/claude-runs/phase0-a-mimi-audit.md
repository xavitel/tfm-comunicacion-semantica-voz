# Fase 0-A · Auditoría del uso actual de MIMI y viabilidad de una ablación de codebooks

- Fecha: 2026-09-01
- Alcance: solo lectura. No se ha ejecutado MIMI, no se ha arrancado AWS, no se ha usado GPU,
  no se han descargado pesos, no se ha usado audio privado y no se ha modificado ningún archivo
  fuera de este informe.
- Raíz auditada: `C:\Users\Javier Espejo\Downloads\VoiceExp\largesc-mimi-lab`
- Objetivo: determinar si el código actual permite una ablación controlada del número de
  codebooks (decodificar con K' < K) para una futura prueba de estructura semántica, y qué
  smoke reproducible es seguro montar.

---

## 1. Resumen ejecutivo

1. **El repositorio ya tiene un camino MIMI limpio, aislado y con provenance**: `MimiRunner`
   (encode/decode) + `scripts/mimi-clean-smoke.py` (preflight sin red, audio sintético 1–2 s,
   `report.json` reproducible). Es la base correcta para la ablación.
2. **El número de codebooks es configurable *en carga*, no *en decodificación*.** Hoy solo
   existe `TestConfig.codebooks` (por defecto 8), aplicado una vez con
   `model.set_num_codebooks(...)` en el constructor (`runner.py:50`). No existe ninguna API para
   decodificar el mismo tensor de tokens con K' < K.
3. **El único mecanismo actual de "quitar información" es enmascarar frames temporales
   completos poniéndolos a 0** (`MimiRunner.decode_token_frames`, `runner.py:188-206`). Eso
   **no** es una ablación de codebooks y, además, **fabrica tokens**: el índice 0 es una entrada
   válida del codebook, no un "token ausente". Sirve para el estudio de pérdidas de red, no para
   estudiar estructura semántica por codebook.
4. **Vía correcta y sin fabricar tokens: truncar filas + reducir `n_q`.** Recortar el tensor a
   las primeras K' filas (`codes[:K', :]`) y decodificar con el cuantizador configurado a K'
   codebooks reproduce exactamente "no sumar los residuos de refinamiento". Esto requiere
   verificar la semántica exacta de `set_num_codebooks` / `decode` en el `moshi` instalado
   (ver §5 y §7): es una **hipótesis fuerte, aún no verificada en este entorno**.
5. **Bloqueo local duro**: en esta máquina no hay `torch`, no hay `moshi` y **no hay pesos de
   MIMI en la caché de Hugging Face**. Cualquier ejecución real (incluido el smoke actual) queda
   bloqueada aquí por diseño (`status: blocked_preflight`, exit 3) hasta ejecutarse en el entorno
   GPU ya existente o en un entorno con checkpoint preposicionado. Ver §6 y §9.

---

## 2. Inventario verificado: módulos, scripts y tests de MIMI

### 2.1 Código fuente (`src/largesc_mimi_lab/`)

| Archivo | Rol respecto a MIMI | Notas verificadas |
|---|---|---|
| `runner.py` | **Adaptador único de MIMI.** `MimiRunner.__init__` carga el modelo; `run()` hace el round-trip completo; `decode_token_frames()` decodifica tokens con máscara de pérdidas | Es el *único* punto del repo que llama a `moshi` para MIMI (`runner.py:40,48,49,50`) |
| `preflight.py` | Preflight sin red, audio sintético, provenance (hash del checkpoint, fingerprint de código, versiones) | `check_mimi_local_weights` usa `local_files_only=True`; un fallo de caché se reporta, no descarga (`preflight.py:69-87`) |
| `types.py` | `TestConfig(sample_rate=24000, codebooks=8, frame_duration_ms=80, max_duration_seconds=60, max_bytes=50MB)`; `MimiTestResult`, `ChannelConfig`, `CodecConfig` | `types.py:9-15` |
| `benchmark.py` | `run_mimi_loss_variant()`: un encode limpio + ocultación de frames lógicos perdidos | Usa `runner.decode_token_frames` y `network.loss_mask` (`benchmark.py:60-77`) |
| `network.py` | Packetización lógica (2 frames MIMI = 160 ms) y máscaras de pérdida reproducibles | `network.py:20` |
| `reuse.py`, `identity.py`, `meanvc2*.py`, `opus.py`, `vad.py`, `analysis.py`, `audio.py`, `evaluation.py`, `storage.py`, `catalog.py`, `corpus.py` | Caminos **ajenos** al codec MIMI (restaurador RE-USE, Seed-VC/MeanVC2, Opus, VAD, métricas, persistencia) | No deben tocarse para la ablación |

### 2.2 Scripts

| Script | Qué hace | Relevancia |
|---|---|---|
| `scripts/mimi-clean-smoke.py` | **Smoke de Fase 0 ya existente.** Preflight → audio sintético (1–2 s, semilla) → `MimiRunner.run(..., include_asr=False)` → `report.json` | Plantilla exacta a reutilizar para la ablación |
| `scripts/run_reuse_pilot.py` | Piloto RE-USE; instancia `MimiRunner(config=TestConfig(codebooks=8))` (`:49`) | Confirma que 8 está fijado en todos los llamantes |
| `scripts/run-identity-benchmark.py`, `scripts/meanvc2-smoke.py` | Otros brazos, no MIMI codec | Fuera de alcance |
| `scripts/*.ps1` (`iniciar-largesc-lab.bat`, `start/restart/publish-largesc-lab.ps1`) | Arranque de la VM GPU vía SSM, publicación a `/opt/largesc-web`, túnel a `localhost:8502` | **No ejecutar** en esta fase |

### 2.3 Tests (`tests/`, `pytest.ini`: `pythonpath=src`, `testpaths=tests`)

| Test | Cobertura verificada |
|---|---|
| `test_preflight.py` | Preflight con `downloader` inyectado (nunca red), determinismo y límites 1.0–2.0 s de `synthetic_clean_audio`, hash de provenance, fingerprint de código, `runtime_versions` import-safe. **13 tests, todos CPU y sin modelo.** |
| `test_mimi_loss_variant.py` | `run_mimi_loss_variant` con un `FakeMimiRunner` (matriz de tokens falsa 8×13) — prueba que la máscara y el `concealment` llegan al decodificador, **sin cargar MIMI** |
| `test_portrait_runner.py` | Construye `MimiRunner` con `object.__new__` y `_embedding` inyectado (`config=TestConfig(sample_rate=100, codebooks=2)`) — patrón ya establecido para testear sin modelo |
| Resto (`test_audio/analysis/network/evaluation/reuse/storage/identity/meanvc2*`) | No cargan MIMI |

**Hecho clave:** existe un patrón consolidado de test sin GPU y sin pesos (doble del runner /
`object.__new__`). La lógica de ablación puede validarse íntegramente en CPU con tests unitarios
antes de tocar la GPU.

---

## 3. API exacta de codificación/decodificación (verificado en este repo)

### 3.1 Carga

```python
# runner.py:38-53
from moshi.models import loaders
resolved_weight_path = str(weight_path) if weight_path is not None \
    else hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)
self.model = loaders.get_mimi(resolved_weight_path, device=device)   # device debe ser indexado: "cuda:0"
self.model.set_num_codebooks(config.codebooks)                        # <-- se fija UNA vez, aquí
self.model.eval()
```

- `device == "cuda"` se normaliza a `"cuda:0"` (`runner.py:27-28`) porque el loader de moshi
  exige dispositivo indexado.
- Fallos de carga se envuelven en `MimiUnavailableError`.

### 3.2 Encode

```python
# runner.py:110-121
waveform = torch.from_numpy(samples).view(1, 1, -1).to(device)   # [B=1, C=1, N]  float32, 24 kHz mono
with torch.inference_mode():
    codes = self.model.encode(waveform)                          # [B=1, K, T]  int64
```

- Forma de salida verificada indirectamente: se registra `codes.shape` y `codes.shape[-1]` como
  `frames`, y se guarda `codes.squeeze(0)` en `tokens.npy` → **matriz 2D `[K, T]`**
  (`runner.py:121,130`; consumido como `[codebooks, frames]` en `app.py:330-332`).
- `T ≈ duración × 12.5` (frame de 80 ms; `frame_duration_ms=80`).

### 3.3 Decode

```python
# runner.py:124
decoded = self.model.decode(codes)      # [B, 1, N']  -> squeeze() -> np.float32 mono 24 kHz
```

```python
# runner.py:188-206  (decode con máscara de pérdidas)
def decode_token_frames(self, codes, missing_frames=None, concealment="zero"):
    matrix = np.asarray(codes, dtype=np.int64).copy()
    if matrix.ndim == 3: matrix = matrix.squeeze(0)          # acepta [1,K,T] o [K,T]
    for frame in sorted(...):
        if concealment == "repeat" and frame > 0: matrix[:, frame] = matrix[:, frame - 1]
        else:                                     matrix[:, frame] = 0      # <-- FABRICA índice 0
    tensor = torch.from_numpy(matrix).unsqueeze(0).to(self.device)           # [1,K,T]
    with torch.inference_mode():
        decoded = self.model.decode(tensor)
```

**Contrato de entrada del decodificador tal como lo usa el repo:** tensor `int64` de forma
`[1, K, T]` en el mismo `device`, con `K` igual al número de codebooks configurado en carga.

### 3.4 Métricas asociadas (para comparabilidad entre brazos)

- `token_count = codes.numel()`; `bitrate = token_count * 11 / duración` (`runner.py:119-120`) →
  **supuesto de 11 bits/token (cardinalidad 2048)**, no leído del modelo. Con K' codebooks el
  bitrate escala linealmente; el `report.json` debe registrar K' explícitamente para que la
  comparación no sea engañosa.
- `benchmark.py:73` repite el mismo `11/8` para el payload en bytes.

---

## 4. Número y orden de codebooks

**Verificado en este repo:**

- Valor por defecto y único usado: **8** (`types.py:11`; `run_reuse_pilot.py:49`; textos fijos en
  `app.py:815,821,865`; `README.md:5`).
- `scripts/mimi-clean-smoke.py --codebooks N` **ya expone** el parámetro y lo propaga a
  `TestConfig(codebooks=N)` → `set_num_codebooks(N)`. Es decir, **ya se puede hacer un barrido de
  K re-codificando**, aunque no una ablación sobre el *mismo* tensor de tokens.
- Frame rate: 12.5 Hz (80 ms). Tokens de ejemplo documentados: `608 = 8 codebooks × 76 frames`
  (`docs/ESTADO_Y_PLAN_EXPERIMENTAL.md:77`).
- Orden: el repo trata la fila 0 como el primer codebook en el mapa `codebook × tiempo`
  (`app.py:330`), pero **en ningún punto del código se distingue el codebook semántico de los
  acústicos**. El único lugar donde aparece esa distinción es el plan (`Fase 4`:
  «Proteger de forma diferente el codebook semántico y los acústicos»,
  `docs/ESTADO_Y_PLAN_EXPERIMENTAL.md:194`), como intención, no como implementación.

**Hipótesis (no verificable en este entorno, ver §6):** en MIMI/moshi el cuantizador es un
`SplitResidualVectorQuantizer` con **1 codebook semántico (índice 0) + 7 acústicos residuales
(índices 1..7)**, y `encode` concatena `[semántico, resto]` en ese orden, de modo que la fila 0 de
`tokens.npy` es el token semántico y las filas 1..7 son refinamientos residuales ordenados de
grueso a fino. Esta es la premisa de toda la prueba de estructura semántica y **debe verificarse
por introspección del paquete instalado antes de interpretar cualquier resultado** (§7, paso V1).

---

## 5. Cómo decodificar con menos codebooks sin fabricar tokens inválidos

### 5.1 Lo que NO sirve

| Opción | Por qué se descarta |
|---|---|
| `matrix[k:, :] = 0` (poner a cero las filas de refinamiento) | **Fabrica tokens**: el índice 0 es una entrada válida del codebook, así que el decodificador *suma* el vector aprendido en la posición 0 de cada RVQ residual en lugar de omitir el residuo. El resultado no es "menos información", es "otra información". Este es exactamente el mecanismo de `decode_token_frames` (`runner.py:200`) y por eso ese método sirve para pérdidas de canal, **no** para ablación. |
| Pasar `codes[:K', :]` con el modelo aún configurado a `K=8` | Depende de que `decode` derive el número de codebooks de `codes.shape[1]`; si en cambio usa `self.n_q` fijo, dará error de forma o (peor) un resultado silenciosamente incorrecto. No asumir. |
| Re-codificar el audio con `--codebooks K'` y comparar | Es un barrido válido y ya soportado, pero **no es la misma cadena de tokens**: el encoder residual produce filas distintas al cambiar `n_q`, así que no aísla "qué añade cada refinamiento" sobre un mismo encode. Útil como control, no como ablación. |

### 5.2 Lo que sí sirve (forma soportada propuesta)

**Truncar filas + reducir `n_q` antes de decodificar, sobre un único encode a K=8:**

```python
# Pseudocódigo de referencia. NO aplicado: este informe no modifica código.
codes8 = model.encode(waveform)          # [1, 8, T]  -- un solo encode, reutilizado
for k in (1, 2, 4, 8):
    model.set_num_codebooks(k)           # el cuantizador deja de sumar residuos > k
    audio_k = model.decode(codes8[:, :k, :].contiguous())
model.set_num_codebooks(8)               # restaurar estado
```

Propiedades:

- **No fabrica ningún token**: cada índice que entra al decodificador es un índice realmente
  emitido por el encoder para ese frame.
- **Es exactamente "no aplicar los refinamientos"**, que es la pregunta de estructura semántica.
- Aísla la ablación de la re-codificación: los `k` primeros codebooks son los mismos bits en
  todos los brazos.

**Estado: hipótesis con dos precondiciones a verificar antes de fiarse del resultado (§7):**

- **V1** — `set_num_codebooks(k)` acepta `k < 8` y su cota inferior es el número de codebooks
  semánticos (se espera `k >= 1`); comprobar si hay un `assert` que prohíba valores por debajo.
- **V2** — `decode` con un tensor de `k` filas y el modelo configurado a `k` no lanza y produce
  audio de la misma longitud que el brazo K=8 (mismo `T`).

Si V1 o V2 fallan, el plan B **sin fabricar tokens** es reconstruir a mano el latente sumando solo
los `k` primeros residuos (`quantizer.decode` por partes) — más invasivo, exige leer el código de
`moshi.quantization.vq`, y solo debe abordarse si la vía soportada queda descartada.

### 5.3 Restricción de estado a tener en cuenta

`set_num_codebooks` **muta el modelo compartido**. `MimiRunner` es un singleton cacheado en la app
(`app.py:211`), así que cualquier ablación debe hacerse en un proceso/script propio, o restaurar
`set_num_codebooks(8)` en un `finally`. Un `MimiRunner` reconfigurado a K'=1 y devuelto al pool
haría que la app produjera silenciosamente audio de 1 codebook. **Riesgo R4 en §8.**

---

## 6. Estado del entorno local (verificado hoy)

| Comprobación | Resultado |
|---|---|
| `python` del sistema | `C:\Python313\python.exe` |
| `torch` | **no instalado** |
| `moshi` | **no instalado** |
| `huggingface_hub` | **no instalado** |
| `speechbrain` | **no instalado** |
| `numpy` / `soundfile` | 2.3.5 / 0.14.0 (disponibles) |
| Caché HF (`~/.cache/huggingface/hub`) | solo `models--speechbrain--spkrec-ecapa-voxceleb`. **Sin pesos de MIMI.** |
| Otros venv del workspace | `voice-manifold-explorer/.venv`: `torch 2.11.0+cpu`, `torchaudio 2.11.0+cpu`, `huggingface_hub 1.25.1`, **sin `moshi`**. `largesc-mimi-lab/meanvc2-lab/venv`: solo `pip`/`setuptools` |
| `requirements.txt` | `torch>=2.4,<2.8`, `moshi>=0.2.10`, `speechbrain>=1.0,<2`, `numpy>=2.2,<3` |
| `.runs/` | solo `benchmark-opus.wav`; **no hay ninguna ejecución previa de `mimi-clean-smoke`** |
| Repo git | `git log` vacío / no es un repositorio → `code_fingerprint()` devolverá `git_commit: null` y caerá al `source_sha256` |

**Consecuencia directa:** aquí y ahora, `python scripts/mimi-clean-smoke.py` termina en
`status: blocked_preflight`, exit 3, sin tocar la red — el comportamiento correcto y esperado.
El único bloqueo real de la Fase 0-B es **disponer de pesos MIMI locales + `moshi` + `torch`** en
algún entorno; no es un problema de código.

Nota de riesgo de entorno: el venv que sí tiene torch trae **2.11**, fuera del rango `<2.8` de
`requirements.txt`, y no tiene `moshi`. No es un entorno válido para el smoke: no reutilizarlo
sin verificar compatibilidad `moshi`/`torch`.

---

## 7. Prueba sintética segura de 1–2 s

**Ya existe y es la correcta**: `preflight.synthetic_clean_audio(duration_seconds, sample_rate, seed)`
(`preflight.py:98-109`), verificada por tests:

- Suma de tonos 110/220/440 Hz con fase aleatoria por semilla + ruido gaussiano (σ=0.01),
  normalizada a pico 0.2, `float32`, mono, 24 kHz.
- **Rechaza duraciones fuera de [1.0, 2.0] s** con `ValueError` — el acotamiento de Fase 0 es
  explícito y testeado.
- Determinista por semilla (`test_preflight.py`), nunca lee disco ni audio privado.

Idoneidad para la ablación de codebooks — **hipótesis y limitación importante**: es un proxy
armónico, **no habla**. Sirve perfectamente para el smoke funcional (¿decodifica?, ¿longitudes
correctas?, ¿RTF?, ¿monotonía de la degradación?), pero **no** para concluir nada sobre estructura
*semántica*: no tiene contenido lingüístico, así que el codebook «semántico» no se ejercita como
tal. Cualquier conclusión sobre semántica exigirá, en una fase posterior, habla con transcripción
y permiso — con las puertas de contenido del plan (`ESTADO_Y_PLAN_EXPERIMENTAL.md` §6). Para
Fase 0-B esto es una feature, no un defecto: acota el smoke a "la ablación es mecánicamente
válida y reproducible".

Métrica adecuada para el smoke con señal sintética: `energy_correlation` y SI-SDR
(`benchmark.si_sdr`) frente a la entrada, más el bitrate del payload por K. **No** usar WER ni
ECAPA con esta señal (el propio plan lo prohíbe: `ESTADO_Y_PLAN_EXPERIMENTAL.md`, puerta de
salida de Fase 1).

---

## 8. Hechos, hipótesis y riesgos

### 8.1 Hechos verificados (leídos en el código de este repo)

- F1. `MimiRunner` es el único adaptador de MIMI; `moshi` solo se importa en `runner.py:40` y
  `preflight.py:63`.
- F2. `set_num_codebooks` se llama **una sola vez, en el constructor** (`runner.py:50`); no hay
  ninguna ruta que lo cambie después.
- F3. `encode` → `[1, K, T]`; `tokens.npy` guarda `[K, T]`; `decode` espera `[1, K, T]` int64 en
  el device del modelo.
- F4. `decode_token_frames` solo enmascara **columnas** (frames), con `zero` o `repeat`; el modo
  `zero` escribe el índice 0, que es un índice válido.
- F5. No existe hoy ninguna API, script, test ni parámetro que decodifique un tensor dado con
  menos codebooks de los configurados en carga.
- F6. `--codebooks` de `mimi-clean-smoke.py` ya permite un **barrido por re-codificación**.
- F7. El preflight nunca descarga: `local_files_only=True`, y el fallo se reporta como
  `not ready` (`preflight.py:69-87`, y `test_preflight.py` lo prueba con downloader espía).
- F8. `report.json` ya registra fingerprint de código, sha256+tamaño del checkpoint, versiones
  Python/Torch/CUDA/moshi, `codebooks`, semilla, duración, RTF, rutas y errores.
- F9. Existe patrón de test sin modelo ni GPU (`FakeMimiRunner`, `object.__new__(MimiRunner)`).
- F10. En esta máquina faltan `torch`, `moshi`, `huggingface_hub` y los pesos de MIMI (§6).
- F11. El bitrate reportado asume 11 bits/token; el valor no se lee del modelo.
- F12. El repo no es un checkout git → provenance por `source_sha256`, sin commit.

### 8.2 Hipótesis (a verificar, no asumir)

- H1. El cuantizador de MIMI es split-residual con **1 semántico + 7 acústicos**, concatenados en
  el orden fila 0 = semántico.
- H2. `set_num_codebooks(k)` admite `1 <= k <= 8` y hace que `decode` sume solo los `k` primeros.
- H3. `decode(codes[:, :k, :])` con el modelo configurado a `k` funciona y devuelve la misma
  longitud temporal que `k=8`.
- H4. La cardinalidad de cada codebook es 2048 (los 11 bits/token de F11).
- H5. La degradación al bajar `k` será monótona en SI-SDR/correlación de energía sobre la señal
  sintética (esperado, pero no garantizado: con un proxy armónico puede haber no monotonías).

### 8.3 Riesgos

- **R1 · Interpretación semántica sobre señal no lingüística.** Concluir «el codebook 0 lleva la
  semántica» a partir de tonos sería un error de método. Mitigación: el smoke de Fase 0-B solo
  reporta validez mecánica y reproducibilidad; las conclusiones semánticas se posponen.
- **R2 · Fabricación silenciosa de tokens.** Si alguien implementa la ablación reutilizando
  `decode_token_frames` con `missing`, obtendrá índices 0 (F4) y creerá que ha ablacionado. Es el
  fallo más probable de esta línea de trabajo. Mitigación: la ablación debe ir en una función
  separada, con nombre distinto, y un test que verifique que **ningún índice se altera** (solo se
  recortan filas).
- **R3 · Ausencia de pesos/entorno.** Bloqueo operativo de §6; sin GPU ni checkpoint
  preposicionado el smoke real no se puede ejecutar. Mitigación: la parte de lógica y provenance
  se valida en CPU con tests; el brazo con modelo se ejecuta cuando haya entorno.
- **R4 · Mutación de estado global del modelo.** `set_num_codebooks` muta un objeto cacheado
  (§5.3). Un runner devuelto en K'≠8 corrompería la app entera de forma silenciosa. Mitigación:
  proceso separado + restauración en `finally` + aserción final de `num_codebooks == 8`.
- **R5 · Comparación de bitrate engañosa.** Con K' distinto, `bitrate_bps` cambia por
  construcción; comparar calidad sin normalizar por bitrate invita a conclusiones triviales.
  Mitigación: registrar `codebooks`, `token_count` y `bitrate_bps` por brazo y reportar la curva
  calidad–bitrate, no un único número.
- **R6 · Deriva de versión de `moshi`.** H1–H3 dependen de la versión instalada (`>=0.2.10`).
  Mitigación: registrar `moshi.__version__` (ya lo hace `runtime_versions`) y adjuntar la
  evidencia de introspección (§9, V1) a cada informe.
- **R7 · Contaminación de alcance.** RE-USE, MeanVC2/Seed-VC, Moshi/LoRA y streaming están en el
  mismo repo. Mitigación: reutilizar el bloque `safety` de `mimi-clean-smoke.py`, que declara
  explícitamente los cinco caminos en `false`.

---

## 9. Plan ejecutable (Fase 0-B) y bloqueo concreto

### 9.1 Bloqueo concreto, único

> **No hay entorno capaz de ejecutar MIMI en esta máquina**: faltan `torch`, `moshi`,
> `huggingface_hub` y **no hay pesos de MIMI en la caché local de Hugging Face**.
> Desbloquear exige **una** de estas dos vías, ambas decisión del usuario:
> **(a)** ejecutar en la VM GPU ya existente (`iniciar-largesc-lab.bat` / SSM), donde el entorno
> `/opt/semantic-voice-communication/.../largesc/.venv` ya tiene la pila; o
> **(b)** preposicionar un checkpoint MIMI local en disco e instalar `moshi`+`torch<2.8` en un
> venv CPU dedicado, y pasar `--checkpoint-path`.
> Hasta entonces, los pasos P1–P3 y V0 de abajo **sí** son ejecutables aquí (CPU, sin red, sin
> modelo); V1–V3 requieren el desbloqueo.

### 9.2 Pasos

**P0 · (este informe)** Auditoría. Hecho.

**P1 · Verificación estática de la API de `moshi` (requiere entorno con `moshi`; sin GPU, sin
pesos, sin red).** Comando de evidencia — solo introspección de código instalado:

```bash
python - <<'PY'
import inspect, moshi
import moshi.models.compression as C
import moshi.quantization.vq as VQ
print("moshi", getattr(moshi, "__version__", "unknown"))
print(inspect.signature(C.MimiModel.encode))
print(inspect.signature(C.MimiModel.decode))
print(inspect.getsource(C.MimiModel.set_num_codebooks))
print(inspect.getsource(VQ.SplitResidualVectorQuantizer.__init__))
print(inspect.getsource(VQ.SplitResidualVectorQuantizer.encode))
print(inspect.getsource(VQ.SplitResidualVectorQuantizer.decode))
print(inspect.getsource(VQ.SplitResidualVectorQuantizer.set_num_codebooks))
PY
```

Resuelve **H1, H2, H4** y decide entre la vía soportada (§5.2) y el plan B. Evidencia a guardar:
la salida literal, en `work/claude-runs/phase0-b-moshi-api.txt`.

**P2 · Test unitario de la ablación, sin modelo ni GPU (ejecutable en cualquier CPU).**
Con un doble del modelo que registre `(num_codebooks, codes.shape, codes.tolist())` en cada
`decode`, aserciones mínimas:

1. para cada `k`, `codes` recibido tiene forma `[1, k, T]`;
2. **todos los índices recibidos son idénticos a los del encode original** (ningún 0 fabricado,
   ninguna sustitución) — cierra R2;
3. `set_num_codebooks` se llamó con `k` **antes** de `decode`;
4. al terminar, el modelo queda en `num_codebooks == 8` incluso si `decode` lanza — cierra R4.

Sigue el patrón ya establecido en `tests/test_mimi_loss_variant.py`. Comando:
`python -m pytest tests -q`.

**P3 · Script de smoke de ablación, seguro por defecto** — `scripts/mimi-codebook-ablation.py`,
clonando las garantías de `mimi-clean-smoke.py`: preflight sin red, `synthetic_clean_audio`
1.5 s / semilla 0, `include_asr=False`, bloque `safety` con MeanVC2/Seed-VC/Moshi-LoRA/RE-USE/
streaming en `false`, y un `report.json` con `schema_version`, `code_fingerprint`,
`model_file` (sha256), `runtime` (incl. `moshi`), y **un brazo por `k ∈ {1,2,4,8}`** con
`codebooks`, `token_count`, `bitrate_bps`, `encode_seconds` (uno solo, compartido),
`decode_seconds`, `rtf`, `energy_correlation`, `si_sdr_db`, `output_samples` y ruta del WAV.
Exit codes iguales a los actuales: `3` = `blocked_preflight`, `1` = fallo, `0` = `passed`.

**V0 · (aquí y ahora, CPU)** `python -m pytest tests -q` → línea base verde antes de tocar nada.

**V1 · (tras desbloqueo)** Ejecutar P1 y adjuntar la salida.

**V2 · (tras desbloqueo, CPU con checkpoint local)**
`python scripts/mimi-codebook-ablation.py --checkpoint-path <ruta> --duration-seconds 1.5 --seed 0`
→ esperado `status: passed`, cuatro brazos, `download_attempted: false`.

**V3 · Reproducibilidad**: repetir V2 dos veces y comprobar que `source_sha256`,
`model_file.sha256`, `token_count` por brazo y los tokens guardados son idénticos; los tiempos
(RTF) no lo serán y no deben usarse como criterio de igualdad.

### 9.3 Evidencia mínima para considerar la Fase 0-B superada

1. Salida de P1 (fuente real de `set_num_codebooks`/`decode`) archivada.
2. `pytest` verde, incluyendo los tests nuevos de P2 (en particular «ningún token fabricado»).
3. Dos `report.json` de V2/V3 con hashes coincidentes y `codebooks ∈ {1,2,4,8}`.
4. Cuatro WAV de 1.5 s con la curva `k → (SI-SDR, correlación de energía, bitrate)` y una nota
   explícita de que la señal es sintética, por lo que **no** se afirma nada semántico (R1).

### 9.4 Explícitamente fuera de alcance de la Fase 0-B

Arrancar AWS/GPU; descargar pesos; audio privado o de corpus; ASR/WER; ECAPA; RE-USE; MeanVC2 /
Seed-VC; Moshi/LoRA; streaming; y cualquier afirmación sobre qué codebook «lleva» la semántica.
