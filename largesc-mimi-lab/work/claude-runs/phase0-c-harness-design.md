# Fase 0-C · Diseño del cambio mínimo para un smoke limpio y reproducible de Mimi

- Fecha: 2026-09-01
- Alcance: **diseño, sin implementar**. No se ha modificado código fuente, no se ha arrancado AWS,
  no se ha descargado nada, no se ha usado GPU ni audio privado. Único archivo escrito: este informe.
- Raíz: `C:\Users\Javier Espejo\Downloads\VoiceExp\largesc-mimi-lab`
- Antecedentes: `work/claude-runs/phase0-a-mimi-audit.md` (API de Mimi y ablación de codebooks),
  `work/claude-runs/phase0-b-repro-vm-audit.md` (entorno, VM y esquema de resultado).
- Convención: **[E]** evidencia leída en el repo (ruta/línea); **[S]** suposición no verificada.
- Fuera de alcance de Fase 0, sin excepción: MeanVC2, Seed-VC, Moshi/LoRA, RE-USE, streaming, UEP,
  ASR/Whisper y ECAPA. Este smoke **no autoriza ninguna afirmación sobre comunicación semántica**:
  mide únicamente que el códec codifica y reconstruye una señal sintética de forma reproducible.

---

## 1. Punto de partida y por qué hace falta un cambio

`scripts/mimi-clean-smoke.py` ya existe y ya cubre la mayor parte del objetivo **[E]**: preflight
sin red, audio sintético determinista, `report.json` con provenance, exit codes 0/1/3. El diseño de
esta fase **no es escribir un harness nuevo**, es cerrar cuatro huecos concretos detectados al
leerlo junto con `runner.py`:

| # | Hueco | Evidencia | Consecuencia |
|---|---|---|---|
| **H1** | `MimiRunner.run()` ejecuta **siempre** ECAPA: `_embedding_cosine()` y `_speaker_portrait()` en `runner.py:141-144`, sin ningún flag que lo desactive (a diferencia de `include_asr`) **[E]** | `_embedding()` hace `EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=cache, …)` (`runner.py:357-362`) **[E]** | El smoke **puede intentar una descarga de Hugging Face** para ECAPA, contradiciendo la garantía «nunca descarga pesos» del propio script **[E]**. Además `_embedding` **captura toda excepción y devuelve `None`** (`runner.py:368-370`) **[E]**, así que el intento falla en silencio y `safety.download_attempted: false` queda como **declaración no verificada**. Es el hueco más grave |
| **H2** | `energy_correlation()` devuelve `None` si la desviación típica de la envolvente RMS es `< 1e-12` (`audio.py`, rama `count < 2 or np.std(...) < 1e-12`) **[E]** | `synthetic_clean_audio()` es una suma de tonos estacionarios 110/220/440 Hz + ruido σ=0.01 (`preflight.py:98-109`) **[E]** | Su envolvente es casi constante, así que **la única métrica de calidad que hoy reporta el smoke será casi con seguridad `null`** **[S, muy probable]**. El smoke pasaría sin medir nada útil. Hace falta una validación que sí discrimine |
| **H3** | No se valida el WAV reconstruido: `run()` escribe `mimi.wav` y devuelve métricas, pero nadie comprueba tasa, canales, longitud, finitud ni silencio **[E]** | — | Un decodificador que devolviera silencio o `NaN` daría `status: passed` |
| **H4** | Sin hashes de salida ni tiempos con warm-up/percentiles; `_SOURCE_FILES_FOR_FINGERPRINT` cubre solo 4 archivos **[E]** | `preflight.py:22` **[E]** | Sin criterio objetivo de «dos ejecuciones son iguales» (ver §7.3 del informe Fase 0-B) |

**Nota sobre H1:** la caché `.ecapa-cache/` existe en el repo **[E]**, así que en local el intento
probablemente acierte en caché y no salga a la red — pero eso es suerte de entorno, no una
garantía, y en una VM recién publicada `LARGESC_ECAPA_CACHE=/opt/largesc-web/ecapa-cache` **[E]**
puede estar vacía.

---

## 2. Convenciones existentes que el diseño debe respetar

Leídas en el repo **[E]**, y el diseño se ajusta a todas:

**Scripts de smoke** (`mimi-clean-smoke.py`, `meanvc2-smoke.py`):

- `ROOT = Path(__file__).resolve().parents[1]`; `sys.path.insert(0, str(ROOT / "src"))`.
- `argparse` con `--device`/flags explícitos; nada implícito.
- **Imprimen un único JSON a stdout** y devuelven un exit code: `0` ok, `1` fallo,
  `3` `blocked_preflight`. `meanvc2-smoke.py` añade `ready_not_executed` con exit 0 y exige un
  `--execute` explícito tras el health check **[E]** — patrón reutilizable como *dry-run*.
- Docstring de módulo en español que enumera las garantías de seguridad.
- Audio sintético generado en el propio proceso; nunca se lee de disco.

**Tests** (`pytest.ini`: `pythonpath=src`, `testpaths=tests`, `--basetemp=.pytest-tmp` **[E]**):

- Sin GPU, sin red, sin modelos. Tres patrones ya establecidos:
  1. **Doble completo del runner**: `class FakeMimiRunner` con `config = SimpleNamespace(...)`
     (`test_mimi_loss_variant.py`) **[E]**.
  2. **Instancia sin `__init__`**: `object.__new__(MimiRunner)` + atributos inyectados
     (`test_portrait_runner.py`) **[E]**.
  3. **`monkeypatch` de la frontera**: `monkeypatch.setattr(audio.sf, "read", …)`,
     `monkeypatch.setattr("largesc_mimi_lab.reuse.subprocess.run", fake_run)`
     (`test_audio.py`, `test_reuse.py`) **[E]**.
- **Inyección de dependencias en la firma** para lo que toca la red: el parámetro `downloader` de
  `check_mimi_local_weights` permite probar acierto y fallo de caché con un espía, sin red
  (`test_preflight.py`) **[E]**. Es la convención a imitar.
- `tmp_path` para artefactos; aserciones sobre determinismo (`np.array_equal` con la misma semilla)
  y sobre límites (`pytest.raises(ValueError)` fuera de [1.0, 2.0] s) **[E]**.
- Nombres de test descriptivos y largos, en inglés; cuerpo en estilo directo.

**Audio**: `write_wav()` escribe siempre `PCM_16` a 24 kHz vía `soundfile` **[E]**;
`read_audio()` normaliza a mono 24 kHz y divide por el pico si excede 1.0 **[E]**.

---

## 3. Archivos exactos a crear o modificar

**Regla de diseño: tres archivos existentes tocados con cambios aditivos y retrocompatibles, dos
archivos nuevos.** `app.py` no se toca; ningún camino de MeanVC2/Seed-VC/RE-USE/identidad/Opus/red
se toca.

### 3.1 A modificar (3)

| Archivo | Cambio propuesto | Tamaño | Por qué es mínimo |
|---|---|---|---|
| `src/largesc_mimi_lab/runner.py` | Añadir **un kwarg** `include_portrait: bool = True` a `run()` y envolver el bloque ECAPA (`runner.py:141-144`) en `if include_portrait:`; cuando es `False`, `cosine = None`, `portrait = None` y la etapa `ecapa` se cierra con `complete(ecapa_stage, "Desactivado por el usuario")`, exactamente como ya hace la etapa `asr` cuando `include_asr=False` (`runner.py:166-167`) **[E]** | ~6 líneas | Cierra **H1**. Por defecto `True` ⇒ `app.py` y `run_reuse_pilot.py` no cambian de comportamiento. Simetría literal con `include_asr`, que ya existe |
| `src/largesc_mimi_lab/preflight.py` | Añadir `"smoke.py"` a `_SOURCE_FILES_FOR_FINGERPRINT` (`preflight.py:22`) | 1 línea | Sin esto, el módulo nuevo queda **fuera** del `source_sha256` y la provenance sería falsa (H4). Nota: cambia el `source_sha256` de todas las ejecuciones futuras — es deseado y hay que anotarlo |
| `scripts/mimi-clean-smoke.py` | (a) `include_portrait=False` en la llamada a `runner.run` (junto al `include_asr=False` ya presente **[E]**); (b) nuevas banderas de §4; (c) guarda de red de §4.3; (d) llamada a las validaciones de §6 y volcado del bloque `validation`; (e) hashes de salida y bloque `timing`; (f) `schema_version: 2` | ~70 líneas, todas dentro de `_run()` y del parser | Es el único punto de orquestación; la lógica testeable vive en `smoke.py` |

### 3.2 A crear (2)

| Archivo | Contenido | Nota |
|---|---|---|
| `src/largesc_mimi_lab/smoke.py` | **Funciones puras, sin torch, sin moshi, sin red.** `WavCheck`/`ValidationReport` (dataclasses); `validate_wav_file(path, *, expected_sample_rate, expected_channels=1, expected_subtype="PCM_16")`; `validate_reconstruction(input_samples, output_samples, sample_rate, *, tone_frequencies=(110.0,220.0,440.0))`; `sha256_file(path)`; `timing_percentiles(encode, decode, rtf)`; `synthetic_input_digest(samples)` | Todo lo que hay que probar sin GPU. Se importa desde el script, no desde `runner.py`, para no ampliar la superficie del adaptador |
| `tests/test_smoke_harness.py` | Los tests de §7 | Un solo archivo nuevo de tests, siguiendo `test_preflight.py` |

### 3.3 Opcional, no requerido para el gate

| Archivo | Cambio |
|---|---|
| `README.md` | Un párrafo: nuevas banderas y que el smoke ya no ejecuta ECAPA ni ASR |
| `docs/ESTADO_Y_PLAN_EXPERIMENTAL.md` | Marcar como resuelto el riesgo 8 («falta procedencia reproducible») **[E]** |

### 3.4 Lo que explícitamente NO se toca

`app.py`; `meanvc2.py`; `meanvc2_subprocess.py`; `reuse.py`; `identity.py`; `opus.py`; `network.py`;
`benchmark.py`; `vad.py`; `analysis.py`; `evaluation.py`; `storage.py`; `catalog.py`; `corpus.py`;
`types.py`; `audio.py`; `requirements*.txt`; cualquier `.ps1` o `.bat`; cualquier test existente.

**`types.py` y `audio.py` no cambian a propósito**: forman parte del `source_sha256` **[E]** y son
compartidos con los caminos de Opus/RE-USE/identidad. `TestConfig` ya tiene todo lo necesario
(`sample_rate`, `codebooks`, `frame_duration_ms`) **[E]**.

---

## 4. Interfaz del comando batch reproducible

Se mantiene el nombre, el punto de entrada y todas las banderas actuales **[E]**; solo se añaden
opciones con valores por defecto que preservan el comportamiento observable.

```
python scripts/mimi-clean-smoke.py [opciones]

Ya existentes (sin cambios):
  --device DEV                Dispositivo Torch. Por defecto: cpu
  --codebooks N               Número de codebooks Mimi. Por defecto: 8
  --duration-seconds S        Duración del audio sintético, 1.0–2.0. Por defecto: 1.5
  --seed N                    Semilla del audio sintético. Por defecto: 0
  --checkpoint-path RUTA      Checkpoint local explícito. Si se omite, solo caché local; nunca descarga
  --output-dir RUTA           Por defecto: .runs/mimi-clean-smoke

Nuevas:
  --warmup N                  Iteraciones de calentamiento no medidas. Por defecto: 0 (≡ hoy)
  --repeats N                 Repeticiones medidas de encode+decode. Por defecto: 1 (≡ hoy)
  --dry-run                   Ejecuta preflight + validación de argumentos y sale con
                              status "ready_not_executed", exit 0, sin cargar el modelo
                              (patrón de meanvc2-smoke.py, invertido: aquí el default es ejecutar)
  --strict-offline / --no-strict-offline
                              Fija HF_HUB_OFFLINE=1 y TRANSFORMERS_OFFLINE=1 en el proceso
                              antes de cualquier import de modelo. Por defecto: --strict-offline
  --allow-portrait            Reactiva ECAPA/PCA. Por defecto DESACTIVADO. Fuera del alcance de
                              Fase 0; existe solo para depuración manual
  --run-id ID                 Identificador estable del informe. Por defecto: phase0-<UTC>-<seed>
```

**Contrato de salida (estable, es la interfaz real):**

- stdout: **exactamente un** documento JSON, `indent=2`, `ensure_ascii=False` (como hoy **[E]**).
- `report.json` con el mismo contenido bajo `<output-dir>/run-<ts>/`, más `input.wav`, `mimi.wav`,
  `mimi-loudness-matched.wav`, `tokens.npy` bajo el subdirectorio `web-<uuid>` que ya crea
  `run()` **[E]**.
- Exit codes: `0` `passed` o `ready_not_executed` · `1` `failed` (carga, encode/decode) ·
  `3` `blocked_preflight` · **`4` `failed_validation`** (nuevo: el round-trip terminó pero el WAV
  no pasa §6). Los tres primeros no cambian de significado.

### 4.1 Determinismo de la invocación

Misma línea de comandos + mismo checkpoint + mismo entorno ⇒ mismo `input.wav`, mismo
`tokens.npy` y mismo `source_sha256`. Los tiempos no son parte del contrato (riesgo R8 del informe
Fase 0-B).

### 4.2 Comandos de referencia

```bash
# Local: comprobar que el bloqueo por falta de pesos funciona (hoy: exit 3)
python scripts/mimi-clean-smoke.py --dry-run

# VM, vía ssm send-command con --parameters "file://…json" (nunca en línea; ver Fase 0-B §3.2)
$V scripts/mimi-clean-smoke.py --device cuda:0 --checkpoint-path <ruta> \
    --duration-seconds 1.5 --seed 0 --warmup 3 --repeats 10 --run-id phase0c-01
```

### 4.3 Guarda de red

`--strict-offline` (por defecto) fija `HF_HUB_OFFLINE=1` y `TRANSFORMERS_OFFLINE=1` **antes** del
primer import de `moshi`/`huggingface_hub`/`speechbrain`, y el informe registra
`safety.strict_offline: true` junto con los valores efectivos. Esto convierte
`download_attempted: false` de **declaración** en **garantía comprobable**: con `include_portrait=False`
(H1 cerrado) y las variables puestas, cualquier intento de red falla de forma ruidosa en vez de
silenciosa. **[S]** El efecto exacto de esas variables depende de la versión de
`huggingface_hub`/`speechbrain` instalada en la VM; hay que confirmarlo en el preflight P1 del
informe Fase 0-B.

---

## 5. Generación determinista de audio sintético

**Decisión: reutilizar `preflight.synthetic_clean_audio()` sin modificarla.** Ya es determinista
por semilla, mono, `float32`, 24 kHz, pico 0.2, y **rechaza duraciones fuera de [1.0, 2.0] s**
**[E]**; está cubierta por cinco tests **[E]**. Cambiarla invalidaría esos tests y rompería la
comparabilidad con cualquier ejecución previa. Contrato completo en §7 del informe Fase 0-A.

Lo que **sí** hay que añadir es la **huella** de la señal, no la señal:

- `audio.input_sha256`: sha256 de los bytes de `input.wav` tal como se escribe (PCM_16 **[E]**).
- `audio.samples_sha256`: sha256 de `samples.tobytes()` en `float32` — independiente del formato de
  archivo, es la comparación fuerte entre ejecuciones.
- `audio.peak_abs`, `audio.rms_dbfs`, `audio.channels`, `audio.frames`.

**Limitación que debe quedar escrita en el informe** (`notes[]`): la señal es un proxy armónico
estacionario, **no habla**. Sirve para «el códec funciona y es reproducible»; **no** sustenta nada
sobre inteligibilidad, identidad ni comunicación semántica. Consecuencia técnica directa: es la
causa de **H2** (§1), y por eso las validaciones de §6 no pueden apoyarse en
`energy_correlation`.

**Alternativa descartada:** modular la amplitud para «despertar» `energy_correlation`. Cambiaría
`synthetic_clean_audio`, rompería sus tests de determinismo y mezclaría dos objetivos. Si en el
futuro se quiere una señal con envolvente, debe ser una **función nueva** con su propia semilla y
su propio nombre, nunca una modificación de la actual.

---

## 6. Validaciones de salida WAV y registro de métricas

Todas en `smoke.py`, puras y testeables sin GPU. Fallar cualquiera **bloqueante** ⇒
`status: "failed_validation"`, exit 4, con el detalle en `validation.failures[]`.

### 6.1 Validación del archivo (`validate_wav_file`)

| Check | Criterio | Severidad |
|---|---|---|
| Existe y tamaño > 44 B | encabezado WAV mínimo | bloqueante |
| `samplerate == 24000` | `TestConfig.sample_rate` **[E]** | bloqueante |
| `channels == 1` | mono | bloqueante |
| `subtype == "PCM_16"` | lo que escribe `write_wav` **[E]** | bloqueante |
| `frames > 0` | | bloqueante |

Implementación: `soundfile.info(path)` — ya es dependencia **[E]**, sin torch.

### 6.2 Validación de la reconstrucción (`validate_reconstruction`)

| Check | Criterio propuesto | Severidad | Motivo |
|---|---|---|---|
| Finitud | `np.all(np.isfinite(output))` | bloqueante | Detecta `NaN`/`inf` |
| No silencio | `rms_dbfs(output) > -60.0` | bloqueante | Detecta decodificador muerto (H3) |
| Sin recorte severo | `max(abs(output)) <= 1.0 + 1e-6` | bloqueante | `write_wav` no clipea; PCM_16 sí **[E]** |
| Longitud | `abs(len(out) - len(in)) <= sample_rate * 0.12` (≈1,5 frames de 80 ms) | bloqueante | Mimi puede rellenar hasta el frame; el tamaño exacto del padding es **[S]** y se registra en `validation.length_delta_samples` para calibrar el margen tras la primera ejecución real |
| **Tonos presentes** | En el espectro de magnitud de la salida, para cada f ∈ {110, 220, 440} Hz existe un pico local dentro de ±10 Hz cuya magnitud supera en ≥6 dB la mediana del espectro | **bloqueante** | **Sustituye a `energy_correlation` como prueba real de reconstrucción (H2).** Es la comprobación adecuada para una señal estacionaria: si el códec reconstruye algo, los parciales están ahí |
| SI-SDR | `si_sdr(input, output)` registrado; **no** se usa como gate en Fase 0 | informativo | `benchmark.si_sdr` ya existe **[E]**. Un códec de 1,1 kbps no preserva la fase: un SI-SDR bajo es esperable y **no** es un fallo |
| `energy_correlation` | registrado, `null` admitido | informativo | H2: casi con seguridad `null` con esta señal |
| Coherencia de tokens | `token_count == codebooks * frames` | bloqueante | Invariante de §7.1 del informe Fase 0-B |

`si_sdr` vive hoy en `benchmark.py` **[E]**, que también importa `corpus`/`opus`/`vad`. Para no
arrastrar esas dependencias al smoke, `smoke.py` **replica la función corta de SI-SDR** o la importa
de forma perezosa dentro de la función; se prefiere **importarla** para no duplicar una métrica
—duplicar invita a que las dos versiones divergan. Decisión: `from .benchmark import si_sdr`
dentro del cuerpo de `validate_reconstruction`, no en el encabezado del módulo.

### 6.3 Registro de métricas

Se adopta el esquema `schema_version: 2` de §7 del informe Fase 0-B. Concretamente, lo que este
harness debe rellenar y no existe hoy:

- `metrics.timing`: `encode_p50/p95`, `decode_p50/p95`, `rtf_p50/p95` cuando `--repeats > 1`,
  calculado con `np.percentile` igual que `benchmark.opus_performance()` **[E]**; `null` si
  `repeats == 1`.
- `metrics.frames`, `metrics.codes_shape`, `metrics.bits_per_token_assumed: 11` (hoy es un supuesto
  implícito de `runner.py:120` **[E]**).
- `metrics.si_sdr_db`, `metrics.rms_input_dbfs`, `metrics.rms_output_dbfs`.
- `outputs.sha256` de `input.wav`, `mimi.wav`, `tokens.npy`.
- `validation`: `{ "ok": bool, "checks": {nombre: {"ok":…, "value":…, "threshold":…}},
  "failures": [str], "length_delta_samples": int }`.
- `safety.strict_offline`, `safety.portrait_disabled: true`, `safety.asr_disabled: true`.
- `notes[]` con las dos advertencias fijas: señal sintética sin valor semántico; RTF de archivo ≠
  latencia de streaming.

**Warm-up y repeticiones:** requieren repetir encode+decode sobre el mismo tensor. `MimiRunner.run()`
hace una sola pasada y escribe archivos **[E]**; llamarlo N veces escribiría N directorios. Por eso
`--repeats > 1` debe medirse **fuera** de `run()`, reutilizando `MimiRunner.decode_token_frames(codes,
missing_frames=None)` —que ya decodifica sin máscara y sin tocar disco **[E]**— para el decode, y
`model.encode` para el encode. **[S]** Esto asume que `decode_token_frames` con
`missing_frames=None` es equivalente a `model.decode(codes)`; leyendo `runner.py:195-206` lo es
(el bucle sobre un conjunto vacío no altera nada) **[E]**, salvo por el `.copy()` y el
round-trip numpy, cuyo coste hay que descontar o declarar. Si esa medición resulta ambigua en la
VM, la alternativa honesta es dejar `--repeats 1` y **no** reportar percentiles, en lugar de
reportar percentiles de algo que no es la ruta real.

---

## 7. Pruebas unitarias sin GPU (`tests/test_smoke_harness.py`)

Todas sin torch, sin moshi, sin red, sin modelo. `tmp_path` para artefactos.

**Validación de archivo WAV** — se generan con `write_wav` **[E]** y `soundfile`:

1. `test_validate_wav_accepts_canonical_mono_24k_pcm16`
2. `test_validate_wav_rejects_wrong_sample_rate` (escribir a 16 kHz)
3. `test_validate_wav_rejects_stereo`
4. `test_validate_wav_rejects_non_pcm16_subtype` (`subtype="FLOAT"`)
5. `test_validate_wav_rejects_missing_or_truncated_file`

**Validación de reconstrucción** — entrada: `synthetic_clean_audio(1.5, seed=0)`:

6. `test_validate_reconstruction_passes_for_identity_roundtrip` (salida = entrada)
7. `test_validate_reconstruction_fails_on_silence` (salida de ceros → falla «no silencio» y
   «tonos presentes»)
8. `test_validate_reconstruction_fails_on_nan`
9. `test_validate_reconstruction_fails_when_tones_are_missing` (salida = ruido blanco de la misma
   RMS: **prueba que el check de tonos discrimina**, que es lo que `energy_correlation` no hace)
10. `test_validate_reconstruction_tolerates_frame_padding` (salida = entrada + 1920 ceros → pasa)
11. `test_validate_reconstruction_fails_on_large_length_mismatch` (salida al 50 % de longitud)
12. `test_validate_reconstruction_reports_null_energy_correlation_without_failing`
    (**fija H2 por contrato**: `energy_correlation` puede ser `None` y eso no es un fallo)

**Determinismo y huellas:**

13. `test_synthetic_input_digest_is_stable_for_same_seed` y difiere entre semillas
14. `test_sha256_file_matches_hashlib`
15. `test_timing_percentiles_are_none_for_single_repeat_and_ordered_otherwise` (p50 ≤ p95)

**Contrato del informe, con un doble del runner** (patrón `FakeMimiRunner` de
`test_mimi_loss_variant.py` **[E]**, más `monkeypatch` de `MimiRunner` y de
`check_mimi_local_weights` en el namespace del script — el script es importable porque su cuerpo
está bajo `if __name__ == "__main__"` **[E]**):

16. `test_smoke_reports_blocked_preflight_and_exit_3_without_local_weights` (downloader espía que
    lanza; se afirma **exit 3** y que el runner **nunca se construyó**)
17. `test_smoke_dry_run_does_not_load_the_model_and_exits_zero`
18. `test_smoke_never_calls_the_network_downloader_with_explicit_checkpoint` (espía que hace
    `AssertionError` si se le llama — copia literal del patrón de `test_preflight.py` **[E]**)
19. `test_smoke_disables_portrait_and_asr` (el doble registra los kwargs recibidos por `run`;
    se afirma `include_asr is False` **e** `include_portrait is False`) → **regresión permanente
    de H1**
20. `test_smoke_report_has_schema_version_2_and_safety_invariants`
    (`download_attempted is False`, `private_audio_used is False`, `strict_offline is True`,
    `meanvc2/seedvc/moshi_lora/reuse/streaming` todos `False`) → **regresión permanente del
    alcance de Fase 0**
21. `test_smoke_returns_exit_4_and_failed_validation_when_output_is_silent`
22. `test_smoke_status_passed_implies_exit_zero_and_no_errors` (invariante de §7.1 del informe
    Fase 0-B)

**No se modifica ningún test existente.** Los 15 de `test_preflight.py` deben seguir verdes sin
tocarlos; el único que podría verse afectado es
`test_code_fingerprint_has_reproducible_hash_and_expected_keys`, que afirma
`"runner.py" in fingerprinted_files` **[E]** — sigue siendo cierto al **añadir** `smoke.py`.

---

## 8. Pruebas de integración que quedan para la VM

Nada de lo siguiente puede validarse en local (faltan `torch`, `moshi`, `huggingface_hub` y los
pesos **[E]**). Se ejecutan por `ssm send-command` con `--parameters "file://…json"`, **sin túnel y
sin publicar** (informe Fase 0-B §3.3, y `publish` hace `rm -rf /opt/largesc-web/app/*` **[E]**).

| # | Prueba | Criterio de aceptación |
|---|---|---|
| **I1** | Preflight de entorno (P1 del informe Fase 0-B) | Python/Torch/CUDA/cuDNN/driver/`moshi`/`pip freeze` capturados y archivados |
| **I2** | Preflight de pesos | `check_mimi_local_weights()` → `ready: true` con `repo`/`filename`/`sha256` reales; si `false`, **STOP legítimo**, sin red |
| **I3** | `--dry-run` en la VM | `status: ready_not_executed`, exit 0, modelo no cargado |
| **I4** | Smoke en `cuda:0`, `--repeats 1` | `status: passed`, exit 0, `validation.ok: true` |
| **I5** | Calibración del padding | Registrar `validation.length_delta_samples` real y confirmar que el margen de 0,12 s de §6.2 es correcto (hoy **[S]**) |
| **I6** | Reproducibilidad | Dos ejecuciones idénticas ⇒ igualdad bit a bit de `tokens.npy`, `audio.samples_sha256`, `model_file.sha256`, `source_sha256` (§7.3 del informe Fase 0-B). Los tiempos **no** se comparan |
| **I7** | Determinismo del audio en GPU | ¿Es `mimi.wav` idéntico bit a bit entre ejecuciones? **[S]** depende de cuDNN/TF32. Si no lo es, se documenta y el gate pasa a ser: `tokens.npy` idéntico + tolerancia numérica estrecha en el audio |
| **I8** | Warm-up y percentiles | `--warmup 3 --repeats 10` produce `timing.*` con p50 ≤ p95 y RTF plausible en L4. Único dato previo de RTF de Mimi (1,11×, medición única, audio real, sin warm-up) **[E]** no sirve de referencia |
| **I9** | Barrido de codebooks por re-codificación | `--codebooks` ∈ {1,2,4,8} (ya soportado **[E]**): comprobar que `token_count == codebooks * frames` en los cuatro. **No** es la ablación de Fase 0-A (que reutiliza un único encode); es solo consistencia del harness |
| **I10** | No regresión de la app | Tras el smoke, `restart-largesc-lab.ps1` deja Streamlit sirviendo y la ruta limpia sigue funcionando con ECAPA (porque `include_portrait` **por defecto es `True`**) |
| **I11** | Higiene | `safety.download_attempted: false` y `private_audio_used: false` en ambos informes; VM apagada y coste registrado (1,03008 USD/h **[E]**) |

**I10 es el test de integración que protege el cambio de `runner.py`**: el riesgo de añadir
`include_portrait` es exactamente que alguien invierta el valor por defecto y la app pierda el
retrato ECAPA en silencio.

---

## 9. Criterios de éxito

**Gate local (sin GPU, obligatorio antes de tocar la VM):**

1. `python -m pytest tests -q` en verde, con los **22 tests nuevos** y **todos los existentes sin
   modificar** (referencia previa conocida: `37 passed in 4.49s`, `meanvc2-lab/baseline.json` **[E]**).
2. `python scripts/mimi-clean-smoke.py --dry-run` en esta máquina ⇒ `status: blocked_preflight`,
   exit 3, sin tráfico de red.
3. `git diff --stat` equivalente: **exactamente 5 archivos** (3 modificados, 2 nuevos), ninguno
   fuera de la lista de §3.1–3.2.
4. Ninguna aparición nueva de `meanvc2`, `seedvc`, `seed_vc`, `reuse`, `lora`, `moshi_lora` ni
   `stream` en los archivos tocados, salvo las claves `false` del bloque `safety` que ya existen
   **[E]**.

**Gate en VM:** I1–I11 en verde, con I5 y I7 documentados aunque su resultado sea negativo (son
calibraciones, no fallos).

**Gate de honestidad (no automatizable, pero es criterio de aceptación):** el informe y cualquier
resumen derivado deben decir que la señal es sintética y que el resultado **no** sustenta
afirmaciones sobre inteligibilidad, identidad ni comunicación semántica. `notes[]` lo lleva
incrustado para que no se pierda al copiar cifras.

---

## 10. Rollback

El cambio está diseñado para ser reversible en un paso, y esto **compensa la ausencia de git**
(`git log` vacío **[E]**).

**Antes de implementar** — registrar en `work/claude-runs/phase0-c-baseline.json` (patrón de
`meanvc2-lab/baseline.json` **[E]**): sha256 de `src/largesc_mimi_lab/runner.py`,
`src/largesc_mimi_lab/preflight.py`, `scripts/mimi-clean-smoke.py`, más `test_command` y
`test_result` de la línea base.

**Revertir:**

1. Borrar `src/largesc_mimi_lab/smoke.py` y `tests/test_smoke_harness.py`.
2. Restaurar los 3 archivos modificados y verificar sha256 contra el baseline.
3. Purgar `__pycache__` (`find … -name __pycache__ -prune -exec rm -rf {} +`, como ya hace
   `restart-largesc-lab.ps1` **[E]**).
4. `python -m pytest tests -q` debe volver a la cifra de la línea base.
5. En la VM: `restart-largesc-lab.ps1` tras `publish`. **No** hace falta re-publicar solo por
   revertir, porque `app.py` no cambia.

**Rollback parcial disponible sin revertir código** — el diseño permite desactivar el harness por
banderas:

- `--allow-portrait` restaura el comportamiento ECAPA anterior del smoke.
- `--no-strict-offline` quita la guarda de red.
- `--repeats 1 --warmup 0` (valores por defecto) ⇒ métricas idénticas en forma a las de hoy.
- `include_portrait=True` por defecto ⇒ **la app no cambia aunque el rollback no se ejecute**.

**Disparadores de rollback:** cualquier test existente en rojo; la ruta limpia de la app pierde el
retrato ECAPA (I10); el smoke resulta más lento por un factor que no se explique por
`--repeats`; o `validation` falla de forma que revele que el margen de padding de §6.2 estaba mal
calibrado y no baste con ajustar el umbral.

---

## 11. Riesgos del propio cambio

| # | Riesgo | Mitigación |
|---|---|---|
| C1 | Invertir el valor por defecto de `include_portrait` y romper la app en silencio | Default `True`; test 19 fija que **el script** lo pasa `False`; I10 comprueba la app |
| C2 | Añadir `smoke.py` al fingerprint cambia `source_sha256` en todas las ejecuciones futuras | Es intencionado. Anotar en `notes[]` la primera ejecución con el nuevo valor, junto al valor anterior |
| C3 | El umbral de «tonos presentes» (±10 Hz, ≥6 dB) se elige sin datos reales de Mimi | Se calibra en I4/I5 y se registra en `validation.checks` con `threshold` explícito, de modo que un ajuste posterior sea auditable |
| C4 | Medir `--repeats` fuera de `run()` mide una ruta ligeramente distinta (§6.3) | Declararlo en `notes[]`; si es ambiguo, `--repeats 1` y sin percentiles |
| C5 | `HF_HUB_OFFLINE` puede no tener el efecto esperado en la versión instalada **[S]** | Confirmar en I1; el informe registra los valores efectivos, no solo la intención |
| C6 | Ampliar el script invita a añadir «solo una cosa más» (ASR, ECAPA, RE-USE) | El bloque `safety` y el test 20 convierten el alcance en una aserción, no en una convención |
