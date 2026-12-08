# Fase 2B-0 · Viabilidad de decodificación MIMI con K variable en el tiempo (mezcla de latentes)

> **Nota de supersesión (3-sep-2026):** este informe conserva el estado de la
> decisión en el momento de cerrar la sonda. La propuesta de ejecutar 2B-Lite
> que aparece en §6 quedó posteriormente autorizada y ejecutada; el resultado
> final está documentado en
> `phase2b-lite-loss-resilience.md`. La VM también fue apagada al cerrar esa
> campaña. Por tanto, las referencias de §6 a una decisión pendiente y de §7
> a la VM encendida son históricas, no el estado actual del proyecto.

- Fecha: 2026-09-02 (VM 21:13–21:19 UTC; análisis local hasta 21:35 UTC)
- Run id: `phase2b0-20260902T2115Z`
- Artefactos: `work/phase2-results/phase2b0-20260902T2115Z/` (`run/` copia íntegra del remoto con WAV, `analysis/` tablas y `ANALYSIS.md`); remoto `/root/voiceexp-phase2/phase2b0-20260902T2115Z/`; S3 pública `listen/phase2b0-20260902T2115Z/`.
- Código: `scripts/phase2b0-latent-mix-probe.py` (VM, venv MIMI), `scripts/phase2b0-analyze-probe.py` (local), tests `tests/test_phase2b0_helpers.py` (4 verdes). Solo datos públicos (MInDS-14/FLEURS de la Fase 1).
- Convención: **[E]** evidencia en archivo del run; **[S]** inferencia.

## 1. Estado: COMPLETE · veredicto de la sonda

| Puerta | Criterio | Resultado |
|---|---|---|
| 1 · Equivalencia con K constante | `decode_from_latent(decode_latent(codes_K))` = `model.decode(codes_K)` para K = 1, 2, 4, 8 | **Bit a bit idéntico** en los 10 audios × 4 K (máx. \|Δ\| = 0,0) |
| 1b · Mezcla con schedule constante | Latente mixto con K_t = 4 en todos los frames decodificado una vez = `decode(codes_4)` | **Bit a bit idéntico** en 10/10 |
| 1c · Localidad por frame de `decode_latent` | Recorte temporal de los códigos = recorte del latente | 9/10 dentro de 2,5·10⁻⁵ (ruido numérico de la convolución 1×1 con otra longitud); 1 caso 5,6·10⁻³ (`minds-60266095…`) a inspeccionar. Operativamente irrelevante: la mezcla se hace seleccionando columnas de latentes calculados sobre la secuencia completa (1b) |
| 2 · Transiciones de K | Artefactos de frontera de la mezcla frente a concatenación de forma de onda con crossfade | La mezcla de latentes produce fronteras más limpias (exceso de LSD 0,66 dB frente a 4,27 dB en `half_2_8`; salto de energía 2,1 dB frente a 2,8, con 1,6 dB natural) e igual WER e intención |
| 2b · Frames sin ninguna capa | Ocultación en latente frente a forma de onda | Repetir el último latente es la mejor ocultación dentro del hueco (LSD 11,4 dB frente a 13,7 repetición de audio, 26 latente cero, 34 latente de silencio, 49 mute); pero **cualquier alteración del latente se propaga por el contexto causal del decodificador al resto del enunciado** (≈ 5 dB de LSD frente al decodificado limpio, sin decaer en 4 s), mientras la ocultación en forma de onda es local |
| Reproducibilidad | Tokens K=8 y ASR | Tokens idénticos a los de Fase 1 en 10/10; ASR idéntico en 3 repeticiones en 5/5 trabajos de comprobación |

**Conclusión:** la mezcla de latentes es viable y exacta como mecanismo para decodificar un enunciado con K variable por frame; es preferible a la concatenación de segmentos. Tiene una propiedad que la Fase 2B debe asumir y medir: el decodificador de MIMI (remuestreo `conv` 12,5 → 25 Hz + transformer causal + SEANet) tiene memoria, así que tras una caída de K o un hueco la señal no vuelve al decodificado «limpio» dentro del enunciado, aunque la tarea (WER, intención) no lo acuse en esta sonda. La decisión de autorizar 2B-Lite corresponde al usuario (§6).

## 2. Qué se ejecutó

10 audios de evaluación de la Fase 1 con duración ≥ 8 s (6 MInDS-14, 4 FLEURS; 9,7–19,0 s; 121–238 frames), elegidos por orden de identificador. Para cada uno: encode único a 8 (idéntico a Fase 1), decodificados de referencia K = 1, 2, 4, 8, latentes por K, y cinco schedules de K por frame:

| Schedule | Definición | Métodos comparados |
|---|---|---|
| `const4` | K = 4 en todos los frames | mezcla de latentes (control exacto) |
| `half_2_8` | K = 2 en la primera mitad, 8 en la segunda | mezcla de latentes · concatenación de segmentos decodificados con 1 frame de contexto y crossfade de 20 ms |
| `alt_8_2` | bloques alternos de 10 frames (0,8 s) K = 8 / 2 | ídem |
| `hole_mid` | K = 8 salvo 5 frames (0,4 s) sin ninguna capa en el centro | latente: repetir último, cero, silencio codificado · forma de onda: repetir vecino con crossfade, silenciar |
| `hole_start` | 5 frames sin capas al inicio | ídem (sin latente previo, «repetir último» usa el de silencio) |

Ruta latente → audio reproducida de `MimiModel.decode` (moshi 0.2.13, modo no-streaming): `_to_encoder_framerate` (conv aprendida, 12,5 → 25 Hz) → `decoder_transformer` → `decoder` (SEANet). Latente de silencio: codificar 1,5 s de ceros y tomar la columna central (su desviación entre frames es ≈ 1,0, es decir, no es constante). Métricas: distancia log-espectral (LSD, ventanas de 512 muestras) en ±40 ms de cada frontera frente al decodificado del K vigente a cada lado, comparada con el interior de los tramos; salto de energía en ±20 ms frente al mismo salto en la referencia; SI-SDR frente a K=8 (diagnóstico); LSD dentro del hueco; LSD frente a K=8 por ventanas posteriores al evento; WER frente a la referencia (humana en FLEURS, texto del dataset en MInDS) e intención con el clasificador de Fase 1, con una repetición ASR. **[E]** `analysis/schedule_methods.csv`, `analysis/propagation_after_event.csv`

## 3. Resultados

### 3.1 Transiciones (n = 10)

| Schedule | Método | LSD frontera | LSD interior | Exceso | Salto energía salida / natural | SI-SDR vs K8 | WER | Acc. intención (6 MInDS) |
|---|---|---|---|---|---|---|---|---|
| `half_2_8` | mezcla de latentes | 4,44 dB | 3,78 | **0,66** | 2,15 / 1,58 dB | −5,0 dB | 0,769 | 5/6 |
| `half_2_8` | crossfade de forma de onda | 9,25 | 4,98 | 4,27 | 2,75 / 1,58 | −4,5 | 0,766 | 5/6 |
| `alt_8_2` | mezcla de latentes | 8,15 | 7,41 | 0,74 | 4,15 / 4,00 | −2,8 | 0,764 | 5/6 |
| `alt_8_2` | crossfade de forma de onda | 12,33 | 11,98 | 0,35 | 4,57 / 4,00 | −3,2 | 0,798 | 6/6 |
| referencia | K=2 fijo / K=4 fijo / K=8 fijo | — | — | — | — | — | 0,817 / 0,746 / 0,579 | 6/6 / 6/6 / 6/6 |

El interior de los tramos ya difiere del decodificado de K constante (3,8–7,4 dB con mezcla; 5–12 dB con segmentos) porque el decodificador ve una historia distinta; en la concatenación de segmentos la pérdida de contexto largo degrada todo el tramo, no solo la frontera. La mezcla mantiene el contexto y concentra la diferencia en la frontera con un exceso pequeño. El WER de los schedules mixtos queda entre el de K=2 y K=8 fijos, como corresponde.

### 3.2 Huecos sin ninguna capa (0,4 s; n = 10)

| Hueco | Método | LSD en el hueco vs K8 | Salto de energía (natural 2,0 / 2,7 dB) | LSD tras el hueco 0–0,25 s / 1–2 s / 2–4 s | WER | Acc. |
|---|---|---|---|---|---|---|
| central | **repetir último latente** | **11,4 dB** | 4,4 dB | 6,3 / 4,9 / 5,0 | 0,626 | 6/6 |
| central | latente cero | 26,1 | 6,1 | 9,2 / 5,5 / 5,4 | 0,612 | 6/6 |
| central | latente de silencio | 34,2 | 12,5 | 7,4 / 4,9 / 5,0 | 0,612 | 6/6 |
| central | repetir audio vecino (forma de onda) | 13,7 | 8,6 | 0 / 0 / 0 | 0,619 | 6/6 |
| central | silenciar (forma de onda) | 49,3 | 61,3 | 0 / 0 / 0 | 0,612 | 6/6 |
| inicial | repetir último = silencio (sin latente previo) | 21,8 | 3,9 | 9,2 / 5,9 / 5,7 | 0,576 | 6/6 |
| inicial | latente cero | 38,2 | 10,3 | 9,6 / 7,1 / 6,6 | 0,584 | 6/6 |
| inicial | repetir audio vecino | 15,4 | 13,0 | 0 / 0 / 0 | 0,583 | 6/6 |
| inicial | silenciar | 33,2 | 40,3 | 0 / 0 / 0 | 0,589 | 6/6 |

Un hueco de 0,4 s en K=8 cuesta unas 3–5 centésimas de WER (0,58 → 0,61–0,63) con cualquier método, y ninguno en el inicio; la intención no cambia. Dentro del hueco, repetir el último latente es lo más parecido al decodificado limpio y lo que menos rompe la energía; después del hueco, la salida sigue a ≈ 5 dB de LSD del decodificado limpio hasta el final del enunciado (también con `half_2_8`: 8,5 dB a los 0,25 s y 7,2 dB a los 2–4 s de la transición a K=8). Es memoria del decodificador, no un artefacto audible evidente, pero implica que «K=8 tras un tramo a K=2» no equivale a K=8 puro. **[E]**

## 4. Interpretación y salvaguardas para la Fase 2B

1. **Mecanismo validado**: seleccionar por frame la columna del latente del K disponible y decodificar una vez es exacto para K constante y limpio en las transiciones. Es la base correcta para `MIMI-LAYERED-v2` bajo pérdidas parciales de capas.
2. **Memoria del decodificador**: cualquier pérdida altera el resto del enunciado; hay que medir la tarea (intención, WER, ítems críticos) y no la fidelidad de forma de onda, y reportar la propagación como propiedad del códec. La comparación con Opus bajo pérdidas debe declararlo: Opus con PLC nativo se recupera localmente.
3. **Ocultación de frames sin capas**: repetir el último latente como método principal; repetir audio vecino como brazo de comparación local; descartar latente cero y latente de silencio (el «silencio» codificado no es estacionario y suena a ruido). Hueco al inicio: latente de silencio, sin coste de tarea observado.
4. **Sensibilidad numérica**: la localidad por frame de `decode_latent` muestra ruido de 10⁻⁵ y un caso de 5,6·10⁻³ al recortar códigos; no afecta al procedimiento (no se recortan códigos), pero conviene fijar `torch.backends.cudnn.deterministic` en la 2B y registrar el caso.
5. Tamaño: 10 audios, 6 con intención; resultados descriptivos.

## 5. Archivos, tests y reproducción

Nuevos: `scripts/phase2b0-latent-mix-probe.py`, `scripts/phase2b0-analyze-probe.py`, `tests/test_phase2b0_helpers.py`, `work/phase2-results/phase2b0-20260902T2115Z/` (README, `run/`, `analysis/`, `driver/`, `logs/`, `SHA256SUMS`). Sin cambios en `public/` de la Fase 2A ni en el código de Fase 1. Tests locales: 4 (ayudas de la sonda) + 32 (Fase 2A) + 4 (addendum) verdes.

```bash
source work/phase2-results/phase2b0-20260902T2115Z/driver/ssm-lib.sh && ssm_start_bg work/phase2-results/phase2b0-20260902T2115Z/driver/remote-p2b0-10-probe.sh p2b0-step10-probe
```

```bash
../voice-manifold-explorer/.venv/Scripts/python.exe scripts/phase2b0-analyze-probe.py --run work/phase2-results/phase2b0-20260902T2115Z/run --phase1-run work/phase1-results/phase1-20260902T1630Z/run --out-dir work/phase2-results/phase2b0-20260902T2115Z/analysis
```

## 6. Decisión pendiente del usuario

Según lo acordado, 2B-Lite no se ejecuta hasta que la mezcla de latentes esté auditada. Esta sonda la audita con resultado favorable y una salvaguarda (memoria del decodificador). Propuesta para 2B-Lite si se autoriza: contenedor `MIMI-LAYERED-v2` con cabecera de sesión y cabecera de paquete corta, paquetes de 160 ms (2 frames) por franja de capas, máscara temporal común con Opus, `application_bytes` y `wire_bytes` (40 B IPv4+UDP+RTP) separados, ocultación «repetir último latente», feedback perfecto, 0/5/10 % IID y Gilbert–Elliott, tres semillas, una repetición ASR con comprobación puntual de determinismo.

## 7. Estado de la VM

`i-0d42b6d90be4caf04` sigue `running` (arrancada por el usuario a las 20:13 UTC). No se ha detenido ni reconfigurado. Contiene además `/root/voiceexp-phase2/phase2b0-20260902T2115Z/` (117 MB, datos públicos). Recordatorio: tarea de apagado programado a las 19:00.
