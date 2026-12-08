# Fase 2C · L8 · Tabla de reutilización prevista y estimaciones

Preparado en local, antes de cualquier campaña. **[E]** = leído de un archivo o comprobado por un test/script; **[S]** = inferencia.
Ninguna reutilización de esta tabla se da por buena: cada casilla «reutilizable» exige la prueba de identidad descrita en §3 antes de lanzar ASR.

## 1. Matriz de trabajos

Realizaciones: 12 con pérdidas (4 condiciones × 3 semillas) + 1 limpia, sobre los 100 audios de Fase 1 (70 MInDS-14, 30 FLEURS). **[E]** `plan/masks.jsonl` (1 300 líneas = 100 × 13)

| Etapa / brazo | Población | Realizaciones | ¿Reutiliza 2B-Lite? | WAV nuevos | Prueba de identidad exigida |
|---|---|---|---|---|---|
| **F8** (K=8 sin protección) | 100 | 12 | **Sí**, es el brazo `k8` histórico | 0 | tokens efectivos idénticos: el receptor v3 con esquema `none` reproduce `phase2b.received_k_per_frame` en **1300/1300** realizaciones **[E]** `mask_analysis.json → gates.f8_matches_2b_rule`; además hash del WAV contra `run/SHA256SUMS` |
| **O6** (Opus 6 k) | 100 | 12 | **Sí**, brazo `opus_6k` histórico | 0 | misma máscara base, sin protección; hash del WAV |
| **A0** (adaptativa sin protección) | 70 MInDS | 12 | **Sí**, brazo `adaptive` histórico; sus etapas se leen de los WAV `k2`/`k4`/`k8` de la misma realización | 0 | hash de los WAV por etapa + política 2A intacta (`a67abb6b…`) |
| **R8** (repetición, K=8) | 100 | 12 | No | **1 200** | — |
| **U8** (control uniforme, K=8) | 100 | 12 | No | **1 200** | — |
| **X8** (XOR, K=8) | 100 | 12 | No | **1 200** | — |
| **AR** etapas K=2 y K=4 | 70 MInDS | 12 | No (los tokens cambian: hay slots recuperados) | **1 680** | la etapa K=8 de AR **puede** coincidir con R8; no se presupone, se prueba por hash |
| **AX** etapas K=2 y K=4 | 70 MInDS | 12 | No | **1 680** | ídem con X8 |
| Condición **limpia** (todos los brazos protegidos) | 100 | 1 | **Sí**: sin pérdidas no hay recuperación y R8/U8/X8 emiten los mismos tokens que F8 | 0 | hash del WAV contra el `k8` limpio histórico; si no coincide, hay un fallo mecánico y se detiene |
| **Sensibilidad 160 ms** para F8/R8/U8 | 100 | 12 | **Sí**, mismos tokens que con 320 ms | 0 | el retardo máximo de recuperación de R8 y U8 es exactamente 160 ms en las 1 200 realizaciones, así que el plazo corto no cambia nada **[E]** `per_realization.csv` |
| **Sensibilidad 160 ms** para X8 (opcional) | 100 | 12 | No | **1 200** (opcional) | X8 cambia en **580/1 200** realizaciones al pasar de 320 a 160 ms **[E]** `per_realization.csv` |
| **Diagnóstico R2** «tier 1 entregado perfectamente» | 100 | 12 | No | **1 200** | primera puerta de la campaña (§8.2 R2) |
| **Smoke R4** (MIMI real, audios de desarrollo) | fuera de la matriz | — | No | ~20 | audios ajenos a los 100 evaluados |
| **Smoke R5** (Opus-FEC/LBRR) | fuera de la matriz | — | No | ~20 | confirma SILK/LBRR, agrupamiento, `decode_fec`, estado del decoder y plazo |

**Total de trabajos nuevos: 9 400** (WAV + ASR) = 6 960 de los brazos MIMI protegidos (R8 1 200 + U8 1 200 + X8 1 200 + AR K2/K4 1 680 + AX K2/K4 1 680) + 1 200 del diagnóstico R2 + 1 200 de la sensibilidad opcional de X8 + ≈40 de los smokes. Los brazos F8, O6 y A0 y toda la condición limpia se reutilizan (0 trabajos nuevos si la prueba de identidad pasa).

Sin la sensibilidad opcional de X8 ni los smokes: **8 160**. Solo el bloque A a K=8 (cierre reducido de la regla R3): **3 600** más el diagnóstico.
La revisión externa citada en el plan §8.2 estimaba «hasta unos 8 400 trabajos nuevos»: la cifra es del mismo orden, y la diferencia se explica por el diagnóstico R2 y la sensibilidad, que esa estimación no contaba. **[S]** No se convierte en objetivo de cobertura.

## 2. Estimaciones de disco, tiempo y coste

Escaladas linealmente desde 2B-Lite: 8 400 trabajos = 282,1 s de generación **[E]** `run/generation_report.json`; ASR de 8 400 trabajos ≈ 40 min **[E]** informe 2B-Lite §2; VM encendida 21:41–22:33 UTC (52 min).

| Concepto | 2B-Lite (medido) | 2C previsto | Base |
|---|---|---|---|
| Generación de WAV (decode MIMI + Opus) | 282 s / 8 400 | ≈ 315 s / 9 400 (≈ 5,3 min) | escala lineal **[S]** |
| ASR (`large-v3-turbo`, 1 repetición) | ≈ 40 min / 8 400 | ≈ 45 min / 9 400 | escala lineal **[S]** |
| Decodificación adicional del plan §8.2 | 5 min | 5 min | plan **[E]** |
| Total GPU | ≈ 52 min de VM | **≈ 70–85 min** de VM, incluidos smokes y verificación | **[S]** |
| Disco en la VM (WAV sin comprimir) | ≈ 4 GB para 9 100 WAV | ≈ 4,2 GB para 9 400 WAV | **[S]** |
| Archivo en S3 (tgz) | 2,95 GB / 9 100 WAV **[E]** | ≈ 3,0 GB | **[S]** |
| Artefactos locales del run (sin WAV) | 16 MB `run/` + 3,2 MB `eval/` **[E]** | ≈ 30 MB | **[S]** |
| Coste monetario | no registrado en el informe 2B-Lite | **no estimable aquí**: depende del tipo de instancia y de la tarifa, que no constan en los artefactos locales | — |

El coste en euros y el presupuesto operativo deben concretarse **con la autorización de ejecución** (plan §11), junto con la política de apagado. Este bloque local no los infiere.

## 3. Prueba de identidad exigida antes de reutilizar (plan §8.2)

Un WAV o una transcripción se reutilizan **solo si coinciden**: tokens efectivos, tiempos de recuperación, latente mixto, estado del decodificador, PCM y configuración ASR. Procedimiento previsto, sin descargar nada de S3:

1. `run/SHA256SUMS` del run de 2B-Lite contiene los **9 000 hashes de WAV** además de los artefactos **[E]**. La identidad se demuestra regenerando el WAV en la VM y comparando su sha256 con esa lista; no hace falta traer los 2,95 GB.
2. Los tokens efectivos por realización se comparan contra `run/generation_report.json → samples[*].realizations[*].k_per_frame` (histogramas de K por frame) **[E]**.
3. La configuración ASR se compara contra `run/asr/lossy.report.json` y el modelo declarado (`large-v3-turbo`, 1 repetición).
4. Si algún hash difiere, **no se reutiliza**: se regenera y se documenta la diferencia. En particular, la igualdad AR-K8 = R8 y AX-K8 = X8 es una hipótesis a comprobar, no un supuesto.
5. La condición limpia es la comprobación más barata y la más informativa como puerta mecánica: cualquier diferencia allí indica un fallo de implementación, no un efecto de la protección.

## 4. Lo que esta tabla no dice

- No autoriza la campaña ni fija su calendario: el encargo local termina en estado PREPARED.
- Las cifras de tiempo y disco son extrapolaciones lineales de un único run; la duración real depende de la instancia y del estado de la VM, que **no** se ha comprobado (fuera de alcance).
- La reducción de trabajos por reutilización es una previsión: si las pruebas de identidad fallan, el número de trabajos nuevos sube hasta 9 400 + los brazos reutilizados (F8, O6, A0 y la condición limpia), es decir hasta ≈ 16 000. **[S]**
