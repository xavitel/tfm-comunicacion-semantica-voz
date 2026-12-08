# Fase 2C · Protocolo congelado (L3)

Estado: **FROZEN**. Versión legible de `protocol.json` (mismo contenido; el JSON manda en caso de discrepancia).
Fecha: 4 de septiembre de 2026. Plan de referencia: `02_PLAN_2C_PROTECCION.md` v1.2, tratado como especificación congelada.

Nada de este documento autoriza la campaña remota: el bloque local (§8.1) no arranca la VM, no llama a AWS y no descarga de S3.
Convención: **[E]** afirmación leída de un archivo o comprobada por un test; **[S]** inferencia.

## 1. Contenedor `MIMI-LAYERED-v3`

Extiende `MIMI-LAYERED-v2` de 2B-Lite sin modificarlo. **[E]** `src/largesc_mimi_lab/phase2c.py`, `tests/test_phase2c.py`

| Elemento | Valor |
|---|---|
| Slot | 2 frames MIMI = 160 ms; un paquete por slot y franja de capas |
| Franjas (tiers) | 1 = capas 1–2 (K=2), 2 = capas 3–4 (K=4), 3 = capas 5–8 (K=8) |
| Índices | 11 bits MSB-first, orden frame-mayor, relleno a byte por paquete |
| Cabecera de sesión | **29 B** big-endian: `MLV3`, versión, flags, sample_rate, frame_size, bits, total_codebooks, n_frames, segment_id, **scheme**, **final_k**, **deadline_slots**, CRC-32. Viaja dentro del primer portador, sin paquete de transporte adicional |
| Cabecera de paquete | **4 B**: `(version<<4 \| tier<<2 \| flags)`, slot uint16, CRC-8 (poly 0x07) de cabecera+cuerpo. `flags 0x1` = paquete de un frame. **`tier = 0` = cabecera de cierre** |
| Portador | el paquete del **tier 1** del slot t; en los esquemas protegidos lleva su payload **y** el bloque de redundancia. Perder el portador pierde ambos |
| Bloque de redundancia | **12 B** = 6 B de cabecera + 6 B de datos |
| Cabecera de redundancia | `(version<<4 \| scheme<<2 \| flags)`, `ref_slot` uint16, `unit_id`, `data_len`, CRC-8 de cabecera+datos. `flags`: bit 0 = válido, bit 1 = cierre |
| Unidad | 6 B. Un slot K=8 de 2 frames tiene **4 unidades**: tier 1 (6 B), tier 2 (6 B), tier 3 (6 B + 5 B). `data_len` registra la longitud real |
| Paquete de cierre | 4 B de cabecera de cierre + 12 B de bloque = **16 B**, en el índice de slot `n_slots`, disponible en `n_slots × 160 ms`. Uno por audio protegido |
| Feedback | mensajes `MLF1` de 16 B, uno por etapa; perfecto (supuesto explícito) |

### Esquemas

| Esquema | Brazos | Qué emite el portador del slot t |
|---|---|---|
| `none` | F8, A0 | nada: recepción idéntica a 2B-Lite **[E]** verificado 1300/1300 contra `phase2b.received_k_per_frame` |
| `repeat` | R8, AR | copia de la unidad de 6 B del tier 1 del slot t−1 |
| `xor` | X8, AX (secundario) | paridad de los bloques de tier 1 de t−1 y t−2 |
| `uniform` | U8 (control) | **una** unidad del slot t−1, elegida por ciclo determinista entre las 4 posiciones; fase inicial = `sha256("phase2c-uniform\|" + sample_id) mod 4` |

El campo `unit_id` existe en los tres esquemas protegidos (valor 0 en `repeat`/`xor`): es el **campo reservado común** que exige §6 para igualar tamaños. Los tres emiten exactamente 12 B por portador y un cierre de 16 B, así que **R8 y U8 tienen los mismos bytes y el mismo calendario por audio** (comprobado paquete a paquete). **[E]** `tests/test_phase2c.py::test_r8_u8_equal_bytes_and_schedule`

### Recepción

Regla de prefijo por slot sobre franjas **utilizables antes del plazo**: la franja t solo cuenta si todas las inferiores del mismo slot son utilizables; `K ∈ {0, 2, 4, 8}`; `K = 0` es un hueco. El receptor **mantiene en búfer** los tiers superiores de un slot aunque falte tier 1 y reaplica el prefijo si tier 1 se recupera a tiempo. Si falta tier 2, un tier 3 en búfer **no** desbloquea K=8. Si faltan fragmentos para completar el payload de una franja, no se cuenta como recuperada. Por slot se registran: paquetes recibidos, franjas recuperadas, instante de recuperación, `K` desbloqueado, instante de desbloqueo y `K` usado al vencer el plazo.

## 2. Modelo temporal

- Disponibilidad del paquete del slot s: `s × 160 ms`. Cierre: `n_slots × 160 ms`.
- Plazo del slot s: `(s + deadline_slots) × 160 ms`. **Principal `deadline_slots = 2` (320 ms)**; **sensibilidad `= 1` (160 ms)**, decidida antes de mirar resultados.
- Una franja recuperada **después** de su plazo se registra (`k_unlocked`, `unlock_ms`, `late`) y **no se usa** para decodificar.
- El plazo pertenece al modelo temporal simulado sobre enunciado completo. Se separan: disponibilidad de paquete · espera de recuperación · codificación/decodificación · ASR · rondas de feedback. **No convierte el pipeline offline en streaming ni acredita tiempo real.**

## 3. Presupuestos y contabilidad

`application_bytes` = sesión + cabeceras de paquete + payloads + bloques de redundancia + cierres + feedback.
`wire_bytes` = application + **40 B** (IPv4+UDP+RTP) por paquete —incluido el cierre— y por mensaje de feedback. Sensibilidad separada a **4 B** (ROHC idealizado). Se informan bytes **enviados** y recibidos. Bitrate agregado = suma de bits / suma de duraciones de la misma población.

Coste de protección por audio: **12 × n_slots + 16** bytes de aplicación y **+40** bytes de red (un único paquete extra: el cierre).

| Población | n_slots medio | Protección app (B) | Protección wire (B) |
|---|---|---|---|
| MInDS-14 (70) | 57,43 | 705,1 | 745,1 |
| FLEURS (30) | 69,17 | 846,0 | 886,0 |
| Los 100 audios | 60,95 | 747,4 | 787,4 |

Sobre MInDS-14: **+32,7 % de bytes de aplicación y +7,9 % de red** frente a K=8 fijo; **+53,0 % / +12,1 %** frente a la adaptativa de `iid10`. **[E]** calculado sobre `plan/masks.jsonl` y `eval/by_condition_arm.csv`.

> Corrección explícita: la estimación de 2B-Lite (≈+17 % app, ≈+4 % red) contaba **solo los 6 B de payload**, sin señalización ni cierre. El plan §7 ya advertía que esa cifra no era el coste completo. La cifra real es aproximadamente el doble.

## 4. Puertas científicas (§10 del plan, congeladas)

**Validez.** Todas las puertas técnicas superadas y datos completos. Un fallo técnico invalida las conclusiones del brazo afectado.

**Valor específico de UEP.** R8 supera a U8 en la media por audio de IID10 y GE10, al mismo tráfico y plazo (precondición: igualdad exacta de bytes y calendario, verificada en L8). Se informa intervalo por bootstrap por audio y tamaño de efecto; **si el intervalo incluye cero, la evidencia se etiqueta INCONCLUSA aunque la media favorezca a UEP**.

**Puertas de ingeniería para continuar** (valores exactos recalculados desde `eval/by_condition_arm.csv`, denominador 210 = 70 MInDS × 3 semillas):

| Puerta | Umbral exacto |
|---|---|
| AR recupera ≥ 50 % de la brecha A0→O6 en IID10 | accuracy ≥ **0,8452380952380952** (0,845 redondeado) |
| … y en GE10 | accuracy ≥ **0,880952380952381** (0,881 redondeado) |
| AR con ≥ 20 % menos `wire_bytes` que O6 en los mismos MInDS | ≤ **9 698,12** B por audio (O6 = 12 122,65) |
| Espera de protección | ≤ **320 ms** |
| En iid05 / ge05, AR no cae más de 2 puntos frente a A0 | ≥ **0,8704761904761905** / ≥ **0,8752380952380953** |

Fracción recuperada = `(acc_AR − acc_A0) / (acc_O6 − acc_A0)` con cifras exactas; si el denominador es cero o negativo, no se usa el cociente y se reporta la diferencia directa. Brechas A0→O6: iid05 0,04762 · iid10 0,14762 · ge05 0,05238 · ge10 0,08571.

Estos objetivos y el margen del 20 % son **propuestas de ingeniería congeladas antes de ejecutar**, no evidencia de significación ni de no inferioridad.

**Selección para 2H-1.** R es la candidata principal si cumple las puertas. X solo la sustituye si cumple las mismas puertas **y** mejora ≥ 2 puntos la media de accuracy de IID10/GE10 sin superar sus bytes ni su plazo. Si ninguna cumple, 2H-1 puede evaluar R como prueba de un resultado negativo, con su estado claro. Toda elección se registra como selección sobre desarrollo.

## 5. Regla operativa congelada para R3

Se activa si el diagnóstico «tier 1 entregado perfectamente» de R2 queda por debajo de 0,845 en IID10 o de 0,881 en GE10.

1. **No se rebaja ninguna puerta ni umbral** tras observar el diagnóstico: la puerta original se mantiene y se registra que la evidencia preliminar la hace poco plausible.
2. Si el diagnóstico alcanza **ambos** valores (≥ 0,845 IID10 y ≥ 0,881 GE10), la campaña continúa completa (R4–R8).
3. Si queda por debajo en alguna de las dos condiciones **pero por encima** de la accuracy histórica de F8 sin protección de esa condición (**0,8142857142857144** IID10 / **0,8714285714285714** GE10): **cierre reducido** — solo el bloque A a K=8 fijo (F8, R8, U8, X8) sobre MInDS y FLEURS, más el O6 histórico reutilizado. El bloque B adaptativo (A0/AR/AX) queda fuera salvo autorización nueva y explícita.
4. Si queda **por debajo de la accuracy histórica de F8** en alguna de las dos condiciones: la campaña se cierra tras el bloque A y se documenta que la pérdida de tier 1 no es el cuello de botella dominante.
5. Cualquier umbral nuevo pertenece a un protocolo exploratorio nuevo, no a la Fase 2C.

El diagnóstico no es un techo matemático de accuracy: ASR, clasificador y política pueden ser no monótonos.

## 6. Ambigüedades del plan y lectura conservadora elegida

Cada punto se resolvió por la lectura **más conservadora** (la que reconoce menos capacidad de recuperación o más coste), y queda registrado aquí tal como pide el encargo.

| Punto del plan | Ambigüedad | Lectura elegida |
|---|---|---|
| §6 «al inicio no hay dato anterior» | qué emite el portador sin dato previo | bloque **inválido del mismo tamaño** (12 B, `data_len = 0`). Ni se omite (rompería la igualdad de bytes) ni se rellena con ceros como si fuese dato |
| §6 XOR al inicio | si el portador 1 puede emitir paridad con un solo operando | **no**: sin dos operandos reales el bloque se marca inválido. Se descarta la lectura de «t−2 = ceros», que equivaldría a una repetición gratuita |
| §6 «longitud/padding definidos» del XOR | qué longitud declara la paridad | `data_len` = longitud del mayor de los dos operandos; la paridad se calcula sobre representaciones rellenadas a 6 B y el resultado se trunca a la longitud determinista del slot destino |
| §6 «solo se podrá omitir un campo si su valor es inequívoco» | `data_len` es deducible de `n_frames` | **se transmite igualmente** |
| §6 ciclo uniforme | qué hace el ciclo si apunta a una unidad que no existe (último slot de un frame: 3 unidades) | bloque **inválido del mismo tamaño**; no se sustituye por otra unidad (sustituirla favorecería artificialmente a U8 y rompería el ciclo determinista) |
| §6 encadenamiento XOR | qué información puede usar una ecuación | solo la llegada; un operando recuperado tarde puede resolver otra ecuación, pero el resultado se descarta si supera el plazo del slot destino. **[E]** `test_late_recovery_rejected` |
| §6 «plazo de dos slots» | si una llegada en el instante exacto del plazo cuenta | **sí, se admite** (`<=`). Es decisivo con 160 ms: la copia de repetición llega justo en el límite. Declarado antes de mirar resultados |
| §6 cierres | pérdida del paquete de cierre | continuación determinista del generador base a `n_slots+1` franjas; el prefijo coincide bit a bit con las máscaras congeladas en **1300/1300** realizaciones **[E]**. Los cierres **no** son infalibles |
| §6 «un solo paquete de cierre» | cuántos cierres hacen falta para XOR | **uno**: la paridad de (n−1, n−2) es la única que faltaría; el resto ya viajó. Se contabiliza siempre |
| §7 «seis bytes por slot» | si ese es el coste de protección | **no**: son 12 B por portador más 16 B de cierre; se publica el coste completo y la corrección respecto a 2B-Lite |
| §7 pérdida del portador | si la redundancia puede llegar cuando su portador se pierde | **no**: viaja dentro del paquete del tier 1 y se pierde con él |
| CRC inválido | qué hace el receptor | **descarta el paquete como perdido** y lo cuenta (`invalid_packets`) |
| §5 alcance de la política | si FLEURS entra en el bloque adaptativo | **no**: la política adaptativa se evalúa solo en MInDS-14; FLEURS solo aporta WER en brazos fijos |

## 7. Reproducción y hashes

`protocol.json` se generó desde el propio módulo (`phase2c.CONTAINER_SPEC_DOC` y sus constantes) para que no pueda desviarse de la implementación. El script generador se ejecutó **fuera del repositorio** (en `$TEMP`), porque el encargo limita los archivos nuevos a las rutas de los entregables; la garantía de no divergencia no depende de ese script sino del test `test_protocol_json_matches_module`, que comprueba en cada ejecución que el bloque `container`, los presupuestos, los plazos y el ciclo uniforme del JSON coinciden con `phase2c.py`. Análisis de máscaras:

```bash
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 ../voice-manifold-explorer/.venv/Scripts/python.exe scripts/phase2c-mask-analysis.py
```

Los sha256 de las entradas (plan, máscaras, `plan.json`, política 2A, `phase2.py`, `phase2b.py`, `phase2c.py`, script de análisis) están en `protocol.json → sources`. Los de todo el directorio, en `verification.json → sha256sums`.
