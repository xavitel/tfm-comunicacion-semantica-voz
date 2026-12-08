# Fase 2C · Bloque local (§8.1: L1, L3–L8) · Informe

- Fecha: 4 de septiembre de 2026. Plan: `02_PLAN_2C_PROTECCION.md` **v1.2**, tratado como especificación congelada (sha256 en `protocol.json → plan`).
- Estado: **PREPARED** · puertas binarias **18/18** **[E]** `verification.json`
- Alcance ejecutado: L1, L3, L4, L5, L6, L7, L8. **L2 (addendum estadístico) es de otra tarea en paralelo y no se ha tocado.**
- No se ha arrancado ni consultado la VM, no se ha llamado a AWS, no se ha descargado nada de S3, no se ha decodificado MIMI real, no se ha ejecutado ASR, no hay commit ni push. Solo datos públicos.
- Convención: **[E]** leído de un archivo o comprobado por un test/script · **[S]** inferencia.

## 1. Qué se entrega

| Entregable | Ruta |
|---|---|
| Contenedor v3 con redundancia, modelo temporal, receptor y contabilidad | `src/largesc_mimi_lab/phase2c.py` |
| Análisis de máscaras reales (L4) | `scripts/phase2c-mask-analysis.py` → `work/phase2c-prep/mask-analysis/{mask_analysis.json, mask_analysis.md, per_realization.csv}` |
| Protocolo congelado (L3) | `work/phase2c-prep/protocol.json` y `protocol.md` |
| Pruebas locales (L6, L7, L8) | `tests/test_phase2c.py` · 46 pruebas |
| Inventario (L1) | `work/phase2c-prep/inventory.json` |
| Tabla de reutilización y estimaciones (L8) | `work/phase2c-prep/reuse_table.md` |
| Puertas binarias y SHA256SUMS | `work/phase2c-prep/verification.json` |

Ningún archivo preexistente se ha modificado: `phase2b.py`, `phase2.py`, los scripts `phase2b-*`, las pruebas existentes y los runs cerrados conservan su hash **[E]** `verification.json → evidence.baseline_hashes_unchanged`, `gates.no_closed_run_touched`.

## 2. Fuentes leídas (L1)

**[E]** Plan 2C v1.2 · `work/claude-runs/phase2b-lite-loss-resilience.md` · `work/phase2-results/phase2b-lite-20260902T2150Z/{plan/plan.json, plan/masks.jsonl, eval/by_condition_arm.csv, run/generation_report.json, run/SHA256SUMS, run/asr/lossy.jsonl}` · `work/phase2-results/phase2a-20260902T1900Z/public/policy/policy.json` · `src/largesc_mimi_lab/{phase2.py, phase2b.py}` · `tests/test_phase2b.py` · `pytest.ini`.

Hashes verificados: máscaras `48e1c066…` (coincide con `plan.json`), política 2A `a67abb6b…`, `phase2b.py` `8b9e2fb2…`, `phase2.py` `a7a491df…` **[E]**.
No existía ninguna Fase 2C previa **[E]**. No hay `CLAUDE.md`/`AGENTS.md` en el repositorio **[E]**.

Diferencias respecto a los informes (detalle en `inventory.json → differences_vs_reports`):

1. **Coste de la protección.** El informe 2B-Lite estimaba ≈6 B por slot (≈+17 % app, ≈+4 % red). Con señalización en bytes reales el bloque son **12 B por portador** más un **cierre de 16 B**: **+32,7 % de bytes de aplicación y +7,9 % de red** sobre K=8 en MInDS **[E]**. El plan §7 ya advertía que la cifra previa no era el coste completo.
2. **Variantes de audio necesarias.** La adaptativa histórica no necesitaba WAV propios (se derivaba de los WAV por etapa); AR y AX **sí**, porque sus etapas K=2 y K=4 llevan slots recuperados **[S]**.
3. **Cifras redondeadas.** 0,845 (IID10) y 0,881 (GE10) coinciden exactamente con las medias recalculadas (0,8452380952380952 y 0,880952380952381) **[E]**; se usan los valores exactos como constantes.
4. **Cierres.** El informe no contemplaba paquetes posteriores al enunciado; la continuación determinista del generador base cubre ese hueco sin tocar las máscaras congeladas **[E]** 1300/1300.
5. **WAV en S3.** Dependencia registrada, no descargada: los 9 000 hashes están en `run/SHA256SUMS` y bastan para probar identidad regenerando en la VM **[E]**.

## 3. Cambios (L3 y L5): contenedor `MIMI-LAYERED-v3`

Extiende v2 sin modificarlo **[E]**. Diccionario completo en `protocol.md` §1.

- **Portador**: el paquete del tier 1 del slot t lleva su payload y un **bloque de redundancia de 12 B** (6 de cabecera + 6 de datos). Perder el portador pierde ambos **[E]** `test_carrier_loss_removes_the_protection_it_carried`.
- **Señalización en bytes reales**: versión, esquema, flags (válido / cierre), `ref_slot`, `unit_id`, `data_len`, CRC-8. `unit_id` existe también en `repeat` y `xor` como **campo reservado común**, así que R8, U8 y X8 emiten exactamente los mismos bytes **[E]**.
- **Cabecera de cierre**: `tier = 0` reservado; un paquete de cierre de 16 B por audio protegido, disponible en `n_slots × 160 ms`, sujeto a pérdida.
- **Unidades de 6 B**: un slot K=8 de 2 frames tiene 4 unidades (tier 1, tier 2, tier 3 ×2 de 6+5 B) **[E]**. Ciclo uniforme de longitud 4 con fase = `sha256("phase2c-uniform|"+sample_id) mod 4`.
- **Modelo temporal**: disponibilidad `s × 160 ms`; plazo `(s + deadline_slots) × 160 ms`, principal **320 ms**, sensibilidad **160 ms**. Recuperación tardía registrada y **no usada** **[E]** `test_late_recovery_is_recorded_but_rejected`.
- **Receptor**: búfer de tiers superiores, reaplicación del prefijo al recuperar tier 1, `K` desbloqueado ∈ {2,4,8} con su instante; si falta tier 2, un tier 3 en búfer **no** desbloquea K=8 **[E]**.
- **Contabilidad** app/wire con 40 B por paquete (incluido el cierre) y sensibilidad a 4 B; separa bits útiles, relleno de payload, redundancia (cabecera/datos/relleno), cierres y feedback **[E]** `test_accounting_app_and_wire`.
- Sin `torch`: solo `numpy`, `struct`, `hashlib`, `zlib` **[E]**.

Ambigüedades del plan resueltas por la lectura más conservadora y registradas en `protocol.md` §6 (13 puntos): bloques inválidos del mismo tamaño al inicio y cuando el ciclo apunta a una unidad inexistente, XOR sin segundo operando real, `data_len` transmitido aunque sea deducible, plazo inclusivo declarado, descarte de paquetes con CRC inválido, un único cierre, alcance de la política limitado a MInDS.

## 4. Verificaciones

### 4.1 Pruebas locales (L6, L7, L8)

`tests/test_phase2c.py`: **46 pruebas, todas verdes**. Sin regresión en la familia Fase 2/2B (`test_phase2`, `test_phase2b`, `test_phase2b_scripts`, `test_phase2b0_helpers`, `test_phase2_scripts`, `test_phase2_addendum`, `test_mimi_loss_variant`, `test_network` y las nuevas): **101 pruebas verdes** **[E]** `verification.json → evidence.pytest_phase2_family`.

```bash
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 ../voice-manifold-explorer/.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider --basetemp="$TEMP/pt-2c"
```

La suite completa se ejecutó también: **1 fallo y 544 pruebas verdes**. El único fallo es `tests/test_humanstats.py::test_analysis_recovers_a_known_plus_fifteen_point_human_effect`, un módulo que **otra tarea en paralelo (2H-0) está escribiendo ahora mismo** en el mismo repositorio; no toca la Fase 2C ni ninguno de sus archivos **[E]** `verification.json → evidence.pytest_full_suite`. Se declara aquí en lugar de omitirlo.

Cubren: canal limpio bit a bit (4 esquemas × 2 longitudes) · pérdida aislada · ráfaga doble y triple · inicio · fin con y sin cierre · pérdida del portador · recuperación tardía rechazada · CRC inválido · falta de capa inferior · desbloqueo de tiers almacenados · ausencia de dependencia de la verdad y del futuro · igualdad exacta de bytes y calendario R8/U8 (5 longitudes × 3 IDs) · contabilidad app/wire · expectativa Opus-FEC · continuación de máscaras · coherencia de `protocol.json` con el módulo.

L7 en concreto: la firma de `receive` solo admite `(arrived, session, timing, drop_invalid)` **[E]**; los slots en hueco no contienen ningún token (`−1`) en **10 400/10 400** simulaciones **[E]**; y para cada slot, censurar los paquetes posteriores a su plazo no cambia su `K` ni sus tokens, en los tres esquemas **[E]** `test_no_dependence_on_information_after_the_deadline`.

### 4.2 Análisis de las máscaras reales (L4)

10 400 simulaciones byte a byte (1 300 realizaciones × 4 brazos × 2 plazos), 58 s **[E]**. Puertas: máscaras reproducidas 1300/1300 · prefijo del cierre 1300/1300 · recuperación con **igualdad exacta de bytes** 10400/10400 · canal limpio 800/800 · F8 reproduce la regla de 2B-Lite 1300/1300.

Recuperación antes del plazo de 320 ms y huecos residuales (slots base perdidos sobre 1 200 realizaciones por condición):

| Cond. | Perdidos | R8 a tiempo | U8 a tiempo | X8 a tiempo (tardíos) | Huecos F8 → R8 → U8 |
|---|---|---|---|---|---|
| iid05 | 871 | **95,5 %** | 22,3 % | 95,1 % (4,0 %) | 4,8 % → **0,2 %** → 3,7 % |
| iid10 | 1 827 | **90,2 %** | 22,0 % | 89,2 % (8,1 %) | 10,0 % → **1,0 %** → 7,8 % |
| ge05 | 924 | **49,4 %** | 10,8 % | 47,7 % (23,8 %) | 5,1 % → **2,6 %** → 4,5 % |
| ge10 | 1 745 | **51,1 %** | 13,0 % | 49,2 % (23,3 %) | 9,5 % → **4,7 %** → 8,3 % |

**[E]** `mask-analysis/mask_analysis.md`. Retardo de recuperación: R8 y U8 exactamente 160 ms; X8 hasta 320 ms. Con el plazo de 160 ms, R8 y U8 no cambian y X8 pierde la mitad de sus recuperaciones (580/1 200 realizaciones cambian) **[E]**.

Expectativa Opus-FEC (LBRR, ≈20 ms por hueco): recupera **11,8 %** (iid05), **11,2 %** (iid10), **6,1 %** (ge05) y **6,3 %** (ge10) de los milisegundos perdidos **[E]**. Coherente con la predicción del plan §7 (≈1/8 en IID; menos en Gilbert porque las ráfagas son más largas) **[S]**. Es una expectativa condicional: el smoke R5 debe confirmar SILK/LBRR, agrupamiento, `decode_fec`, estado del decoder y plazo.

Estas cifras son **expectativa de entrega, no de accuracy**: nada aquí predice el resultado del receptor.

### 4.3 Igualdad R8/U8 (L8)

Sobre los **100 audios reales** (n_slots 19–125): mismo conjunto de paquetes, mismos tamaños por paquete, mismo calendario, mismos `app_bytes` y `wire_bytes`, misma pérdida del portador **[E]** `verification.json → gates.L8_r8_u8_x8_equal_bytes_and_schedule_100_audios`. X8 también coincide. La precondición de la puerta de UEP queda satisfecha antes de la campaña.

### 4.4 Presupuestos

Protección = `12 × n_slots + 16` bytes de aplicación y **+40 B de red** (un único paquete extra) **[E]**. Medias: 705 B app / 745 B wire en MInDS, 846 / 886 en FLEURS. Sobre MInDS: **+32,7 % app y +7,9 % red** frente a K=8; **+53,0 % / +12,1 %** frente a la adaptativa de iid10 **[E]**.

Aritmética previa de las puertas §10, sin resultados nuevos: AR heredaría ≈ 6 901 B de red por audio en iid10 (6 155,6 + 745,1), es decir **0,569 × O6**, con margen frente al límite de 0,80 **[S]**. R8 quedaría en 0,842 × O6, por encima del 0,80: la puerta de bytes es de AR, no de R8, y conviene no presentar R8 como ahorro frente a Opus **[S]**.

## 5. Límites

- Todo es **entrega y contabilidad**: ni una cifra de accuracy, WER o calidad. Los tokens del análisis de máscaras son sintéticos deterministas; la igualdad exacta de bytes es independiente del contenido **[E]**.
- El plazo pertenece al modelo temporal simulado sobre enunciado completo. **No** convierte el pipeline offline en streaming ni acredita tiempo real. El feedback sigue siendo perfecto por supuesto explícito.
- R8 y X8 no protegen los tiers 2 y 3: el `K` al vencer el plazo sigue limitado por sus máscaras, y recuperar tier 1 no implica K=8 **[E]**.
- Los cierres no son infalibles: su pérdida se sortea con la continuación del generador y elimina la protección del último slot **[E]**.
- Las estimaciones de tiempo, disco y trabajos son extrapolaciones lineales de un único run **[S]**. El coste monetario no es estimable con los artefactos locales: no consta tipo de instancia ni tarifa.
- El estado real de la VM **no** se ha comprobado (prohibido por el encargo). Un informe histórico no acredita su estado actual.
- Tres semillas y 70 intenciones: el diseño hereda los límites de 2B-Lite; esta fase es un estudio derivado de desarrollo, no una confirmación independiente.
- La incertidumbre principal (bootstrap por audio) es L2 y no está incluida aquí; las puertas de §10 usan las medias exactas, no intervalos.

## 6. Siguiente decisión

El bloque local está completo y congelado: **PREPARED**. La decisión pendiente es del encargo, no técnica:

1. **Autorizar o no el bloque §8.2** (campaña GPU/remota) con presupuesto y política de apagado explícitos. Estimación: **9 400 trabajos nuevos**, ≈45 min de ASR, ≈5 min de decodificación, ≈70–85 min de VM, ≈3 GB en S3 **[S]** `reuse_table.md`.
2. Si se autoriza, la secuencia es R1 → **R2 (diagnóstico «tier 1 entregado perfectamente») como primera puerta** → R3 según la regla operativa ya congelada en `protocol.json → r3_operational_rule` (cinco puntos, sin rebajar umbrales) → R4/R5 smokes → R6–R8.
3. Antes de apoyar cualquier puerta en significación histórica hace falta el addendum de **L2** (bootstrap por audio), que corre en paralelo.
4. Nada de este bloque autoriza publicar, hacer commit/push ni modificar la web.

Expectativa preregistrada, para que no se reinterprete después: la repetición diferida elimina casi todos los huecos aislados (IID) pero solo la mitad de los de ráfaga (Gilbert), y el control uniforme entrega ≈4 veces menos tier 1 al mismo tráfico. Si la accuracy no mejora en consecuencia, el cuello de botella no es la pérdida del tier 1 y así debe documentarse.
