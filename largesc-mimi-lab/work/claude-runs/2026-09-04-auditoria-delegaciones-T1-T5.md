# Acta de auditoría · tareas delegadas T1–T5 (planes VoiceExp v1.2)

> **Nota de supersesión (4-sep-2026, cierre):** esta acta conserva la fotografía
> pre-campaña de las tareas T1–T5. Sus estados `PREPARED`, estimaciones de coste,
> cifras de la primera sonda de cobertura y decisiones pendientes son evidencia
> histórica, no el estado vigente. La campaña GPU y la recuperación de estímulos
> se cerraron en `phase2c-tier1-protection.md`; la corrección estadística se cerró
> en `docs/PHASE2H0_CI_CALIBRATION.md`. Estado actual: 2C COMPLETE, R seleccionada
> para 2H-1, coste medido +34,7 % app/+8,4 % red, intervalo 2H-0 con cobertura
> 0,947/0,953 y VM apagada a las 18:46 UTC.

- Fecha: 2026-09-04. Auditor: sesión principal (Claude). Ejecutores: T1, T3, T5 con Opus; T2, T4 con Sonnet.
- Planes de referencia: `Documents/Codex/2026-09-03/realtime-voice-chat/outputs/planes-voiceexp/0[0-4]_*.md` (v1.2).
- Convención: **[E]** comprobado por ejecución en esta auditoría; **[S]** lectura o recomendación.

## 1. Comprobaciones transversales [E]

| Comprobación | Resultado |
|---|---|
| Suite completa `tests/` + `tools/` | 559 tests en verde (194 previos + 365 nuevos) |
| Archivos preexistentes | `phase1.py`, `phase2.py`, `phase2b.py`, `phase2b-evaluate.py`, `phase2b-plan.py`, `test_phase2b.py` idénticos byte a byte a las instantáneas `code/` de los runs cerrados |
| Runs cerrados | `sha256sum -c`: 2B-Lite 162/162, 2B-0 219/219, addendum 2A 9/9 |
| Excepción a «solo archivos nuevos» | T4 añadió la entrada `humanstudy-2h0` al `launch.json` de la raíz de VoiceExp (aditiva, inocua) |
| Infraestructura | Ninguna tarea tocó VM, AWS ni S3; la VM sigue apagada desde 2026-09-02 22:44 UTC |

## 2. Veredicto por tarea

### T1 · Fase 2C bloque local (`work/phase2c-prep/`, `src/largesc_mimi_lab/phase2c.py`) — APROBADO, PREPARED
- 18/18 puertas en `verification.json` [E].
- Escenarios construidos a mano sobre `phase2c.receive` [E]: pérdida aislada de tier 1 recuperada en el slot siguiente con desbloqueo a K=8; tier 1 + tier 2 perdidos → K=2; tier 1 + tier 3 → K=4; ráfaga de dos slots → hueco en el primero, recuperado el segundo; cierre recupera el último slot y su pérdida deja hueco; XOR con dos incógnitas no recupera y con plazo de un slot sí recupera una pérdida aislada; el control uniforme no recupera tier 1 cuando la unidad transportada es de otro tier; R8/U8/X8 con bytes, tamaños y calendario idénticos.
- Análisis de máscaras (10 400 simulaciones, igualdad exacta de bytes) [E]: recuperación antes del plazo R8 95,5 / 90,2 / 49,4 / 51,1 % (iid05 / iid10 / ge05 / ge10); U8 22,3 / 22,0 / 10,8 / 13,0 %; X8 ≈ R8 con 4–24 % de recuperaciones tardías a 320 ms y 10–49 % a 160 ms. Huecos residuales del brazo K=8: iid10 10,0 % → 1,0 %; ge10 9,5 % → 4,7 %. Opus-FEC esperado: 11,2–11,8 % de los ms perdidos en IID, 6,1–6,3 % en Gilbert.
- Coste real de la protección: bloque de 12 B por portador + cierre de 16 B → **+32,7 % app / +7,9 % red** sobre K=8 en MInDS. Corrige la estimación de 2B-Lite (≈ +17 % / +4 %, que solo contaba el payload). Consecuencia: la puerta «≥ 20 % menos bytes de red que O6» solo la puede cumplir AR (≈ 0,569 × O6), no R8 (≈ 0,842 × O6). Bajo Gilbert la puerta de 0,881 en ge10 es poco plausible por construcción; queda congelada igualmente.
- Siguiente paso: §8.2 (campaña GPU) pendiente de autorización; ≈ 9 400 trabajos nuevos, ≈ 45 min de ASR, 70–85 min de VM.

### T2 · Addendum estadístico de 2B-Lite (`work/phase2-results/phase2b-lite-20260902T2150Z-addendum/`, `work/claude-runs/phase2b-lite-statistical-addendum.md`) — APROBADO, COMPLETE
- Puntos estimados idénticos a §3.1 del informe original [E]. Bootstrap por audio (70 MInDS / 30 FLEURS, 3 semillas arrastradas, 2 000 réplicas, semilla 20260902).
- Lectura: adaptativa − K4 robusta (+0,095 a +0,124, IC excluye 0 en las 4 condiciones); adaptativa − Opus 6k robustamente negativa en iid10 (−0,148) y ge10 (−0,086); adaptativa − K8 toca el cero en iid10, ge05 y ge10 → inconcluso según la regla del plan. K8 mejor que el parche en onda en WER FLEURS (IC excluye 0 en iid05 y ge10).
- Sustituye el McNemar sobre 210 pares no independientes del informe original (nota de supersesión añadida allí).

### T3 · 2H-0 protocolo, selección y asignación (`work/phase2h0-prep/`) — APROBADO, PREPARED
- 54/54 puertas [E]. Comprobado por separado [E]: 28 MInDS de validación con exactamente 2 por intención + 14 FLEURS de evaluación; reserva 2H-1 disjunta con la misma estructura; 56/56 hashes esperados de K=2/K=4 coinciden con `validation-vm/variants/*/state.json`; 630 ensayos, 15 participantes, ningún oyente repite enunciado, 5 juicios por celda, 42 por condición; la prohibición de leer métricas está implementada como excepción en el lector.
- Bloqueadores declarados y correctos: 56 WAV K=2/K=4 de validación pendientes (solo existen hashes; ventana de VM T6), herramienta integrada, adjudicación humana, revisión institucional del consentimiento.
- Decisión pendiente del usuario: un enunciado seleccionado y tres de la reserva ya aparecieron en la galería pública; fijar una regla ciega de sustitución antes de recoger respuestas.

### T4 · Herramienta de recogida (`tools/humanstudy/`) — APROBADO, PREPARED
- 9 tests [E], incluida la prueba que recorre por HTTP todo lo servido en una sesión de 42 ensayos y falla si aparece condición, `sample_id`, ruta o clave. Servidor de biblioteca estándar, 14 intenciones tomadas de `labels.json` real.
- Supuestos [S] a confirmar al integrar con T3: columna `corpus` en `assignment.csv` (T3 la expone vía clave), `critical_items.csv` opcional.

### T5 · Normalización numérica y análisis 2H-0 (`textnorm.py`, `humanstats.py`, `scripts/phase2h0-analyze.py`) — APROBADO CON CORRECCIÓN OBLIGATORIA
- Normalización dual sólida (302 tests, tabla de decisiones en `docs/TEXTNORM_NUMERICA.md`, huella de reglas publicada). Detectó una entrada que faltaba en el encargo: la condición original de validación está en `run/asr/validation_original.jsonl` (255 filas) [E].
- **Cobertura del intervalo de intención insuficiente.** Con 30 pilotos simulados por escenario, 300 réplicas [E]:

| Escenario (K=2, intención) | Observado | Nominal |
|---|---|---|
| Efecto verdadero +15 pp: el IC cubre la verdad | 25/30 (83 %) | 95 % |
| Efecto nulo: el IC incluye el cero | 26/30 (87 %) | 95 % |
| Efecto +15 pp: el IC excluye el cero (potencia) | 13/30 (43 %) | — |
| WER FLEURS: cobertura con efecto / con nulo | 29/30 / 28/30 | 95 % |

  Los tests del módulo exigen solo «≥ 6 de 8» y «≥ 7 de 10», por lo que pasan aunque el intervalo sea anticonservador. Con la regla del plan (INCONCLUSIVE si el IC incluye cero) la tasa de confirmaciones falsas sería ≈ 13 %, no 5 %. **Antes de congelar `protocol.json` de 2H-0 hay que calibrar el estimador** (BCa, bootstrap por enunciado corregido u otra variante) con 300–500 pilotos simulados hasta cobertura 93–95 %, y subir los umbrales de los tests a ese nivel. El WER no requiere cambio. La potencia del 43 % confirma que el piloto es exploratorio y debe declararse así.

## 3. Lecciones de delegación [S]
- Opus resolvió sin ayuda las tareas con semántica sutil (contenedor v3, selección ciega, análisis) y detectó omisiones del encargo. Sonnet cumplió con las tareas acotadas (addendum estadístico, herramienta web) sin incidentes.
- El contrato de esquema escrito en los tres prompts paralelos evitó colisiones; la única fricción es la columna `corpus`.
- Riesgo detectado: tests con umbrales permisivos que hacen pasar una propiedad estadística deficiente. Exigir en futuros encargos que la cobertura se estime con ≥ 200 pilotos y que el umbral del test sea ≥ 0,93.

## 4. Decisiones pendientes del usuario
1. Autorizar la campaña GPU de 2C (§8.2), idealmente en la misma ventana de VM que la recuperación de los 56 WAV de validación (T6).
2. Encargar la calibración del intervalo de 2H-0 (T5) antes de congelar el protocolo.
3. Fijar la regla ciega de sustitución para enunciados expuestos en la galería.

## 5. Cierre de la corrección de T5 (4-sep-2026, tarde) [E]

Calibración delegada (Opus, `scripts/phase2h0-calibrate-ci.py`, `docs/PHASE2H0_CI_CALIBRATION.md`): el estimador no estaba sesgado y la varianza era correcta; el defecto era de contabilidad en la réplica (un enunciado sorteado *k* veces entraba una vez en las medias humanas y *k* veces en el receptor). Nuevo intervalo principal `percentil_cruzado_multiplicidad`: cobertura 0,947 / 0,953 (300 pilotos por escenario; 600 agregados 0,947 / 0,960), anchura ≈ 0,38, potencia ≈ 0,31 ante +15 pp. El percentil anterior queda como secundario; métricas puntuales y regla INCONCLUSIVE sin cambios. Tests lentos (100 pilotos, 2 000 réplicas) exigen ≥ 0,93 y se activan con `VOICEEXP_SLOW_TESTS=1`. Comprobación independiente del auditor con 24 pilotos nuevos por escenario (semillas 201–224): 24/24 con efecto y 23/24 con nulo. La advertencia de potencia se mantiene: con 28 MInDS el piloto es exploratorio y lo más probable es INCONCLUSIVE aunque el efecto exista.
