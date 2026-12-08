# Fase 2C · Protección desigual del tier 1 de MIMI bajo pérdidas (UEP mínima)

- Fecha: 2026-09-04 (bloque local delegado, 4-sep mañana; campaña GPU 17:36–18:46 UTC; evaluación local hasta 18:55 UTC)
- Run id: `phase2c-20260904T1735Z` · Protocolo congelado antes de generar audio: `work/phase2c-prep/protocol.json` (sha `3eeff928…`) · Plan: `02_PLAN_2C_PROTECCION.md` v1.2
- Artefactos: `work/phase2-results/phase2c-20260904T1735Z/` (README, `run/` sin WAV, `eval/`, `verification/`, `r3_decision.json`, `code/`, `SHA256SUMS`). WAV (8 400 + 1 200 + 54) en S3 `listen/phase2c-20260904T1735Z/…-wavs.tgz` (3,18 GB, sha `c4db252c…`).
- Código: `src/largesc_mimi_lab/phase2c.py` (T1), `scripts/phase2c-generate.py` (VM), `phase2c-evaluate.py`, `phase2c-verify-run.py`, `phase2c-mask-analysis.py` (T1). Solo datos públicos (MInDS-14 / FLEURS de Fase 1). Política 2A intacta (sha `a67abb6b…`).
- Convención: **[E]** evidencia en archivo del run; **[S]** inferencia.

## 1. Estado: COMPLETE · veredicto

| Puerta (congelada en el protocolo) | Resultado |
|---|---|
| Identidades mecánicas | Canal limpio con esquemas protegidos = `mimi_k8` de Fase 1 bit a bit (100/100); F8 y A0 vía receptor v3 = WAV de 2B-Lite (3 600/3 600); AR-K8 = R8 y AX-K8 = X8 (1 200/1 200); igualdad exacta de bytes y calendario R8/U8/X8 (100 audios) **[E]** |
| R2/R3 · diagnóstico «tier 1 perfecto» | 0,924 (iid10) y 0,938 (ge10) ≥ objetivos 0,845 / 0,881 → lectura 2, campaña completa **[E]** `r3_decision.json`, aplicado antes de generar la matriz |
| Valor específico de UEP (R8 − U8, mismos bytes y plazo) | iid10 **+7,1 pp** [+2,9, +11,4] favorable; ge10 +1,4 pp [−1,9, +4,8] **inconcluso**; iid05 +3,8 [+1,4, +6,7]; ge05 +1,9 [−0,5, +4,8]. En WER FLEURS R8 mejor que U8 en las 4 condiciones con IC que excluye 0 **[E]** |
| Puertas de ingeniería (AR) | Recupera el 77 % (iid10) y el **50 %** (ge10, justo en el umbral) de la brecha A0→O6; 0,54 × los bytes de red de Opus 6k (umbral 0,80); espera ≤ 320 ms por construcción; en 5 % mejora a A0 (+7,1 y +3,3 pp) → **todas cumplidas** **[E]** `eval/gates.json` |
| Selección para 2H-1 | **R (repetición diferida)**, «selección sobre desarrollo». XOR no la sustituye: +0,5 pp o menos, muy por debajo de los 2 pp exigidos, y necesita 320 ms de plazo |
| Opus-FEC (sensibilidad) | Smoke R5: a 6 kbit/s CBR libopus no emite LBRR (salida con `decode_fec` idéntica al PLC, mismos bytes) → «sin FEC utilizable en estas condiciones»; brazo no generado, como prevé el plan |
| Verificador | 13/13 puertas (hashes, identidades, cobertura 8 400/8 400 y 1 200/1 200, determinismo ASR 8/8, política intacta) |

**Lectura:** proteger solo las capas 1-2 con una copia diferida de 6 bytes por slot elimina la mayor parte del daño de las pérdidas en MIMI: a 10 % IID, K=8 pasa de 0,814 a 0,910 y la adaptativa de 0,771 a 0,886, quedando a 1–4 pp de Opus 6k con la mitad de bytes de red. La misma redundancia repartida uniformemente entre todas las capas recupera muy poco (U8 0,838), lo que demuestra que el valor está en *qué* se protege y no en *cuánto*. Bajo ráfagas Gilbert la repetición diferida no alcanza el primer slot de cada ráfaga, la ganancia se reduce a la mitad y la puerta UEP queda inconclusa: es el límite de esta variante y el punto de partida de cualquier extensión.

## 2. Diseño ejecutado (resumen del protocolo)

- Corpus y máscaras: las 12 realizaciones de 2B-Lite (100 audios, iid05/iid10/ge05/ge10 × 3 semillas, `masks.jsonl` sha `48e1c066…`). Cierre: continuación determinista del mismo generador a n_slots+1 (prefijo verificado 1 300/1 300).
- Contenedor `MIMI-LAYERED-v3`: slot 160 ms; bloque de redundancia de 12 B (6 B de cabecera con esquema, `ref_slot`, `unit_id`, longitud, CRC-8 + 6 B de datos) dentro del portador del tier 1; paquete de cierre de 16 B; cabecera de sesión 29 B. Esquemas: `repeat` (copia del tier 1 de t−1), `xor` (paridad de t−1 y t−2), `uniform` (una unidad de 6 B de t−1 elegida por ciclo determinista entre las 4 unidades del slot; misma talla, mismo calendario). Receptor causal con búfer, desbloqueo de tiers superiores al recuperar el tier 1, plazo 320 ms (recuperación tardía registrada y no usada).
- Brazos: F8, R8, U8, X8 (K=8 fijo), T1P (diagnóstico, tier 1 nunca perdido), A0 (adaptativa histórica), AR y AX (política 2A congelada decidiendo con su propia confianza sobre las etapas protegidas), O6 (Opus 6k histórico). Decodificación por mezcla de latentes con ocultación repetir-último-latente, ASR a 1 repetición (spot 8 × 3 idéntico).
- Contabilidad: `application_bytes` (v3) y `wire_bytes` (+40 B por paquete y feedback). F8 recontado con v3 difiere de 2B-Lite en los 3 B de la cabecera de sesión.

## 3. Resultados (MInDS n = 70 × 3 semillas; FLEURS n = 30 × 3)

### 3.1 Bloque A · K=8 fijo, mismo contenido, mismas máscaras

| Cond. | Brazo | Accuracy (por semilla) | WER FLEURS | Slots hueco tras protección / audio | Bytes app / wire por audio | bit/s wire agregado |
|---|---|---|---|---|---|---|
| iid05 | F8 | 0,924 (0,900 / 0,929 / 0,943) | 0,122 | ≈ 2,9 | 2 034 / 8 925 | 7 827 |
| iid05 | **R8** | **0,967** (0,957 / 0,971 / 0,971) | **0,071** | 0,13 | 2 739 / 9 671 | 8 478 |
| iid05 | U8 | 0,929 (0,914 / 0,929 / 0,943) | 0,105 | 2,26 | 2 739 / 9 671 | 8 478 |
| iid05 | X8 | 0,967 | 0,071 | 0,14 | 2 739 / 9 671 | 8 478 |
| iid05 | T1P (diag.) | 0,962 | 0,068 | 0 | — | — |
| iid05 | O6 | 0,938 (0,929 / 0,929 / 0,957) | 0,080 | — | 6 844 / 11 420 | 10 018 |
| iid10 | F8 | 0,814 (0,757 / 0,843 / 0,843) | 0,234 | ≈ 5,9 | 2 034 / 8 925 | 7 827 |
| iid10 | **R8** | **0,910** (0,886 / 0,914 / 0,929) | **0,090** | 0,60 | 2 739 / 9 671 | 8 478 |
| iid10 | U8 | 0,838 (0,800 / 0,857 / 0,857) | 0,182 | 4,75 | 2 739 / 9 671 | 8 478 |
| iid10 | X8 | 0,914 (0,886 / 0,914 / 0,943) | 0,089 | 0,66 | 2 739 / 9 671 | 8 478 |
| iid10 | T1P (diag.) | 0,924 | 0,077 | 0 | — | — |
| iid10 | O6 | 0,919 (0,871 / 0,957 / 0,929) | 0,115 | — | 6 844 / 11 420 | 10 018 |
| ge05 | F8 | 0,914 (0,929 / 0,871 / 0,943) | 0,120 | ≈ 2,9 | 2 034 / 8 925 | 7 827 |
| ge05 | **R8** | **0,938** (0,943 / 0,914 / 0,957) | 0,109 | 1,56 | 2 739 / 9 671 | 8 478 |
| ge05 | U8 | 0,919 (0,943 / 0,857 / 0,957) | 0,128 | 2,75 | 2 739 / 9 671 | 8 478 |
| ge05 | X8 | 0,938 | 0,110 | 1,61 | 2 739 / 9 671 | 8 478 |
| ge05 | T1P (diag.) | 0,957 | 0,066 | 0 | — | — |
| ge05 | O6 | 0,948 (0,943 / 0,943 / 0,957) | 0,097 | — | 6 844 / 11 420 | 10 018 |
| ge10 | F8 | 0,871 (0,886 / 0,843 / 0,886) | 0,197 | ≈ 5,7 | 2 034 / 8 925 | 7 827 |
| ge10 | **R8** | **0,905** (0,900 / 0,900 / 0,914) | 0,154 | 2,84 | 2 739 / 9 671 | 8 478 |
| ge10 | U8 | 0,890 (0,900 / 0,871 / 0,900) | 0,270 | 5,06 | 2 739 / 9 671 | 8 478 |
| ge10 | X8 | 0,910 (0,900 / 0,914 / 0,914) | 0,156 | 2,96 | 2 739 / 9 671 | 8 478 |
| ge10 | T1P (diag.) | 0,938 | 0,077 | 0 | — | — |
| ge10 | O6 | 0,924 (0,929 / 0,914 / 0,929) | 0,167 | — | 6 844 / 11 420 | 10 018 |

**[E]** `eval/by_condition_arm.csv`. Bytes por audio: medias sobre MInDS. La protección cuesta +34,7 % de bytes de aplicación y +8,4 % de red sobre F8 (12 B por slot + cierre de 16 B + un paquete de red adicional).

### 3.2 Contrastes pareados (bootstrap por audio, 3 semillas arrastradas, 2 000 réplicas)

| Cond. | R8 − U8 (intención) | R8 − F8 (intención) | R8 − U8 (WER FLEURS) | R8 − O6 (intención) | X8 − R8 |
|---|---|---|---|---|---|
| iid05 | +0,038 [+0,014, +0,067] | +0,043 [+0,010, +0,081] | −0,034 [−0,048, −0,020] | +0,029 [−0,019, +0,081] | 0,000 |
| iid10 | **+0,071 [+0,029, +0,114]** | +0,095 [+0,052, +0,143] | −0,092 [−0,120, −0,067] | −0,010 [−0,071, +0,057] | +0,005 [0, +0,014] |
| ge05 | +0,019 [−0,005, +0,048] | +0,024 [0,000, +0,052] | −0,019 [−0,028, −0,011] | −0,010 [−0,057, +0,048] | 0,000 |
| ge10 | +0,014 [−0,019, +0,048] | +0,033 [0,000, +0,071] | −0,116 [−0,273, −0,030] | −0,019 [−0,076, +0,038] | +0,005 [0, +0,014] |

R8 frente a Opus 6k: diferencia de intención dentro del ruido en las cuatro condiciones (IC incluyen 0) con 0,85 × los bytes de red; en WER FLEURS R8 es mejor en iid10 (−0,026 [−0,047, −0,004]) e indistinguible en el resto. **[E]** `eval/contrasts.json`

### 3.3 Bloque B · política adaptativa protegida

| Cond. | A0 | **AR** | AX | AR − A0 [IC 95 %] | AR − O6 [IC 95 %] | K medio A0 → AR | Bytes wire AR / O6 | Fracción de brecha recuperada |
|---|---|---|---|---|---|---|---|---|
| iid05 | 0,890 | **0,962** | 0,962 | +0,071 [+0,029, +0,119] | +0,024 [−0,019, +0,071] | 4,41 → 4,12 | 0,53 | 1,50 (supera a O6) |
| iid10 | 0,771 | **0,886** | 0,890 | **+0,114 [+0,057, +0,176]** | −0,033 [−0,100, +0,033] | 4,90 → 4,28 | 0,54 | **0,77** |
| ge05 | 0,895 | **0,929** | 0,924 | +0,033 [+0,005, +0,067] | −0,019 [−0,067, +0,034] | 4,35 → 4,33 | 0,54 | 0,64 |
| ge10 | 0,838 | **0,881** | 0,886 | +0,043 [+0,005, +0,091] | −0,043 [−0,105, +0,019] | 4,72 → 4,34 | 0,55 | **0,50** |

Con el tier 1 protegido la política pide menos capas (K medio baja de 4,4–4,9 a 4,1–4,3 y las rondas de 2,1 a 1,9) y acierta más: la confianza del receptor deja de caer por los huecos. AR queda a 2–4 pp de Opus 6k con 0,53–0,55 × sus bytes de red; ninguna de esas diferencias tiene IC que excluya cero. **[E]** `eval/gates.json`, `eval/contrasts.json`

### 3.4 Diagnóstico y límites del mecanismo

- «Tier 1 perfecto» recupera 0,924 / 0,938 en iid10 / ge10 frente a 0,814 / 0,871 de F8: la pérdida del tier 1 explica la mayor parte del daño; el resto (tiers 2-3 perdidos, ~1–2 pp) es el residuo con protección perfecta. **[E]**
- Repetición diferida: en IID recupera el 90–95 % de los slots base perdidos y deja 0,1–0,6 huecos por audio (R8 ≈ T1P). En Gilbert recupera ≈ 50 % (el primer slot de cada ráfaga no tiene copia) y deja 1,6–2,8 huecos por audio; ahí R8 queda 2–3 pp por debajo de T1P y la puerta UEP es inconclusa. **[E]** `mask-analysis`, `eval/`
- XOR de t−1 y t−2 no añade nada sobre la repetición con este patrón de pérdidas (mismas ráfagas no recuperables) y exige el plazo de 320 ms; con 160 ms perdería el 10–49 % de sus recuperaciones (análisis de máscaras de T1). R8 recupera siempre en 160 ms, así que la sensibilidad de plazo no cambia sus resultados.
- Coste: +705 B de aplicación por audio MInDS (+34,7 % sobre K=8; +53 % sobre la adaptativa sin protección), +40 B de red (un paquete de cierre). La estimación previa de 2B-Lite (+17 %/+4 %) solo contaba el payload y queda corregida (ya lo señaló el bloque local).

## 4. Límites y lecturas prohibidas

- 70 intenciones, 3 semillas: las diferencias de 1–2 pp (X8 vs R8, ge05/ge10 R8 vs U8) no son concluyentes. La fracción recuperada en ge10 es exactamente 0,50 (por semilla +7,1 / +2,9 / +2,9 pp): cumple la puerta en el límite y debe leerse como tal.
- Comparación con Opus: O6 usa 1,85 × los bytes de red de AR y 1,18 × los de R8; no es una comparación a igual presupuesto. Opus con FEC en banda no es aplicable a 6 kbit/s con este paqueteado; un Opus a mayor tasa quedaría fuera del presupuesto MIMI («sin punto factible» para AR).
- Feedback perfecto, plazo simulado sobre enunciado completo, sin streaming ni tiempo real. Sin corpus privado bajo pérdidas. Estudio derivado de desarrollo sobre los 70 audios ya analizados, no confirmación independiente.
- El receptor automático no es comprensión humana: la validación humana de R frente a A0 y O6 corresponde a 2H-1.

## 5. Operativa

VM `i-0d42b6d90be4caf04` encendida 17:36–18:46 UTC (arranque tras un `InsufficientInstanceCapacity` a las 17:35), dos ventanas por la tarea de apagado de las 19:00: ventana 1 (T6 recuperación de 170 WAV de validación para 2H-0, smoke R4/R5, diagnóstico R2 con 1 200 ASR), decisión R3 local, ventana 2 (8 400 WAV nuevos en 346 s, ASR ≈ 45 min, empaquetado a S3). Apagada por mí a las 18:46 UTC con todo archivado. Directorio remoto conservado (4,3 GB, públicos).

## 6. Siguiente paso

R (repetición diferida del tier 1) queda seleccionada para 2H-1 como variante protegida. La calibración del intervalo del análisis 2H-0 quedó completada posteriormente (`docs/PHASE2H0_CI_CALIBRATION.md`; cobertura 0,947/0,953 y potencia ≈31 %). Antes de la recogida humana faltan la adjudicación de referencias, la revisión institucional del consentimiento y el reclutamiento. Como trabajo futuro del mecanismo: una copia con retardo de dos slots o paridad entrelazada para cubrir el primer slot de las ráfagas, comparada de nuevo con protección uniforme al mismo tráfico.
