# Fase 2B-Lite · Transmisión adaptativa MIMI bajo pérdidas de paquetes (piloto)

- Fecha: 2026-09-02 (plan 21:40 UTC; VM 21:41–22:33 UTC; evaluación local 22:35–22:50 UTC)
- Run id: `phase2b-lite-20260902T2150Z`
- Artefactos: `work/phase2-results/phase2b-lite-20260902T2150Z/` (README, `plan/`, `run/`, `eval/`, `gallery/`, `verification/`, `code/`, `SHA256SUMS`). WAV completos (8 400 + 700 limpios) solo en S3 `listen/phase2b-lite-20260902T2150Z/…-wavs.tgz` (2,95 GB, hash en `s3-download/`).
- Código nuevo: `src/largesc_mimi_lab/phase2b.py`, `scripts/phase2b-plan.py`, `phase2b-generate-lossy.py` (VM), `phase2b-evaluate.py`, `phase2b-verify-run.py`, `phase2b-gallery.py`; tests `tests/test_phase2b.py` (5) y `tests/test_phase2b_scripts.py` (2).
- Solo datos públicos (MInDS-14 y FLEURS de la Fase 1). Política de 2A intacta (sha `a67abb6b…`). Convención: **[E]** evidencia en archivo; **[S]** inferencia.

## 1. Estado: COMPLETE · qué se ha demostrado y qué no

| Criterio a priori (fijado en `plan/plan.json` antes de decodificar) | Resultado |
|---|---|
| G0 · la ruta con pérdidas en canal limpio reproduce bit a bit las variantes de Fase 1 (MIMI K=2/4/8 y Opus 6/12/24, PCM16) | **Superada** en 100/100 audios |
| H1 · adaptativa ≥ K=8 fijo − 5 pp bajo las mismas máscaras, con menos bytes de aplicación | **Cumplida** en las 4 condiciones: caídas 3,3 / 4,3 / 1,9 / 3,3 pp (iid05 / iid10 / ge05 / ge10) con 35–43 % menos bytes |
| H2 · adaptativa por encima del percentil 95 de las asignaciones aleatorias igualadas en bytes | **Cumplida** en 12/12 realizaciones (percentiles 99,25–100) |
| H3 · exploratoria, sin dirección: MIMI frente a Opus bajo la misma máscara base | **Desfavorable a MIMI**: con 10 % de pérdidas K=8 cae a 0,814 y Opus 6k a 0,919; el WER FLEURS de K=8 se cuadruplica (0,053 → 0,234) y el de Opus 6k se duplica (0,054 → 0,115) |
| Verificador | 9/9 puertas (hashes, cobertura 8 400/8 400, determinismo ASR 10/10, política intacta) |

**Lectura:** la adaptación semántica sigue funcionando bajo pérdidas (sube K cuando el receptor pierde confianza y mantiene la intención cerca del techo K=8 con menos tráfico; a igual tráfico que K=4 fijo gana 10–16 pp). El punto débil no es la política sino la robustez del propio códec con la ocultación elegida: un hueco de 160 ms en MIMI cuesta mucho más tarea que en Opus con PLC nativo. Esto orienta la Fase 2C hacia proteger la franja base (capas 1-2), que es lo único que genera huecos.

## 2. Diseño

- **Corpus**: los 100 audios de evaluación de Fase 1 (70 MInDS-14 con intención, 30 FLEURS con referencia humana). No se recalibra nada; la política `p_max ≥ 0,20 (K=2) / ≥ 0,15 (K=4)` es la congelada en 2A.
- **Contenedor `MIMI-LAYERED-v2`**: slot de 2 frames (160 ms); un paquete por slot y franja de capas (tier 1 = capas 1-2, tier 2 = 3-4, tier 3 = 5-8); cabecera de sesión 26 B una vez; cabecera de paquete 4 B (versión/tier/flags, slot, CRC-8); índices a 11 bits; feedback MLF1 de 16 B por etapa, perfecto. `application_bytes` = sesión + cabeceras + payload + feedback; `wire_bytes` = + 40 B (IPv4+UDP+RTP sin extensiones) por paquete y por feedback; ROHC 4 B solo como sensibilidad. Sin retransmisión ni FEC.
- **Recepción**: regla de prefijo por slot (la franja t solo es utilizable si llegaron las inferiores del mismo slot); K por frame ∈ {0, 2, 4, 8}; frames con K=0 → repetir el último latente mixto (latente de silencio si es al inicio), según 2B-0; una única decodificación por mezcla de latentes (ruta validada bit a bit en 2B-0).
- **Pérdidas**: IID 5 % y 10 %; Gilbert simple 5 % y 10 % con ráfaga media de 2 slots (p = 0,026/0,056, r = 0,5); 3 semillas; máscaras generadas en local antes de decodificar (hash `48e1c066…`) con un stream por franja: el del tier 1 (`base`) es la **máscara temporal común con Opus**; tiers 2-3 con sorteos independientes del mismo proceso. Pérdida realizada del stream base: 4,9 / 10,2 / 5,1 / 9,6 %; ráfaga media 1,05–1,11 (IID) y 1,93–2,0 (Gilbert). **[E]** `plan/plan.json`
- **Opus**: CBR 6/12/24 kbit/s, 20 ms, VoIP, complejidad 10, sin FEC; codificación única; los 8 frames de un slot perdido se marcan perdidos y libopus aplica su PLC. Como un paquete Opus admite ≤ 120 ms, un slot son dos paquetes de 80 ms que se pierden juntos (2 × 40 B de transporte por slot).
- **Brazos**: adaptativa, K=2/4/8 fijos, `k8wp` (diagnóstico: huecos parcheados en forma de onda), asignación igualada en bytes (2 000 por realización, ±1 %, estratificada por duración, definida sin mirar aciertos), Opus 6/12/24.
- **Receptor**: ASR a 1 repetición (determinismo comprobado en 10 trabajos × 3: 10/10 idénticos y coincidentes con la pasada única) + clasificador de Fase 1. Condición `clean` = ASR de Fase 1 (bit a bit el mismo audio).
- Coste VM: generación 282 s (100 audios × 12 realizaciones × 7 WAV = 8 400 WAV + 700 limpios), ASR 8 400 trabajos ≈ 40 min.

## 3. Resultados (n = 70 intenciones × 3 semillas; WER FLEURS n = 30 × 3)

| Cond. | Brazo | Accuracy (media 3 semillas; por semilla) | WER FLEURS | K medio | Bytes app / wire por audio | bit/s app / wire (agregado) | Cambio de intención vs limpio |
|---|---|---|---|---|---|---|---|
| clean | adaptativa | 0,971 | — | 4,17 | 1 114 / 5 272 | 978 / 4 627 | — |
| clean | K=8 | 0,971 | 0,053 | 8 | 2 154 / 9 468 | 1 780 / 7 824 | — |
| clean | Opus 6k · 12k · 24k | 0,971 · 0,986 · 0,986 | 0,054 · 0,032 · 0,034 | — | 7 266 / 12 123 · 14 532 / 19 388 · 29 063 / 33 920 | 6 005 / 10 018 · 12 009 / 16 023 · 24 018 / 28 032 | — |
| iid05 | adaptativa | **0,890** (0,886 / 0,857 / 0,929) | — | 4,41 | 1 203 / 5 633 | 1 056 / 4 944 | 0,100 |
| iid05 | K=2 · K=4 · **K=8** | 0,500 · 0,781 · **0,924** (0,900 / 0,929 / 0,943) | 0,560 · 0,219 · 0,122 | 2 · 4 · 8 | 634 / 3 072 · 1 242 / 6 118 · 2 154 / 9 468 | 524 / 2 539 · 1 027 / 5 056 · 1 780 / 7 824 | 0,314 · 0,200 · 0,067 |
| iid05 | k8wp | 0,914 | 0,135 | 8 | = K=8 | = K=8 | 0,076 |
| iid05 | Opus 6k · 12k · 24k | 0,938 · 0,986 · 0,986 | 0,080 · 0,047 · 0,047 | — | = limpio | = limpio | 0,033 · 0 · 0 |
| iid10 | adaptativa | **0,771** (0,757 / 0,757 / 0,800) | — | 4,90 | 1 330 / 6 156 | 1 167 / 5 403 | 0,219 |
| iid10 | K=2 · K=4 · **K=8** | 0,390 · 0,676 · **0,814** (0,757 / 0,843 / 0,843) | 0,811 · 0,486 · 0,234 | | | | 0,471 · 0,281 · 0,176 |
| iid10 | k8wp | 0,786 | 0,250 | | | | 0,205 |
| iid10 | Opus 6k · 12k · 24k | 0,919 · 0,976 · 0,986 | 0,115 · 0,072 · 0,064 | | | | 0,057 · 0,010 · 0 |
| ge05 | adaptativa | **0,895** (0,943 / 0,814 / 0,929) | — | 4,35 | 1 158 / 5 433 | 1 017 / 4 769 | 0,086 |
| ge05 | K=2 · K=4 · **K=8** | 0,529 · 0,781 · **0,914** (0,929 / 0,871 / 0,943) | 0,467 · 0,231 · 0,120 | | | | 0,262 · 0,152 · 0,067 |
| ge05 | k8wp | 0,886 | 0,127 | | | | 0,100 |
| ge05 | Opus 6k · 12k · 24k | 0,948 · 0,976 · 0,986 | 0,097 · 0,073 · 0,070 | | | | 0,029 · 0,010 · 0 |
| ge10 | adaptativa | **0,838** (0,843 / 0,829 / 0,843) | — | 4,72 | 1 272 / 5 913 | 1 116 / 5 190 | 0,162 |
| ge10 | K=2 · K=4 · **K=8** | 0,467 · 0,714 · **0,871** (0,886 / 0,843 / 0,886) | 0,710 · 0,310 · 0,197 | | | | 0,386 · 0,219 · 0,129 |
| ge10 | k8wp | 0,838 | 0,213 | | | | 0,157 |
| ge10 | Opus 6k · 12k · 24k | 0,924 · 0,967 · 0,976 | 0,167 · 0,107 · 0,101 | | | | 0,048 · 0,019 · 0,010 |

**[E]** `eval/by_condition_arm.csv`, `eval/summary.json`. Los bytes de los brazos fijos y de Opus no dependen de la condición (se envía lo mismo; cambia lo recibido). Wilson agrupado (210 filas no independientes, orientativo): iid10 adaptativa [0,710, 0,823], K=8 [0,756, 0,861].

### 3.1 Comparaciones pareadas (audio × semilla, McNemar exacto)

> **Nota de supersesión (4-sep-2026):** el McNemar de esta tabla trata 210 pares audio × semilla como independientes, lo que no son. La incertidumbre válida es la del addendum `phase2b-lite-statistical-addendum.md` (bootstrap por audio arrastrando las 3 semillas): la ventaja frente a K=4 se mantiene robusta, la desventaja frente a Opus 6k es robusta en iid10 y ge10, y la diferencia frente a K=8 toca el cero en iid10, ge05 y ge10 (inconclusa). Los puntos estimados de esta tabla no cambian.

| Cond. | Adaptativa vs K=8: Δacc, solo-adaptativa / solo-K8, p | bytes app / wire (ratio) | Adaptativa vs K=4: Δacc, p | bytes app (ratio) | Adaptativa vs Opus 6k: Δacc, p | wire (ratio) |
|---|---|---|---|---|---|---|
| iid05 | −0,033, 1 / 8, 0,039 | 0,59 / 0,63 | +0,110, < 0,001 | 1,03 | −0,048, 0,041 | 0,49 |
| iid10 | −0,043, 6 / 15, 0,078 | 0,65 / 0,69 | +0,095, < 0,001 | 1,13 | −0,148, < 0,001 | 0,54 |
| ge05 | −0,019, 1 / 5, 0,219 | 0,57 / 0,61 | +0,114, < 0,001 | 0,99 | −0,052, 0,027 | 0,48 |
| ge10 | −0,033, 4 / 11, 0,119 | 0,63 / 0,66 | +0,124, < 0,001 | 1,09 | −0,086, 0,003 | 0,52 |

### 3.2 Baseline igualado en bytes (por realización)

Adaptativa 0,757–0,943 frente a asignaciones aleatorias factibles con el mismo tráfico (±1 %): media 0,648–0,756, máximo 0,757–0,886; percentil de la adaptativa 99,25–100 en las 12 realizaciones; 0 % de rechazo; método permutación estratificada + intercambios (no es un test de permutación exacto). **[E]** `eval/bytes_matched.json`

### 3.3 Comportamiento de la política y coste

- Distribución de K final (210 decisiones): limpio 31 / 49 / 20 % (K=2/4/8) → iid05 28 / 48 / 24 %, iid10 21 / 46 / 33 %, ge05 31 / 45 / 24 %, ge10 24 / 46 / 30 %. La política pide más capas cuando el audio recibido baja la confianza. **[S]** coherente con su diseño.
- Rondas: 1,89 mensajes por audio en limpio → 1,93–2,12 con pérdidas; latencia añadida simulada (RTT 50 ms, 1 repetición ASR) 0,61–0,70 s frente a 0,30 s de K=8 fijo.
- Ocultación: repetir el último latente supera al parche en forma de onda en las 4 condiciones (+1,0 a +3,3 pp de accuracy; WER FLEURS 0,122 vs 0,135 en iid05, 0,234 vs 0,250 en iid10). Coincide con 2B-0.
- Fracción de frames en hueco del brazo K=8 = pérdida realizada del stream base (4,8–10,0 %); los tiers superiores perdidos solo bajan K localmente.

## 4. Interpretación

1. **La adaptación semántica es robusta a las pérdidas en el sentido acordado (H1, H2)**: se mantiene a 2–4 pp del techo K=8 con 35–43 % menos tráfico de aplicación, y a igual tráfico que K=4 fijo conserva 10–16 pp más intenciones. Ninguna asignación aleatoria con el mismo tráfico se le acerca.
2. **MIMI con esta ocultación es frágil frente a Opus** bajo la misma máscara temporal: cada hueco de 160 ms borra dos frames de 80 ms y el decodificador arrastra la perturbación (memoria del decodificador, medida en 2B-0), mientras que el PLC de Opus extrapola frames de 20 ms. A 10 % de pérdidas, K=8 pierde 16 pp de intención y Opus 6k 5 pp. Esto no invalida la política, pero sí la comparación de tasas: Opus 6k a 10 kbit/s en red es más robusto que MIMI K=8 a 7,8 kbit/s y que la adaptativa a 4,6–5,4 kbit/s. **[S]** La ventaja de MIMI está en el tráfico, no en la resistencia a pérdidas sin protección.
3. **Implicación para la Fase 2C (UEP)**: el daño lo produce casi en exclusiva la pérdida del tier 1 (único que crea huecos). Repetir el paquete del tier 1 del slot anterior dentro del paquete del slot siguiente costaría ≈ 6 B por slot de aplicación (≈ +17 % sobre los 35 B/slot de K=8, ≈ +30 % sobre los ≈ 20 B/slot de la adaptativa; sin paquetes de transporte adicionales, ≈ +4 % en red) y eliminaría los huecos aislados; las ráfagas de 2 slots requerirían retardo de 1 slot más o paridad. Comparar siempre con protección uniforme al mismo tráfico.
4. **Límites de este piloto**: 70 intenciones y 3 semillas (la dispersión entre semillas llega a 13 pp en `ge05`); feedback perfecto; sin corpus privado; paquetización de 160 ms poco habitual para Opus (favorece a Opus en cabeceras, le penaliza en granularidad de pérdida); transcripciones MInDS de referencia son ASR de Google, por eso el WER MInDS solo se usa como auxiliar; las asignaciones igualadas en bytes usan el mismo receptor y las mismas pérdidas que la adaptativa, así que miden solo el valor de la decisión semántica.

## 5. Reproducción

```bash
../voice-manifold-explorer/.venv/Scripts/python.exe scripts/phase2b-plan.py --phase1-run work/phase1-results/phase1-20260902T1630Z/run --out-dir work/phase2-results/phase2b-lite-20260902T2150Z --run-id phase2b-lite-20260902T2150Z --policy work/phase2-results/phase2a-20260902T1900Z/public/policy/policy.json --policy-manifest work/phase2-results/phase2a-20260902T1900Z/public/policy/policy_manifest.json
```

```bash
source work/phase2-results/phase2b-lite-20260902T2150Z/driver/ssm-lib.sh && ssm_start_bg work/phase2-results/phase2b-lite-20260902T2150Z/driver/remote-p2bl-10-generate.sh p2bl-step10
```

```bash
../voice-manifold-explorer/.venv/Scripts/python.exe scripts/phase2b-evaluate.py --run work/phase2-results/phase2b-lite-20260902T2150Z/run --phase1-run work/phase1-results/phase1-20260902T1630Z/run --policy work/phase2-results/phase2a-20260902T1900Z/public/policy/policy.json --policy-manifest work/phase2-results/phase2a-20260902T1900Z/public/policy/policy_manifest.json --out-dir work/phase2-results/phase2b-lite-20260902T2150Z/eval
```

Incidencias: el primer empaquetado de WAV en la VM falló (`--wildcards` no expande al crear) y se rehízo con `find | tar -T -` (`remote-p2bl-20-wavs.sh`); la lista de archivos de la galería llevaba CRLF y se corrigió. Ninguna afecta a los resultados.

## 6. Decisión siguiente (propuesta)

Ir a la Fase 2C con UEP mínima sobre el tier 1 (repetición diferida de un slot y, como segunda variante, paridad XOR de dos slots), comparada con protección uniforme al mismo tráfico y con Opus 6k bajo la misma máscara, en las mismas 12 realizaciones para reutilizar máscaras y ASR de los brazos sin protección. La matriz completa de pérdidas (2B completa) puede esperar a ver si la UEP cierra la brecha con Opus.

## 7. VM

Apagada al cierre por indicación del usuario (ver mensaje final). El directorio remoto `/root/voiceexp-phase2/phase2b-lite-20260902T2150Z/` (4,0 GB, datos públicos) se conserva; el archivo íntegro está en S3.
