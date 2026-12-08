# Fase 2H-0 · Calibración del intervalo de la ventaja humana de intención

Fecha: 2026-09-04. Alcance: `src/largesc_mimi_lab/humanstats.py::bootstrap_crossed`,
`scripts/phase2h0-analyze.py`, `scripts/phase2h0-calibrate-ci.py`, `tests/test_humanstats.py`.
Plan de referencia: `01_PLAN_2H0_PILOTO_HUMANO.md` §8 (bootstrap cruzado por oyente y enunciado, algoritmo y
semilla publicados) y §9 (regla INCONCLUSIVE si el intervalo incluye el cero o es amplio).

Marcas: **[E]** medido en esta calibración; **[S]** inferido.

## 1. Problema

Una auditoría independiente midió, con 30 pilotos simulados (`--simulate --simulate-seed S`, S = 101..130,
`--n-boot 300`), que el IC 95 % bootstrap percentil cruzado del contraste `minds_intent_delta__mimi_k2`
(ventaja humana − receptor, media por audio-condición, receptor una vez por celda, contraste pareado por
enunciado) cubría la verdad en 25/30 con efecto +0,15 e incluía el cero en 26/30 con efecto nulo, con
potencia 13/30. Los tests exigían solo ≥ 6/8 y ≥ 7/10.

## 2. Método de calibración

`scripts/phase2h0-calibrate-ci.py` genera pilotos con **el mismo generador** (`humanstats.simulate_pilot`,
diseño completo 28 MInDS + 14 FLEURS, 15 oyentes en 3 listas, `incident_rate=0`, como el modo `--simulate`
del script de análisis) y **la misma construcción de ensayos** (`humanstats.build_trials`,
`simulated_receiver_rows`). Para cada piloto extrae el diseño del contraste (matriz enunciado × oyente de
aciertos, vector del receptor) y evalúa varios intervalos con un bootstrap vectorizado que reproduce
**exactamente** los sorteos de `bootstrap_crossed` (misma semilla, mismo orden de estratos). La opción
`--verify` comprueba esa igualdad contra el módulo: en las semillas 101 y 102 los cuatro intervalos
coinciden hasta 1e-16 **[E]**.

- Escenarios: `efecto_0.15` (ventaja humana verdadera +0,15 en K=2, 0 en K=4) y `nulo` (0 en ambos).
- 300 pilotos por escenario, semillas de simulación 101..400 (las mismas que la auditoría, prolongadas),
  2000 réplicas por piloto, semilla de bootstrap `20260904 + S`. Error de Monte Carlo de la cobertura con
  300 pilotos: ±0,013.
- Cobertura = fracción de pilotos cuyo IC contiene la verdad; anchura = media de `ci_high − ci_low`;
  potencia = fracción con `ci_low > 0` (criterio `intent_interval_excludes_zero` de la regla §9). En el
  escenario nulo esa misma columna es la tasa de falsos positivos.
- Se informa también la condición K=4 (efecto verdadero 0 en ambos escenarios): un segundo nulo gratuito.

Métodos (todos sobre el mismo estadístico; ninguno cambia las métricas puntuales):

| Método | Descripción |
|---|---|
| `percentil_colapsado` | Vigente antes de la calibración. Percentil cruzado en el que las copias de un enunciado sorteado varias veces se **colapsan** en una sola celda para las medias macro (clave `(sample_id, condición)` en `estimate_all`), mientras el receptor sí conserva la multiplicidad. |
| `percentil` | Percentil cruzado con multiplicidad correcta: cada copia sorteada es una celda propia. |
| `percentil_enunciado` | Percentil remuestreando solo enunciados (oyentes fijos). |
| `basico` | Intervalo *basic* (2·θ̂ − cuantiles) sobre las réplicas cruzadas. |
| `bca` | BCa (Efron) sobre las réplicas cruzadas; aceleración por jackknife de enunciados. |
| `percentil_t` | Bootstrap-t cruzado; error típico por réplica = jackknife de enunciados dentro de la réplica. |
| `normal_t_boot` | θ̂ ± t(n−1) · sd bootstrap cruzada. |
| `jackknife_t` | θ̂ ± t(n−1) · se jackknife por enunciado (sin bootstrap). |

## 3. Resultados (300 pilotos por escenario, 2000 réplicas) [E]

Salida completa: `work/phase2h0-results/ci-calibration-20260904T1200Z/` (`calibration_summary.json`,
`calibration_pilots.json`, `calibration_table.md`). Condición principal K=2:

| Método | Escenario | n pilotos | Cobertura (±EMC) | Anchura media | Potencia / tasa IC>0 |
|---|---|---|---|---|---|
| `percentil_colapsado` (previo) | efecto +0,15 | 300 | 0,937 (±0,014) | 0,367 | 0,360 |
| `percentil_colapsado` (previo) | nulo | 300 | 0,947 (±0,013) | 0,389 | 0,020 |
| **`percentil` (elegido)** | efecto +0,15 | 300 | **0,947** (±0,013) | 0,380 | 0,310 |
| **`percentil` (elegido)** | nulo | 300 | **0,953** (±0,012) | 0,408 | 0,017 |
| `percentil_enunciado` | efecto +0,15 | 300 | 0,917 (±0,016) | 0,346 | 0,387 |
| `percentil_enunciado` | nulo | 300 | 0,930 (±0,015) | 0,358 | 0,030 |
| `basico` | efecto +0,15 | 300 | 0,927 (±0,015) | 0,380 | 0,283 |
| `basico` | nulo | 300 | 0,953 (±0,012) | 0,408 | 0,017 |
| `bca` | efecto +0,15 | 300 | 0,970 (±0,010) | 0,382 | 0,353 |
| `bca` | nulo | 300 | 0,960 (±0,011) | 0,410 | 0,017 |
| `percentil_t` | efecto +0,15 | 300 | 0,973 (±0,009) | 0,395 | 0,350 |
| `percentil_t` | nulo | 300 | 0,963 (±0,011) | 0,413 | 0,017 |
| `normal_t_boot` | efecto +0,15 | 300 | 0,953 (±0,012) | 0,398 | 0,263 |
| `normal_t_boot` | nulo | 300 | 0,963 (±0,011) | 0,428 | 0,010 |
| `jackknife_t` | efecto +0,15 | 300 | 0,920 (±0,016) | 0,370 | 0,307 |
| `jackknife_t` | nulo | 300 | 0,930 (±0,015) | 0,384 | 0,023 |

Condición K=4 (verdad 0 en ambos escenarios):

| Método | efecto +0,15 (K=2): cobertura K=4 | nulo: cobertura K=4 | Anchura media |
|---|---|---|---|
| `percentil_colapsado` (previo) | 0,933 | **0,923** | 0,304 / 0,300 |
| **`percentil` (elegido)** | 0,947 | 0,937 | 0,320 / 0,315 |
| `percentil_enunciado` | 0,910 | 0,897 | 0,277 / 0,273 |
| `basico` | 0,947 | 0,933 | 0,320 / 0,315 |
| `bca` | 0,950 | 0,937 | 0,324 / 0,320 |
| `percentil_t` | 0,933 | 0,927 | 0,332 / 0,326 |
| `normal_t_boot` | 0,950 | 0,943 | 0,335 / 0,330 |
| `jackknife_t` | 0,927 | 0,910 | 0,297 / 0,293 |

Diagnósticos de varianza (K=2, media sobre los 300 pilotos) **[E]**:

| Escenario | sd muestral del estimador | sd bootstrap colapsado | sd bootstrap `percentil` | sd bootstrap solo enunciado | se jackknife | media del estimador |
|---|---|---|---|---|---|---|
| efecto +0,15 | 0,097 | 0,094 | 0,097 | 0,089 | 0,090 | 0,147 (verdad 0,150) |
| nulo | 0,096 | 0,100 | 0,104 | 0,092 | 0,094 | −0,002 (verdad 0) |

## 4. Causa diagnosticada

1. **El estimador no está sesgado** [E]: media 0,147 frente a 0,15 y −0,002/0,002 frente a 0. El sesgo
   queda descartado como causa.
2. **La varianza no está groseramente mal estimada** [E]: la sd bootstrap del método previo (0,094–0,100) es
   casi igual a la sd muestral del estimador (0,097–0,096). No hay inflación ni deflación importante del
   remuestreo cruzado; el remuestreo de oyentes añade una pequeña varianza que compensa el factor (n−1)/n
   del remuestreo de 28 clústeres, y por eso el cruzado alcanza lo que el solo-enunciado (0,917/0,930) y el
   jackknife-t (0,920/0,930) no alcanzan.
3. **Defecto real, pero leve, del método previo** [E]: en cada réplica, `estimate_all` agrupa los ensayos
   por `(sample_id, condición)`, así que un enunciado sorteado *k* veces entra **una** vez en las medias
   macro (humano) pero *k* veces en las del receptor. La réplica no calcula el mismo estadístico que el
   punto: el lado humano se comporta como un submuestreo sin reemplazo de ~63 % de los enunciados a peso
   igual, con menos varianza y con el emparejamiento humano–receptor parcialmente roto. El efecto es
   pequeño en K=2 (0,937/0,947) y algo mayor en K=4 (0,923 en el nulo, con la sd bootstrap 0,077 frente a
   0,079 muestral). Con la multiplicidad correcta la cobertura sube a 0,947/0,953 (K=2) y 0,947/0,937 (K=4).
4. **La magnitud vista por la auditoría era en gran parte ruido de Monte Carlo** [S a partir de E]: con 30
   pilotos el error típico de la cobertura es ±0,04. Bajo la cobertura real del método previo (0,937 en el
   escenario +0,15), observar ≤ 25/30 tiene probabilidad ≈ 0,04; bajo 0,947 en el nulo, ≤ 26/30 tiene
   probabilidad ≈ 0,12. La conclusión de la auditoría ("infracubre") era correcta en dirección pero no en
   magnitud; el defecto de fondo era el punto 3, y los tests (≥ 6/8, ≥ 7/10) no podían detectarlo.
5. **El percentil ingenuo con 28 clústeres** no es el problema dominante aquí: el `basico`, que corrige la
   asimetría en sentido inverso al percentil, cubre peor (0,927) en el escenario con efecto; BCa y
   bootstrap-t sobrecubren (0,96–0,97) sin ganar anchura. La distribución del contraste con 28 enunciados es
   suficientemente simétrica para que el percentil con multiplicidad correcta quede en la banda nominal.

## 5. Decisión

Criterio del encargo: cobertura ≥ 0,93 en ambos escenarios y menor anchura media, sin cambiar la
definición del estadístico publicado.

- Cumplen ≥ 0,93 en K=2 en ambos escenarios: `percentil_colapsado`, `percentil`, `bca`, `percentil_t`,
  `normal_t_boot`. No cumplen: `percentil_enunciado`, `basico`, `jackknife_t`.
- `percentil_colapsado` es el más estrecho (0,367/0,389) pero se descarta: su réplica no calcula el
  estadístico publicado (§4.3) y cae a 0,923 en el nulo de K=4.
- Entre los restantes, `percentil` (0,380/0,408) y `bca` (0,382/0,410) empatan en anchura dentro del error
  de Monte Carlo. `percentil` queda **dentro de la banda objetivo 93–95 %** (0,947/0,953); `bca` la
  sobrepasa (0,970/0,960), tiene algo más de potencia (0,353 frente a 0,310) a costa de desplazar el
  intervalo, y su corrección de sesgo (fracción de réplicas por debajo del punto) es frágil para las
  ~200 métricas del `summary.json`, muchas discretas (recuentos pareados, tasas con 28 celdas) donde los
  empates sesgan `z0`. Los bootstrap-t ensanchan (0,395–0,428) y pierden potencia.

**Elegido como intervalo PRINCIPAL: `percentil_cruzado_multiplicidad`** (`humanstats.CI_METHOD_MAIN`):
percentil cruzado en el que cada copia sorteada de un enunciado recibe una etiqueta propia
(`sample_id#b<k>`) en los ensayos y en la fila del receptor, de modo que las medias macro y los recuentos
pareados de la réplica ponderan cada enunciado por su multiplicidad, igual que el receptor. Es la misma
familia y los mismos sorteos que el método publicado en el plan (§8: "bootstrap que tenga en cuenta oyentes
y enunciados, remuestreo cruzado, conservando las observaciones existentes"); solo se corrige la
contabilidad de la réplica. **Intervalo SECUNDARIO: `percentil_cruzado_colapsado`** (método previo),
calculado con los mismos sorteos y publicado en `summary.json` (`ci_low_secondary`/`ci_high_secondary`,
`boot_std_secondary`) y en `tables/metrics.csv` por trazabilidad. El informe (`report.md` §7) muestra ambos
para la ventaja de intención.

Sin cambios: métricas puntuales (`estimate_all`), regla INCONCLUSIVE (§9, que ahora consume el intervalo
principal y deja `decision.ci_method`), `n_boot` 2000 y semilla 20260904 por defecto, orden de sorteo del
generador (los tests de contrato del remuestreo siguen pasando sin cambios). Coste: dos evaluaciones de
`estimate_all` por réplica (~2×, unos 20 s para la demo completa con 2000 réplicas); `bootstrap_crossed`
admite `secondary=False` para omitir el secundario (los tests largos lo usan; el análisis publicado no).

## 6. Advertencia sobre la potencia [E]

Con el diseño del plan (28 MInDS, una salida del receptor por celda), la sd muestral de la ventaja humana
es ≈ 0,097: un efecto verdadero de +0,15 equivale a 1,5 errores típicos y el intervalo principal lo excluye
del cero solo en el 31 % de los pilotos (BCa 35 %, ningún método supera el 39 %). La regla §9 marcará
INCONCLUSIVE en la mayoría de los pilotos aunque el efecto exista. No es un defecto del intervalo sino del
tamaño del panel; la calibración no lo corrige y el plan ya lo prevé ("presentar resultados descriptivos e
incertidumbre explícita"). La tasa de falsos positivos (IC > 0 con efecto nulo) del método elegido es 0,017.

## 7. Verificación

- `scripts/phase2h0-calibrate-ci.py --verify`: el intervalo principal del módulo coincide con el método
  `percentil` del script y el secundario con `percentil_colapsado` en las semillas 101 y 102, K=2 y K=4
  (`main_matches_fast_percentil` y `secondary_matches_fast_percentil_colapsado` verdaderos) **[E]**.
- Tests (`tests/test_humanstats.py`): humo rápido con el diseño reducido (10 pilotos por escenario, ≥ 8/10);
  tests lentos con 100 pilotos del diseño completo (semillas 101..200, 2000 réplicas, semilla de bootstrap
  `DEFAULT_SEED + S`, es decir, la configuración exacta de la calibración) y umbral ≥ 0,93 por escenario,
  activados con `VOICEEXP_SLOW_TESTS=1`; `test_main_interval_is_the_calibrated_method`
  (constantes, campos de `bootstrap_crossed`, `decision.ci_method`);
  `test_main_replicate_weights_utterances_by_multiplicity` (sorteo forzado: el principal pondera por
  multiplicidad y el secundario colapsa); comprobaciones del `summary.json`, `metrics.csv` y `report.md`
  del script.
- Suite completa (`pytest tests -q`): 551 passed, 2 skipped (los lentos) **[E]**.
- Demo regenerada: `work/phase2h0-results/SIMULATED-demo-20260904T1755Z/` (2000 réplicas, semilla
  20260904, INCONCLUSIVE; K=2 0,136 [−0,071; 0,350] principal frente a [−0,057; 0,335] secundario) **[E]**.
  Sin figuras porque el venv de ejecución no tiene matplotlib (aviso del propio script).

## 8. Corrida de confirmación (otras semillas) y tests lentos

Confirmación con semillas 1001..1300 (300 pilotos por escenario, 2000 réplicas):
`work/phase2h0-results/ci-calibration-20260904T1200Z/confirmation-seeds-1001/` **[E]**.

| Método | Escenario | Cobertura K=2 (semillas 1001..) | Cobertura K=4 | Anchura K=2 | Potencia / IC>0 K=2 |
|---|---|---|---|---|---|
| `percentil_colapsado` (previo) | efecto +0,15 | 0,943 | 0,917 | 0,367 | 0,333 |
| `percentil_colapsado` (previo) | nulo | 0,957 | 0,950 | 0,389 | 0,017 |
| **`percentil` (elegido)** | efecto +0,15 | **0,947** | 0,940 | 0,379 | 0,307 |
| **`percentil` (elegido)** | nulo | **0,967** | 0,957 | 0,409 | 0,013 |
| `bca` | efecto +0,15 | 0,957 | 0,933 | 0,382 | 0,340 |
| `bca` | nulo | 0,973 | 0,947 | 0,411 | 0,010 |
| `normal_t_boot` | efecto +0,15 | 0,953 | 0,940 | 0,398 | 0,243 |
| `normal_t_boot` | nulo | 0,973 | 0,963 | 0,429 | 0,007 |

Agregado de las dos corridas (600 pilotos por escenario, EMC ±0,009) **[E]**:

| Método | efecto +0,15 · K=2 | nulo · K=2 | efecto +0,15 · K=4 | nulo · K=4 | Anchura K=2 (efecto / nulo) | Potencia K=2 |
|---|---|---|---|---|---|---|
| `percentil_colapsado` (previo) | 0,940 | 0,952 | 0,925 | 0,937 | 0,367 / 0,389 | 0,347 |
| **`percentil` (elegido)** | **0,947** | **0,960** | 0,943 | 0,947 | 0,379 / 0,408 | 0,308 |
| `bca` | 0,963 | 0,967 | 0,942 | 0,942 | 0,382 / 0,410 | 0,347 |
| `normal_t_boot` | 0,953 | 0,968 | 0,945 | 0,953 | 0,398 / 0,428 | 0,253 |

La decisión se mantiene: el método elegido es el único que queda dentro o en el borde superior de la banda
93–95 % en las cuatro combinaciones escenario × condición con la menor anchura de los que cumplen; el
previo sigue por debajo de 0,93 en K=4 con efecto (0,925). En el nulo de K=2 el elegido queda ligeramente
conservador (0,960 ± 0,009).

Tests lentos (`VOICEEXP_SLOW_TESTS=1`, 100 pilotos, 2000 réplicas, semillas 101..200, `secondary=False`):
**2 passed en 44 min 49 s** **[E]**. Esas mismas 100 semillas en la calibración dan 95/100 (efecto +0,15) y
93/100 (nulo) con el método principal; el módulo reproduce el método vectorizado exactamente, así que el
test es una comprobación de regresión determinista de que el módulo sigue calculando el intervalo calibrado.

Nota sobre el umbral de los tests **[E]**: dos versiones previas fallaron el escenario con efecto por ruido
de Monte Carlo, no por el método: 60 pilotos × 250 réplicas dieron 54/60 (0,90; con 2000 réplicas esas 60
semillas dan 56/60) y 100 pilotos × 500 réplicas quedaron por debajo de 93/100. El umbral 0,93 está a
1,7 pp de la cobertura real (≈0,947), a menos de un error típico con 100 pilotos (±0,022), y el percentil
con pocas réplicas añade ruido propio. Por eso los tests lentos usan la configuración exacta publicada
(2000 réplicas) y semillas fijas; la evidencia estadística definitiva es la de 600 pilotos de este documento,
y cualquier cambio futuro del generador o del remuestreo obliga a recalibrar, no a mover semillas.
