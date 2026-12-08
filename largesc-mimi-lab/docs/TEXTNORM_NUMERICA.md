# Canonicalización numérica `numeric-canon-v1` (Fase 2H-0)

Reglas congeladas de `largesc_mimi_lab.textnorm`. Se diseñan y se prueban **antes** de recoger
respuestas humanas (plan 2H-0 §8) y se aplican **por igual** a los tres textos que se comparan:
referencia adjudicada, transcripción humana y transcripción ASR. El texto bruto se conserva siempre.

## 1. Las dos normalizaciones

| id | función | qué hace |
|---|---|---|
| `historic` | `normalize_historic` | Envoltorio literal de `phase1.normalize_text` (NFC, minúsculas, borra todo lo que no sea palabra o espacio, colapsa espacios). Es la normalización congelada de Fase 1/2A: **no se toca**. |
| `numeric` | `canonicalize_numeric` | La histórica **más** la canonicalización palabra↔dígito de este documento. |

Consecuencias que hay que tener presentes al leer las tablas:

- Los denominadores difieren entre normalizaciones: `8 %` son 1 palabra en histórica (`8`; el `%` se
  borra) y 2 en numérica (`8 pct`). El WER histórico y el numérico son **dos estadísticas distintas**,
  no dos estimaciones de la misma cosa.
- El WER puede superar 1 y no se recorta.
- `canonicalize_numeric` es idempotente y su salida es punto fijo del normalizador histórico:
  `f(f(x)) == f(x)` y `normalize_historic(f(x)) == f(x)`. Probado sobre todos los casos de la tabla y
  sobre 600 frases aleatorias mixtas.
- La huella `rules_fingerprint()["sha256"]` cubre todas las tablas léxicas y el orden de pasadas; se
  publica en `summary.json` para poder demostrar que las reglas no cambiaron durante la recogida.

## 2. Orden de pasadas (fijo)

1. **Símbolos** (sobre el texto bruto, antes de que la normalización histórica borre la puntuación):
   horas con `:`, `%`, `°`, símbolos de moneda, separador de millares y coma/punto decimal.
2. **Normalización histórica**.
3. **`por ciento` → `pct`** (protege la palabra `ciento`) y **`medio`/`media` + unidad**.
4. **Horas en palabras**.
5. **Secuencias de dígitos deletreadas** (≥ 3 palabras, o ≥ 1 tras separador decimal).
6. **Cardinales** con gramática restrictiva.
7. **Decimales** (`3 coma 5` → `3 punto 5`).
8. **Unidades y monedas** que siguen a un número.

## 3. Formas canónicas

| Concepto | Forma canónica | Ejemplos de entrada → salida |
|---|---|---|
| Cardinal | dígitos sin separadores | `veinticinco` → `25`; `mil cuatrocientos` → `1400`; `dos mil ocho` → `2008`; `novecientos noventa y nueve mil novecientos noventa y nueve` → `999999`; `un millón doscientos mil` → `1200000` |
| Decimal | `<entero> punto <dígitos>` | `3,5` / `3.5` / `tres coma cinco` → `3 punto 5`; `tres coma uno cuatro` / `3.14` → `3 punto 14`; `tres coma veinticinco` → `3 punto 25` |
| Millares | se juntan | `1.400` → `1400`; `1.234.567` → `1234567` |
| Hora | `<H>h<MM>` | `las tres y media` → `las 3h30`; `las 15:45` → `las 15h45`; `la una menos cuarto` → `la 12h45`; `las tres en punto` → `las 3h00`; `a las tres y media de la tarde` → `a las 15h30 de la tarde` |
| Porcentaje | `<n> pct` | `8 %` / `ocho por ciento` → `8 pct` |
| Moneda | `<n> eur\|usd\|gbp\|jpy\|cent` | `20 €` / `€20` / `veinte euros` → `20 eur`; `cincuenta céntimos` → `50 cent` |
| Unidad | código corto | `kg g mg t km m cm mm l ml h min s kb mb gb`: `tres kilos` → `3 kg`; `cinco segundos` → `5 s`; `quinientos megas` → `500 mb` |
| Grados | `grados [c\|f]` | `22 °C` → `22 grados c` |
| Mitades | `0 punto 5 <unidad>` | `medio kilo` → `0 punto 5 kg`; `media hora` → `0 punto 5 h` |
| Dígitos deletreados | concatenados | `cuatro cinco seis` → `456`; `cero cero siete` → `007` |

Se eligen códigos sin puntuación (`pct`, `eur`, `3h30`, `punto`) precisamente para que sobrevivan al
normalizador histórico y la salida sea su punto fijo.

## 4. Reglas de decisión y falsos positivos

| Caso | Decisión | Motivo |
|---|---|---|
| `un`, `una`, `uno` a solas | **no** se convierten (`un coche`, `una vez`, `uno nunca sabe`) | Artículo y pronombre son mucho más frecuentes que el numeral. Coste asumido: `ni uno ni dos` → `ni uno ni 2`, asimétrico pero conservador. |
| `un`/`uno` en compuesto o con escala | sí (`treinta y un años` → `31 años`; `veintiún mil` → `21000`; `un millón` → `1000000`) | La lectura numérica es forzosa. |
| `uno coma cinco` | sí → `1 punto 5` | Única excepción a la regla anterior: parte entera de un decimal explícito. |
| `unos`, `unas` | nunca | Cuantificador vago. |
| Ordinales (`primero`, `segundo`, `tercera`, `décimo`, `milésimo`, `último`…) | nunca | `su milésimo sello` (FLEURS 01556) no es 1000. Ninguno está en la tabla léxica; hay un test por palabra. |
| `segundo` singular | nunca | Ordinal ambiguo. `segundos` (plural) sí → `s`. |
| `libras` | nunca | Peso o divisa; sin desambiguación fiable. |
| `medio`/`media` sin unidad detrás | nunca (`la media de los datos`) | Sustantivo. |
| `cientos de personas` | nunca | Cuantificador vago; `cientos` no está en la tabla. |
| `dos y tres` | `2 y 3`, **no** 5 | La `y` solo une decena + unidad (`treinta y cinco` → 35). Es la diferencia clave con `phase2.number_words_to_int`, que sumaría 5. |
| `cinco cien` | `5 100`, **no** 105 | Una centena no puede seguir a una unidad; la gramática parte la secuencia en vez de sumar. |
| `cien uno` | `100 uno` | `cien` no admite resto (sería `ciento uno`). |
| Unidad/moneda sin cifra delante | nunca (`el metro de Madrid`, `pagar en euros`, `a la hora de comer`) | Evita convertir sustantivos comunes en códigos. |
| Dígitos ya escritos en cifra | nunca se concatenan (`el 9 1 2 3` se queda igual; `20 30 40` también) | Solo se unen dígitos **deletreados**. Garantiza idempotencia y evita fusionar cantidades vecinas. |
| Secuencia deletreada de 2 palabras | no se une (`cuatro cinco` → `4 5`) | Umbral `DIGIT_RUN_MIN = 3`; por debajo, un recuento normal es más probable que un código. |
| Secuencia deletreada seguida de escala | la última palabra vuelve al cardinal (`cuatro cinco seis mil` → `4 5 6000`) | Prioriza la lectura con escala, que sí es gramatical. |
| `las tres condiciones` | `las 3 condiciones`, no una hora | La conversión a hora exige artículo `la`/`las` **y** expresión de minutos, `en punto` o parte del día. |
| `tres y media tazas` | `3 y media tazas` | Sin artículo no hay contexto de hora. |
| `12:30:45` | `12 30 45` (camino histórico) | `H:MM:SS` no se canonicaliza; solo `H:MM`. |
| Negaciones (`no`, `ni`, `nunca`, `nada`, `nadie`, `ningún…`, `tampoco`, `sin`, `jamás`) | intocables | Requisito del plan §8. Hay un test por palabra y una prueba de que ninguna palabra no numérica se pierde. |

## 5. Límites conocidos (no se adivinan)

- **12 h ↔ 24 h sin parte del día**: `son las tres y media` → `3h30` y `son las 15:30` → `15h30` no
  coinciden. Resolverlo exigiría inventar información o borrar tokens; se prefiere dejarlo visible.
  Con parte del día sí converge (`las tres y media de la tarde` → `15h30`).
- **Números leídos por pares**: `calle 2385` frente a `veintitrés ochenta y cinco` → `23 85`. La
  lectura por pares no es recuperable con una gramática de cardinales; queda como discrepancia real.
  Afecta a un enunciado MInDS del corpus (`minds-60266480…`).
- **Convención de separadores**: se asume la española (`.` millares, `,` decimal). `1.000` es mil, no
  uno con tres decimales. `3.14` sí se lee como decimal porque la parte tras el punto no tiene 3
  dígitos.
- **Unidades y monedas solo inmediatamente tras la cifra**: `2 millones de euros` deja `euros` sin
  canonicalizar porque `de` se interpone.
- Las secuencias deletreadas de ≥ 3 dígitos capturan también recuentos legítimos
  (`uno dos tres` → `123`). Es un falso positivo aceptado y preespecificado.

## 6. Ampliación auditada de `phase2._UNITS`

Se **reutiliza** la tabla léxica de `phase2._UNITS` (comprobado por test: todas sus entradas
coinciden) y se añaden solo formas que faltaban: `veintiuna`, `veintiúna`, y los femeninos
`doscientas`…`novecientas`. No se usa `phase2.number_words_to_int` sobre frases completas en ningún
punto del módulo (también verificado por test).
