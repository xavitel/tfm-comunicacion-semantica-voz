#!/usr/bin/env bash
# Paso 55 · Cadena de campaña: 50 receptor+puertas → 60 variantes → 70 ASR campaña → 80 evaluación. Cada paso deja su propio log.
# Las puertas no detienen la cadena: los artefactos descriptivos se completan igualmente y la interpretación
# queda condicionada al resultado de las puertas (gates_report.json).
set +e
for step in 50-receiver 60-generate 70-asr 80-evaluate; do
  name="step${step}"
  script="$R/driver/remote-${step}.sh"
  echo "=== $name start $(date -u +%FT%TZ) ==="
  RUN_ID=$RUN_ID R=$R bash "$script" > "$R/logs/$name.out" 2> "$R/logs/$name.err"
  rc=$?
  echo "EXIT=$rc" > "$R/logs/$name.exit"
  echo "=== $name exit=$rc $(date -u +%FT%TZ) ==="
  tail -c 1500 "$R/logs/$name.out"
  echo
done
echo DONE
