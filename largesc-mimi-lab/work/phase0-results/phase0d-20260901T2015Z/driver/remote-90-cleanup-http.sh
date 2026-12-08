#!/usr/bin/env bash
# Paso 90 · Apagar el servidor HTTP temporal (solo ese proceso). No se borra nada.
set +e
PID=$(cat "$R/export/http.pid" 2>/dev/null)
[ -n "$PID" ] && kill "$PID" 2>/dev/null && echo "killed http.server pid=$PID"
sleep 1; echo "listening_8765=$(ss -ltnp 2>/dev/null | grep -c ':8765 ')"
echo "remote_dir_kept=$R"; du -sh "$R" | awk '{print "remote_size="$1}'
