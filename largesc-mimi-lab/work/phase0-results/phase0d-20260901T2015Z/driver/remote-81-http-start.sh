#!/usr/bin/env bash
# Paso 81 · (Re)arrancar el servidor HTTP temporal solo en 127.0.0.1 sirviendo $R/export (sin regenerar el tarball).
set +e
pkill -f "http.server 8765" 2>/dev/null; sleep 1
nohup python3 -m http.server 8765 --bind 127.0.0.1 --directory "$R/export" > "$R/export/http.log" 2>&1 &
echo $! > "$R/export/http.pid"; sleep 1
echo "http_pid=$(cat "$R/export/http.pid") listening=$(ss -ltnp 2>/dev/null | grep -c ':8765 ')"; cat "$R/export/phase0d-artifacts.tgz.sha256"
