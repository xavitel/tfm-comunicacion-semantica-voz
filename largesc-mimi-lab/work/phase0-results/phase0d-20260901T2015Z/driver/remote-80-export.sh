#!/usr/bin/env bash
# Paso 80 · Exportar artefactos: tarball (sin código ni paquete subido) + sha256 + servidor HTTP temporal SOLO en 127.0.0.1
# (se descarga por túnel SSM de puerto, como hace ya el proyecto con Streamlit; no se abren puertos ni security groups).
set +e
cd "$R" || exit 2
mkdir -p "$R/export"
pkill -f "http.server 8765" 2>/dev/null
du -sh "$R"/* 2>/dev/null | sort -k2 > "$R/export/du.txt"
find "$R" -type f -not -path "$R/upload/*" -not -path "$R/code/*" -not -path "$R/.pytest-tmp/*" -not -path "$R/export/*" -printf '%s %P\n' | sort -k2 > "$R/export/files.txt"
tar czf "$R/export/phase0d-artifacts.tgz" --exclude='./upload' --exclude='./code' --exclude='./.pytest-tmp' --exclude='./export' --exclude='./.pytest_cache' -C "$R" .
sha256sum "$R/export/phase0d-artifacts.tgz" | awk '{print $1}' > "$R/export/phase0d-artifacts.tgz.sha256"
ls -la "$R/export"
cat "$R/export/phase0d-artifacts.tgz.sha256"
nohup python3 -m http.server 8765 --bind 127.0.0.1 --directory "$R/export" > "$R/export/http.log" 2>&1 &
echo $! > "$R/export/http.pid"
sleep 1; echo "http_pid=$(cat "$R/export/http.pid") listening=$(ss -ltnp 2>/dev/null | grep -c ':8765 ')"
wc -l "$R/export/files.txt"; cat "$R/export/du.txt"
