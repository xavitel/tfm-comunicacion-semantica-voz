#!/usr/bin/env python3
"""Restaura los ficheros que la instantánea guarda comprimidos y comprueba su hash.

Dos tablas por audio superan el tamaño que admite el alojamiento del repositorio y se
guardan en gzip. Los sellos de cada ejecución y las pruebas esperan el fichero original:

    python INSTANTANEA/restaurar_comprimidos.py

Escribe cada original junto a su .gz y falla si el SHA-256 no coincide con el registrado
en INSTANTANEA/COMPRIMIDOS.csv, que es también el del sello de la ejecución.
"""
import csv
import gzip
import hashlib
import shutil
import sys
from pathlib import Path

raiz = Path(__file__).resolve().parent.parent
fallos = 0
with open(raiz / 'INSTANTANEA' / 'COMPRIMIDOS.csv', encoding='utf-8', newline='') as f:
    for fila in csv.DictReader(f):
        origen = raiz / fila['ruta_en_la_instantanea']
        destino = raiz / fila['ruta_original']
        with gzip.open(origen, 'rb') as fi, open(destino, 'wb') as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
        h = hashlib.sha256()
        with open(destino, 'rb') as fo:
            for bloque in iter(lambda: fo.read(1 << 20), b''):
                h.update(bloque)
        ok = h.hexdigest() == fila['sha256_original']
        fallos += not ok
        print(('correcto  ' if ok else 'DISTINTO  ') + fila['ruta_original'])
sys.exit(1 if fallos else 0)
