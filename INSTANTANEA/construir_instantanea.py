#!/usr/bin/env python3
"""Construye la instantánea del código y los resultados del TFM sin audio ni corpus privado.

Uso:
    python construir_instantanea.py --laboratorio RUTA_LAB --destino RUTA_NUEVA
                                    [--privado RUTA ...] [--permitir RUTA_RELATIVA ...]

Lee el laboratorio sin modificarlo y escribe solo en --destino, que no debe existir.
Selecciona por lista de inclusión, descarta por reglas y, al final, busca en lo
seleccionado texto procedente de las fuentes privadas (secuencias de seis palabras de
sus transcripciones e hipótesis del reconocedor) y descarta cualquier fichero que lo contenga.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------- selección
RAICES_FICHERO = ['README.md', 'requirements.txt', 'requirements-web.txt', 'requirements-phase1-asr.txt',
                  'requirements-phase1-aux.txt', 'requirements-e01a1-w2v.txt', 'pytest.ini', 'app.py']
RAICES_DIR = ['src', 'scripts', 'tests', 'config', 'docs',
              'work/claude-runs', 'work/e01-prep', 'work/e03-prep', 'work/phase2c-prep',
              'work/phase0-results', 'work/phase1-results', 'work/phase2-results',
              'work/asr-sensitivity-largev3-20260912T1109Z', 'work/e01-results', 'work/e03-results']

AUDIO = {'.wav', '.flac', '.mp3', '.m4a', '.ogg', '.opus', '.aac', '.webm'}
# .mlv1: mensajes del contenedor propio con tokens de MIMI.
TOKENS = {'.npy', '.npz', '.pt', '.pth', '.safetensors', '.bin', '.onnx', '.mlv1'}
PAQUETES = {'.tgz', '.gz', '.zip', '.tar', '.7z', '.b64'}
TEMPORALES = {'.pyc', '.pyo', '.log', '.tmp'}
LIMITE_COMPRESION = 50 * 1000 * 1000

R_PRIVADO = 'corpus privado'
R_HABLA_F0 = 'entrada de habla privada de la fase 0'
R_AUDIO = 'audio'
R_TOKENS = 'tokens o modelos (decodificables a audio o pesos)'
R_PAQUETE = 'paquete o contenido codificado sin inspeccionar'
R_TEMPORAL = 'temporal o caché'
R_ALCANCE = 'fuera del alcance del TFM'
R_SESION = 'registro de sesión de trabajo'
R_FUGA = 'contiene texto de una fuente privada'


def motivo_exclusion(rel):
    """Devuelve el motivo por el que un fichero seleccionado no entra, o None."""
    partes = rel.lower().split('/')
    nombre = partes[-1]
    ext = os.path.splitext(nombre)[1]
    en_codigo = partes[0] in ('src', 'scripts', 'tests') or 'code' in partes
    if any(p in ('__pycache__', '.pytest_cache') for p in partes) or ext in TEMPORALES:
        return R_TEMPORAL
    if ext in AUDIO:
        return R_AUDIO
    if ext in TOKENS:
        return R_TOKENS
    if ext in PAQUETES:
        return R_PAQUETE
    if not en_codigo:
        # En el código, «private» nombra funciones y scripts; fuera de él, datos.
        if any('private' in p or 'privad' in p for p in partes):
            return R_PRIVADO
        if any(p in ('reuse-pilot', 'humanstudy', 'owner_review') or p.startswith('meanvc2') for p in partes):
            return R_ALCANCE
        if partes[:2] == ['work', 'phase0-results'] and 'speech' in partes:
            return R_HABLA_F0
        if partes[:2] == ['work', 'claude-runs'] and ext != '.md':
            return R_SESION
        if partes[0] == 'docs' and len(partes) > 2:
            return R_ALCANCE
    return None


# ---------------------------------------------------------------- utilidades
def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def recorrer(base):
    for dp, dn, fn in os.walk(base, onerror=lambda e: None):
        dn.sort()
        for f in sorted(fn):
            yield Path(dp) / f


PALABRA = re.compile(r'[a-záéíóúüñ]{2,}')
N = 6
HEX = re.compile(r'[a-f]+')
# Coincidencias revisadas el 7/12/2026 que no son contenido privado: una frase de FLEURS, una
# muletilla que el reconocedor inventa en silencios y dos valores de metadatos de las pruebas.
GENERICAS = {'en el centro de la ciudad', 'nos vemos en el próximo video',
             'allowed false reference status human verified',
             'publication allowed false reference status human'}
# Campos que llevan contenido del corpus privado (transcripciones, hipótesis, ítems críticos).
CAMPOS = {'transcript', 'transcript_normalized', 'text', 'hypothesis', 'hypothesis_rep1', 'hypothesis_rep2',
          'hypothesis_rep3', 'hypothesis_normalized', 'reference', 'reference_normalized', 'asr_hypothesis',
          'asr_original', 'critical_items', 'normalized', 'raw_text', 'human_transcript'}


def frases(texto):
    """Conjunto de secuencias de N palabras alfabéticas consecutivas de un texto."""
    w = PALABRA.findall(texto.lower())
    if len(w) < N:
        return set()
    # Sin repeticiones del reconocedor («no no no no…»), que no identifican nada.
    # Tampoco fragmentos de hashes en hexadecimal ni las frases genéricas revisadas a mano.
    return {t for t in zip(*(w[i:] for i in range(N)))
            if len(set(t)) >= 5 and not all(HEX.fullmatch(x) for x in t) and ' '.join(t) not in GENERICAS}


def cadenas_json(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from cadenas_json(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from cadenas_json(v)


def cadenas_de(ruta):
    """Valores de texto de un fichero (no las claves ni la estructura)."""
    ext = ruta.suffix.lower()
    try:
        bruto = ruta.read_bytes()
    except OSError:
        return
    texto = bruto.decode('utf-8', 'replace')
    if ext == '.json':
        try:
            yield from cadenas_json(json.loads(texto))
            return
        except ValueError:
            pass
    if ext == '.jsonl':
        for linea in texto.splitlines():
            try:
                yield from cadenas_json(json.loads(linea))
            except ValueError:
                yield linea
        return
    if ext == '.csv':
        for fila in csv.reader(io.StringIO(texto)):
            yield from fila
        return
    yield from texto.splitlines()


TEXTO_EXT = {'.json', '.jsonl', '.csv', '.md', '.txt', '.tsv', '.html', '.out', '.err', '.ssm', '.sh', '.ps1',
             '.py', '.meta', '.exit', '.sha256', '.local', '.ini', ''}


def contenido_json(obj, dentro=False):
    if isinstance(obj, str):
        if dentro:
            yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from contenido_json(v, dentro or k in CAMPOS)
    elif isinstance(obj, list):
        for v in obj:
            yield from contenido_json(v, dentro)


def contenido_privado(ruta):
    """Texto de los campos de contenido de un fichero privado."""
    ext = ruta.suffix.lower()
    try:
        if ext == '.json':
            yield from contenido_json(json.loads(ruta.read_text(encoding='utf-8')))
        elif ext == '.jsonl':
            for linea in ruta.read_text(encoding='utf-8').splitlines():
                if linea.strip():
                    yield from contenido_json(json.loads(linea))
        elif ext == '.csv':
            with open(ruta, encoding='utf-8', newline='') as f:
                for fila in csv.DictReader(f):
                    for k, v in fila.items():
                        if k in CAMPOS and v:
                            yield v
        elif ext == '.sqlite3':
            import sqlite3
            con = sqlite3.connect(f'file:{ruta.as_posix()}?mode=ro&immutable=1', uri=True)
            try:
                for (tabla,) in con.execute("select name from sqlite_master where type='table'").fetchall():
                    for fila in con.execute(f'select * from "{tabla}"'):
                        for v in fila:
                            if isinstance(v, str):
                                yield v
            finally:
                con.close()
    except Exception as e:  # una fuente ilegible se avisa, no se ignora en silencio
        print(f'  AVISO: fuente privada no leída ({type(e).__name__}): {ruta.name}')


def frases_privadas(fuentes):
    conjunto = set()
    n = 0
    for ruta in fuentes:
        antes = len(conjunto)
        for c in contenido_privado(ruta):
            conjunto |= frases(c)
        n += len(conjunto) > antes
    return conjunto, n


def coincidencias(ruta, privadas):
    """Número de frases privadas distintas presentes en un fichero y una muestra."""
    try:
        texto = ruta.read_bytes().decode('utf-8', 'replace')
    except OSError:
        return 0, []
    w = PALABRA.findall(texto.lower())
    vistas = set()
    for t in zip(*(w[i:] for i in range(N))):
        if t in privadas:
            vistas.add(t)
    return len(vistas), [' '.join(t) for t in sorted(vistas)]


# ---------------------------------------------------------------- construcción
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--laboratorio', required=True, type=Path)
    ap.add_argument('--destino', required=True, type=Path)
    ap.add_argument('--privado', action='append', default=[], type=Path,
                    help='directorio adicional con material privado, solo para detectar fugas')
    ap.add_argument('--permitir', action='append', default=[],
                    help='ruta relativa que se conserva aunque coincida con texto privado (revisada a mano)')
    ap.add_argument('--readme', type=Path, help='README.md que se copia a la raíz de la instantánea')
    ap.add_argument('--auxiliar', action='append', default=[], type=Path,
                    help='fichero que se copia a INSTANTANEA/')
    ap.add_argument('--publico', action='append', default=[],
                    help='ruta relativa cuyo texto es público: sus frases no cuentan como privadas')
    a = ap.parse_args(argv)
    lab = a.laboratorio.resolve()
    dest = a.destino.resolve()
    if dest.exists():
        sys.exit(f'El destino ya existe: {dest}')
    sub = dest / 'largesc-mimi-lab'
    meta = dest / 'INSTANTANEA'

    # 1. Selección y exclusiones por regla
    candidatos = []
    for f in RAICES_FICHERO:
        if (lab / f).is_file():
            candidatos.append(lab / f)
    for d in RAICES_DIR:
        candidatos.extend(recorrer(lab / d))
    # Ficheros que los protocolos de E01 y E03 congelaron por su hash, estén donde estén:
    # sus análisis se niegan a ejecutarse si falta alguno o ha cambiado.
    vistos = set(candidatos)
    for prep in ('work/e01-prep', 'work/e03-prep'):
        for lista in recorrer(lab / prep):
            if lista.name != 'code.sha256':
                continue
            for linea in lista.read_text(encoding='utf-8').splitlines():
                partes = linea.split(None, 1)
                if len(partes) == 2:
                    ruta = lab / partes[1].strip().lstrip('*')
                    if ruta.is_file() and ruta not in vistos:
                        vistos.add(ruta)
                        candidatos.append(ruta)
                        print(f'  congelado añadido: {ruta.relative_to(lab).as_posix()}')
    incluidos, excluidos = [], []
    for ruta in candidatos:
        rel = ruta.relative_to(lab).as_posix()
        m = motivo_exclusion(rel)
        (excluidos if m else incluidos).append((rel, ruta, m))
    print(f'candidatos {len(candidatos)}; incluidos por regla {len(incluidos)}; excluidos {len(excluidos)}')

    # 2. Texto privado: lo excluido por privado y las fuentes privadas externas
    fuentes = [r for rel, r, m in excluidos if m in (R_PRIVADO, R_HABLA_F0)]
    fuentes += list(recorrer(lab / 'corpus'))
    for p in a.privado:
        fuentes += list(recorrer(p))
    privadas, n_fuentes = frases_privadas(fuentes)
    publicas = set()
    for rel in a.publico:
        for c in cadenas_de(lab / rel):
            publicas |= frases(c)
    privadas -= publicas
    print(f'fuentes privadas con texto: {n_fuentes}; frases de {N} palabras: {len(privadas)} '
          f'(descontadas {len(publicas)} públicas)')

    # 3. Fugas
    limpio, fugas = [], []
    permitir = set(a.permitir)
    for rel, ruta, _ in incluidos:
        if ruta.suffix.lower() in TEXTO_EXT or ruta.name.startswith('SHA256SUMS'):
            n, muestra = coincidencias(ruta, privadas)
            if n and rel not in permitir:
                fugas.append((rel, ruta, n, muestra))
                continue
            if n:
                print(f'  permitido con {n} coincidencias: {rel}')
        limpio.append((rel, ruta))
    for rel, ruta, n, muestra in fugas:
        excluidos.append((rel, ruta, R_FUGA))
    print(f'ficheros con texto privado: {len(fugas)}; finales: {len(limpio)}')

    # 4. Copia
    comprimidos = []
    for rel, ruta in limpio:
        d = sub / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if ruta.stat().st_size > LIMITE_COMPRESION:
            original = sha256(ruta)
            with open(ruta, 'rb') as fi, open(str(d) + '.gz', 'wb') as fo:
                with gzip.GzipFile(filename='', mode='wb', fileobj=fo, mtime=0, compresslevel=9) as gz:
                    shutil.copyfileobj(fi, gz, 1 << 20)
            comprimidos.append((rel, ruta.stat().st_size, original))
        else:
            shutil.copyfile(ruta, d)

    # 5. Registros
    meta.mkdir(parents=True, exist_ok=True)
    with open(meta / 'EXCLUSIONES.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['ruta', 'bytes', 'sha256', 'motivo'])
        for rel, ruta, m in sorted(excluidos):
            if m == R_TEMPORAL:
                continue
            try:
                w.writerow(['largesc-mimi-lab/' + rel, ruta.stat().st_size, sha256(ruta), m])
            except OSError:
                w.writerow(['largesc-mimi-lab/' + rel, '', '', m])
    with open(meta / 'COMPRIMIDOS.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['ruta_en_la_instantanea', 'ruta_original', 'bytes_original', 'sha256_original'])
        for rel, n, h in comprimidos:
            w.writerow([f'largesc-mimi-lab/{rel}.gz', f'largesc-mimi-lab/{rel}', n, h])
    with open(meta / 'FUGAS_DESCARTADAS.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['ruta', 'frases_coincidentes'])
        for rel, ruta, n, muestra in sorted(fugas):
            w.writerow(['largesc-mimi-lab/' + rel, n])
    shutil.copyfile(Path(__file__), meta / 'construir_instantanea.py')
    for aux in a.auxiliar:
        shutil.copyfile(aux, meta / aux.name)
    # Los originales restaurados no deben volver al repositorio: superan su límite por fichero.
    with open(dest / '.gitignore', 'w', newline='', encoding='utf-8') as f:
        f.write('__pycache__/' + chr(10) + '.pytest-tmp/' + chr(10) + '.pytest_cache/' + chr(10))
        for rel, _, _ in comprimidos:
            f.write(f'/largesc-mimi-lab/{rel}' + chr(10))
    # Sin conversión de finales de línea: git debe devolver cada fichero byte a byte,
    # o dejarían de coincidir con el manifiesto y con los sellos de cada ejecución.
    with open(dest / '.gitattributes', 'w', newline='', encoding='utf-8') as f:
        f.write('* -text' + chr(10))
    if a.readme:
        shutil.copyfile(a.readme, dest / 'README.md')
    # Manifiesto de todo lo anterior, en el formato de sha256sum.
    with open(meta / 'MANIFEST.sha256', 'w', newline='', encoding='utf-8') as f:
        for p in sorted(recorrer(dest), key=lambda x: x.relative_to(dest).as_posix()):
            rel = p.relative_to(dest).as_posix()
            if rel != 'INSTANTANEA/MANIFEST.sha256':
                f.write(f'{sha256(p)}  {rel}' + chr(10))

    resumen = {}
    for rel, ruta, m in excluidos:
        resumen.setdefault(m, [0, 0])
        resumen[m][0] += 1
        try:
            resumen[m][1] += ruta.stat().st_size
        except OSError:
            pass
    print('exclusiones por motivo:')
    for m, (n, b) in sorted(resumen.items(), key=lambda kv: -kv[1][1]):
        print(f'  {n:6} ficheros {b / 1e6:9.1f} MB  {m}')
    print('fugas descartadas (muestra para revisión local, no se guarda):')
    for rel, ruta, n, muestra in sorted(fugas, key=lambda x: -x[2])[:60]:
        print(f'  {n:5}  {rel}')
    for fr in sorted({m for _, _, _, muestra in fugas for m in muestra}):
        print(f'      «{fr}»')
    total = sum(p.stat().st_size for p in recorrer(dest))
    print(f'instantánea: {sum(1 for _ in recorrer(dest))} ficheros, {total / 1e6:.1f} MB, comprimidos {len(comprimidos)}')


if __name__ == '__main__':
    main()
