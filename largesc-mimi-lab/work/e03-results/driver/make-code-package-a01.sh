#!/usr/bin/env bash
# E03 · anexo 01 · paquete de código para la VM (local, Git Bash). Como make-code-package.sh, más work/e03-prep/amendment-01
# y su comprobación; acepta una ruta de salida relativa (se resuelve antes de cambiar al laboratorio).
# Incluye lo que necesitan los pasos remotos con sus rutas relativas: scripts/, src/, tests/, el requisito del venv-w2v,
# work/e01-prep/ (comprobación de los hashes congelados de E01 y del anexo), los manifiestos que lista
# work/e01-prep/code.sha256, work/e03-prep/ y el manifiesto del corpus de E01 (frases compartidas).
# Uso: bash make-code-package-a01.sh <salida.tgz>
set -eu
LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${1:?uso: make-code-package-a01.sh <salida.tgz>}"
mkdir -p "$(dirname "$OUT")"; OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
cd "$LAB"
grep -q '"status": "FROZEN' work/e03-prep/protocol.json || { echo "protocolo E03 sin congelar: no se empaqueta"; exit 3; }
[ -f work/e03-prep/SHA256SUMS ] || { echo "falta work/e03-prep/SHA256SUMS"; exit 3; }
sha256sum -c --quiet work/e01-prep/code.sha256 && (cd work/e01-prep && sha256sum -c --quiet SHA256SUMS)
sha256sum -c --quiet work/e01-prep/amendment-01/code.sha256 && (cd work/e01-prep/amendment-01 && sha256sum -c --quiet SHA256SUMS)
sha256sum -c --quiet work/e03-prep/code.sha256 && (cd work/e03-prep && sha256sum -c --quiet SHA256SUMS)
grep -q '"status": "FROZEN' work/e03-prep/amendment-01/amendment.json || { echo "anexo 01 de E03 sin congelar: no se empaqueta"; exit 3; }
sha256sum -c --quiet work/e03-prep/amendment-01/code.sha256 && (cd work/e03-prep/amendment-01 && sha256sum -c --quiet SHA256SUMS)
tar czf "$OUT" --exclude='__pycache__' --exclude='*.pyc' \
  scripts src tests requirements-e01a1-w2v.txt pytest.ini \
  work/e01-prep work/e03-prep work/e03-results/driver \
  work/phase1-results/phase1-20260902T1630Z/run/corpus/corpus_manifest.jsonl \
  work/phase1-results/phase1-20260902T1630Z/run/corpus/split_manifest.json \
  work/phase2h0-prep/selection_manifest.csv work/phase2h0-prep/reserve_2h1.csv work/phase2h0-prep/training_material.csv \
  work/e01-results/e01-20261015T1504Z/run/corpus/corpus_manifest.jsonl
sha256sum "$OUT" | tee "$OUT.sha256"
tar tzf "$OUT" | wc -l
