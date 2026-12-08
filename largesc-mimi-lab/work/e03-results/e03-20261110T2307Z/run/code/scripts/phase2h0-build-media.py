"""Fase 2H-0 · Construye ``media/<neutral_stimulus_id>.wav`` para la herramienta de recogida a partir de la clave de
asignación congelada (``assignment_key.csv``), el manifiesto de selección y los WAV históricos exactos:
- ``original``: canónico de Fase 1 (``corpus/<dataset>/canonical/<sample_id>.wav``);
- ``mimi_k2`` / ``mimi_k4``: MInDS de validación desde ``stimuli/validation/variants/<sample_id>/mimi_kX.wav`` (recuperados de la
  VM y verificados contra ``state.json`` de 2A); FLEURS de evaluación desde ``variants/<sample_id>/mimi_kX.wav`` de Fase 1.
Cada copia se verifica por hash contra el manifiesto (``k2_sha256_expected`` / ``k4_sha256_expected`` / ``canonical_sha256``).
Escribe ``stimuli/media_manifest.csv`` y ``stimuli/media_verification.json``. Los nombres de medio son los IDs neutros.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", default="work/phase2h0-prep")
    parser.add_argument("--phase1-run", default="work/phase1-results/phase1-20260902T1630Z/run")
    args = parser.parse_args(argv)
    prep, r1 = Path(args.prep_dir), Path(args.phase1_run)
    media = prep / "stimuli" / "media"
    media.mkdir(parents=True, exist_ok=True)
    sel = {r["sample_id"]: r for r in csv.DictReader((prep / "selection_manifest.csv").open(encoding="utf-8"))}
    key = list(csv.DictReader((prep / "assignment_key.csv").open(encoding="utf-8")))
    rows, problems = [], []
    for k in key:
        sid, cond, nid = k["sample_id"], k["condition"], k["neutral_stimulus_id"]
        s = sel[sid]
        if cond == "original":
            expected = s["canonical_sha256"]
            given = Path(s["canonical_file"])
            candidates = [given, ROOT.parent / given, ROOT / given, r1 / given, r1 / Path(*given.parts[given.parts.index("corpus"):]) if "corpus" in given.parts else given]
            src = next((c for c in candidates if c.is_file()), given)
        else:
            kk = cond.replace("mimi_", "")
            expected = s[f"{kk}_sha256_expected"]
            src = (prep / "stimuli" / "validation" / "variants" / sid / f"mimi_{kk}.wav") if s["split"] == "validation" else (r1 / "variants" / sid / f"mimi_{kk}.wav")
        if not src.is_file():
            problems.append(f"{sid}:{cond}: falta {src}")
            continue
        got = sha(src)
        if got != expected:
            problems.append(f"{sid}:{cond}: hash {got[:12]} ≠ esperado {expected[:12]}")
            continue
        dst = media / f"{nid}.wav"
        shutil.copyfile(src, dst)
        rows.append({"neutral_stimulus_id": nid, "media_file": dst.name, "sha256": got, "bytes": dst.stat().st_size})
    with (prep / "stimuli" / "media_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["neutral_stimulus_id", "media_file", "sha256", "bytes"])
        w.writeheader()
        w.writerows(rows)
    report = {"kind": "phase2h0-media", "created_utc": p1.utc_now_iso(), "expected": len(key), "written": len(rows), "problems": problems, "all_ok": not problems and len(rows) == len(key), "note": "media_manifest.csv no contiene sample_id ni condición; la clave sigue solo en assignment_key.csv"}
    p1.write_json(prep / "stimuli" / "media_verification.json", report)
    print(json.dumps({k: report[k] for k in ("expected", "written", "all_ok")}, ensure_ascii=False), *problems[:5], sep="\n")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
