"""Fase 2B-Lite · Galería pública de escucha: extrae del tarball de WAV los ejemplos seleccionados a partir de ``rows.csv``
(solo datos públicos MInDS-14/FLEURS) y escribe ``gallery/index.md``.

Selección determinista en la realización ``ge10__s1`` (ráfagas): los dos MInDS con más frames de hueco donde la adaptativa
acierta, un MInDS donde K=8 con pérdidas falla pero K=8 limpio acertaba (si existe), y el FLEURS con más frames de hueco.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

ARMS = ("k2", "k4", "k8", "k8wp", "opus_6k", "opus_24k")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, help="eval/rows.csv")
    parser.add_argument("--wavs-tgz", required=True)
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--realization", default="ge10__s1")
    parser.add_argument("--list-only", action="store_true", help="solo imprime los WAV necesarios (para extraerlos en remoto)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cond, seed = args.realization.split("__s")
    rows = [r for r in csv.DictReader(Path(args.rows).open(encoding="utf-8")) if r["condition"] == cond and r["seed"] == seed]
    by = {(r["sample_id"], r["arm"]): r for r in rows}
    clean = {(r["sample_id"], r["arm"]): r for r in csv.DictReader(Path(args.rows).open(encoding="utf-8")) if r["condition"] == "clean"}
    minds = sorted({r["sample_id"] for r in rows if r["dataset"] == "minds14"})
    fleurs = sorted({r["sample_id"] for r in rows if r["dataset"] == "fleurs"})

    def holes(s: str) -> int:
        return int(float(by[(s, "k8")]["hole_frames"] or 0))

    picks: list[tuple[str, str]] = []
    ok = [s for s in minds if by[(s, "adaptive")]["intent_correct"] == "True"]
    for s in sorted(ok, key=lambda s: (-holes(s), s))[:2]:
        picks.append((s, "adaptativa acierta con huecos"))
    flips = [s for s in minds if by[(s, "k8")]["intent_correct"] == "False" and clean[(s, "k8")]["intent_correct"] == "True"]
    if flips:
        s = sorted(flips, key=lambda s: (-holes(s), s))[0]
        picks.append((s, "K=8 con pérdidas cambia de intención (limpio acertaba)"))
    if fleurs:
        s = sorted(fleurs, key=lambda s: (-holes(s), s))[0]
        picks.append((s, "FLEURS con más frames de hueco"))
    wanted = {f"./variants/{s}/{args.realization}__{arm}.wav" for s, _ in picks for arm in ARMS} | {f"variants/{s}/{args.realization}__{arm}.wav" for s, _ in picks for arm in ARMS}
    if args.list_only:
        for name in sorted(w for w in wanted if not w.startswith("./")):
            print(name)
        return 0
    extracted = 0
    with tarfile.open(args.wavs_tgz, "r:gz") as tar:
        for member in tar:
            if member.name in wanted:
                data = tar.extractfile(member)
                target = out / Path(member.name).name.replace(f"{args.realization}__", f"{Path(member.name).parent.name}__{args.realization}__")
                target.write_bytes(data.read())
                extracted += 1
    for s, _ in picks:
        shutil.copyfile(Path(args.phase1_run) / "variants" / s / "mimi_k8.wav", out / f"{s}__clean__k8.wav")
    lines = ["# Galería 2B-Lite (pública: MInDS-14 / FLEURS, CC BY 4.0)", "", f"Realización `{args.realization}` (Gilbert 10 %, ráfaga media 2 slots). Cada fila: audio limpio K=8 de la Fase 1 y las variantes recibidas con pérdidas.", "", "| Audio | Motivo | Huecos (frames) | Intención | Adaptativa (K, acierto) | K=8 (acierto) | Opus 6k (acierto) | Archivos |", "|---|---|---|---|---|---|---|---|"]
    for s, why in picks:
        a, k8, o6 = by[(s, "adaptive")] if (s, "adaptive") in by else None, by[(s, "k8")], by[(s, "opus_6k")]
        files = ", ".join(f"`{s}__{args.realization}__{arm}.wav`" for arm in ARMS)
        lines.append(f"| `{s}` | {why} | {holes(s)} | {k8['intent_truth'] or '—'} | {(a['final_k'] + ', ' + a['intent_correct']) if a else '—'} | {k8['intent_correct'] or '—'} | {o6['intent_correct'] or '—'} | `{s}__clean__k8.wav`, {files} |")
        lines.append(f"|  | transcripciones | | | adaptativa: «{(a or k8)['text'][:90]}» | K8: «{k8['text'][:90]}» | Opus 6k: «{o6['text'][:90]}» | referencia: «{_ref(Path(args.phase1_run), s)[:90]}» |")
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({"picks": picks, "extracted": extracted})
    return 0


def _ref(r1: Path, sample_id: str) -> str:
    for row in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl"):
        if row["sample_id"] == sample_id:
            return row["reference_text_normalized"]
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
