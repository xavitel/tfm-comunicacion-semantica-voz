"""E03 · Anexo 01 · Sensibilidad descriptiva al nivel original de las grabaciones inglesas (local, una sola vez).

Se ejecuta después de la evaluación congelada (``scripts/e03-evaluate.py``, sin cambios). Lee ``<eval>/lang_by_sentence.csv``
(diferencias español − inglés por frase del análisis B) y el manifiesto del run inglés (``level_rms_original_dbfs`` por
frase) y repite la familia primaria del análisis B (L1, L2@iid10, L2@ge10, L3@iid10, L3@ge10), en WER y CER, con Whisper
y con el segundo receptor si está, en el subconjunto de frases cuya grabación inglesa tenía una RMS original de al menos
``e03_level.SENSITIVITY_MIN_ORIGINAL_DBFS``: media de español − inglés, IC del 95 % por bootstrap por frase de 2000
réplicas (semilla 20261111, etiqueta ``e03-level-sens``) y n. Sin Holm ni veredicto.

Antes comprueba que anexo y protocolo están congelados y sin cambios de código, que existe la evaluación principal y que
corresponde al protocolo padre. Escribe ``<eval>/level_sensitivity.json`` y ``<eval>/LEVEL_SENSITIVITY.md`` (no toca
``SUMMARY.md``); se niega si ya existe su salida.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e03, e03_level  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

csv.field_size_limit(1 << 30)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--protocol", required=True, help="work/e03-prep/protocol.json")
    parser.add_argument("--amendment", required=True, help="work/e03-prep/amendment-01/amendment.json")
    parser.add_argument("--eval-dir", default=None, help="por defecto <run>/eval")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    run = Path(args.run_dir).resolve()
    ev = Path(args.eval_dir) if args.eval_dir else run / "eval"
    out_json, out_md = ev / "level_sensitivity.json", ev / "LEVEL_SENSITIVITY.md"
    if out_json.exists() or out_md.exists():
        raise SystemExit(f"{out_json} ya existe: la sensibilidad se calcula una sola vez")
    for name in ("summary.json", "lang_by_sentence.csv"):
        if not (ev / name).is_file():
            raise SystemExit(f"falta {ev / name}: la evaluación principal (e03-evaluate.py) debe hacerse antes")
    am = e03_level.verify_frozen_amendment(Path(args.amendment), Path(args.protocol), ROOT)
    summary = json.loads((ev / "summary.json").read_text(encoding="utf-8"))
    if summary.get("protocol_id") != e03.PROTOCOL_ID or summary.get("inputs", {}).get("protocol_sha256") != am["protocol_sha256"]:
        raise SystemExit("la evaluación principal no corresponde al protocolo padre del anexo")
    manifest = [r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"]
    if any("level_rms_original_dbfs" not in r for r in manifest):
        raise SystemExit("el manifiesto del run no lleva level_rms_original_dbfs: no es un run del anexo 01")
    level = {int(r["sentence_id"]): r["level_rms_original_dbfs"] for r in manifest}
    keep = e03_level.eligible_sentences(level)
    diffs: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    with (ev / "lang_by_sentence.csv").open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["contrast"] in e03.LANG_PRIMARY_IDS:
                diffs[(r["receiver"], r["metric"], r["contrast"])][int(r["sentence_id"])] = float(r["es_minus_en"])
    primary = summary.get("lang", {}).get("primary", {})
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for receiver in ("whisper", "w2v"):
        if not any(k[0] == receiver for k in diffs):
            continue
        results[receiver] = {}
        for cid in e03.LANG_PRIMARY_IDS:
            entry: dict[str, Any] = {}
            for metric in e03.LANG_METRICS:
                d = diffs.get((receiver, metric, cid))
                entry[metric] = e03_level.sensitivity_contrast(d, keep, e03_level.sensitivity_rng(receiver, cid)) if d else {"n_sentences": 0, "diff_mean": None, "ci95": None, "note": "sin filas en lang_by_sentence.csv"}
            if receiver == "whisper" and cid in primary:
                entry["main_analysis"] = {k: primary[cid].get(k) for k in ("es_minus_en", "ci95", "p_holm", "n_sentences", "verdict")}
            results[receiver][cid] = entry
    out = {
        "kind": "e03-level-sensitivity",
        "amendment_id": e03_level.AMENDMENT_ID,
        "created_utc": p1.utc_now_iso(),
        "inputs": {"protocol_sha256": am["protocol_sha256"], "amendment_sha256": am["amendment_sha256"], "lang_by_sentence_sha256": p1.sha256_file(ev / "lang_by_sentence.csv"), "summary_sha256": p1.sha256_file(ev / "summary.json"), "corpus_manifest_sha256": p1.sha256_file(run / "corpus" / "corpus_manifest.jsonl")},
        "threshold_min_original_rms_dbfs": e03_level.SENSITIVITY_MIN_ORIGINAL_DBFS,
        "n_english_samples": len(manifest),
        "n_english_at_or_above_threshold": len(keep),
        "bootstrap": {"n_boot": e03_level.N_BOOT, "seed": e03_level.SENSITIVITY_SEED, "label": e03_level.SENSITIVITY_LABEL, "unit": "frase emparejada"},
        "results": results,
        "framing": "sensibilidad descriptiva del anexo 01: familia primaria del análisis B en las frases cuya grabación inglesa ya estaba en el rango de nivel del español antes de la ganancia; sin Holm ni veredicto; no sustituye al análisis principal",
    }
    p1.write_json(out_json, out)
    out_md.write_text(render(out), encoding="utf-8")
    print(json.dumps({"n_english_samples": len(manifest), "n_at_or_above_threshold": len(keep), "receivers": list(results)}, ensure_ascii=False))
    return 0


def _ci(ci: Any) -> str:
    return "—" if not ci else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _d(v: Any) -> str:
    return "—" if v is None else f"{v:+.4f}"


def render(s: dict[str, Any]) -> str:
    lines = [f"# E03 · Anexo 01 · Sensibilidad al nivel original del inglés ({s['amendment_id']})", "", f"Subconjunto: frases cuya grabación inglesa tenía una RMS original ≥ {s['threshold_min_original_rms_dbfs']} dBFS ({s['n_english_at_or_above_threshold']} de {s['n_english_samples']} audios ingleses). Bootstrap por frase, {s['bootstrap']['n_boot']} réplicas; sin Holm ni veredicto.", ""]
    for receiver, cs in s["results"].items():
        lines += [f"## {receiver}", "", "| Contraste | Δ WER es − en (subconjunto) | IC 95 % | n | Δ WER (todas) | Δ CER es − en (subconjunto) | IC 95 % | n |", "|---|---|---|---|---|---|---|---|"]
        for cid, e in cs.items():
            w, c = e["wer"], e["cer"]
            lines.append(f"| {cid} | {_d(w.get('diff_mean'))} | {_ci(w.get('ci95'))} | {w.get('n_sentences')} | {_d(w.get('diff_mean_full'))} | {_d(c.get('diff_mean'))} | {_ci(c.get('ci95'))} | {c.get('n_sentences')} |")
        lines.append("")
    lines.append(f"Lectura: {s['framing']}.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
