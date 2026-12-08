"""Fase 2A · Validación externa con el corpus privado curado (solo local; nada se publica).

Entradas: snapshot del curador (transcripción literal humana, elementos críticos aceptados/editados, hablante
seudonimizado, condición de grabación) y los resultados del trabajo AWS (variantes MIMI/Opus + ASR ×3).
Salidas en ``private/``: tabla larga por clip × condición (WER/CER frente a la transcripción humana, recall de
elementos críticos estricto y flexible, éxito de enunciado), agregados por condición, tipo de ítem, condición de
grabación y hablante (descriptivo), ejemplos auditables, galería privada etiquetada ``PRIVATE – DO NOT PUBLISH`` y un
``summary_sanitized.json`` con agregados sin texto para citar en el informe.
La política bancaria MInDS **no** se usa como resultado: opcionalmente se registran sus probabilidades como
exploración fuera de dominio, etiquetadas así.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2 as p2  # noqa: E402

PRIVATE_LABEL = "PRIVATE – DO NOT PUBLISH"
ITEM_TYPES = ("negation", "number", "quantity", "currency", "date", "time", "person", "place", "org", "entity", "action")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--vm-results", required=True, help="private/vm-results con variants/ y asr/campaign.jsonl")
    parser.add_argument("--out-dir", required=True, help="private/eval")
    parser.add_argument("--model", default=None, help="model.joblib de Fase 1 para la exploración fuera de dominio (opcional)")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--no-gallery", dest="gallery", action="store_false", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    snapshot = Path(args.snapshot).resolve()
    vm = Path(args.vm_results).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = {r["clip_id"]: r for r in p1.read_jsonl(snapshot / "manifest.jsonl")}
    asr_rows = p1.read_jsonl(vm / "asr" / "campaign.jsonl")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in asr_rows:
        grouped[(r["sample_id"], r["condition"])].append(r)
    model = None
    if args.model:
        import joblib

        model = joblib.load(args.model)
    long_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    item_rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for clip_id in sorted(clips):
        clip = clips[clip_id]
        reference = clip["transcript"]
        items = clip["critical_items"]
        state_path = vm / "variants" / clip_id / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
        for condition in p1.CONDITIONS:
            reps = sorted(grouped.get((clip_id, condition), []), key=lambda r: int(r["rep"]))
            if len(reps) != args.reps or any(r.get("text") is None for r in reps):
                missing.append(f"{clip_id}:{condition}:{len(reps)}")
                continue
            texts = [p1.normalize_text(r["text"]) for r in reps]
            metrics = [p1.wer_cer(reference, t) for t in texts]
            crit = [p2.evaluate_critical_items(items, t) for t in texts]
            for rep, t, m, c in zip(reps, texts, metrics, crit):
                long_rows.append({"clip_id": clip_id, "speaker_id": clip["speaker_id"], "recording_condition": clip["recording_condition"], "condition": condition, "rep": int(rep["rep"]), "hypothesis_normalized": t, "wer": m["wer"], "cer": m["cer"], "hyp_ref_word_ratio": m["hyp_ref_word_ratio"], "empty": m["empty_hypothesis"], "n_items": c["n_items"], "strict_hits": c["strict_hits"], "soft_hits": c["soft_hits"], "utterance_success_strict": c["utterance_success_strict"], "utterance_success_soft": c["utterance_success_soft"], "avg_logprob_mean": rep.get("avg_logprob_mean"), "compression_ratio_mean": rep.get("compression_ratio_mean")})
            # por clip×condición: mediana de WER/CER; ítems evaluados sobre la hipótesis de la repetición 1 (idénticas en la práctica)
            c1 = crit[0]
            ood = None
            if model is not None:
                probs = np.asarray(model.predict_proba([texts[0] or " "]))[0]
                ood = {"label": "OUT-OF-DOMAIN (clasificador bancario MInDS-14; no es un resultado)", "p_max": float(probs.max()), "argmax": str(model.classes_[int(probs.argmax())])}
            signal = state.get("files", {}).get(condition, {})
            pair_rows.append({"clip_id": clip_id, "speaker_id": clip["speaker_id"], "recording_condition": clip["recording_condition"], "duration_ms": clip["duration_ms"], "condition": condition, "family": p1.condition_rate_info(condition)["family"], "nominal_bps": p1.condition_rate_info(condition)["nominal_bps"], "wer_median": float(np.median([m["wer"] for m in metrics])), "cer_median": float(np.median([m["cer"] for m in metrics])), "identical_asr_outputs": len(set(texts)) == 1, "n_items": c1["n_items"], "strict_hits": c1["strict_hits"], "soft_hits": c1["soft_hits"], "utterance_success_strict": c1["utterance_success_strict"], "utterance_success_soft": c1["utterance_success_soft"], "hypothesis_rep1": texts[0], "reference_normalized": p1.normalize_text(reference), "si_sdr_db_diagnostic": signal.get("si_sdr_db_diagnostic"), "ood_exploratory": ood})
            for item, res in zip(items, c1["items"]):
                item_rows.append({"clip_id": clip_id, "condition": condition, "type": item["type"], "item_text": item["text"], "item_normalized": item.get("normalized"), "strict": res["strict"], "soft": res["soft"], "hypothesis_rep1": texts[0]})
    if missing:
        print(json.dumps({"missing_pairs": missing[:10], "count": len(missing)}, indent=2))
    _write_csv(out_dir / "long_table_private.csv", long_rows)
    _write_csv(out_dir / "per_clip_condition_private.csv", [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v) for k, v in r.items()} for r in pair_rows])
    _write_csv(out_dir / "critical_items_private.csv", item_rows)

    # ---- Agregados (sin texto) para el informe
    n_clips = len(clips)
    conditions_summary: dict[str, Any] = {}
    for condition in p1.CONDITIONS:
        prs = [p for p in pair_rows if p["condition"] == condition]
        irs = [i for i in item_rows if i["condition"] == condition]
        with_items = [p for p in prs if p["n_items"]]
        conditions_summary[condition] = {
            **{k: v for k, v in p1.condition_rate_info(condition).items() if k in ("family", "nominal_bps", "rate_kind")},
            "n_clips": len(prs),
            "wer": {**p1.summarize_distribution([p["wer_median"] for p in prs]), "mean_ci95": p1.bootstrap_ci([p["wer_median"] for p in prs])},
            "cer": {**p1.summarize_distribution([p["cer_median"] for p in prs]), "mean_ci95": p1.bootstrap_ci([p["cer_median"] for p in prs])},
            "fraction_wer_ge_1": float(np.mean([p["wer_median"] >= 1 for p in prs])) if prs else None,
            "critical_items_total": len(irs),
            "critical_recall_strict": (sum(1 for i in irs if i["strict"]) / len(irs)) if irs else None,
            "critical_recall_strict_wilson": p2.wilson_interval(sum(1 for i in irs if i["strict"]), len(irs)),
            "critical_recall_soft": (sum(1 for i in irs if i["soft"]) / len(irs)) if irs else None,
            "recall_strict_by_type": {t: {"n": sum(1 for i in irs if i["type"] == t), "hits": sum(1 for i in irs if i["type"] == t and i["strict"])} for t in ITEM_TYPES if any(i["type"] == t for i in irs)},
            "recall_soft_by_type": {t: {"n": sum(1 for i in irs if i["type"] == t), "hits": sum(1 for i in irs if i["type"] == t and i["soft"])} for t in ITEM_TYPES if any(i["type"] == t for i in irs)},
            "utterance_success_strict": {"n_with_items": len(with_items), "success": sum(1 for p in with_items if p["utterance_success_strict"]), "wilson": p2.wilson_interval(sum(1 for p in with_items if p["utterance_success_strict"]), len(with_items))},
            "utterance_success_soft": {"n_with_items": len(with_items), "success": sum(1 for p in with_items if p["utterance_success_soft"])},
            "by_recording_condition": {rc: {"n": sum(1 for p in prs if p["recording_condition"] == rc), "wer_mean": float(np.mean([p["wer_median"] for p in prs if p["recording_condition"] == rc])), "critical_recall_strict": _ratio([i for i in irs if clips[i["clip_id"]]["recording_condition"] == rc], "strict")} for rc in sorted({p["recording_condition"] for p in prs})},
            "by_speaker_descriptive": {sp: {"n": sum(1 for p in prs if p["speaker_id"] == sp), "wer_mean": float(np.mean([p["wer_median"] for p in prs if p["speaker_id"] == sp])), "critical_recall_strict": _ratio([i for i in irs if clips[i["clip_id"]]["speaker_id"] == sp], "strict")} for sp in sorted({p["speaker_id"] for p in prs})},
            "identical_asr_outputs_fraction": float(np.mean([p["identical_asr_outputs"] for p in prs])) if prs else None,
            "ood_p_max_mean_exploratory": float(np.mean([p["ood_exploratory"]["p_max"] for p in prs if p["ood_exploratory"]])) if model is not None and prs else None,
        }
    # Ejemplos auditables (con texto: SOLO en private/)
    examples = build_examples(pair_rows, item_rows, clips)
    p1.write_json(out_dir / "examples_private.json", examples)
    (out_dir / "examples_private.md").write_text(render_examples(examples), encoding="utf-8")
    summary_private = {"kind": "phase2a-private-external-validation", "label": PRIVATE_LABEL, "created_utc": p1.utc_now_iso(), "snapshot": snapshot.name, "n_clips": n_clips, "n_items": sum(len(c["critical_items"]) for c in clips.values()), "speakers": dict(Counter(c["speaker_id"] for c in clips.values())), "recording_conditions": dict(Counter(c["recording_condition"] for c in clips.values())), "item_types": dict(Counter(i["type"] for c in clips.values() for i in c["critical_items"])), "total_audio_seconds": sum(c["duration_ms"] for c in clips.values()) / 1000, "conditions": conditions_summary, "missing_pairs": missing, "measures": {"critical_recall_strict": "coincidencia exacta y contigua de los tokens normalizados del ítem en la hipótesis normalizada (principal)", "critical_recall_soft": p2.critical_recall_soft.__doc__.strip(), "utterance_success": "todos los ítems aceptados/editados del clip preservados (estricto)"}, "intent_note": "Las etiquetas 'intent' privadas no forman una taxonomía consistente (variantes ortográficas, valores nulos) y no se usan como tarea supervisada. La política bancaria MInDS no es válida fuera de dominio; sus probabilidades solo se registran como exploración etiquetada OUT-OF-DOMAIN.", "examples_count": {k: len(v) for k, v in examples.items()}}
    p1.write_json(out_dir / "summary_private.json", summary_private)
    sanitized = {k: v for k, v in summary_private.items() if k not in ("examples_count",)}
    sanitized["note"] = "Agregados sin transcripciones ni nombres; los ejemplos con texto quedan solo en private/. Identificadores: clip-NNNNNN y seudónimos spk-NNN."
    sanitized["examples_sanitized"] = sanitize_examples(examples)
    p1.write_json(out_dir / "summary_sanitized.json", sanitized)
    (out_dir / "SUMMARY_PRIVATE.md").write_text(render_summary(summary_private), encoding="utf-8")
    if args.gallery:
        try:
            summary_private["gallery"] = build_gallery(out_dir.parent / "gallery", vm, clips, pair_rows)
            p1.write_json(out_dir / "summary_private.json", summary_private)
        except Exception as exc:  # noqa: BLE001
            print("gallery error", type(exc).__name__, exc)
    print(json.dumps({"n_clips": n_clips, "missing": len(missing), "conditions": {c: {"wer": round(v["wer"]["mean"], 3), "recall_strict": v["critical_recall_strict"], "recall_soft": v["critical_recall_soft"], "utt_success": f"{v['utterance_success_strict']['success']}/{v['utterance_success_strict']['n_with_items']}"} for c, v in conditions_summary.items()}}, ensure_ascii=False, indent=2))
    return 0 if not missing else 1


def _ratio(items: list[dict[str, Any]], key: str) -> float | None:
    return (sum(1 for i in items if i[key]) / len(items)) if items else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in keys})


def build_examples(pair_rows: list[dict[str, Any]], item_rows: list[dict[str, Any]], clips: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by = {(p["clip_id"], p["condition"]): p for p in pair_rows}
    ex: dict[str, list[dict[str, Any]]] = {"degraded_text_items_preserved": [], "negation_lost": [], "number_altered_or_lost": [], "person_place_entity_lost": [], "asr_hallucination": []}
    for p in pair_rows:
        if p["condition"] == "original":
            continue
        if p["n_items"] and p["utterance_success_strict"] and p["wer_median"] >= 0.3:
            ex["degraded_text_items_preserved"].append(_ex(p, clips))
        if p["wer_median"] >= 1.0 and len(p["hypothesis_rep1"].split()) >= 3:
            ex["asr_hallucination"].append(_ex(p, clips))
    for i in item_rows:
        if i["condition"] == "original" or i["strict"]:
            continue
        p = by[(i["clip_id"], i["condition"])]
        entry = {**_ex(p, clips), "item_type": i["type"], "item_text": i["item_text"], "soft_recovered": i["soft"]}
        if i["type"] == "negation":
            ex["negation_lost"].append(entry)
        elif i["type"] in ("number", "quantity", "currency"):
            ex["number_altered_or_lost"].append(entry)
        elif i["type"] in ("person", "place", "entity", "org"):
            ex["person_place_entity_lost"].append(entry)
    for key in ex:
        ex[key] = ex[key][:12]
    return ex


def _ex(p: dict[str, Any], clips: dict[str, Any]) -> dict[str, Any]:
    return {"clip_id": p["clip_id"], "speaker_id": p["speaker_id"], "condition": p["condition"], "wer": round(p["wer_median"], 3), "reference_normalized": p["reference_normalized"], "hypothesis_rep1": p["hypothesis_rep1"], "strict_hits": p["strict_hits"], "n_items": p["n_items"]}


def sanitize_examples(examples: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Versión sin texto: solo identificadores, condición, tipo de ítem y WER."""
    out: dict[str, list[dict[str, Any]]] = {}
    for key, rows in examples.items():
        out[key] = [{k: v for k, v in r.items() if k in ("clip_id", "speaker_id", "condition", "wer", "item_type", "soft_recovered", "strict_hits", "n_items")} for r in rows]
    return out


def render_examples(examples: dict[str, list[dict[str, Any]]]) -> str:
    lines = [f"# Ejemplos auditables · corpus privado · {PRIVATE_LABEL}", ""]
    titles = {"degraded_text_items_preserved": "Texto degradado pero elementos críticos conservados (estricto)", "negation_lost": "Pérdida de negación", "number_altered_or_lost": "Pérdida o alteración de número/cantidad", "person_place_entity_lost": "Pérdida de persona, entidad o lugar", "asr_hallucination": "Alucinación introducida por el ASR (WER ≥ 1)"}
    for key, rows in examples.items():
        lines += [f"## {titles[key]} ({len(rows)})", ""]
        if not rows:
            lines += ["Sin casos.", ""]
            continue
        for r in rows:
            lines += [f"- `{r['clip_id']}` ({r['speaker_id']}, {r['condition']}, WER {r['wer']})" + (f" · ítem **{r['item_type']}**: «{r['item_text']}»" + (" (recuperado en flexible)" if r.get("soft_recovered") else "") if "item_type" in r else ""), f"  - referencia: {r['reference_normalized']}", f"  - hipótesis: {r['hypothesis_rep1']}"]
        lines.append("")
    return "\n".join(lines) + "\n"


def render_summary(s: dict[str, Any]) -> str:
    lines = [f"# Validación externa · corpus privado · {s['label']}", "", f"Snapshot `{s['snapshot']}` · {s['n_clips']} clips `included` · {s['n_items']} elementos críticos · {s['total_audio_seconds']:.1f} s · hablantes {s['speakers']} · condiciones {s['recording_conditions']} · tipos {s['item_types']}.", "", s["intent_note"], "", "| Condición | WER medio [IC] | CER medio | % WER ≥ 1 | Recall estricto [Wilson] | Recall flexible | Éxito de enunciado (estricto) |", "|---|---|---|---|---|---|---|"]
    for c, v in s["conditions"].items():
        w = v["wer"]
        rs = v["critical_recall_strict_wilson"]
        us = v["utterance_success_strict"]
        lines.append(f"| {c} | {w['mean']:.3f} [{w['mean_ci95']['ci_low']:.3f}, {w['mean_ci95']['ci_high']:.3f}] | {v['cer']['mean']:.3f} | {100 * v['fraction_wer_ge_1']:.0f} % | {v['critical_recall_strict']:.3f} [{rs['ci_low']:.3f}, {rs['ci_high']:.3f}] | {v['critical_recall_soft']:.3f} | {us['success']}/{us['n_with_items']} |")
    lines += ["", "## Recall estricto por tipo de ítem", "", "| Condición | " + " | ".join(ITEM_TYPES) + " |", "|---|" + "---|" * len(ITEM_TYPES)]
    for c, v in s["conditions"].items():
        cells = []
        for t in ITEM_TYPES:
            d = v["recall_strict_by_type"].get(t)
            cells.append(f"{d['hits']}/{d['n']}" if d else "—")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += ["", "## Por condición de grabación (recall estricto, WER medio)", ""]
    for c, v in s["conditions"].items():
        lines.append(f"- {c}: " + "; ".join(f"{rc}: n={d['n']}, WER {d['wer_mean']:.3f}, recall {d['critical_recall_strict'] if d['critical_recall_strict'] is None else round(d['critical_recall_strict'], 3)}" for rc, d in v["by_recording_condition"].items()))
    lines += ["", "## Por hablante seudonimizado (solo descriptivo)", ""]
    for c, v in s["conditions"].items():
        lines.append(f"- {c}: " + "; ".join(f"{sp}: n={d['n']}, WER {d['wer_mean']:.3f}, recall {d['critical_recall_strict'] if d['critical_recall_strict'] is None else round(d['critical_recall_strict'], 3)}" for sp, d in v["by_speaker_descriptive"].items()))
    lines += ["", f"Ejemplos con texto: `examples_private.md` (privado). Galería privada: `../gallery/GALLERY_PRIVATE.md`.", ""]
    return "\n".join(lines) + "\n"


def build_gallery(gallery_dir: Path, vm: Path, clips: dict[str, Any], pair_rows: list[dict[str, Any]]) -> dict[str, Any]:
    gallery_dir.mkdir(parents=True, exist_ok=True)
    by = {(p["clip_id"], p["condition"]): p for p in pair_rows}
    lines = [f"# Galería privada · {PRIVATE_LABEL}", "", "Clips del snapshot curado `included`; identificadores `clip-NNNNNN` y seudónimos `spk-NNN`. No copiar a ningún paquete público ni prefijo S3 compartido.", ""]
    copied = 0
    for clip_id in sorted(clips):
        clip = clips[clip_id]
        target = gallery_dir / clip_id
        target.mkdir(exist_ok=True)
        lines += [f"## {clip_id} · {clip['speaker_id']} · {clip['recording_condition']} · {clip['duration_ms'] / 1000:.1f} s · {PRIVATE_LABEL}", "", f"- Transcripción humana: {clip['transcript']}", f"- Elementos críticos: " + ", ".join(f"{i['type']}:«{i['text']}»" for i in clip["critical_items"]) if clip["critical_items"] else "- Sin elementos críticos", "", "| Condición | WER | Ítems estrictos | Hipótesis ASR (rep. 1) | Archivo |", "|---|---|---|---|---|"]
        for cond in p1.CONDITIONS:
            src = vm / "variants" / clip_id / f"{cond}.wav"
            name = f"{clip_id}__{cond}__PRIVATE.wav"
            if src.is_file():
                shutil.copyfile(src, target / name)
                copied += 1
            p = by.get((clip_id, cond))
            if p:
                lines.append(f"| {cond} | {p['wer_median']:.3f} | {p['strict_hits']}/{p['n_items']} | {p['hypothesis_rep1'][:100]} | `{clip_id}/{name}` |")
        lines.append("")
    (gallery_dir / "GALLERY_PRIVATE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (gallery_dir / "PRIVATE_DO_NOT_PUBLISH.txt").write_text(f"{PRIVATE_LABEL}\nAudio privado autorizado solo para investigación interna de VoiceExp. publication_allowed=false.\n", encoding="utf-8")
    return {"dir": str(gallery_dir), "files_copied": copied}


if __name__ == "__main__":
    raise SystemExit(main())
