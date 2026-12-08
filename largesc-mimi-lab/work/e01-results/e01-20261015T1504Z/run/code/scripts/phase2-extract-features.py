"""Fase 2A · Extracción de señales del receptor por (audio, condición) a partir de transcripciones ASR ya existentes.

Para cada audio del split (``validation`` o ``eval``) y cada condición pedida, toma las R repeticiones ASR,
normaliza el texto, obtiene ``predict_proba`` del clasificador de Fase 1 (TF-IDF + regresión logística), promedia
las probabilidades entre repeticiones, aplica voto mayoritario y calcula las señales que el receptor puede
observar sin referencia (``receiver_features``: p_max, margen, entropía, longitud, repetición, avg_logprob,
no_speech_prob, compression_ratio). Guarda también la etiqueta verdadera **solo para evaluar**: la simulación
de la política recibe únicamente el diccionario ``features``.

Entradas reutilizadas (hash registrado): manifiesto de corpus, modelo del receptor, JSONL de ASR, ``mimi_codes8.npy``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2 as p2  # noqa: E402

COND_TO_K = {"mimi_k1": 1, "mimi_k2": 2, "mimi_k4": 4, "mimi_k8": 8}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1-run", required=True, help="run/ de la Fase 1 (manifiesto, receptor, variantes eval)")
    parser.add_argument("--split", choices=("validation", "eval"), required=True)
    parser.add_argument("--asr", action="append", required=True, help="JSONL de ASR (repetible)")
    parser.add_argument("--variants-dir", default=None, help="Directorio variants/ con <sample_id>/mimi_codes8.npy (por defecto el de Fase 1)")
    parser.add_argument("--conditions", nargs="+", default=["mimi_k1", "mimi_k2", "mimi_k4", "mimi_k8", "original", "opus_6k", "opus_12k", "opus_24k"])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    import joblib

    run = Path(args.phase1_run).resolve()
    manifest = {r["sample_id"]: r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["dataset"] == "minds14" and r["role"] == args.split}
    model_path = run / "receiver" / "model.joblib"
    model = joblib.load(model_path)
    classes = [str(c) for c in model.classes_]
    variants_dir = Path(args.variants_dir).resolve() if args.variants_dir else run / "variants"
    asr_rows: list[dict[str, Any]] = []
    inputs = {"corpus_manifest": p1.sha256_file(run / "corpus" / "corpus_manifest.jsonl"), "model": p1.sha256_file(model_path), "asr": {}}
    for path in args.asr:
        full = Path(path)
        asr_rows += p1.read_jsonl(full)
        inputs["asr"][full.name] = p1.sha256_file(full)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in asr_rows:
        if row["sample_id"] in manifest and row["condition"] in args.conditions:
            grouped[(row["sample_id"], row["condition"])].append(row)
    out_rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for sample_id in sorted(manifest):
        row = manifest[sample_id]
        codes_path = variants_dir / sample_id / "mimi_codes8.npy"
        codes_sha = p1.sha256_file(codes_path) if codes_path.is_file() else None
        n_frames = int(np.load(codes_path).shape[1]) if codes_path.is_file() else None
        for condition in args.conditions:
            reps = sorted(grouped.get((sample_id, condition), []), key=lambda r: int(r["rep"]))
            if len(reps) != args.reps or any(r.get("text") is None for r in reps):
                missing.append(f"{sample_id}:{condition}:{len(reps)}")
                continue
            texts = [p1.normalize_text(r.get("text") or "") for r in reps]
            probs = np.asarray(model.predict_proba([t if t else " " for t in texts]), dtype=np.float64)
            mean_probs = probs.mean(axis=0)
            rep_preds = [classes[int(np.argmax(p))] for p in probs]
            outcome = p1.intent_outcome(rep_preds, texts, row["intent"])
            signals = {key: _mean([r.get(key) for r in reps]) for key in ("avg_logprob_mean", "no_speech_prob_mean", "compression_ratio_mean")}
            k = COND_TO_K.get(condition)
            features = p2.receiver_features(mean_probs, texts[0], signals, stage_k=k or 8)
            out_rows.append(
                {
                    "sample_id": sample_id,
                    "split": args.split,
                    "dataset": row["dataset"],
                    "condition": condition,
                    "k": k,
                    "duration_seconds": row["duration_seconds"],
                    "canonical_samples": row["canonical_samples"],
                    "n_frames": n_frames,
                    "codes8_sha256": codes_sha,
                    "n_reps": len(reps),
                    "texts_normalized": texts,
                    "identical_asr_outputs": len(set(texts)) == 1,
                    "rep_predictions": rep_preds,
                    "vote_prediction": outcome["prediction"],
                    "vote_unstable": outcome["unstable"],
                    "mean_probs": [float(v) for v in mean_probs],
                    "classes": classes,
                    "argmax_mean_probs": classes[int(np.argmax(mean_probs))],
                    "asr_signals": signals,
                    "features": features,
                    "intent_truth": row["intent"],
                    "vote_correct": outcome["correct"],
                }
            )
    out = Path(args.out)
    p1.write_jsonl(out, out_rows)
    report = {"kind": "phase2-features", "split": args.split, "created_utc": p1.utc_now_iso(), "inputs": inputs, "samples": len(manifest), "rows": len(out_rows), "conditions": args.conditions, "missing_pairs": missing, "classes": classes, "environment": p1.environment_snapshot(("numpy", "sklearn", "joblib"))}
    p1.write_json(out.with_suffix(".report.json"), report)
    print(json.dumps({"rows": len(out_rows), "samples": len(manifest), "missing": len(missing), "missing_examples": missing[:5]}, ensure_ascii=False, indent=2))
    return 0 if not missing else 1


def _mean(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


if __name__ == "__main__":
    raise SystemExit(main())
