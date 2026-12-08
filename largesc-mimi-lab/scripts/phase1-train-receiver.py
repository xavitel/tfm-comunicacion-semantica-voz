"""Fase 1 · Entrenador y verificador del receptor textual de intención (entorno auxiliar, scikit-learn).

Baseline determinista fijado por el encargo:

    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=<seed>)

Entrena con ``corpus/minds14_train_text.jsonl`` (texto normalizado, 14 etiquetas oficiales) y calcula la
**puerta 1** sobre ``corpus/minds14_validation_text.jsonl`` (texto de referencia del dataset → clasificador,
≥ 80 %). No mira nunca las muestras de evaluación selladas. Persiste el pipeline (joblib), la
configuración, las versiones, la matriz de confusión y un diagnóstico de validación cruzada sobre
entrenamiento. La puerta 2 (audio original de validación → ASR → clasificador) la calcula
``phase1-evaluate.py --mode gates`` con las transcripciones ASR.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--gate1-threshold", type=float, default=0.80)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _utf8_stdout()
    run_dir = Path(args.run_dir).resolve()
    corpus_dir, out_dir = run_dir / "corpus", run_dir / "receiver"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    import joblib
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline

    train = p1.read_jsonl(corpus_dir / "minds14_train_text.jsonl")
    validation = p1.read_jsonl(corpus_dir / "minds14_validation_text.jsonl")
    labels = list(p1.MINDS14_INTENTS)
    x_train = [r["norm_text"] for r in train]
    y_train = [r["intent"] for r in train]
    x_val = [r["norm_text"] for r in validation]
    y_val = [r["intent"] for r in validation]

    config = {
        "vectorizer": {"class": "TfidfVectorizer", "analyzer": "char_wb", "ngram_range": [3, 5], "min_df": 2, "sublinear_tf": True},
        "classifier": {"class": "LogisticRegression", "max_iter": 2000, "class_weight": "balanced", "random_state": args.seed, "solver": "lbfgs (por defecto)"},
        "input": "texto normalizado (phase1.normalize_text)",
        "labels": labels,
        "seed": args.seed,
        "gate1_threshold": args.gate1_threshold,
        "no_tuning_note": "Sin ajuste de hiperparámetros; configuración fijada a priori. Las muestras de evaluación selladas no se usan aquí.",
    }
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
            ("logreg", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)),
        ]
    )
    pipeline.fit(x_train, y_train)
    val_pred = list(pipeline.predict(x_val))
    accuracy = float(np.mean([p == t for p, t in zip(val_pred, y_val)])) if y_val else None
    f1 = p1.macro_f1(y_val, val_pred, labels)
    matrix, rows, cols = p1.confusion_matrix(y_val, val_pred, labels, extra_pred_labels=())
    gate1 = p1.gate_result("gate1_reference_text_to_classifier", accuracy, args.gate1_threshold, "Accuracy de intención sobre texto de referencia del dataset (validación, no evaluación) → clasificador")
    acc_ci = p1.bootstrap_ci([1.0 if p == t else 0.0 for p, t in zip(val_pred, y_val)], seed=args.seed)

    cv: dict[str, Any] = {"folds": args.cv_folds, "note": "Diagnóstico sobre entrenamiento; no es puerta"}
    try:
        min_count = min(np.bincount([labels.index(y) for y in y_train], minlength=len(labels)))
        folds = int(min(args.cv_folds, max(2, min_count)))
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)
        cv_pred = cross_val_predict(pipeline, x_train, y_train, cv=skf)
        cv.update({"folds_used": folds, "accuracy": float(np.mean(cv_pred == np.asarray(y_train))), "macro_f1": p1.macro_f1(y_train, list(cv_pred), labels)})
    except Exception as exc:  # noqa: BLE001
        cv["error"] = f"{type(exc).__name__}: {exc}"[:200]

    model_path = out_dir / "model.joblib"
    joblib.dump(pipeline, model_path)
    np.savetxt(out_dir / "confusion_validation_text.csv", matrix, fmt="%d", delimiter=",", header="rows=truth:" + "|".join(rows) + " cols=pred:" + "|".join(cols), comments="# ")
    report = {
        "kind": "phase1-intent-receiver",
        "title": p1.PHASE_TITLE,
        "created_utc": p1.utc_now_iso(),
        "environment": p1.environment_snapshot(("numpy", "scipy", "sklearn", "joblib")),
        "sklearn_version": sklearn.__version__,
        "config": config,
        "data": {
            "train_rows": len(train),
            "train_per_class": {c: y_train.count(c) for c in labels},
            "train_rows_without_audio_qc": sum(1 for r in train if not r.get("qc_ok", True)),
            "validation_rows": len(validation),
            "validation_per_class": {c: y_val.count(c) for c in labels},
            "vocabulary_size": int(len(pipeline.named_steps["tfidf"].vocabulary_)),
        },
        "validation_text": {
            "accuracy": accuracy,
            "accuracy_bootstrap_ci95": acc_ci,
            "macro_f1": f1,
            "per_class": p1.per_class_accuracy(y_val, val_pred, labels),
            "confusion_rows_truth": rows,
            "confusion_cols_pred": cols,
            "confusion": matrix.tolist(),
            "predictions": [{"uid": r["uid"], "truth": t, "pred": p} for r, t, p in zip(validation, y_val, val_pred)],
        },
        "cross_validation_train": cv,
        "gates": {"gate1": gate1},
        "model_file": model_path.relative_to(run_dir).as_posix(),
        "model_sha256": p1.sha256_file(model_path),
        "elapsed_seconds": time.perf_counter() - started,
        "status": "passed" if gate1["passed"] else "gate1_failed",
    }
    p1.write_json(out_dir / "receiver_report.json", report)
    p1.write_json(out_dir / "labels.json", {"labels": labels})
    print(json.dumps({"status": report["status"], "gate1": gate1, "macro_f1": f1, "cv": cv, "train_rows": len(train), "validation_rows": len(validation)}, ensure_ascii=False, indent=2))
    return 0 if gate1["passed"] else 4


def _utf8_stdout() -> None:
    """Salida UTF-8 también en consolas cp1252 (Windows); en Linux no cambia nada."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
