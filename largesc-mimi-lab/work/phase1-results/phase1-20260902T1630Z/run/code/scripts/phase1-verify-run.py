"""Fase 1 · Verificador final de una ejecución (sin torch, sin red).

Gates (fallar ⇒ ``ok=False``, exit 1):
  - Manifiesto presente; conteos esperados por dataset y rol (FLEURS eval, MInDS eval y validación).
  - Cada audio del manifiesto: fuente y canónico existen, no vacíos, SHA-256 coinciden; canónico mono
    24 kHz PCM16, finito, no silencioso.
  - Sin solapamiento entre eval / validación / entrenamiento por uid, hash de audio fuente y texto
    normalizado (recalculado desde los ficheros de texto).
  - Variantes: por cada audio eval, ``state.json`` en ``ok`` y las 8 condiciones con archivo presente, hash
    correcto, finito, no vacío, no silencioso y duración coherente; ``mimi_codes8.npy`` entero ``[8, T]`` con
    T = ⌈muestras/1920⌉ e índices en [0, 2048).
  - ASR: exactamente ``reps`` repeticiones con texto no nulo por (audio, condición) en la campaña y por
    audio de validación (condición original).
  - Evaluación (si se exige): tabla larga, agregados, resumen, figuras; métricas finitas.
  - ``SHA256SUMS`` verificado si existe.
Diagnósticos: conteos, tamaños, avisos.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

MIMI_FRAME_SIZE = 1920
MIMI_CARDINALITY = 2048


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--expect-fleurs", type=int, default=None)
    parser.add_argument("--expect-minds", type=int, default=None)
    parser.add_argument("--expect-validation", type=int, default=None)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--require-eval", action="store_true", default=False)
    parser.add_argument("--require-asr", action="store_true", default=False)
    parser.add_argument("--require-variants", action="store_true", default=False)
    parser.add_argument("--out", default=None, help="Por defecto <run-dir>/verification/verification.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _utf8_stdout()
    run_dir = Path(args.run_dir).resolve()
    result = verify_run(run_dir, expect_fleurs=args.expect_fleurs, expect_minds=args.expect_minds, expect_validation=args.expect_validation, reps=args.reps, require_eval=args.require_eval, require_asr=args.require_asr, require_variants=args.require_variants)
    out = Path(args.out) if args.out else run_dir / "verification" / "verification.json"
    p1.write_json(out, result)
    print(json.dumps({"ok": result["ok"], "gates_failed": result["gates_failed"], "counts": result["diagnostics"].get("counts")}, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def verify_run(run_dir: Path, *, expect_fleurs: int | None, expect_minds: int | None, expect_validation: int | None, reps: int, require_eval: bool, require_asr: bool, require_variants: bool) -> dict[str, Any]:
    gates: dict[str, bool] = {}
    diagnostics: dict[str, Any] = {"warnings": [], "counts": {}}
    corpus = run_dir / "corpus"
    manifest_path = corpus / "corpus_manifest.jsonl"
    gates["manifest_exists"] = manifest_path.is_file()
    rows = p1.read_jsonl(manifest_path) if gates["manifest_exists"] else []
    fleurs_eval = [r for r in rows if r["dataset"] == "fleurs" and r["role"] == "eval"]
    minds_eval = [r for r in rows if r["dataset"] == "minds14" and r["role"] == "eval"]
    minds_val = [r for r in rows if r["dataset"] == "minds14" and r["role"] == "validation"]
    diagnostics["counts"].update({"fleurs_eval": len(fleurs_eval), "minds14_eval": len(minds_eval), "minds14_validation": len(minds_val)})
    if expect_fleurs is not None:
        gates["count_fleurs_eval"] = len(fleurs_eval) == expect_fleurs
    if expect_minds is not None:
        gates["count_minds14_eval"] = len(minds_eval) == expect_minds
        per_class = {c: sum(1 for r in minds_eval if r["intent"] == c) for c in p1.MINDS14_INTENTS}
        diagnostics["minds14_eval_per_class"] = per_class
        present = [v for v in per_class.values() if v]
        gates["minds14_eval_balanced"] = bool(present) and len(set(present)) == 1
    if expect_validation is not None:
        gates["count_minds14_validation"] = len(minds_val) == expect_validation
    gates["sample_ids_unique"] = len({r["sample_id"] for r in rows}) == len(rows)

    # Archivos del corpus
    bad_files: list[str] = []
    for r in rows:
        for key, hash_key in (("source_file", "source_sha256"), ("canonical_file", "canonical_sha256")):
            path = run_dir / r[key]
            if not path.is_file() or path.stat().st_size == 0:
                bad_files.append(f"{r['sample_id']}:{key}:missing_or_empty")
                continue
            if p1.sha256_file(path) != r[hash_key]:
                bad_files.append(f"{r['sample_id']}:{key}:sha256_mismatch")
        try:
            info = sf.info(str(run_dir / r["canonical_file"]))
            if info.samplerate != p1.CANONICAL_SAMPLE_RATE or info.channels != 1 or info.subtype != "PCM_16":
                bad_files.append(f"{r['sample_id']}:canonical:format {info.samplerate}/{info.channels}/{info.subtype}")
            audio, _ = sf.read(str(run_dir / r["canonical_file"]), dtype="float32")
            if audio.size == 0 or not np.all(np.isfinite(audio)) or p1.rms_dbfs(audio) <= -60.0:
                bad_files.append(f"{r['sample_id']}:canonical:empty_nan_or_silent")
        except Exception as exc:  # noqa: BLE001
            bad_files.append(f"{r['sample_id']}:canonical:unreadable {type(exc).__name__}")
    gates["corpus_files_valid"] = not bad_files
    diagnostics["corpus_bad_files"] = bad_files[:50]

    # Solapamientos recalculados
    splits: dict[str, list[dict[str, Any]]] = {}
    for name in ("eval", "validation", "train"):
        path = corpus / f"minds14_{name}_text.jsonl"
        if path.is_file():
            splits[name] = p1.read_jsonl(path)
    if splits:
        overlap = p1.check_overlaps(splits)
        gates["no_overlap_minds14"] = overlap["ok"]
        diagnostics["overlap"] = {"counts": overlap["counts"], "overlaps": overlap["overlaps"][:20]}
        split_manifest = corpus / "split_manifest.json"
        gates["split_manifest_exists"] = split_manifest.is_file()
    fleurs_ids = [r["uid"] for r in fleurs_eval]
    gates["fleurs_unique_sentences"] = len({r["sentence_id"] for r in fleurs_eval}) == len(fleurs_eval)

    # Variantes
    variants_dir = run_dir / "variants"
    eval_rows = fleurs_eval + minds_eval
    variant_problems: list[str] = []
    variants_present = 0
    for r in eval_rows:
        sample_dir = variants_dir / r["sample_id"]
        state_path = sample_dir / "state.json"
        if not state_path.is_file():
            variant_problems.append(f"{r['sample_id']}:state_missing")
            continue
        variants_present += 1
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            variant_problems.append(f"{r['sample_id']}:state_unreadable")
            continue
        if state.get("status") != "ok":
            variant_problems.append(f"{r['sample_id']}:status_{state.get('status')}")
        canonical_len = int(r["canonical_samples"])
        for condition in p1.CONDITIONS:
            entry = state.get("files", {}).get(condition)
            path = sample_dir / f"{condition}.wav"
            if not entry or not path.is_file() or path.stat().st_size == 0:
                variant_problems.append(f"{r['sample_id']}:{condition}:missing")
                continue
            if p1.sha256_file(path) != entry.get("sha256"):
                variant_problems.append(f"{r['sample_id']}:{condition}:sha256_mismatch")
            try:
                audio, sr = sf.read(str(path), dtype="float32")
                if sr != p1.CANONICAL_SAMPLE_RATE or audio.ndim != 1:
                    variant_problems.append(f"{r['sample_id']}:{condition}:format")
                if audio.size == 0 or not np.all(np.isfinite(audio)):
                    variant_problems.append(f"{r['sample_id']}:{condition}:empty_or_nan")
                elif p1.rms_dbfs(audio) <= -60.0:
                    variant_problems.append(f"{r['sample_id']}:{condition}:silent")
                if abs(audio.size - canonical_len) > 2 * MIMI_FRAME_SIZE:
                    variant_problems.append(f"{r['sample_id']}:{condition}:duration_incoherent")
            except Exception as exc:  # noqa: BLE001
                variant_problems.append(f"{r['sample_id']}:{condition}:unreadable {type(exc).__name__}")
        codes_path = sample_dir / "mimi_codes8.npy"
        if not codes_path.is_file():
            variant_problems.append(f"{r['sample_id']}:codes_missing")
        else:
            codes = np.load(codes_path)
            expected_frames = math.ceil(canonical_len / MIMI_FRAME_SIZE)
            if not np.issubdtype(codes.dtype, np.integer) or codes.ndim != 2 or codes.shape[0] != 8 or codes.shape[1] != expected_frames:
                variant_problems.append(f"{r['sample_id']}:codes_shape {codes.shape} dtype {codes.dtype} expected [8,{expected_frames}]")
            elif codes.size and (codes.min() < 0 or codes.max() >= MIMI_CARDINALITY):
                variant_problems.append(f"{r['sample_id']}:codes_out_of_range")
            if state.get("mimi", {}).get("codes8_file_sha256") != p1.sha256_file(codes_path):
                variant_problems.append(f"{r['sample_id']}:codes_sha256_mismatch")
    diagnostics["counts"]["variants_present"] = variants_present
    diagnostics["variant_problems"] = variant_problems[:50]
    if require_variants or variants_present:
        gates["variants_complete"] = variants_present == len(eval_rows) and not variant_problems
        report = variants_dir / "generation_report.json"
        gates["generation_report_exists"] = report.is_file()
        if report.is_file():
            gen = json.loads(report.read_text(encoding="utf-8"))
            tc = gen.get("truncation_checks") or {}
            gates["truncation_checks_ok"] = bool(tc.get("ok", False)) if tc.get("checked") else True
            diagnostics["truncation_checks"] = tc

    # ASR
    asr_dir = run_dir / "asr"
    campaign = asr_dir / "campaign.jsonl"
    validation = asr_dir / "validation_original.jsonl"
    if require_asr or campaign.is_file():
        asr_problems = _check_asr(campaign, [(r["sample_id"], c) for r in eval_rows for c in p1.CONDITIONS], reps)
        gates["asr_campaign_complete"] = not asr_problems
        diagnostics["asr_campaign_problems"] = asr_problems[:50]
    if require_asr or validation.is_file():
        val_problems = _check_asr(validation, [(r["sample_id"], "original") for r in minds_val], reps)
        gates["asr_validation_complete"] = not val_problems
        diagnostics["asr_validation_problems"] = val_problems[:50]

    # Receptor y puertas
    receiver = run_dir / "receiver" / "receiver_report.json"
    if require_eval:
        gates["receiver_report_exists"] = receiver.is_file()
    diagnostics["receiver_report_exists"] = receiver.is_file()
    if receiver.is_file():
        rep = json.loads(receiver.read_text(encoding="utf-8"))
        diagnostics["gate1"] = rep.get("gates", {}).get("gate1")
        model_path = run_dir / "receiver" / "model.joblib"
        gates["receiver_model_hash_ok"] = model_path.is_file() and p1.sha256_file(model_path) == rep.get("model_sha256")
    gates_report = run_dir / "receiver" / "gates_report.json"
    if gates_report.is_file():
        diagnostics["gates_report"] = {k: json.loads(gates_report.read_text(encoding="utf-8")).get(k) for k in ("gate1", "gate2", "both_passed")}

    # Evaluación
    if require_eval:
        eval_dir = run_dir / "eval"
        needed = ["long_table.csv", "per_sample_condition.csv", "summary.json", "SUMMARY.md", "aggregates_fleurs.csv", "aggregates_minds14.csv", "rate_table.csv", "examples.md"]
        missing = [n for n in needed if not (eval_dir / n).is_file() or (eval_dir / n).stat().st_size == 0]
        gates["eval_artifacts_present"] = not missing
        diagnostics["eval_missing"] = missing
        summary_path = eval_dir / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            figures = summary.get("figures", [])
            gates["eval_figures_present"] = bool(figures) and all((run_dir / f).is_file() and (run_dir / f).stat().st_size > 0 for f in figures)
            non_finite = _find_non_finite(summary.get("aggregates", {}))
            gates["eval_metrics_finite"] = not non_finite
            diagnostics["eval_non_finite"] = non_finite[:20]
            gates["eval_status_complete"] = summary.get("status") == "complete"
            gallery = run_dir / "gallery" / "GALLERY.md"
            gates["gallery_index_present"] = gallery.is_file()

    # SHA256SUMS
    sums = run_dir / "SHA256SUMS"
    if sums.is_file():
        mismatches, checked = [], 0
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, _, rel = line.partition("  ")
            path = run_dir / rel
            checked += 1
            if not path.is_file() or p1.sha256_file(path) != digest:
                mismatches.append(rel)
        gates["sha256sums_valid"] = not mismatches
        diagnostics["sha256sums"] = {"checked": checked, "mismatches": mismatches[:20]}

    failed = [name for name, ok in gates.items() if not ok]
    return {"kind": "phase1-verification", "created_utc": p1.utc_now_iso(), "run_dir": str(run_dir), "gates": gates, "gates_failed": failed, "ok": not failed, "diagnostics": diagnostics}


def _check_asr(path: Path, expected_pairs: list[tuple[str, str]], reps: int) -> list[str]:
    if not path.is_file():
        return [f"missing:{path.name}"]
    rows = p1.read_jsonl(path)
    seen: dict[tuple[str, str], set[int]] = {}
    problems: list[str] = []
    for row in rows:
        key = (row["sample_id"], row["condition"])
        if row.get("text") is None:
            problems.append(f"{key[0]}:{key[1]}:rep{row.get('rep')}:null_text")
            continue
        seen.setdefault(key, set()).add(int(row["rep"]))
    for key in expected_pairs:
        got = seen.get(key, set())
        if len(got) != reps or got != set(range(1, reps + 1)):
            problems.append(f"{key[0]}:{key[1]}:reps_{sorted(got)}")
    return problems


def _find_non_finite(node: Any, prefix: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            bad += _find_non_finite(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            bad += _find_non_finite(v, f"{prefix}[{i}]")
    elif isinstance(node, float) and not math.isfinite(node):
        bad.append(prefix)
    return bad


def _utf8_stdout() -> None:
    """Salida UTF-8 también en consolas cp1252 (Windows); en Linux no cambia nada."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
