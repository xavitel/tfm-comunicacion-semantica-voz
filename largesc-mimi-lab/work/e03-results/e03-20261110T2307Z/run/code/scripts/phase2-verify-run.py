"""Fase 2A · Verificador final del directorio de resultados.

Gates:
  - Apéndice estadístico de Fase 1 presente (MD + JSON).
  - Política congelada: ``policy.json`` coincide con el hash de ``policy_manifest.json``; el registro de apertura
    de la evaluación sellada es posterior a la congelación y referencia el mismo hash.
  - Señales: ``features_validation.jsonl`` (85 audios × condiciones) y ``features_eval.jsonl`` (70 × condiciones) completas.
  - Evaluación sellada: 70 decisiones, resumen con veredicto, comparaciones (fijas, oracle, permutaciones, Opus), figuras,
    galería pública; ``k`` finales ∈ {2,4,8}; bytes > 0.
  - Rejilla de calibración completa registrada.
  - Privado: resultados solo bajo ``private/``; ningún WAV ``clip-*`` ni etiqueta privada bajo ``public/``; recibo del
    trabajo AWS con ``status done``, S3 limpio y directorio remoto verificado; hashes del snapshot verificados;
    ``summary_sanitized.json`` sin patrones prohibidos; galería privada etiquetada.
  - ``SHA256SUMS`` del directorio verificado si existe.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

FORBIDDEN = ("C:\\", "C:/", "Users\\", "Users/", "/home/", "Javier", "Espejo", "Grabaci")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--snapshot", default=None, help="Snapshot privado para verificar hashes (opcional)")
    parser.add_argument("--addendum-md", default=None)
    parser.add_argument("--expect-validation", type=int, default=85)
    parser.add_argument("--expect-eval", type=int, default=70)
    parser.add_argument("--expect-private-clips", type=int, default=None)
    parser.add_argument("--out", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    results = Path(args.results_dir).resolve()
    result = verify(results, snapshot=Path(args.snapshot) if args.snapshot else None, addendum_md=Path(args.addendum_md) if args.addendum_md else None, expect_validation=args.expect_validation, expect_eval=args.expect_eval, expect_private_clips=args.expect_private_clips)
    out = Path(args.out) if args.out else results / "verification" / "verification.json"
    p1.write_json(out, result)
    print(json.dumps({"ok": result["ok"], "gates_failed": result["gates_failed"], "counts": result["diagnostics"].get("counts")}, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def verify(results: Path, *, snapshot: Path | None, addendum_md: Path | None, expect_validation: int, expect_eval: int, expect_private_clips: int | None) -> dict[str, Any]:
    gates: dict[str, bool] = {}
    diag: dict[str, Any] = {"counts": {}, "problems": []}
    public, private = results / "public", results / "private"
    # Apéndice
    addendum_json = public / "phase1-statistical-addendum.json"
    gates["addendum_json_exists"] = addendum_json.is_file()
    if addendum_md is not None:
        gates["addendum_md_exists"] = addendum_md.is_file() and addendum_md.stat().st_size > 1000
    # Política
    policy, manifest = public / "policy" / "policy.json", public / "policy" / "policy_manifest.json"
    gates["policy_exists"] = policy.is_file() and manifest.is_file()
    if gates["policy_exists"]:
        m = json.loads(manifest.read_text(encoding="utf-8"))
        gates["policy_hash_matches_manifest"] = p1.sha256_file(policy) == m["policy_sha256"]
        record = public / "eval" / "sealed_evaluation_record.json"
        gates["sealed_record_exists"] = record.is_file()
        if record.is_file():
            rec = json.loads(record.read_text(encoding="utf-8"))
            gates["sealed_opened_after_freeze"] = rec["opened_utc"] >= m["frozen_utc"] and rec["policy_sha256"] == m["policy_sha256"]
        grid = public / "policy" / "calibration_grid.json"
        gates["calibration_grid_exists"] = grid.is_file() and len(json.loads(grid.read_text(encoding="utf-8")).get("grid", [])) > 10
    # Señales
    for name, expect in (("features_validation.jsonl", expect_validation), ("features_eval.jsonl", expect_eval)):
        path = public / name
        if path.is_file():
            rows = p1.read_jsonl(path)
            samples = {r["sample_id"] for r in rows}
            ks = {r["condition"] for r in rows}
            gates[f"{name}_samples"] = len(samples) == expect
            gates[f"{name}_complete"] = all(sum(1 for r in rows if r["sample_id"] == s and r["k"] in (2, 4, 8)) == 3 for s in samples)
            diag["counts"][name] = {"samples": len(samples), "conditions": sorted(ks)}
        else:
            gates[f"{name}_exists"] = False
    # Evaluación sellada
    eval_dir = public / "eval"
    decisions = eval_dir / "decisions.jsonl"
    gates["eval_decisions_exist"] = decisions.is_file()
    if decisions.is_file():
        rows = p1.read_jsonl(decisions)
        gates["eval_decisions_count"] = len(rows) == expect_eval
        gates["eval_final_k_valid"] = all(r["final_k"] in (2, 4, 8) and r["bits_total_bytes"] > 0 for r in rows)
        summary_path = eval_dir / "summary.json"
        gates["eval_summary_exists"] = summary_path.is_file()
        if summary_path.is_file():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            gates["eval_has_all_comparisons"] = all(k in s for k in ("adaptive", "fixed", "oracle", "budget_matched_permutations", "opus_6k_reference", "paired_vs_k8", "verdict", "sensitivity", "confidence"))
            gates["eval_figures_exist"] = bool(s.get("figures")) and all((eval_dir / f).is_file() for f in s["figures"])
            gates["public_gallery_exists"] = (public / "gallery" / "GALLERY.md").is_file()
            diag["verdict"] = s.get("verdict")
    # Privado
    if private.is_dir():
        leaked = [str(p.relative_to(results)) for p in public.rglob("*") if p.is_file() and (p.name.startswith("clip-") or "PRIVATE" in p.name)]
        gates["no_private_files_under_public"] = not leaked
        diag["leaked_public"] = leaked
        receipts = sorted((private / "jobs").glob("job-*/receipt.json")) if (private / "jobs").is_dir() else []
        real = [r for r in receipts if json.loads(r.read_text(encoding="utf-8")).get("status") != "dry_run"]
        gates["private_job_receipt_exists"] = bool(real)
        if real:
            rec = json.loads(real[-1].read_text(encoding="utf-8"))
            gates["private_job_done"] = rec.get("status") == "done"
            gates["private_s3_clean"] = rec.get("s3_clean") is True and not rec.get("s3_remaining")
            gates["private_remote_clean_verified"] = rec.get("remote_clean_verified_by_test") is True
            gates["private_results_hash_verified"] = rec.get("results_sha256_verified") is True
            receipt_text = real[-1].read_text(encoding="utf-8")
            gates["private_receipt_sanitized"] = not [f for f in FORBIDDEN if f.casefold() in receipt_text.casefold()]
            diag["private_job"] = {k: rec.get(k) for k in ("job_id", "status", "stages", "s3_clean", "remote_clean_verified_by_test", "clips")}
            if expect_private_clips is not None:
                gates["private_clip_count"] = len(rec.get("clips", [])) == expect_private_clips
        sanitized = private / "eval" / "summary_sanitized.json"
        gates["private_summary_sanitized_exists"] = sanitized.is_file()
        if sanitized.is_file():
            text = sanitized.read_text(encoding="utf-8")
            gates["private_summary_sanitized_clean"] = not [f for f in FORBIDDEN if f.casefold() in text.casefold()]
        gates["private_gallery_labeled"] = (private / "gallery" / "PRIVATE_DO_NOT_PUBLISH.txt").is_file() and (private / "gallery" / "GALLERY_PRIVATE.md").is_file()
        if snapshot is not None:
            try:
                sys.path.insert(0, str(ROOT.parent / "voice-manifold-explorer" / "src"))
                from corpus_curator.export import verify_snapshot

                problems = verify_snapshot(snapshot)
                gates["private_snapshot_hashes_verified"] = not problems
                diag["snapshot_problems"] = problems[:10]
            except Exception as exc:  # noqa: BLE001
                gates["private_snapshot_hashes_verified"] = False
                diag["snapshot_error"] = f"{type(exc).__name__}: {exc}"
    # SHA256SUMS del directorio
    sums = results / "SHA256SUMS"
    if sums.is_file():
        mismatches, checked = [], 0
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            # Formato sha256sum: "<hash>  <ruta>" (texto) o "<hash> *<ruta>" (binario en Git Bash/Windows)
            digest, _, rest = line.partition(" ")
            rel = rest.lstrip(" *")
            checked += 1
            path = results / rel
            if not path.is_file() or p1.sha256_file(path) != digest:
                mismatches.append(rel)
        gates["sha256sums_valid"] = not mismatches
        diag["sha256sums"] = {"checked": checked, "mismatches": mismatches[:10]}
    failed = [k for k, v in gates.items() if not v]
    return {"kind": "phase2a-verification", "created_utc": p1.utc_now_iso(), "results_dir": str(results), "gates": gates, "gates_failed": failed, "ok": not failed, "diagnostics": diag}


if __name__ == "__main__":
    raise SystemExit(main())
