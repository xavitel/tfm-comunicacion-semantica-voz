"""E01 · Preparador del corpus FLEURS es_419 test (entorno auxiliar, sin torch). Protocolo ``work/e01-prep/protocol.json``.

1. Comprueba que el protocolo está congelado (``status`` FROZEN y hash en ``SHA256SUMS``).
2. Descarga el shard de test por revisión fijada y verifica su SHA-256 contra el Hub y contra el protocolo.
3. QC de fase 1 sobre todo el pool (mismas funciones y umbrales; duración ≤ 20 s).
4. Índice de exclusión con todo lo usado antes (manifiestos de fase 1 y 2H-0): ``sentence_id``, ``uid``, hashes de audio y
   texto normalizado. Una frase con cualquier coincidencia se excluye entera.
5. Una grabación por frase, la primera que pasa el QC en el orden ``stable_key(semilla, 'fleurs-e01', sentence_id, uid)``;
   todas las frases elegibles. Escribe ``corpus/corpus_manifest.jsonl`` (rol ``eval``, mismo esquema que fase 1, de modo que
   ``phase1-generate-variants.py``, ``phase2b-generate-lossy.py`` y ``phase2c-generate.py`` funcionan sin cambios),
   ``exclusions.jsonl``, ``split_manifest.json``, ``ATTRIBUTION.md`` y ``prepare_report.json``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase1_prepare_corpus", ROOT / "scripts" / "phase1-prepare-corpus.py")
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)  # type: ignore[union-attr]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--protocol", required=True, help="work/e01-prep/protocol.json congelado")
    parser.add_argument("--hf-cache-dir", default=None)
    parser.add_argument("--test-shard-path", default=None, help="shard local ya descargado (omite la descarga)")
    parser.add_argument("--exclude-jsonl", action="append", default=[], help="manifiestos JSONL de lo ya usado (repetible)")
    parser.add_argument("--exclude-csv", action="append", default=[], help="manifiestos CSV de 2H-0 (repetible)")
    parser.add_argument("--exclude-split-manifest", action="append", default=[], help="split_manifest.json de fase 1 (decisiones FLEURS)")
    parser.add_argument("--speech-ratio-max-reject-fraction", type=float, default=0.30)
    return parser


def check_frozen(protocol_path: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not str(protocol.get("status", "")).startswith("FROZEN"):
        raise RuntimeError("El protocolo E01 no está congelado")
    sums = protocol_path.parent / "SHA256SUMS"
    listed = {line.split()[-1].lstrip("*"): line.split()[0] for line in sums.read_text(encoding="utf-8").splitlines() if line.strip()}
    sha = p1.sha256_file(protocol_path)
    if listed.get("protocol.json") != sha:
        raise RuntimeError("protocol.json no coincide con SHA256SUMS")
    if protocol["selection"]["seed"] != e01.CORPUS_SEED or protocol["corpus"]["shard_sha256"] != e01.FLEURS_TEST["expected_sha256"]:
        raise RuntimeError("Parámetros del código distintos de los del protocolo")
    return {"sha256": sha, "protocol": protocol}


def load_exclusions(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for path in args.exclude_jsonl:
        rows = [r for r in p1.read_jsonl(Path(path)) if r.get("dataset") in (None, "fleurs")]
        items += rows
        sources.append({"path": path, "kind": "jsonl", "sha256": p1.sha256_file(Path(path)), "fleurs_rows": len(rows)})
    for path in args.exclude_csv:
        with Path(path).open(encoding="utf-8") as handle:
            rows = [r for r in csv.DictReader(handle) if r.get("dataset") == "fleurs"]
        for r in rows:
            sid = r.get("sample_id") or ""
            if sid.startswith("fleurs-") and sid[7:].isdigit():
                r["sentence_id"] = int(sid[7:])
        items += rows
        sources.append({"path": path, "kind": "csv", "sha256": p1.sha256_file(Path(path)), "fleurs_rows": len(rows)})
    for path in args.exclude_split_manifest:
        split = json.loads(Path(path).read_text(encoding="utf-8"))
        decisions = [d for d in split["datasets"]["fleurs"]["decisions"] if d.get("uid")]
        items += decisions
        sources.append({"path": path, "kind": "split_manifest", "sha256": p1.sha256_file(Path(path)), "fleurs_rows": len(decisions)})
    return items, sources


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prep._utf8_stdout()
    run_dir = Path(args.run_dir).resolve()
    corpus_dir = run_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.hf_cache_dir) if args.hf_cache_dir else run_dir.parent / "hf-datasets-cache"
    started = time.perf_counter()
    report: dict[str, Any] = {"kind": "e01-corpus-preparation", "protocol_id": e01.PROTOCOL_ID, "started_utc": p1.utc_now_iso(), "config": vars(args), "qc_thresholds": p1.QC_THRESHOLDS, "text_normalization": p1.TEXT_NORMALIZATION_SPEC, "status": "not_started", "errors": []}
    code = 0
    try:
        frozen = check_frozen(Path(args.protocol))
        report["protocol_sha256"] = frozen["sha256"]
        report["environment"] = p1.environment_snapshot(("numpy", "soundfile", "soxr", "scipy", "pyarrow", "huggingface_hub"))
        p1.DATASETS["fleurs_test"] = e01.FLEURS_TEST  # registro en memoria para reutilizar fetch_shard de fase 1
        shard = prep.fetch_shard("fleurs_test", cache_dir, args.test_shard_path)
        report["shard"] = shard
        if shard["sha256_matches_expected"] is not True or shard["sha256_matches_hub"] is False:
            raise RuntimeError(f"El shard de test no coincide con el hash del protocolo/Hub: {shard}")

        cols = prep.read_parquet_columns(shard["path"])
        n = len(cols["id"])
        if n != e01.FLEURS_TEST["expected_rows"]:
            raise RuntimeError(f"filas del shard {n} ≠ {e01.FLEURS_TEST['expected_rows']}")
        rows: list[dict[str, Any]] = []
        for i in range(n):
            audio = cols["audio"][i] or {}
            rows.append({"uid": Path(cols["path"][i]).stem, "sentence_id": int(cols["id"][i]), "gender": p1.FLEURS_GENDER.get(int(cols["gender"][i]), "unknown"), "num_samples": int(cols["num_samples"][i]), "transcription": cols["transcription"][i], "raw_transcription": cols["raw_transcription"][i], "norm_text": p1.normalize_text(cols["transcription"][i]), "audio_bytes": audio.get("bytes"), "audio_path": audio.get("path") or cols["path"][i]})
        exclusions: list[dict[str, Any]] = []
        policy = prep.qc_pool(rows, "fleurs_test", exclusions, args.speech_ratio_max_reject_fraction)

        used, sources = load_exclusions(args)
        if not used:
            raise RuntimeError("Sin manifiestos de exclusión: la comprobación de independencia es obligatoria")
        index = e01.build_exclusion_index(used)
        selected, decisions = e01.select_one_per_sentence(rows, seed=e01.CORPUS_SEED, exclusion=index)
        for d in decisions:
            if d["decision"] in ("excluded_prior_use", "rejected_qc", "sentence_without_eligible_recording"):
                exclusions.append({"dataset": "fleurs_test", "stage": "selection", **d})
        if not selected:
            raise RuntimeError("Ninguna frase elegible")
        leak = [r["uid"] for r in selected if e01.exclusion_reasons(r, index)]
        if leak:
            raise RuntimeError(f"Selección con coincidencias: {leak[:5]}")

        spec = e01.FLEURS_TEST
        dataset_dir = corpus_dir / "fleurs"
        manifest_rows = []
        for row in sorted(selected, key=lambda r: r["sentence_id"]):
            sample_id = f"fleurs-{row['sentence_id']:05d}"
            files = prep.write_pair(row, dataset_dir, run_dir, sample_id)
            manifest_rows.append({"sample_id": sample_id, "dataset": "fleurs", "split": "test", "role": "eval", "uid": row["uid"], "sentence_id": row["sentence_id"], "gender": row["gender"], "source_dataset_path": row["audio_path"], **files, "reference_text_raw": row["raw_transcription"], "reference_text": row["transcription"], "reference_text_normalized": row["norm_text"], "reference_kind": spec["reference_kind"], "intent": None, "intent_id": None, "qc": {"checks": row["qc"]["checks"], "metrics": row["qc"]["metrics"], "speech_ratio_warning": row["qc_speech_ratio_warning"]}, "license": spec["license"], "attribution": f"{spec['citation']} {spec['url']} @ {spec['revision']} ({spec['split']})"})

        counts = {
            "pool_rows": n,
            "pool_sentences": len({r["sentence_id"] for r in rows}),
            "pool_qc_ok": sum(1 for r in rows if r["qc_ok"]),
            "sentences_excluded_prior_use": sum(1 for d in decisions if d["decision"] == "excluded_prior_use"),
            "sentences_without_eligible_recording": sum(1 for d in decisions if d["decision"] == "sentence_without_eligible_recording"),
            "selected": len(manifest_rows),
            "by_gender": {g: sum(1 for r in manifest_rows if r["gender"] == g) for g in ("female", "male", "other", "unknown")},
            "exclusion_index_sizes": {k: len(v) for k, v in index.items()},
        }
        p1.write_jsonl(corpus_dir / "corpus_manifest.jsonl", manifest_rows)
        p1.write_jsonl(corpus_dir / "exclusions.jsonl", exclusions)
        p1.write_json(corpus_dir / "split_manifest.json", {"protocol_id": e01.PROTOCOL_ID, "protocol_sha256": frozen["sha256"], "seed": e01.CORPUS_SEED, "shard": shard, "exclusion_sources": sources, "decisions": decisions, "speech_ratio_policy": policy, "qc_thresholds": p1.QC_THRESHOLDS, "counts": counts, "eval_sample_ids": [r["sample_id"] for r in manifest_rows]})
        (corpus_dir / "ATTRIBUTION.md").write_text(
            "# Atribución de datos · E01\n\n"
            f"- Repositorio: {spec['url']} (`{spec['repo_id']}`), revisión `{spec['revision']}`, configuración `{spec['config']}`, split `test`, shard `{spec['shard']}` (SHA-256 `{shard['sha256']}`).\n"
            f"- Licencia: {spec['license']} — {spec['license_url']}. Cita: {spec['citation']} {spec['paper']}\n"
            "- Modificaciones: una grabación por frase por orden determinista; mono WAV PCM16 a 24 kHz (soxr/scipy, sin denoise ni normalización); reconstrucciones MIMI y Opus bajo pérdidas simuladas.\n"
            "- Ningún audio privado forma parte de este corpus.\n",
            encoding="utf-8",
        )
        report["counts"] = counts
        report["status"] = "passed"
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc(limit=6)
        code = 1
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(corpus_dir / "prepare_report.json", report)
    print(json.dumps({"status": report["status"], "counts": report.get("counts"), "errors": report["errors"]}, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
