"""E03 · Preparador del corpus FLEURS en_us test (entorno auxiliar, sin torch). Protocolo ``work/e03-prep/protocol.json``.

1. Comprueba que el protocolo está congelado (``status`` FROZEN y hash en ``SHA256SUMS``) y que sus parámetros coinciden
   con los de ``e03.py``.
2. Descarga el shard de test por revisión fijada (misma revisión que E01) y verifica tamaño y SHA-256 contra el Hub y el
   protocolo. Reutiliza ``fetch_shard``, ``read_parquet_columns``, ``qc_pool`` y ``write_pair`` de fase 1 sin cambios.
3. QC de fase 1 sobre todo el pool (mismas funciones y umbrales; duración ≤ 20 s).
4. Sin listas de exclusión (el laboratorio nunca ha usado inglés). Comprobación obligatoria de que todos los
   ``sentence_id`` caen en el rango de test (1660–2009) y recuento informado de las frases compartidas con las 337 de E01
   (manifiesto del run de E01, verificado contra el hash del protocolo).
5. Una grabación por frase, la primera que pasa el QC en el orden ``stable_key(20261110, 'fleurs-e03', sentence_id,
   uid)``. Escribe ``corpus/corpus_manifest.jsonl`` (rol ``eval``, mismo esquema que E01 más ``language``),
   ``exclusions.jsonl``, ``split_manifest.json``, ``ATTRIBUTION.md`` y ``prepare_report.json``. Se niega si ya existe un
   manifiesto: la selección no se regenera.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e03  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase1_prepare_corpus", ROOT / "scripts" / "phase1-prepare-corpus.py")
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)  # type: ignore[union-attr]

DATASET_KEY = "fleurs_en_test"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--protocol", required=True, help="work/e03-prep/protocol.json congelado")
    parser.add_argument("--e01-manifest", required=True, help="corpus_manifest.jsonl del run de E01 (frases compartidas)")
    parser.add_argument("--hf-cache-dir", default=None)
    parser.add_argument("--test-shard-path", default=None, help="shard local ya descargado (omite la descarga)")
    parser.add_argument("--speech-ratio-max-reject-fraction", type=float, default=0.30)
    return parser


def _sums(path: Path) -> dict[str, str]:
    return e03.parse_sums(path.read_text(encoding="utf-8"))


def check_frozen(protocol_path: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not str(protocol.get("status", "")).startswith("FROZEN"):
        raise RuntimeError("El protocolo E03 no está congelado")
    sha = p1.sha256_file(protocol_path)
    if _sums(protocol_path.parent / "SHA256SUMS").get("protocol.json") != sha:
        raise RuntimeError("protocol.json no coincide con SHA256SUMS")
    corpus, sel = protocol["corpus"], protocol["selection"]
    if protocol.get("protocol_id") != e03.PROTOCOL_ID or sel["seed"] != e03.CORPUS_SEED or sel["label"] != e03.SELECTION_LABEL or corpus["shard"] != e03.FLEURS_EN_TEST["shard"] or corpus["shard_sha256"] != e03.FLEURS_EN_TEST["expected_sha256"] or corpus["revision"] != e03.FLEURS_EN_TEST["revision"] or corpus["config"] != e03.FLEURS_EN_TEST["config"]:
        raise RuntimeError("Parámetros del código distintos de los del protocolo")
    return {"sha256": sha, "protocol": protocol}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prep._utf8_stdout()
    run_dir = Path(args.run_dir).resolve()
    corpus_dir = run_dir / "corpus"
    if (corpus_dir / "corpus_manifest.jsonl").exists():
        raise SystemExit("corpus_manifest.jsonl ya existe: la selección no se regenera")
    corpus_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.hf_cache_dir) if args.hf_cache_dir else run_dir.parent / "hf-datasets-cache"
    started = time.perf_counter()
    report: dict[str, Any] = {"kind": "e03-corpus-preparation", "protocol_id": e03.PROTOCOL_ID, "started_utc": p1.utc_now_iso(), "config": vars(args), "qc_thresholds": p1.QC_THRESHOLDS, "text_normalization": p1.TEXT_NORMALIZATION_SPEC, "status": "not_started", "errors": []}
    code = 0
    try:
        frozen = check_frozen(Path(args.protocol))
        report["protocol_sha256"] = frozen["sha256"]
        e01_manifest_path = Path(args.e01_manifest)
        e01_sha = p1.sha256_file(e01_manifest_path)
        if e01_sha != frozen["protocol"]["e01_inputs"]["files"]["corpus/corpus_manifest.jsonl"]:
            raise RuntimeError("el manifiesto de E01 no coincide con el hash del protocolo")
        e01_ids = [int(r["sentence_id"]) for r in p1.read_jsonl(e01_manifest_path) if r.get("role") == "eval"]
        report["environment"] = p1.environment_snapshot(("numpy", "soundfile", "soxr", "scipy", "pyarrow", "huggingface_hub"))
        p1.DATASETS[DATASET_KEY] = e03.FLEURS_EN_TEST  # registro en memoria para reutilizar fetch_shard de fase 1
        shard = prep.fetch_shard(DATASET_KEY, cache_dir, args.test_shard_path)
        report["shard"] = shard
        if shard["sha256_matches_expected"] is not True or shard["sha256_matches_hub"] is False or shard["size_bytes"] != e03.FLEURS_EN_TEST["expected_size_bytes"]:
            raise RuntimeError(f"El shard de test no coincide con el hash o el tamaño del protocolo/Hub: {shard}")

        cols = prep.read_parquet_columns(shard["path"])
        n = len(cols["id"])
        if n != e03.FLEURS_EN_TEST["expected_rows"]:
            raise RuntimeError(f"filas del shard {n} ≠ {e03.FLEURS_EN_TEST['expected_rows']}")
        rows: list[dict[str, Any]] = []
        for i in range(n):
            audio = cols["audio"][i] or {}
            rows.append({"uid": Path(cols["path"][i]).stem, "sentence_id": int(cols["id"][i]), "gender": p1.FLEURS_GENDER.get(int(cols["gender"][i]), "unknown"), "num_samples": int(cols["num_samples"][i]), "transcription": cols["transcription"][i], "raw_transcription": cols["raw_transcription"][i], "norm_text": p1.normalize_text(cols["transcription"][i]), "audio_bytes": audio.get("bytes"), "audio_path": audio.get("path") or cols["path"][i]})
        range_pool = e03.sentence_range_check(r["sentence_id"] for r in rows)
        report["sentence_id_range_pool"] = range_pool
        if not range_pool["ok"]:
            raise RuntimeError(f"sentence_id fuera del rango de test {e03.TEST_SENTENCE_ID_RANGE}: {range_pool['outside']}")
        exclusions: list[dict[str, Any]] = []
        policy = prep.qc_pool(rows, DATASET_KEY, exclusions, args.speech_ratio_max_reject_fraction)
        selected, decisions = e03.select_one_per_sentence(rows, seed=e03.CORPUS_SEED, label=e03.SELECTION_LABEL)
        for d in decisions:
            if d["decision"] in ("rejected_qc", "sentence_without_eligible_recording"):
                exclusions.append({"dataset": DATASET_KEY, "stage": "selection", **d})
        if not selected:
            raise RuntimeError("Ninguna frase elegible")

        spec = e03.FLEURS_EN_TEST
        dataset_dir = corpus_dir / "fleurs"
        manifest_rows = []
        for row in sorted(selected, key=lambda r: r["sentence_id"]):
            sample_id = f"fleurs-{row['sentence_id']:05d}"
            files = prep.write_pair(row, dataset_dir, run_dir, sample_id)
            manifest_rows.append({"sample_id": sample_id, "dataset": "fleurs", "language": spec["config"], "split": "test", "role": "eval", "uid": row["uid"], "sentence_id": row["sentence_id"], "gender": row["gender"], "source_dataset_path": row["audio_path"], **files, "reference_text_raw": row["raw_transcription"], "reference_text": row["transcription"], "reference_text_normalized": row["norm_text"], "reference_kind": spec["reference_kind"], "intent": None, "intent_id": None, "qc": {"checks": row["qc"]["checks"], "metrics": row["qc"]["metrics"], "speech_ratio_warning": row["qc_speech_ratio_warning"]}, "license": spec["license"], "attribution": f"{spec['citation']} {spec['url']} @ {spec['revision']} ({spec['config']}, {spec['split']})"})

        shared = e03.shared_sentences([r["sentence_id"] for r in manifest_rows], e01_ids)
        counts = {
            "pool_rows": n,
            "pool_sentences": len({r["sentence_id"] for r in rows}),
            "pool_qc_ok": sum(1 for r in rows if r["qc_ok"]),
            "sentences_without_eligible_recording": sum(1 for d in decisions if d["decision"] == "sentence_without_eligible_recording"),
            "selected": len(manifest_rows),
            "by_gender": {g: sum(1 for r in manifest_rows if r["gender"] == g) for g in ("female", "male", "other", "unknown")},
            "sentence_id_range_selected": e03.sentence_range_check(r["sentence_id"] for r in manifest_rows),
            "shared_with_e01": {k: v for k, v in shared.items() if not isinstance(v, list)},
        }
        p1.write_jsonl(corpus_dir / "corpus_manifest.jsonl", manifest_rows)
        p1.write_jsonl(corpus_dir / "exclusions.jsonl", exclusions)
        p1.write_json(corpus_dir / "split_manifest.json", {"protocol_id": e03.PROTOCOL_ID, "protocol_sha256": frozen["sha256"], "seed": e03.CORPUS_SEED, "label": e03.SELECTION_LABEL, "shard": shard, "exclusion_sources": [], "exclusion_note": "sin listas de exclusión: el laboratorio nunca ha usado inglés", "e01_manifest_sha256": e01_sha, "shared_with_e01": shared, "decisions": decisions, "speech_ratio_policy": policy, "qc_thresholds": p1.QC_THRESHOLDS, "counts": counts, "eval_sample_ids": [r["sample_id"] for r in manifest_rows]})
        (corpus_dir / "ATTRIBUTION.md").write_text(
            "# Atribución de datos · E03\n\n"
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
