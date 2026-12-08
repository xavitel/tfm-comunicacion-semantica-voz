"""E03 · Anexo 01 · Preparador del corpus FLEURS en_us test con igualación de nivel (entorno auxiliar, sin torch).

Igual que ``scripts/e03-prepare-corpus.py`` (congelado, que se reutiliza sin cambios: comprobación del protocolo,
descarga verificada del shard, lectura del parquet, rango de test, frases compartidas con E01, selección), con el cambio
único del anexo: a cada grabación del shard, antes del QC y de la conversión canónica, se le aplica la ganancia que lleva
su RMS a ``e03_level.TARGET_RMS_DBFS`` y se limitan a ±1 las muestras que superen la escala completa
(``e03_level.equalize``). El límite va antes de ``p1.to_canonical``, que reescala todo el audio si el pico supera 1,0.

- QC de fase 1 con sus umbrales sin cambios sobre la señal igualada; misma regla de selección, semilla 20261110 y
  etiqueta ``fleurs-e03``.
- Fuente: bytes originales sin modificar. Canónico: de la señal igualada (mono 24 kHz PCM16).
- Manifiesto: los campos de ``e03-prepare-corpus.py`` más ``level_rms_original_dbfs``, ``level_gain_db``,
  ``level_clipped_fraction`` (y ``level_target_rms_dbfs``, ``level_fullscale_fraction``, ``level_rms_after_dbfs``).
- ``split_manifest.json`` y ``prepare_report.json`` registran el anexo y su SHA-256.

Comprueba que protocolo y anexo están congelados y coinciden con sus sellos, y que el código de ambos no ha cambiado; se
niega si ya existe el manifiesto.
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

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e03, e03_level  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

_spec = importlib.util.spec_from_file_location("e03_prepare_corpus", ROOT / "scripts" / "e03-prepare-corpus.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)  # type: ignore[union-attr]
prep = base.prep
DATASET_KEY = base.DATASET_KEY


def build_parser() -> argparse.ArgumentParser:
    parser = base.build_parser()
    parser.description = __doc__
    parser.add_argument("--amendment", required=True, help="work/e03-prep/amendment-01/amendment.json congelado")
    return parser


def qc_pool_level(rows: list[dict[str, Any]], dataset: str, exclusions: list[dict[str, Any]], max_reject_fraction: float) -> dict[str, Any]:
    """Como ``qc_pool`` de fase 1, pero el QC se mide sobre la señal igualada (in place: ``level``, ``qc``…)."""
    for row in rows:
        data = row["audio_bytes"]
        row["source_sha256"] = p1.sha256_bytes(data) if data else None
        try:
            if not data:
                raise ValueError("audio vacío")
            samples, sr, info = p1.decode_audio_bytes(data)
            leveled, level = e03_level.equalize(samples)
            row["source_info"], row["level"] = info, level
            row["qc"] = p1.audio_quality_checks(leveled, sr)
        except Exception as exc:  # noqa: BLE001
            row["source_info"], row["level"] = None, None
            row["qc"] = {"ok": False, "checks": {"readable": False}, "metrics": {}, "failed": ["readable"], "error": f"{type(exc).__name__}: {exc}"[:200]}
    policy = p1.speech_ratio_policy([r["qc"] for r in rows], max_reject_fraction=max_reject_fraction)
    for row in rows:
        ok, failed = p1.effective_qc(row["qc"], policy["enforced"])
        row["qc_ok"], row["qc_failed"] = ok, failed
        row["qc_speech_ratio_warning"] = (not policy["enforced"]) and ("speech_ratio" in row["qc"]["failed"])
        if not ok:
            exclusions.append({"dataset": dataset, "uid": row["uid"], "stage": "qc_pool", "reasons": failed, "metrics": row["qc"].get("metrics"), "level": row.get("level"), "error": row["qc"].get("error")})
    return policy


def write_pair_level(row: dict[str, Any], dataset_dir: Path, run_dir: Path, sample_id: str) -> dict[str, Any]:
    """Como ``write_pair`` de fase 1: fuente con los bytes originales; canónico de la señal igualada."""
    info = row["source_info"]
    suffix = ".wav" if (info or {}).get("format") == "WAV" else (Path(row.get("audio_path") or "").suffix or ".bin")
    source_path = dataset_dir / "source" / f"{sample_id}{suffix}"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(row["audio_bytes"])
    samples, sr, _ = p1.decode_audio_bytes(row["audio_bytes"])
    leveled, level = e03_level.equalize(samples)
    if level != row["level"]:
        raise RuntimeError(f"igualación no reproducible para {sample_id}")
    canonical = p1.to_canonical(leveled, sr, p1.CANONICAL_SAMPLE_RATE)
    canonical_path = dataset_dir / "canonical" / f"{sample_id}.wav"
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(canonical_path, canonical["samples"], p1.CANONICAL_SAMPLE_RATE, subtype="PCM_16")
    return {
        "source_file": source_path.relative_to(run_dir).as_posix(),
        "source_sha256": row["source_sha256"],
        "source_format": info["format"],
        "source_subtype": info["subtype"],
        "source_sample_rate": info["sample_rate"],
        "source_channels": info["channels"],
        "source_frames": info["frames"],
        "canonical_file": canonical_path.relative_to(run_dir).as_posix(),
        "canonical_sha256": p1.sha256_file(canonical_path),
        "canonical_sample_rate": p1.CANONICAL_SAMPLE_RATE,
        "canonical_samples": int(canonical["samples"].size),
        "duration_seconds": canonical["samples"].size / p1.CANONICAL_SAMPLE_RATE,
        "resample_method": canonical["resample_method"],
        "peak_scaled": canonical["peak_scaled"],
        "peak_before_scaling": canonical["peak_before_scaling"],
        "canonical_note": "Fuente (bytes originales) y canónico (señal igualada de nivel, anexo 01 de E03) son dos archivos del mismo ítem del corpus. La condición 'original' usa el canónico.",
        **{k: level[k] for k in ("level_target_rms_dbfs", "level_rms_original_dbfs", "level_gain_db", "level_clipped_fraction", "level_fullscale_fraction", "level_rms_after_dbfs")},
    }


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
    report: dict[str, Any] = {"kind": "e03-level-corpus-preparation", "protocol_id": e03.PROTOCOL_ID, "amendment_id": e03_level.AMENDMENT_ID, "started_utc": p1.utc_now_iso(), "config": vars(args), "qc_thresholds": p1.QC_THRESHOLDS, "text_normalization": p1.TEXT_NORMALIZATION_SPEC, "level": {"target_rms_dbfs": e03_level.TARGET_RMS_DBFS, "full_scale_limit": e03_level.FULL_SCALE, "measure": "p1.rms_dbfs sobre la señal mono float32 de p1.decode_audio_bytes"}, "status": "not_started", "errors": []}
    code = 0
    try:
        frozen = base.check_frozen(Path(args.protocol))
        am = e03_level.verify_frozen_amendment(Path(args.amendment), Path(args.protocol), ROOT)
        report.update({"protocol_sha256": frozen["sha256"], "amendment_sha256": am["amendment_sha256"]})
        e01_manifest_path = Path(args.e01_manifest)
        e01_sha = p1.sha256_file(e01_manifest_path)
        if e01_sha != frozen["protocol"]["e01_inputs"]["files"]["corpus/corpus_manifest.jsonl"]:
            raise RuntimeError("el manifiesto de E01 no coincide con el hash del protocolo")
        e01_ids = [int(r["sentence_id"]) for r in p1.read_jsonl(e01_manifest_path) if r.get("role") == "eval"]
        report["environment"] = p1.environment_snapshot(("numpy", "soundfile", "soxr", "scipy", "pyarrow", "huggingface_hub"))
        p1.DATASETS[DATASET_KEY] = e03.FLEURS_EN_TEST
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
        policy = qc_pool_level(rows, DATASET_KEY, exclusions, args.speech_ratio_max_reject_fraction)
        report["level_pool"] = e03_level.level_summary(rows)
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
            files = write_pair_level(row, dataset_dir, run_dir, sample_id)
            manifest_rows.append({"sample_id": sample_id, "dataset": "fleurs", "language": spec["config"], "split": "test", "role": "eval", "uid": row["uid"], "sentence_id": row["sentence_id"], "gender": row["gender"], "source_dataset_path": row["audio_path"], **files, "reference_text_raw": row["raw_transcription"], "reference_text": row["transcription"], "reference_text_normalized": row["norm_text"], "reference_kind": spec["reference_kind"], "intent": None, "intent_id": None, "qc": {"checks": row["qc"]["checks"], "metrics": row["qc"]["metrics"], "speech_ratio_warning": row["qc_speech_ratio_warning"]}, "license": spec["license"], "attribution": f"{spec['citation']} {spec['url']} @ {spec['revision']} ({spec['config']}, {spec['split']}); nivel igualado (anexo 01 de E03)"})

        shared = e03.shared_sentences([r["sentence_id"] for r in manifest_rows], e01_ids)
        counts = {
            "pool_rows": n,
            "pool_sentences": len({r["sentence_id"] for r in rows}),
            "pool_qc_ok": sum(1 for r in rows if r["qc_ok"]),
            "sentences_with_eligible_recording": len(selected),
            "sentences_without_eligible_recording": sum(1 for d in decisions if d["decision"] == "sentence_without_eligible_recording"),
            "selected": len(manifest_rows),
            "by_gender": {g: sum(1 for r in manifest_rows if r["gender"] == g) for g in ("female", "male", "other", "unknown")},
            "sentence_id_range_selected": e03.sentence_range_check(r["sentence_id"] for r in manifest_rows),
            "shared_with_e01": {k: v for k, v in shared.items() if not isinstance(v, list)},
            "selected_below_sensitivity_threshold": sum(1 for r in manifest_rows if r["level_rms_original_dbfs"] is not None and r["level_rms_original_dbfs"] < e03_level.SENSITIVITY_MIN_ORIGINAL_DBFS),
            "selected_peak_scaled_by_to_canonical": sum(1 for r in manifest_rows if r["peak_scaled"]),
        }
        report["level_selected"] = e03_level.level_summary([{"gender": r["gender"], "level": r} for r in manifest_rows])
        amendment_info = {"amendment_id": e03_level.AMENDMENT_ID, "amendment_sha256": am["amendment_sha256"], "target_rms_dbfs": e03_level.TARGET_RMS_DBFS, "full_scale_limit": e03_level.FULL_SCALE}
        p1.write_jsonl(corpus_dir / "corpus_manifest.jsonl", manifest_rows)
        p1.write_jsonl(corpus_dir / "exclusions.jsonl", exclusions)
        p1.write_json(corpus_dir / "split_manifest.json", {"protocol_id": e03.PROTOCOL_ID, "protocol_sha256": frozen["sha256"], "amendment": amendment_info, "seed": e03.CORPUS_SEED, "label": e03.SELECTION_LABEL, "shard": shard, "exclusion_sources": [], "exclusion_note": "sin listas de exclusión: el laboratorio nunca ha usado inglés", "e01_manifest_sha256": e01_sha, "shared_with_e01": shared, "decisions": decisions, "speech_ratio_policy": policy, "qc_thresholds": p1.QC_THRESHOLDS, "counts": counts, "level_pool": report["level_pool"], "eval_sample_ids": [r["sample_id"] for r in manifest_rows]})
        (corpus_dir / "ATTRIBUTION.md").write_text(
            "# Atribución de datos · E03 (anexo 01, nivel igualado)\n\n"
            f"- Repositorio: {spec['url']} (`{spec['repo_id']}`), revisión `{spec['revision']}`, configuración `{spec['config']}`, split `test`, shard `{spec['shard']}` (SHA-256 `{shard['sha256']}`).\n"
            f"- Licencia: {spec['license']} — {spec['license_url']}. Cita: {spec['citation']} {spec['paper']}\n"
            f"- Modificaciones: una grabación por frase por orden determinista; ganancia hasta {e03_level.TARGET_RMS_DBFS} dBFS de RMS con límite a ±1 (anexo 01 de E03); mono WAV PCM16 a 24 kHz (soxr/scipy, sin denoise); reconstrucciones MIMI y Opus bajo pérdidas simuladas. Los ficheros fuente conservan los bytes originales.\n"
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
    print(json.dumps({"status": report["status"], "counts": report.get("counts"), "level_pool": report.get("level_pool"), "errors": report["errors"]}, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
