"""Fase 1 · Preparador del corpus público (FLEURS es_419 + MInDS-14 es-ES). Entorno auxiliar, sin torch.

Qué hace, en orden:

1. Descarga los shards Parquet de cada dataset **por revisión fijada** con ``huggingface_hub`` y
   verifica su SHA-256 contra el ``lfs.sha256`` publicado por el Hub (y contra el hash esperado
   cuando se conoce). No usa scripts de carga ni ``trust_remote_code``.
2. Decodifica todo el pool, aplica los controles de calidad (vacío/ilegible, NaN, silencio,
   duración 1,5–20 s, clipping > 1 %, proporción de habla < 50 % con política de fiabilidad) y
   registra cada rechazo.
3. Selección determinista: FLEURS ``per_gender`` grabaciones por género, una por frase; MInDS-14
   ``per_class`` audios por intención con texto normalizado único (evaluación sellada), más un
   conjunto de validación por intención (para las dos puertas del receptor) y el resto para
   entrenamiento de texto. Sin solapamiento por ID, hash de audio ni texto normalizado.
4. Conserva el audio fuente tal cual y genera la versión canónica mono WAV PCM16 a 24 kHz.
   El remuestreo no recupera información ausente en la fuente (MInDS-14 es 8 kHz).
5. Escribe ``corpus_manifest.jsonl``, ``exclusions.jsonl``, ``split_manifest.json``,
   ``minds14_{train,validation}_text.jsonl``, ``asr_jobs_validation.jsonl``, ``ATTRIBUTION.md``,
   ``LICENSES/`` y ``prepare_report.json``.

Los audios fuente y canónicos se distinguen como **dos archivos del mismo ítem del corpus**, no como
condiciones experimentales distintas. La condición ``original`` de la campaña es el canónico.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

SMOKE_MINDS_CLASSES = ("abroad", "balance")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="Directorio raíz de la ejecución; el corpus se escribe en <run-dir>/corpus")
    parser.add_argument("--hf-cache-dir", default=None, help="Caché de shards (por defecto <run-dir>/../hf-datasets-cache)")
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--fleurs-per-gender", type=int, default=15)
    parser.add_argument("--minds-per-class", type=int, default=5)
    parser.add_argument("--minds-validation-per-class", type=int, default=6)
    parser.add_argument("--minds-classes", nargs="*", default=None, help="Subconjunto de intenciones para evaluación/validación (smoke). Entrenamiento usa siempre las 14.")
    parser.add_argument("--smoke", action="store_true", help="1 por género FLEURS, 1 por clase MInDS en dos intenciones, 1 de validación por clase")
    parser.add_argument("--fleurs-shard-path", default=None, help="Ruta local a un shard ya descargado (omite la descarga)")
    parser.add_argument("--minds-shard-path", default=None, help="Ruta local a un shard ya descargado (omite la descarga)")
    parser.add_argument("--speech-ratio-max-reject-fraction", type=float, default=0.30)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _utf8_stdout()
    if args.smoke:
        args.fleurs_per_gender, args.minds_per_class, args.minds_validation_per_class = 1, 1, 1
        args.minds_classes = args.minds_classes or list(SMOKE_MINDS_CLASSES)
    run_dir = Path(args.run_dir).resolve()
    corpus_dir = run_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.hf_cache_dir) if args.hf_cache_dir else run_dir.parent / "hf-datasets-cache"
    started = time.perf_counter()
    report: dict[str, Any] = {
        "kind": "phase1-corpus-preparation",
        "title": p1.PHASE_TITLE,
        "scope_note": p1.PHASE_SCOPE_NOTE,
        "started_utc": p1.utc_now_iso(),
        "config": {k: v for k, v in vars(args).items()},
        "environment": p1.environment_snapshot(("numpy", "soundfile", "soxr", "scipy", "pyarrow", "huggingface_hub")),
        "qc_thresholds": p1.QC_THRESHOLDS,
        "text_normalization": p1.TEXT_NORMALIZATION_SPEC,
        "datasets": {},
        "status": "not_started",
        "errors": [],
    }
    exclusions: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    split_manifest: dict[str, Any] = {"seed": args.seed, "parameters": {"fleurs_per_gender": args.fleurs_per_gender, "minds_per_class": args.minds_per_class, "minds_validation_per_class": args.minds_validation_per_class, "minds_classes_eval": args.minds_classes}, "datasets": {}}
    exit_code = 0
    try:
        shards = {
            "fleurs": fetch_shard("fleurs", cache_dir, args.fleurs_shard_path),
            "minds14": fetch_shard("minds14", cache_dir, args.minds_shard_path),
        }
        report["shards"] = shards
        for name, shard in shards.items():
            if shard["sha256_matches_hub"] is False or shard["sha256_matches_expected"] is False:
                raise RuntimeError(f"El shard {name} no coincide con el hash publicado/esperado: {shard}")

        fleurs = prepare_fleurs(shards["fleurs"]["path"], corpus_dir, run_dir, args, exclusions)
        report["datasets"]["fleurs"] = fleurs["report"]
        split_manifest["datasets"]["fleurs"] = fleurs["split"]
        manifest_rows += fleurs["manifest_rows"]

        minds = prepare_minds(shards["minds14"]["path"], corpus_dir, run_dir, args, exclusions)
        report["datasets"]["minds14"] = minds["report"]
        split_manifest["datasets"]["minds14"] = minds["split"]
        manifest_rows += minds["manifest_rows"]
        if not minds["overlap"]["ok"]:
            raise RuntimeError(f"Solapamiento detectado entre particiones MInDS-14: {minds['overlap']['overlaps'][:5]}")
        quota_problems = [d for d in fleurs["decisions"] + minds["decisions_eval"] + minds["decisions_validation"] if d.get("decision") == "quota_not_met"]
        if quota_problems:
            raise RuntimeError(f"Cuotas de selección no alcanzadas: {quota_problems}")

        p1.write_jsonl(corpus_dir / "corpus_manifest.jsonl", manifest_rows)
        p1.write_jsonl(corpus_dir / "exclusions.jsonl", exclusions)
        split_manifest["shards"] = shards
        split_manifest["overlap_check"] = minds["overlap"]
        split_manifest["qc_thresholds"] = p1.QC_THRESHOLDS
        split_manifest["text_normalization"] = p1.TEXT_NORMALIZATION_SPEC
        split_manifest["counts"] = {
            "manifest_rows": len(manifest_rows),
            "fleurs_eval": sum(1 for r in manifest_rows if r["dataset"] == "fleurs"),
            "minds14_eval": sum(1 for r in manifest_rows if r["dataset"] == "minds14" and r["role"] == "eval"),
            "minds14_validation": sum(1 for r in manifest_rows if r["dataset"] == "minds14" and r["role"] == "validation"),
            "minds14_train_text": minds["split"]["train_count"],
            "exclusions": len(exclusions),
        }
        p1.write_json(corpus_dir / "split_manifest.json", split_manifest)
        write_attribution(corpus_dir, shards)
        p1.write_jsonl(
            corpus_dir / "asr_jobs_validation.jsonl",
            [
                {"job_id": f"{r['sample_id']}__original", "sample_id": r["sample_id"], "condition": "original", "role": "validation", "dataset": r["dataset"], "wav": r["canonical_file"]}
                for r in manifest_rows
                if r["role"] == "validation"
            ],
        )
        report["counts"] = split_manifest["counts"]
        report["status"] = "passed"
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc(limit=6)
        exit_code = 1
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(corpus_dir / "prepare_report.json", report)
    print(json.dumps({"status": report["status"], "counts": report.get("counts"), "errors": report["errors"]}, ensure_ascii=False, indent=2))
    return exit_code


# --------------------------------------------------------------------------- #
# Descarga fijada por revisión
# --------------------------------------------------------------------------- #
def fetch_shard(name: str, cache_dir: Path, local_path: str | None) -> dict[str, Any]:
    spec = p1.DATASETS[name]
    info: dict[str, Any] = {"dataset": name, "repo_id": spec["repo_id"], "revision": spec["revision"], "shard": spec["shard"], "license": spec["license"], "hub_lfs_sha256": None}
    if local_path:
        path = Path(local_path)
        info["source"] = "local_path"
    else:
        from huggingface_hub import hf_hub_download

        cache_dir.mkdir(parents=True, exist_ok=True)
        path = Path(hf_hub_download(spec["repo_id"], spec["shard"], repo_type="dataset", revision=spec["revision"], cache_dir=str(cache_dir)))
        info["source"] = "hf_hub_download(revision fijada)"
    info["path"] = str(path)
    info["size_bytes"] = path.stat().st_size
    info["sha256"] = p1.sha256_file(path)
    try:
        from huggingface_hub import HfApi

        entries = HfApi().get_paths_info(spec["repo_id"], [spec["shard"]], repo_type="dataset", revision=spec["revision"])
        for entry in entries:
            lfs = getattr(entry, "lfs", None)
            if lfs is not None:
                info["hub_lfs_sha256"] = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
    except Exception as exc:  # noqa: BLE001
        info["hub_lfs_lookup_error"] = f"{type(exc).__name__}: {exc}"[:200]
    info["sha256_matches_hub"] = (info["sha256"] == info["hub_lfs_sha256"]) if info["hub_lfs_sha256"] else None
    expected = spec.get("expected_sha256")
    info["expected_sha256"] = expected
    info["sha256_matches_expected"] = (info["sha256"] == expected) if expected else None
    return info


def read_parquet_columns(path: str) -> dict[str, list[Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pydict()


# --------------------------------------------------------------------------- #
# Audio: QC del pool y escritura de fuente/canónico
# --------------------------------------------------------------------------- #
def qc_pool(rows: list[dict[str, Any]], dataset: str, exclusions: list[dict[str, Any]], max_reject_fraction: float) -> dict[str, Any]:
    """Decodifica y evalúa QC de todas las filas (in place: ``qc``, ``qc_ok``, ``qc_failed``, ``source_sha256``…)."""
    for row in rows:
        data = row["audio_bytes"]
        row["source_sha256"] = p1.sha256_bytes(data) if data else None
        try:
            if not data:
                raise ValueError("audio vacío")
            samples, sr, info = p1.decode_audio_bytes(data)
            row["source_info"] = info
            row["qc"] = p1.audio_quality_checks(samples, sr)
        except Exception as exc:  # noqa: BLE001
            row["source_info"] = None
            row["qc"] = {"ok": False, "checks": {"readable": False}, "metrics": {}, "failed": ["readable"], "error": f"{type(exc).__name__}: {exc}"[:200]}
    policy = p1.speech_ratio_policy([r["qc"] for r in rows], max_reject_fraction=max_reject_fraction)
    for row in rows:
        ok, failed = p1.effective_qc(row["qc"], policy["enforced"])
        row["qc_ok"], row["qc_failed"] = ok, failed
        row["qc_speech_ratio_warning"] = (not policy["enforced"]) and ("speech_ratio" in row["qc"]["failed"])
        if not ok:
            exclusions.append({"dataset": dataset, "uid": row["uid"], "stage": "qc_pool", "reasons": failed, "metrics": row["qc"].get("metrics"), "error": row["qc"].get("error")})
    return policy


def write_pair(row: dict[str, Any], dataset_dir: Path, run_dir: Path, sample_id: str) -> dict[str, Any]:
    """Escribe fuente (bytes tal cual) y canónico (mono 24 kHz PCM16); devuelve campos para el manifiesto."""
    info = row["source_info"]
    suffix = ".wav" if (info or {}).get("format") == "WAV" else (Path(row.get("audio_path") or "").suffix or ".bin")
    source_path = dataset_dir / "source" / f"{sample_id}{suffix}"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(row["audio_bytes"])
    samples, sr, _ = p1.decode_audio_bytes(row["audio_bytes"])
    canonical = p1.to_canonical(samples, sr, p1.CANONICAL_SAMPLE_RATE)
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
        "canonical_note": "Fuente y canónico son dos archivos del mismo ítem del corpus, no dos condiciones. La condición 'original' usa el canónico.",
    }


# --------------------------------------------------------------------------- #
# FLEURS
# --------------------------------------------------------------------------- #
def prepare_fleurs(shard_path: str, corpus_dir: Path, run_dir: Path, args: argparse.Namespace, exclusions: list[dict[str, Any]]) -> dict[str, Any]:
    spec = p1.DATASETS["fleurs"]
    cols = read_parquet_columns(shard_path)
    n = len(cols["id"])
    rows: list[dict[str, Any]] = []
    for i in range(n):
        audio = cols["audio"][i] or {}
        rows.append(
            {
                "uid": Path(cols["path"][i]).stem,
                "sentence_id": int(cols["id"][i]),
                "gender": p1.FLEURS_GENDER.get(int(cols["gender"][i]), "unknown"),
                "num_samples": int(cols["num_samples"][i]),
                "transcription": cols["transcription"][i],
                "raw_transcription": cols["raw_transcription"][i],
                "audio_bytes": audio.get("bytes"),
                "audio_path": audio.get("path") or cols["path"][i],
            }
        )
    policy = qc_pool(rows, "fleurs", exclusions, args.speech_ratio_max_reject_fraction)
    selected, decisions = p1.select_fleurs(rows, per_gender=args.fleurs_per_gender, seed=args.seed)
    for decision in decisions:
        if decision.get("decision") in ("rejected_qc", "skipped_sentence_used"):
            exclusions.append({"dataset": "fleurs", "uid": decision.get("uid"), "stage": "selection", "reasons": [decision["decision"]] + list(decision.get("qc_failed", [])), "rank": decision.get("rank"), "gender": decision.get("gender")})
    dataset_dir = corpus_dir / "fleurs"
    manifest_rows = []
    for row in sorted(selected, key=lambda r: r["sentence_id"]):
        sample_id = f"fleurs-{row['sentence_id']:05d}"
        files = write_pair(row, dataset_dir, run_dir, sample_id)
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset": "fleurs",
                "role": "eval",
                "uid": row["uid"],
                "sentence_id": row["sentence_id"],
                "gender": row["gender"],
                "source_dataset_path": row["audio_path"],
                **files,
                "reference_text_raw": row["raw_transcription"],
                "reference_text": row["transcription"],
                "reference_text_normalized": p1.normalize_text(row["transcription"]),
                "reference_kind": spec["reference_kind"],
                "intent": None,
                "intent_id": None,
                "qc": {"checks": row["qc"]["checks"], "metrics": row["qc"]["metrics"], "speech_ratio_warning": row["qc_speech_ratio_warning"]},
                "license": spec["license"],
                "attribution": f"{spec['citation']} {spec['url']} @ {spec['revision']}",
            }
        )
    counts = {"pool_rows": n, "pool_qc_ok": sum(1 for r in rows if r["qc_ok"]), "selected": len(manifest_rows), "by_gender": {g: sum(1 for r in manifest_rows if r["gender"] == g) for g in ("female", "male")}}
    return {
        "report": {"counts": counts, "speech_ratio_policy": policy, "decisions_summary": _decision_summary(decisions)},
        "split": {"eval_sample_ids": [r["sample_id"] for r in manifest_rows], "eval_uids": [r["uid"] for r in manifest_rows], "decisions": decisions, "speech_ratio_policy": policy, "counts": counts},
        "manifest_rows": manifest_rows,
        "decisions": decisions,
    }


# --------------------------------------------------------------------------- #
# MInDS-14
# --------------------------------------------------------------------------- #
def prepare_minds(shard_path: str, corpus_dir: Path, run_dir: Path, args: argparse.Namespace, exclusions: list[dict[str, Any]]) -> dict[str, Any]:
    spec = p1.DATASETS["minds14"]
    cols = read_parquet_columns(shard_path)
    n = len(cols["path"])
    rows: list[dict[str, Any]] = []
    for i in range(n):
        audio = cols["audio"][i] or {}
        intent_id = int(cols["intent_class"][i])
        rows.append(
            {
                "uid": Path(cols["path"][i]).stem,
                "intent": p1.MINDS14_INTENTS[intent_id],
                "intent_id": intent_id,
                "transcription": cols["transcription"][i],
                "english_transcription": cols.get("english_transcription", [None] * n)[i],
                "norm_text": p1.normalize_text(cols["transcription"][i]),
                "audio_bytes": audio.get("bytes"),
                "audio_path": audio.get("path") or cols["path"][i],
            }
        )
    policy = qc_pool(rows, "minds14", exclusions, args.speech_ratio_max_reject_fraction)
    groups = p1.group_by_text(rows)
    for row in rows:
        row["group_size"] = len(groups[row["norm_text"]])
    classes_eval = args.minds_classes or list(p1.MINDS14_INTENTS)
    unknown = [c for c in classes_eval if c not in p1.MINDS14_INTENTS]
    if unknown:
        raise ValueError(f"Intenciones desconocidas: {unknown}")
    eval_rows, decisions_eval = p1.select_minds_eval(rows, per_class=args.minds_per_class, seed=args.seed, classes=classes_eval)
    eval_uids = {r["uid"] for r in eval_rows}
    for decision in decisions_eval:
        if decision.get("decision") in ("rejected_qc", "skipped_duplicate_text_group"):
            exclusions.append({"dataset": "minds14", "uid": decision.get("uid"), "stage": "selection_eval", "reasons": [decision["decision"]] + list(decision.get("qc_failed", [])), "rank": decision.get("rank"), "intent": decision.get("intent")})
    remaining = [r for r in rows if r["uid"] not in eval_uids]
    validation_rows, train_rows, decisions_validation = p1.split_minds_validation(remaining, per_class=args.minds_validation_per_class, seed=args.seed, classes=classes_eval)
    overlap = p1.check_overlaps({"eval": eval_rows, "validation": validation_rows, "train": train_rows})

    dataset_dir = corpus_dir / "minds14"
    manifest_rows = []
    for role, subset in (("eval", eval_rows), ("validation", validation_rows)):
        for row in sorted(subset, key=lambda r: (r["intent"], r["uid"])):
            sample_id = f"minds-{row['uid']}"
            files = write_pair(row, dataset_dir, run_dir, sample_id)
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "dataset": "minds14",
                    "role": role,
                    "uid": row["uid"],
                    "sentence_id": None,
                    "gender": None,
                    "source_dataset_path": row["audio_path"],
                    **files,
                    "reference_text_raw": row["transcription"],
                    "reference_text": row["transcription"],
                    "reference_text_normalized": row["norm_text"],
                    "reference_kind": spec["reference_kind"],
                    "reference_caveat": spec["reference_caveat"],
                    "intent": row["intent"],
                    "intent_id": row["intent_id"],
                    "text_group_size": row["group_size"],
                    "qc": {"checks": row["qc"]["checks"], "metrics": row["qc"]["metrics"], "speech_ratio_warning": row["qc_speech_ratio_warning"]},
                    "license": spec["license"],
                    "attribution": f"{spec['citation']} {spec['url']} @ {spec['revision']}",
                }
            )

    def text_row(row: dict[str, Any], split: str) -> dict[str, Any]:
        return {
            "uid": row["uid"],
            "split": split,
            "sample_id": f"minds-{row['uid']}" if split != "train" else None,
            "intent": row["intent"],
            "intent_id": row["intent_id"],
            "text": row["transcription"],
            "norm_text": row["norm_text"],
            "source_sha256": row["source_sha256"],
            "group_size": row["group_size"],
            "qc_ok": row["qc_ok"],
            "qc_failed": row["qc_failed"],
            "audio_used": split != "train",
            "duration_seconds": (row["qc"].get("metrics") or {}).get("duration_seconds"),
        }

    p1.write_jsonl(corpus_dir / "minds14_train_text.jsonl", [text_row(r, "train") for r in sorted(train_rows, key=lambda r: r["uid"])])
    p1.write_jsonl(corpus_dir / "minds14_validation_text.jsonl", [text_row(r, "validation") for r in sorted(validation_rows, key=lambda r: r["uid"])])
    p1.write_jsonl(corpus_dir / "minds14_eval_text.jsonl", [text_row(r, "eval") for r in sorted(eval_rows, key=lambda r: r["uid"])])

    def per_class(subset: list[dict[str, Any]]) -> dict[str, int]:
        return {c: sum(1 for r in subset if r["intent"] == c) for c in p1.MINDS14_INTENTS}

    counts = {
        "pool_rows": n,
        "pool_qc_ok": sum(1 for r in rows if r["qc_ok"]),
        "duplicate_text_groups": sum(1 for g in groups.values() if len(g) > 1),
        "rows_in_duplicate_groups": sum(len(g) for g in groups.values() if len(g) > 1),
        "eval": len(eval_rows),
        "validation": len(validation_rows),
        "train": len(train_rows),
        "train_qc_ok": sum(1 for r in train_rows if r["qc_ok"]),
        "per_class": {"eval": per_class(eval_rows), "validation": per_class(validation_rows), "train": per_class(train_rows)},
    }
    return {
        "report": {"counts": counts, "speech_ratio_policy": policy, "decisions_eval_summary": _decision_summary(decisions_eval), "decisions_validation_summary": _decision_summary(decisions_validation), "overlap_check": overlap, "reference_caveat": spec["reference_caveat"]},
        "split": {
            "classes_eval": classes_eval,
            "eval_sample_ids": [f"minds-{r['uid']}" for r in sorted(eval_rows, key=lambda r: r["uid"])],
            "validation_sample_ids": [f"minds-{r['uid']}" for r in sorted(validation_rows, key=lambda r: r["uid"])],
            "eval_uids": sorted(r["uid"] for r in eval_rows),
            "validation_uids": sorted(r["uid"] for r in validation_rows),
            "train_uids": sorted(r["uid"] for r in train_rows),
            "train_count": len(train_rows),
            "decisions_eval": decisions_eval,
            "decisions_validation": decisions_validation,
            "speech_ratio_policy": policy,
            "counts": counts,
        },
        "manifest_rows": manifest_rows,
        "overlap": overlap,
        "decisions_eval": decisions_eval,
        "decisions_validation": decisions_validation,
    }


def _decision_summary(decisions: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for d in decisions:
        summary[d.get("decision", "?")] = summary.get(d.get("decision", "?"), 0) + 1
    return summary


# --------------------------------------------------------------------------- #
# Atribución y licencias
# --------------------------------------------------------------------------- #
def write_attribution(corpus_dir: Path, shards: dict[str, Any]) -> None:
    lines = [
        "# Atribución de datos · Fase 1",
        "",
        "Los dos corpus son públicos y se distribuyen bajo Creative Commons Attribution 4.0 (CC BY 4.0).",
        "Este directorio conserva una selección determinista de audios, su versión canónica remuestreada",
        "y transformaciones derivadas (reconstrucciones MIMI y Opus). Las modificaciones se declaran abajo.",
        "",
    ]
    for name, spec in p1.DATASETS.items():
        shard = shards.get(name, {})
        lines += [
            f"## {name}",
            "",
            f"- Repositorio: {spec['url']} (`{spec['repo_id']}`)",
            f"- Revisión fijada: `{spec['revision']}`",
            f"- Configuración/split: `{spec['config']}` / `{spec['split']}`; shard `{spec['shard']}`",
            f"- SHA-256 del shard descargado: `{shard.get('sha256')}` (Hub LFS: `{shard.get('hub_lfs_sha256')}`)",
            f"- Licencia: {spec['license']} — {spec['license_url']}",
            f"- Cita: {spec['citation']} {spec['paper']}",
            f"- Referencia textual: {spec['reference_kind']}" + (f". {spec['reference_caveat']}" if spec.get("reference_caveat") else ""),
            "- Modificaciones: selección determinista de una submuestra; conversión a mono WAV PCM16 a 24 kHz "
            "(remuestreo soxr/scipy, sin denoise ni normalización de sonoridad); reconstrucciones con códecs MIMI y Opus.",
            "",
        ]
    lines += ["Ningún audio privado del usuario forma parte de este corpus.", ""]
    (corpus_dir / "ATTRIBUTION.md").write_text("\n".join(lines), encoding="utf-8")
    licenses = corpus_dir / "LICENSES"
    licenses.mkdir(exist_ok=True)
    (licenses / "CC-BY-4.0.md").write_text(
        "# Creative Commons Attribution 4.0 International (CC BY 4.0)\n\n"
        "Texto legal completo: https://creativecommons.org/licenses/by/4.0/legalcode\n"
        "Resumen: https://creativecommons.org/licenses/by/4.0/\n\n"
        "Se permite compartir y adaptar el material con atribución adecuada, enlace a la licencia e indicación de los cambios realizados.\n"
        "Datasets cubiertos en esta fase: google/fleurs (es_419) y PolyAI/minds14 (es-ES). Véase ATTRIBUTION.md.\n",
        encoding="utf-8",
    )


def _utf8_stdout() -> None:
    """Salida UTF-8 también en consolas cp1252 (Windows); en Linux no cambia nada."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
