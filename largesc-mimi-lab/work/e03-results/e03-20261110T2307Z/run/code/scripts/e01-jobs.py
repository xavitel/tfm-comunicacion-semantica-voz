"""E01 · Lista de trabajos ASR restringida a los brazos del protocolo.

``phase2b-generate-lossy.py`` y ``phase2c-generate.py`` generan más brazos de los que E01 analiza (k8wp, Opus 12/24k, X8).
Este script conserva solo F8, K2, K4, O6 (``lossy/``), T1P, R8 y U8 (``protect/``) y las referencias limpias (original,
K=8 y Opus 6k de fase 1), reescribe las rutas relativas a la raíz del run y comprueba la cobertura esperada.
Escribe ``asr/jobs_main.jsonl``, ``asr/jobs_spot.jsonl`` (24 trabajos para 3 repeticiones) y ``asr/jobs_report.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run = Path(args.run_dir).resolve()
    manifest = [r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"]
    jobs = e01.clean_jobs(manifest)
    jobs += e01.filter_jobs(p1.read_jsonl(run / "lossy" / "variants" / "asr_jobs.jsonl"), "lossy", "lossy")
    for stage in ("diagnostic", "main"):
        jobs += e01.filter_jobs(p1.read_jsonl(run / "protect" / "variants" / f"asr_jobs_{stage}.jsonl"), "protect", "protect")
    ids = [j["job_id"] for j in jobs]
    expected = e01.expected_job_ids([r["sample_id"] for r in manifest])
    missing_wav = [j["job_id"] for j in jobs if not (run / j["wav"]).is_file()]
    report = {"n_samples": len(manifest), "jobs": len(jobs), "expected": len(expected), "duplicates": len(ids) - len(set(ids)), "missing": sorted(expected - set(ids))[:20], "unexpected": sorted(set(ids) - expected)[:20], "missing_wav": missing_wav[:20], "n_missing_wav": len(missing_wav)}
    report["ok"] = report["duplicates"] == 0 and not report["missing"] and not report["unexpected"] and not missing_wav
    (run / "asr").mkdir(exist_ok=True)
    p1.write_jsonl(run / "asr" / "jobs_main.jsonl", jobs)
    p1.write_jsonl(run / "asr" / "jobs_spot.jsonl", e01.spot_jobs(jobs))
    p1.write_json(run / "asr" / "jobs_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
