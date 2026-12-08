"""E03 · Lista de trabajos ASR (Whisper) restringida a los brazos del protocolo.

Como ``scripts/e01-jobs.py`` (que rechaza semillas distintas de 101–103), con las semillas de E03 y las referencias
limpias de E01 más K2 y K4 en canal limpio (``mimi_k2`` y ``mimi_k4`` de fase 1, descriptivos). Conserva F8, K2, K4, O6
(``lossy/``), T1P, R8 y U8 (``protect/``); fuera k8wp, Opus 12/24k y X8. Escribe ``asr/jobs_main.jsonl``,
``asr/jobs_spot.jsonl`` (24 trabajos para 3 repeticiones) y ``asr/jobs_report.json``; sale con 1 si la cobertura no es la
esperada o falta algún WAV.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e03  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run = Path(args.run_dir).resolve()
    manifest = [r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"]
    jobs = e03.clean_jobs(manifest)
    jobs += e03.filter_jobs(p1.read_jsonl(run / "lossy" / "variants" / "asr_jobs.jsonl"), "lossy", "lossy")
    for stage in ("diagnostic", "main"):
        jobs += e03.filter_jobs(p1.read_jsonl(run / "protect" / "variants" / f"asr_jobs_{stage}.jsonl"), "protect", "protect")
    ids = [j["job_id"] for j in jobs]
    expected = e03.expected_job_ids([r["sample_id"] for r in manifest])
    missing_wav = [j["job_id"] for j in jobs if not (run / j["wav"]).is_file()]
    spot = e03.spot_jobs(jobs)
    report = {"kind": "e03-jobs", "protocol_id": e03.PROTOCOL_ID, "language": e03.LANGUAGE, "n_samples": len(manifest), "jobs": len(jobs), "expected": len(expected), "jobs_per_sample": len(e03.CLEAN_ARMS) + len(e03.ARMS) * len(e03.CONDITIONS) * len(e03.MASK_SEEDS), "duplicates": len(ids) - len(set(ids)), "missing": sorted(expected - set(ids))[:20], "unexpected": sorted(set(ids) - expected)[:20], "missing_wav": missing_wav[:20], "n_missing_wav": len(missing_wav), "spot": {"n": len(spot), "seed": e03.CORPUS_SEED, "label": e03.SPOT_LABEL}}
    report["ok"] = report["duplicates"] == 0 and not report["missing"] and not report["unexpected"] and not missing_wav and len(spot) == e03.SPOT_N
    (run / "asr").mkdir(exist_ok=True)
    p1.write_jsonl(run / "asr" / "jobs_main.jsonl", jobs)
    p1.write_jsonl(run / "asr" / "jobs_spot.jsonl", spot)
    p1.write_json(run / "asr" / "jobs_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
