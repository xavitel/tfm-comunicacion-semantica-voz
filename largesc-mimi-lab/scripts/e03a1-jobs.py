"""E03 · Trabajos del segundo receptor ASR, derivados de ``asr/jobs_main.jsonl`` de E03.

Como ``scripts/e01a1-jobs.py`` (mismos brazos: limpios original, K8 y Opus 6k; con pérdidas F8, R8, U8 y O6; fuera
T1P, K2, K4 y K2/K4 limpios), con las semillas de E03. Mismo job_id y mismas rutas wav relativas al run. Escribe
``asr/w2v/jobs_main.jsonl``, ``jobs_spot.jsonl`` (24 trabajos para 3 repeticiones) y ``jobs_report.json``; sale con 1 si la
cobertura no es la esperada.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e03, e03a1  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run = Path(args.run_dir).resolve()
    manifest = [r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"]
    source_path = run / "asr" / "jobs_main.jsonl"
    source = p1.read_jsonl(source_path)
    jobs = sorted(e03a1.filter_jobs(source), key=lambda j: j["job_id"])
    ids = [j["job_id"] for j in jobs]
    expected = e03a1.expected_job_ids([r["sample_id"] for r in manifest])
    missing_wav = [j["job_id"] for j in jobs if not (run / j["wav"]).is_file()]
    spot = e03a1.spot_jobs(jobs)
    report = {
        "kind": "e03a1-jobs",
        "protocol_id": e03.PROTOCOL_ID,
        "receiver": f"{e03a1.RECEIVER['repo_id']}@{e03a1.RECEIVER['revision']}",
        "created_utc": p1.utc_now_iso(),
        "source_jobs": "asr/jobs_main.jsonl",
        "source_jobs_sha256": p1.sha256_file(source_path),
        "n_source_jobs": len(source),
        "n_samples": len(manifest),
        "jobs": len(jobs),
        "expected": len(expected),
        "jobs_per_sample": len(e03a1.CLEAN_ARMS) + len(e03a1.LOSSY_ARMS) * len(e03.CONDITIONS) * len(e03.MASK_SEEDS),
        "duplicates": len(ids) - len(set(ids)),
        "missing": sorted(expected - set(ids))[:20],
        "n_missing": len(expected - set(ids)),
        "unexpected": sorted(set(ids) - expected)[:20],
        "missing_wav": missing_wav[:20],
        "n_missing_wav": len(missing_wav),
        "spot": {"n": len(spot), "seed": e03.CORPUS_SEED, "label": e03a1.SPOT_LABEL, "repetitions": e03a1.SPOT_REPETITIONS},
    }
    report["ok"] = report["duplicates"] == 0 and not report["n_missing"] and not report["unexpected"] and not missing_wav and len(spot) == e03a1.SPOT_N
    out = run / e03a1.ASR_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    p1.write_jsonl(out / "jobs_main.jsonl", jobs)
    p1.write_jsonl(out / "jobs_spot.jsonl", spot)
    p1.write_json(out / "jobs_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
