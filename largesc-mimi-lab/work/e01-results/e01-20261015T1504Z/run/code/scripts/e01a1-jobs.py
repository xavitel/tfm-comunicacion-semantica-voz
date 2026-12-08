"""E01 · Anexo 01 · Trabajos del segundo receptor ASR, derivados de ``asr/jobs_main.jsonl`` de E01.

Filtra los trabajos que genera ``scripts/e01-jobs.py`` (mismo job_id y mismas rutas wav relativas al run) y conserva
solo los brazos del anexo: limpios ``original``, ``K8_clean`` y ``O6_clean``; con pérdidas F8, R8, U8 y O6 en las
cuatro condiciones y las tres semillas (fuera T1P, K2 y K4). Comprueba la cobertura esperada frente al manifiesto del
run y la existencia de los WAV. Escribe ``asr/<key>/jobs_main.jsonl``, ``asr/<key>/jobs_spot.jsonl`` (24 trabajos para
3 repeticiones) y ``asr/<key>/jobs_report.json``; sale con 1 si la cobertura no es la esperada.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01, e01a1  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run = Path(args.run_dir).resolve()
    manifest = [r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"]
    source_path = run / "asr" / "jobs_main.jsonl"
    source = p1.read_jsonl(source_path)
    jobs = sorted(e01a1.filter_jobs(source), key=lambda j: j["job_id"])
    ids = [j["job_id"] for j in jobs]
    expected = e01a1.expected_job_ids([r["sample_id"] for r in manifest])
    missing_wav = [j["job_id"] for j in jobs if not (run / j["wav"]).is_file()]
    spot = e01a1.spot_jobs(jobs)
    report = {
        "kind": "e01a1-jobs",
        "amendment_id": e01a1.AMENDMENT_ID,
        "receiver": f"{e01a1.RECEIVER['repo_id']}@{e01a1.RECEIVER['revision']}",
        "created_utc": p1.utc_now_iso(),
        "source_jobs": "asr/jobs_main.jsonl",
        "source_jobs_sha256": p1.sha256_file(source_path),
        "n_source_jobs": len(source),
        "n_samples": len(manifest),
        "jobs": len(jobs),
        "expected": len(expected),
        "jobs_per_sample": len(e01a1.CLEAN_ARMS) + len(e01a1.LOSSY_ARMS) * len(e01.CONDITIONS) * len(e01.MASK_SEEDS),
        "duplicates": len(ids) - len(set(ids)),
        "missing": sorted(expected - set(ids))[:20],
        "n_missing": len(expected - set(ids)),
        "unexpected": sorted(set(ids) - expected)[:20],
        "missing_wav": missing_wav[:20],
        "n_missing_wav": len(missing_wav),
        "spot": {"n": len(spot), "seed": e01a1.SPOT_SEED, "label": e01a1.SPOT_LABEL, "repetitions": e01a1.SPOT_REPETITIONS},
    }
    report["ok"] = report["duplicates"] == 0 and not report["n_missing"] and not report["unexpected"] and not missing_wav and len(spot) == e01a1.SPOT_N
    out = run / e01a1.ASR_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    p1.write_jsonl(out / "jobs_main.jsonl", jobs)
    p1.write_jsonl(out / "jobs_spot.jsonl", spot)
    p1.write_json(out / "jobs_report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
