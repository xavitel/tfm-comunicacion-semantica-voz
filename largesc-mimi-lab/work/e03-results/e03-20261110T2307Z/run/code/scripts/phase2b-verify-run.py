"""Fase 2B-Lite · Verificador independiente del run: integridad (SHA256SUMS del paquete remoto), plan/máscaras/generación
coherentes, puerta G0, cobertura completa de ASR y de la evaluación, política congelada intacta, determinismo puntual."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

ARMS = ("k2", "k4", "k8", "k8wp", "opus_6k", "opus_12k", "opus_24k")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run/ descargado")
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-manifest", required=True)
    parser.add_argument("--out", required=True)
    return parser


def _gate(name: str, passed: bool, details: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "details": details}


def check_sha256sums(root: Path, sums: Path, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    ok = bad = missing = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(" ", 1)
        name = name.strip().lstrip("*").lstrip("./")
        if any(name.startswith(s) for s in skip):
            continue
        path = root / name
        if not path.is_file():
            missing += 1
            continue
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() == digest:
            ok += 1
        else:
            bad += 1
    return {"ok": ok, "bad": bad, "missing": missing}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run, ev = Path(args.run), Path(args.eval_dir)
    gates: list[dict[str, Any]] = []
    plan = json.loads((run / "plan" / "plan.json").read_text(encoding="utf-8"))
    gen = json.loads((run / "generation_report.json").read_text(encoding="utf-8"))
    masks_sha = p1.sha256_file(run / "plan" / "masks.jsonl")
    gates.append(_gate("masks_hash_consistent", masks_sha == plan["masks_sha256"] == gen["masks_sha256"], {"masks_sha256": masks_sha}))
    gates.append(_gate("gate_G0_clean_bit_exact", bool(gen.get("gate_G0_all_passed")) and gen["status"] == "passed", {"samples": len(gen["samples"])}))
    sums = check_sha256sums(run, run / "SHA256SUMS", skip=("variants/",)) if (run / "SHA256SUMS").is_file() else {"ok": 0, "bad": 0, "missing": -1}
    wav_lines = sum(1 for line in (run / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if "/variants/" in line and line.endswith(".wav")) if (run / "SHA256SUMS").is_file() else 0
    gates.append(_gate("remote_sha256sums_non_wav_verified", sums["bad"] == 0 and sums["missing"] == 0 and sums["ok"] > 0, {**sums, "wav_entries_listed_not_checked_locally": wav_lines}))
    jobs = p1.read_jsonl(run / "variants" / "asr_jobs.jsonl")
    asr = {r["job_id"] for r in p1.read_jsonl(run / "asr" / "lossy.jsonl") if r.get("text") is not None}
    gates.append(_gate("asr_coverage_complete", len(jobs) == gen["jobs"] and all(j["job_id"] in asr for j in jobs), {"jobs": len(jobs), "asr_rows": len(asr)}))
    expected_jobs = gen["jobs"]
    n_samples = len(gen["samples"])
    n_lossy_real = sum(1 for m in p1.read_jsonl(run / "plan" / "masks.jsonl") if m["condition"] != "clean") // max(1, n_samples)
    gates.append(_gate("jobs_match_plan", expected_jobs == n_samples * n_lossy_real * len(ARMS), {"expected": n_samples * n_lossy_real * len(ARMS), "jobs": expected_jobs}))
    manifest = json.loads(Path(args.policy_manifest).read_text(encoding="utf-8"))
    gates.append(_gate("policy_frozen_hash_intact", p1.sha256_file(Path(args.policy)) == manifest["policy_sha256"], {"sha256": manifest["policy_sha256"]}))
    summary = json.loads((ev / "summary.json").read_text(encoding="utf-8"))
    gates.append(_gate("evaluation_used_same_inputs", summary["inputs"]["masks_sha256"] == masks_sha and summary["inputs"]["policy_sha256"] == manifest["policy_sha256"], {}))
    gates.append(_gate("evaluation_no_missing_rows", not summary["missing"], {"rows": summary["rows"], "missing": len(summary["missing"])}))
    det = summary["asr_determinism_spot"]
    gates.append(_gate("asr_determinism_spot", det["jobs"] > 0 and det["identical_3_reps"] == det["jobs"] and det["lossy_vs_spot_identical"] == det["jobs"], det))
    ok = all(g["passed"] for g in gates)
    report = {"kind": "phase2b-lite-verification", "created_utc": p1.utc_now_iso(), "all_passed": ok, "gates": gates}
    p1.write_json(Path(args.out), report)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
