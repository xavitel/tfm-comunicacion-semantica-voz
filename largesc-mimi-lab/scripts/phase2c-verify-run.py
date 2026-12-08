"""Fase 2C · Verificador independiente del run: protocolo y máscaras intactos, identidades (limpio, F8/A0, AR-K8=R8,
AX-K8=X8), regla R3 aplicada antes de la matriz, cobertura ASR completa, determinismo puntual, política congelada,
SHA256SUMS remoto (sin WAV) y coherencia de la evaluación con sus entradas."""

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


def _gate(name: str, passed: bool, details: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "details": details}


def check_sums(root: Path, sums: Path, skip: tuple[str, ...]) -> dict[str, int]:
    ok = bad = missing = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(" ", 1)
        name = name.strip().lstrip("*").lstrip("./")
        if any(name.startswith(s) for s in skip) or name.endswith(".wav") or name.endswith(".tgz"):  # WAV y tarballs quedan en S3
            continue
        path = root / name
        if not path.is_file():
            missing += 1
            continue
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        ok += h.hexdigest() == digest
        bad += h.hexdigest() != digest
    return {"ok": ok, "bad": bad, "missing": missing}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="directorio local del run 2C (con run/, eval/, r3_decision.json)")
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--phase2b-run", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    base = Path(args.run_dir)
    run, ev = base / "run", base / "eval"
    gates: list[dict[str, Any]] = []
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    masks_sha = p1.sha256_file(Path(args.phase2b_run) / "plan" / "masks.jsonl")
    gd = json.loads((run / "generation_report_diagnostic.json").read_text(encoding="utf-8"))
    gm = json.loads((run / "generation_report_main.json").read_text(encoding="utf-8"))
    gs = json.loads((run / "generation_report_smoke.json").read_text(encoding="utf-8"))
    gates.append(_gate("masks_intact_vs_protocol", masks_sha == protocol["sources"]["masks"]["sha256"] == gd["masks_sha256"] == gm["masks_sha256"], {"sha256": masks_sha}))
    ig = gd.get("identity_gates", {})
    gates.append(_gate("identity_clean_protected_equals_phase1_k8", ig.get("clean_protected_all_k8") is True and ig.get("clean_repeat_wav_equals_phase1_k8") == len(gd["samples"]), ig))
    gates.append(_gate("identity_f8_a0_equals_2b_lite", ig.get("f8_a0_wav_equals_2b_lite") == ig.get("expected_per_gate") == ig.get("f8_a0_kpf_equals_2b_rule"), ig))
    im = gm.get("identity_gates", {})
    gates.append(_gate("identity_ar_k8_r8_and_ax_k8_x8", im.get("ar_k8_identical_to_r8") == im.get("expected") == im.get("ax_k8_identical_to_x8"), im))
    r3 = json.loads((base / "r3_decision.json").read_text(encoding="utf-8"))
    diag_before_main = gd["finished_utc"] < gm["started_utc"]
    gates.append(_gate("r3_rule_applied_before_main", diag_before_main and r3.get("rule") in ("2", "3", "4"), {"rule": r3.get("rule"), "diag_finished": gd["finished_utc"], "main_started": gm["started_utc"], "t1p": {c: round(v["mean"], 4) for c, v in r3["t1p"].items()}}))
    full_expected = r3.get("rule") == "2"
    gates.append(_gate("main_arms_match_r3_rule", (not full_expected) or ("--skip-adaptive" not in json.dumps(gm["config"])), {"skip_adaptive": gm["config"].get("skip_adaptive")}))
    fec = gs.get("opus_fec_smoke", {})
    gates.append(_gate("opus_fec_decision_consistent", (fec.get("fec_effective_single_20ms") is True) == (not gm["config"].get("skip_opus_fec")), {"fec_effective": fec.get("fec_effective_single_20ms"), "silk": fec.get("silk_mode_first_packet"), "skipped": gm["config"].get("skip_opus_fec")}))
    jobs_main = p1.read_jsonl(run / "variants" / "asr_jobs_main.jsonl")
    jobs_diag = p1.read_jsonl(run / "variants" / "asr_jobs_diagnostic.jsonl")
    asr_main = {r["job_id"] for r in p1.read_jsonl(run / "asr" / "main.jsonl") if r.get("text") is not None}
    asr_diag = {r["job_id"] for r in p1.read_jsonl(run / "asr" / "diagnostic.jsonl") if r.get("text") is not None}
    gates.append(_gate("asr_coverage_complete", len(jobs_main) == gm["jobs"] and all(j["job_id"] in asr_main for j in jobs_main) and len(jobs_diag) == gd["jobs"] and all(j["job_id"] in asr_diag for j in jobs_diag), {"main": f"{len(asr_main)}/{len(jobs_main)}", "diagnostic": f"{len(asr_diag)}/{len(jobs_diag)}"}))
    sums = check_sums(run, run / "SHA256SUMS", skip=("upload/",))
    gates.append(_gate("remote_sha256sums_non_wav_verified", sums["bad"] == 0 and sums["missing"] == 0 and sums["ok"] > 0, sums))
    manifest = json.loads(Path(args.policy_manifest).read_text(encoding="utf-8"))
    gates.append(_gate("policy_frozen_hash_intact", p1.sha256_file(Path(args.policy)) == manifest["policy_sha256"], {"sha256": manifest["policy_sha256"]}))
    summary = json.loads((ev / "summary.json").read_text(encoding="utf-8"))
    gates.append(_gate("evaluation_inputs_consistent", summary["inputs"]["masks_sha256"] == masks_sha and summary["inputs"]["protocol_sha256"] == p1.sha256_file(Path(args.protocol)) and summary["inputs"]["policy_sha256"] == manifest["policy_sha256"], {}))
    gates.append(_gate("evaluation_no_missing_rows", summary["n_missing"] == 0, {"rows": summary["rows"], "missing": summary["n_missing"]}))
    det = summary["asr_determinism_spot"]
    gates.append(_gate("asr_determinism_spot", det["jobs"] > 0 and det["identical_3_reps"] == det["jobs"] == det["main_vs_spot_identical"], det))
    ok = all(g["passed"] for g in gates)
    report = {"kind": "phase2c-verification", "created_utc": p1.utc_now_iso(), "all_passed": ok, "gates": gates}
    p1.write_json(Path(args.out), report)
    print(json.dumps({"all_passed": ok, "gates": [(g["name"], g["passed"]) for g in gates]}, ensure_ascii=False, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
