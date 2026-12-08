#!/usr/bin/env bash
# Paso 90 · verificacion: (a) los arboles historicos no se han tocado, (b) cobertura y calidad del ASR nuevo.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
mkdir -p "$R/verification"

echo "=== A · integridad de los arboles historicos (sha256sum -c de sus propios sellos)"
for d in /root/voiceexp-phase1/phase1-20260902T1630Z \
         /root/voiceexp-phase2/phase2a-20260902T1900Z \
         /root/voiceexp-phase2/phase2b-lite-20260902T2150Z \
         /root/voiceexp-phase2/phase2c-20260904T1735Z; do
  name=$(basename "$d")
  if [ -f "$d/SHA256SUMS" ]; then
    (cd "$d" && sha256sum -c SHA256SUMS > "$R/verification/seal-$name.txt" 2>&1)
    ok=$(grep -c ': OK$' "$R/verification/seal-$name.txt")
    bad=$(grep -v ': OK$' "$R/verification/seal-$name.txt" | grep -c . || true)
    echo "$name: ok=$ok not_ok=$bad"
    [ "$bad" = "0" ] || grep -v ': OK$' "$R/verification/seal-$name.txt" | head -5
  else
    echo "$name: sin SHA256SUMS"
  fi
done

echo "=== B · cobertura y calidad del ASR large-v3"
$AUX - "$R" <<'PY'
import json, pathlib, sys, collections
R = pathlib.Path(sys.argv[1])
EXPECT = {  # bloque: (trabajos, repeticiones historicas)
    "p1_validation": (85, 3), "p1_campaign": (800, 3), "p2a_validation": (340, 3),
    "p2a_private": (128, 3), "p2b_lossy": (8400, 1), "p2c_diagnostic": (1200, 1),
    "p2c_main": (8400, 1), "p2b_spot": (10, 3), "p2c_spot": (8, 3),
}
report = {"kind": "asr-sensitivity-verification", "blocks": {}, "issues": []}
tot_rows = tot_expected = 0
for block, (jobs, reps) in EXPECT.items():
    path = R / "asr" / f"{block}.jsonl"
    if not path.exists():
        report["blocks"][block] = {"present": False}
        report["issues"].append(f"{block}: fichero ausente")
        continue
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    pairs = {(r["job_id"], r["rep"]) for r in rows}
    reps_seen = sorted({r["rep"] for r in rows})
    errors = [r for r in rows if r.get("text") is None]
    empty = [r for r in rows if r.get("text") == ""]
    models = sorted({r.get("model") for r in rows})
    langs = collections.Counter(r.get("language") for r in rows)
    # determinismo entre repeticiones
    by_job = collections.defaultdict(dict)
    for r in rows:
        by_job[r["job_id"]][r["rep"]] = r.get("text")
    multi = {j: v for j, v in by_job.items() if len(v) > 1}
    identical = sum(1 for v in multi.values() if len(set(v.values())) == 1)
    expected = jobs * reps
    rec = {
        "present": True, "rows": len(rows), "unique_pairs": len(pairs), "expected_rows": expected,
        "complete": len(pairs) == expected, "reps_seen": reps_seen, "jobs": len(by_job),
        "errors": len(errors), "empty_text": len(empty), "models": models,
        "language_counts": dict(langs),
        "determinism": {"jobs_with_multiple_reps": len(multi), "identical_across_reps": identical},
    }
    report["blocks"][block] = rec
    tot_rows += len(rows); tot_expected += expected
    if not rec["complete"]:
        report["issues"].append(f"{block}: {len(pairs)} pares vs {expected} esperados")
    if errors:
        report["issues"].append(f"{block}: {len(errors)} filas con error")
    if models != ["large-v3"]:
        report["issues"].append(f"{block}: modelos inesperados {models}")
    if multi and identical != len(multi):
        report["issues"].append(f"{block}: {len(multi) - identical} trabajos no deterministas entre repeticiones")
report["total"] = {"rows": tot_rows, "expected_rows": tot_expected, "complete": tot_rows >= tot_expected}
report["verdict"] = "OK" if not report["issues"] else "REVISAR"
(R / "verification/asr-coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"total": report["total"], "verdict": report["verdict"], "issues": report["issues"]}, ensure_ascii=False, indent=2))
for b, v in report["blocks"].items():
    if v.get("present"):
        print(f'  {b:<16} rows={v["rows"]:>6}/{v["expected_rows"]:<6} err={v["errors"]} empty={v["empty_text"]} det={v["determinism"]["identical_across_reps"]}/{v["determinism"]["jobs_with_multiple_reps"]}')
PY
echo "=== VERIFY_90_DONE"
