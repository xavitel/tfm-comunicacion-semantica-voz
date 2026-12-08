"""Contrasta los hashes calculados en la VM (inventory/wav-inventory.jsonl) con los SHA256SUMS
historicos sellados en local. No modifica nada; escribe verification/inventory-hash-audit.json."""
import json, pathlib, collections

RUN = pathlib.Path(__file__).resolve().parent
WORK = RUN.parent

SEALS = {
    "/root/voiceexp-phase1/phase1-20260902T1630Z": [
        WORK / "phase1-results/phase1-20260902T1630Z/run/SHA256SUMS",
    ],
    "/root/voiceexp-phase2/phase2b-lite-20260902T2150Z": [
        WORK / "phase2-results/phase2b-lite-20260902T2150Z/run/SHA256SUMS",
    ],
    "/root/voiceexp-phase2/phase2c-20260904T1735Z": [
        WORK / "phase2-results/phase2c-20260904T1735Z/run/SHA256SUMS",
    ],
    "/root/voiceexp-phase2/phase2a-20260902T1900Z": [
        WORK / "phase2-results/phase2c-20260904T1735Z/run/stimuli/SHA256SUMS.validation-k2k4",
    ],
}


def load_seal(paths):
    out = {}
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, _, name = line.partition("  ")
            name = name.strip().lstrip("./")
            if name.endswith(".wav"):
                out[name] = digest.strip()
    return out


seals = {root: load_seal(paths) for root, paths in SEALS.items()}
rows = [json.loads(l) for l in (RUN / "inventory/wav-inventory.jsonl").open(encoding="utf-8") if l.strip()]

stats = collections.defaultdict(lambda: {"jobs": 0, "unique": set(), "matched": 0, "not_in_seal": 0, "mismatch": 0, "missing_file": 0})
mismatches = []
for r in rows:
    st = stats[r["block"]]
    st["jobs"] += 1
    if r["wav"] in st["unique"]:
        continue
    st["unique"].add(r["wav"])
    if not r["exists"]:
        st["missing_file"] += 1
        continue
    seal = seals.get(r["root"], {})
    want = seal.get(r["wav"])
    if want is None:
        st["not_in_seal"] += 1
    elif want == r["sha256"]:
        st["matched"] += 1
    else:
        st["mismatch"] += 1
        mismatches.append({"block": r["block"], "wav": r["wav"], "vm": r["sha256"], "seal": want})

out = {
    "kind": "asr-sensitivity-inventory-hash-audit",
    "seals_used": {k: [str(p.relative_to(WORK)) for p in v if p.exists()] for k, v in SEALS.items()},
    "blocks": {
        b: {"jobs": s["jobs"], "unique_wav": len(s["unique"]), "hash_matched_vs_seal": s["matched"],
            "not_covered_by_seal": s["not_in_seal"], "hash_mismatch": s["mismatch"], "missing_file": s["missing_file"]}
        for b, s in sorted(stats.items())
    },
    "mismatches": mismatches[:20],
}
tot = {k: sum(v[k] for v in out["blocks"].values()) for k in ("jobs", "unique_wav", "hash_matched_vs_seal", "not_covered_by_seal", "hash_mismatch", "missing_file")}
out["total"] = tot
out["verdict"] = "OK" if tot["hash_mismatch"] == 0 and tot["missing_file"] == 0 else "FAIL"
(RUN / "verification").mkdir(exist_ok=True)
(RUN / "verification/inventory-hash-audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"blocks": out["blocks"], "total": tot, "verdict": out["verdict"], "mismatches": out["mismatches"]}, ensure_ascii=False, indent=2))
