#!/usr/bin/env bash
# Paso 40 · Corpus completo (30 FLEURS + 70 MInDS eval + validación MInDS) en el directorio de la campaña.
set +e
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
cd "$R/code" || exit 2
echo "=== prepare corpus ($(date -u +%T)) ==="
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 $AUX scripts/phase1-prepare-corpus.py --run-dir "$R" --hf-cache-dir /root/voiceexp-phase1/hf-datasets-cache --seed 20260902 --fleurs-per-gender 15 --minds-per-class 5 --minds-validation-per-class 6; echo "exit=$?"
echo "=== resumen ==="
$AUX - "$R" <<'PY'
import json, sys, collections
from pathlib import Path
R = Path(sys.argv[1]); c = R / "corpus"
rep = json.load((c / "prepare_report.json").open(encoding="utf-8"))
print("status", rep["status"], "counts", rep.get("counts"))
for ds in ("fleurs", "minds14"):
    d = rep["datasets"][ds]; print(ds, "policy", d["speech_ratio_policy"]); print(ds, "counts", json.dumps({k: v for k, v in d["counts"].items() if k != "per_class"}))
ex = [json.loads(l) for l in (c / "exclusions.jsonl").open(encoding="utf-8")]
print("exclusions", collections.Counter((e["dataset"], e["stage"], tuple(e["reasons"])) for e in ex).most_common())
print("shards", {k: (v["sha256"][:16], v["sha256_matches_hub"], v["sha256_matches_expected"]) for k, v in rep["shards"].items()})
rows = [json.loads(l) for l in (c / "corpus_manifest.jsonl").open(encoding="utf-8")]
print("manifest rows", len(rows), collections.Counter((r["dataset"], r["role"]) for r in rows))
PY
du -sh "$R/corpus"
echo DONE
