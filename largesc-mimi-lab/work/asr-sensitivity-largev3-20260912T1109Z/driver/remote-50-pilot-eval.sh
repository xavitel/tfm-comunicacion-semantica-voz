#!/usr/bin/env bash
# Paso 50 · run sombra de Fase 1 + evaluacion con las transcripciones large-v3 (piloto, 1 repeticion).
# Los arboles historicos se montan por enlace simbolico y solo se leen; todo lo escrito va al run sombra.
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
CODE=/root/voiceexp-phase1/phase1-20260902T1630Z/code
P1=/root/voiceexp-phase1/phase1-20260902T1630Z
S="$R/shadow/p1"

rm -rf "$S"; mkdir -p "$S/asr" "$S/receiver" "$S/eval"
ln -s "$P1/corpus" "$S/corpus"
ln -s "$P1/variants" "$S/variants"
cp "$P1/receiver/receiver_report.json" "$P1/receiver/model.joblib" "$S/receiver/"
ln -s "$R/asr/p1_validation.jsonl" "$S/asr/validation_original.jsonl"
ln -s "$R/asr/p1_campaign.jsonl" "$S/asr/campaign.jsonl"
cp "$P1/config.json" "$S/" 2>/dev/null || true
echo "=== run sombra"; ls -l "$S"; echo "rows val=$(wc -l < "$S/asr/validation_original.jsonl") camp=$(wc -l < "$S/asr/campaign.jsonl")"

cd "$CODE"
echo "=== gates (puertas 1 y 2 con large-v3) $(date -u +%T)"
$AUX scripts/phase1-evaluate.py --run-dir "$S" --mode gates --reps 1 --no-gallery --no-figures; echo "exit_gates=$?"
echo "=== campaign $(date -u +%T)"
$AUX scripts/phase1-evaluate.py --run-dir "$S" --mode campaign --reps 1 --n-boot 2000 --seed 20260902 --no-gallery --no-figures; echo "exit_campaign=$?"

echo "=== comparativa large-v3 vs turbo (piloto)"
$AUX - "$S" "$P1" "$R" <<'PY'
import json, pathlib, sys, csv
S, P1, R = (pathlib.Path(x) for x in sys.argv[1:4])

def agg(path):
    with path.open(encoding="utf-8") as fh:
        return {r["condition"]: r for r in csv.DictReader(fh)}

out = {"kind": "asr-sensitivity-pilot-comparison", "blocks": {}}
g_new = json.loads((S / "receiver/gates_report.json").read_text(encoding="utf-8"))
g_old = json.loads((P1 / "receiver/gates_report.json").read_text(encoding="utf-8"))

def gate2(g):
    x = g["gates"]["gate2"]
    return {"accuracy": x.get("accuracy"), "macro_f1": x.get("macro_f1"), "passed": x.get("passed"),
            "wer_mean_aux": x.get("wer_mean"), "unstable": x.get("unstable"), "empty": x.get("empty")}

out["gate2"] = {"turbo": gate2(g_old), "large_v3": gate2(g_new)}
print("GATE2 turbo   :", json.dumps(out["gate2"]["turbo"], ensure_ascii=False))
print("GATE2 large-v3:", json.dumps(out["gate2"]["large_v3"], ensure_ascii=False))

for name, key in (("fleurs", "wer_mean"), ("minds14", "accuracy_mean")):
    new = agg(S / f"eval/aggregates_{name}.csv"); old = agg(P1 / f"eval/aggregates_{name}.csv")
    rows = []
    kk = key if key in next(iter(new.values())) else ("wer_mean" if "wer_mean" in next(iter(new.values())) else "accuracy")
    for cond in old:
        if cond not in new:
            continue
        try:
            o, n = float(old[cond][kk]), float(new[cond][kk])
        except (KeyError, ValueError):
            continue
        rows.append({"condition": cond, "turbo": round(o, 4), "large_v3": round(n, 4), "delta": round(n - o, 4)})
    out["blocks"][name] = {"metric": kk, "rows": rows}
    print(f"--- {name} ({kk})")
    for r in rows:
        print(f'   {r["condition"]:<12} turbo={r["turbo"]:.4f}  large-v3={r["large_v3"]:.4f}  d={r["delta"]:+.4f}')

# columnas disponibles, para el informe
out["columns"] = {n: sorted(next(iter(agg(S / f"eval/aggregates_{n}.csv").values())).keys()) for n in ("fleurs", "minds14")}
(R / "metrics").mkdir(exist_ok=True)
(R / "metrics/pilot-comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
PY
echo "=== PILOT_EVAL_50_DONE"
