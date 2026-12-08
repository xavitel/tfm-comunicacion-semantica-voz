#!/usr/bin/env bash
# Paso 51 · comparativa piloto large-v3 vs turbo (solo lectura de metricas ya calculadas).
set -uo pipefail
R="${R:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python
P1=/root/voiceexp-phase1/phase1-20260902T1630Z
S="$R/shadow/p1"

$AUX - "$S" "$P1" "$R" <<'PY'
import json, pathlib, sys, csv
S, P1, R = (pathlib.Path(x) for x in sys.argv[1:4])

def agg(path):
    with path.open(encoding="utf-8") as fh:
        return {r["condition"]: r for r in csv.DictReader(fh)}

def gate_block(path):
    g = json.loads(path.read_text(encoding="utf-8"))
    def find(node, name):
        if isinstance(node, dict):
            if node.get("name", "").startswith(name):
                return node
            for v in node.values():
                r = find(v, name)
                if r:
                    return r
        elif isinstance(node, list):
            for v in node:
                r = find(v, name)
                if r:
                    return r
        return None
    out = {}
    for key, prefix in (("gate1", "gate1"), ("gate2", "gate2")):
        node = find(g, prefix) or {}
        out[key] = {k: node.get(k) for k in ("value", "threshold", "passed", "accuracy", "macro_f1", "wer_mean", "unstable", "empty") if k in node}
    out["top_keys"] = sorted(g.keys())
    return out

out = {"kind": "asr-sensitivity-pilot-comparison", "gates": {}, "blocks": {}}
out["gates"]["turbo"] = gate_block(P1 / "receiver/gates_report.json")
out["gates"]["large_v3"] = gate_block(S / "receiver/gates_report.json")
print("GATES turbo   :", json.dumps(out["gates"]["turbo"], ensure_ascii=False))
print("GATES large-v3:", json.dumps(out["gates"]["large_v3"], ensure_ascii=False))

for name in ("fleurs", "minds14"):
    new, old = agg(S / f"eval/aggregates_{name}.csv"), agg(P1 / f"eval/aggregates_{name}.csv")
    cols = sorted(next(iter(new.values())).keys())
    metric = "wer_mean" if name == "fleurs" else ("accuracy" if "accuracy" in cols else "accuracy_mean")
    extra = "cer_mean" if name == "fleurs" else "wer_aux_mean"
    rows = []
    for cond in old:
        if cond not in new:
            continue
        rec = {"condition": cond}
        for m in (metric, extra):
            if m in old[cond] and m in new[cond]:
                try:
                    o, n = float(old[cond][m]), float(new[cond][m])
                except ValueError:
                    continue
                rec[f"{m}_turbo"], rec[f"{m}_largev3"], rec[f"{m}_delta"] = round(o, 4), round(n, 4), round(n - o, 4)
        rows.append(rec)
    out["blocks"][name] = {"metric": metric, "columns": cols, "rows": rows}
    print(f"--- {name} · {metric} (+ {extra})")
    for r in rows:
        base = f'   {r["condition"]:<12}'
        if f"{metric}_turbo" in r:
            base += f' {metric}: turbo={r[f"{metric}_turbo"]:.4f} largev3={r[f"{metric}_largev3"]:.4f} d={r[f"{metric}_delta"]:+.4f}'
        if f"{extra}_turbo" in r:
            base += f' | {extra}: {r[f"{extra}_turbo"]:.4f} -> {r[f"{extra}_largev3"]:.4f} ({r[f"{extra}_delta"]:+.4f})'
        print(base)

(R / "metrics").mkdir(exist_ok=True)
(R / "metrics/pilot-comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("written metrics/pilot-comparison.json")
PY
echo "=== PILOT_COMPARE_51_DONE"
