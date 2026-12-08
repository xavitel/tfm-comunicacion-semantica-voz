"""Comparativa pareada Turbo vs large-v3 sobre todos los bloques historicos.

Lee las metricas historicas (arbol local, selladas) y las del rescoring large-v3 descargado
en ``metrics/shadow/``. No modifica ningun artefacto historico. Escribe:
  metrics/comparison.json          datos completos
  report/tablas-comparativas.md    tablas listas para el addendum
"""
from __future__ import annotations
import csv, json, pathlib, sys

RUN = pathlib.Path(__file__).resolve().parent
WORK = RUN.parent
SH = RUN / "metrics/shadow"
HIST = {
    "p1": WORK / "phase1-results/phase1-20260902T1630Z",
    "p1run": WORK / "phase1-results/phase1-20260902T1630Z/run",
    "p2a": WORK / "phase2-results/phase2a-20260902T1900Z/public",
    "p2b": WORK / "phase2-results/phase2b-lite-20260902T2150Z",
    "p2c": WORK / "phase2-results/phase2c-20260904T1735Z",
}


def read_csv_map(path: pathlib.Path, keys: tuple[str, ...]) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {tuple(r[k] for k in keys): r for r in csv.DictReader(fh)}


def jload(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v


def delta_rows(old, new, keys, metrics, label_fn):
    rows = []
    for k in sorted(set(old) & set(new)):
        rec = {"key": label_fn(k)}
        for m in metrics:
            o, n = num(old[k].get(m)), num(new[k].get(m))
            if o is None or n is None:
                continue
            rec[m] = {"turbo": round(o, 4), "largev3": round(n, 4), "delta": round(n - o, 4)}
        if len(rec) > 1:
            rows.append(rec)
    return rows


out = {"kind": "asr-sensitivity-largev3-comparison", "blocks": {}, "conclusions": {}}

# ---------------------------------------------------------------- Fase 1
for name, metrics in (("fleurs", ("wer_mean", "cer_mean", "wer_bounded_mean")),
                      ("minds14", ("intent_accuracy", "macro_f1", "wer_vs_dataset_text_mean"))):
    old = read_csv_map(HIST["p1run"] / f"eval/aggregates_{name}.csv", ("condition",))
    new = read_csv_map(SH / f"p1/eval/aggregates_{name}.csv", ("condition",))
    out["blocks"][f"phase1_{name}"] = delta_rows(old, new, ("condition",), metrics, lambda k: k[0])

g_old, g_new = jload(HIST["p1run"] / "receiver/gates_report.json"), jload(SH / "p1/receiver/gates_report.json")
if g_old and g_new:
    out["blocks"]["phase1_gates"] = {
        g: {"turbo": g_old[g]["value"], "largev3": g_new[g]["value"],
            "delta": round(g_new[g]["value"] - g_old[g]["value"], 4),
            "passed_turbo": g_old[g]["passed"], "passed_largev3": g_new[g]["passed"]}
        for g in ("gate1", "gate2") if g in g_old and g in g_new
    }

# ---------------------------------------------------------------- 2A
a_old, a_new = jload(HIST["p2a"] / "eval/summary.json"), jload(SH / "p2a/eval/summary.json")
if a_old and a_new:
    def pick(s):
        return {
            "adaptive_accuracy": s["adaptive"]["accuracy"], "adaptive_mean_k": s["adaptive"]["mean_k"],
            "adaptive_macro_f1": s["adaptive"]["macro_f1"],
            "k8_accuracy": s["fixed"]["8"]["accuracy"], "k4_accuracy": s["fixed"]["4"]["accuracy"],
            "k2_accuracy": s["fixed"]["2"]["accuracy"],
            "bytes_reduction_vs_k8": s["paired_vs_k8"]["bytes_reduction_fraction_vs_k8"],
            "budget_matched_mean": s["budget_matched_permutations"]["accuracy_mean"],
            "semantic_percentile": s["budget_matched_permutations"]["semantic_percentile"],
            "all_targets_met": s["verdict"]["all_targets_met"],
            "oracle_mean_k": s["oracle"]["mean_k"],
        }
    o, n = pick(a_old), pick(a_new)
    out["blocks"]["phase2a_sealed"] = {
        k: {"turbo": o[k], "largev3": n[k],
            "delta": (round(n[k] - o[k], 4) if isinstance(o[k], (int, float)) and not isinstance(o[k], bool) else None)}
        for k in o
    }

# ---------------------------------------------------------------- 2B y 2C
for tag, hist_dir, shadow_dir, metrics in (
    ("phase2b", HIST["p2b"] / "eval", SH / "p2b/eval",
     ("accuracy_mean_over_seeds", "wer_fleurs_mean", "wer_minds_mean", "mean_final_k")),
    ("phase2c", HIST["p2c"] / "eval", SH / "p2c/eval",
     ("accuracy_mean_over_seeds", "wer_fleurs_mean", "wer_minds_mean", "mean_final_k")),
):
    old = read_csv_map(hist_dir / "by_condition_arm.csv", ("arm", "condition"))
    new = read_csv_map(shadow_dir / "by_condition_arm.csv", ("arm", "condition"))
    out["blocks"][tag] = delta_rows(old, new, ("arm", "condition"), metrics, lambda k: f"{k[0]}/{k[1]}")

b_old, b_new = jload(HIST["p2b"] / "eval/summary.json"), jload(SH / "p2b/eval/summary.json")
if b_old and b_new:
    out["blocks"]["phase2b_extra"] = {
        "determinism_spot": {"turbo": b_old.get("asr_determinism_spot"), "largev3": b_new.get("asr_determinism_spot")},
        "hypotheses_turbo": (jload(HIST["p2b"] / "eval/hypotheses.json") or {}),
        "hypotheses_largev3": (jload(SH / "p2b/eval/hypotheses.json") or {}),
    }
c_gold, c_gnew = jload(HIST["p2c"] / "eval/gates.json"), jload(SH / "p2c/eval/gates.json")
if c_gold and c_gnew:
    out["blocks"]["phase2c_gates"] = {"turbo": c_gold, "largev3": c_gnew}
c_sold, c_snew = jload(HIST["p2c"] / "eval/summary.json"), jload(SH / "p2c/eval/summary.json")
if c_sold and c_snew:
    out["blocks"]["phase2c_extra"] = {
        "determinism_spot": {"turbo": c_sold.get("asr_determinism_spot"), "largev3": c_snew.get("asr_determinism_spot")},
    }

# ---------------------------------------------------------------- conclusiones
def cond_map(block, metric):
    return {r["key"]: r[metric] for r in out["blocks"].get(block, []) if metric in r}


def check(name, turbo, largev3, holds_turbo, holds_largev3, note=""):
    out["conclusions"][name] = {
        "turbo": turbo, "largev3": largev3,
        "holds_turbo": holds_turbo, "holds_largev3": holds_largev3,
        "changed": bool(holds_turbo) != bool(holds_largev3), "note": note,
    }


f = cond_map("phase1_fleurs", "wer_mean")
m = cond_map("phase1_minds14", "intent_accuracy")
if f and m:
    ks = ["mimi_k1", "mimi_k2", "mimi_k4", "mimi_k8"]
    if all(k in f for k in ks):
        wt = [f[k]["turbo"] for k in ks]; wn = [f[k]["largev3"] for k in ks]
        check("C1_wer_monotonic_in_K", wt, wn,
              all(a > b for a, b in zip(wt, wt[1:])), all(a > b for a, b in zip(wn, wn[1:])),
              "WER debe bajar al anadir codebooks")
    if all(k in m for k in ks):
        at = [m[k]["turbo"] for k in ks]; an = [m[k]["largev3"] for k in ks]
        check("C2_accuracy_monotonic_in_K", at, an,
              all(a < b for a, b in zip(at, at[1:])), all(a < b for a, b in zip(an, an[1:])),
              "accuracy de intencion debe subir al anadir codebooks")
    if "mimi_k8" in m and "opus_6k" in m:
        dt = round(m["mimi_k8"]["turbo"] - m["opus_6k"]["turbo"], 4)
        dn = round(m["mimi_k8"]["largev3"] - m["opus_6k"]["largev3"], 4)
        check("C3_k8_matches_opus6k_intent", dt, dn, abs(dt) <= 0.02, abs(dn) <= 0.02,
              "K=8 equipara a Opus 6k en intencion (|delta| <= 0,02)")

a = out["blocks"].get("phase2a_sealed")
if a:
    dt = round(a["adaptive_accuracy"]["turbo"] - a["k8_accuracy"]["turbo"], 4)
    dn = round(a["adaptive_accuracy"]["largev3"] - a["k8_accuracy"]["largev3"], 4)
    check("C4_adaptive_not_worse_than_k8_clean", dt, dn, dt >= -0.02, dn >= -0.02,
          "criterio de calibracion: accuracy adaptativa >= K8 - 0,02")
    check("C5_adaptive_mean_k_le_6", a["adaptive_mean_k"]["turbo"], a["adaptive_mean_k"]["largev3"],
          a["adaptive_mean_k"]["turbo"] <= 6, a["adaptive_mean_k"]["largev3"] <= 6, "K medio <= 6")
    check("C6_beats_budget_matched", a["semantic_percentile"]["turbo"], a["semantic_percentile"]["largev3"],
          a["semantic_percentile"]["turbo"] >= 95, a["semantic_percentile"]["largev3"] >= 95,
          "percentil frente a permutaciones igualadas en bits")

b = cond_map("phase2b", "accuracy_mean_over_seeds")
if b:
    for cond in ("iid10", "ge10"):
        k8, op = f"k8/{cond}", f"opus_6k/{cond}"
        if k8 in b and op in b:
            dt = round(b[k8]["turbo"] - b[op]["turbo"], 4)
            dn = round(b[k8]["largev3"] - b[op]["largev3"], 4)
            check(f"C7_mimi_more_fragile_than_opus_{cond}", dt, dn, dt < 0, dn < 0,
                  "2B-Lite: K8 por debajo de Opus 6k bajo perdidas (fragilidad de MIMI)")
        ad, k8b = f"adaptive/{cond}", f"k8/{cond}"
        if ad in b and k8b in b:
            dt = round(b[ad]["turbo"] - b[k8b]["turbo"], 4)
            dn = round(b[ad]["largev3"] - b[k8b]["largev3"], 4)
            check(f"C8_adaptive_close_to_k8_{cond}", dt, dn, dt >= -0.05, dn >= -0.05,
                  "adaptativa a menos de 5 pp de K8 con menos bytes")

c = cond_map("phase2c", "accuracy_mean_over_seeds")
if c:
    for cond in ("iid10", "ge10"):
        r8, u8 = f"R8/{cond}", f"U8/{cond}"
        if r8 in c and u8 in c:
            dt = round(c[r8]["turbo"] - c[u8]["turbo"], 4)
            dn = round(c[r8]["largev3"] - c[u8]["largev3"], 4)
            check(f"C9_uep_beats_uniform_{cond}", dt, dn, dt > 0, dn > 0,
                  "2C: proteger el tier 1 supera a la proteccion uniforme")
        ar, a0 = f"AR/{cond}", f"A0/{cond}"
        if ar in c and a0 in c:
            dt = round(c[ar]["turbo"] - c[a0]["turbo"], 4)
            dn = round(c[ar]["largev3"] - c[a0]["largev3"], 4)
            check(f"C10_protected_adaptive_gains_{cond}", dt, dn, dt > 0, dn > 0,
                  "adaptativa protegida mejora a la adaptativa sin proteger")
gates = out["blocks"].get("phase2c_gates")
if gates:
    for cond in ("iid10", "ge10"):
        t = gates["turbo"]["uep_specific_value"].get(cond, {})
        n = gates["largev3"]["uep_specific_value"].get(cond, {})
        if t and n:
            check(f"C11_uep_gate_verdict_{cond}", t.get("verdict"), n.get("verdict"),
                  t.get("verdict") == "favorable", n.get("verdict") == "favorable",
                  "veredicto de la puerta UEP (IC excluye el cero)")

out["summary"] = {
    "conclusions_total": len(out["conclusions"]),
    "conclusions_changed": sorted(k for k, v in out["conclusions"].items() if v["changed"]),
    "blocks_present": sorted(k for k, v in out["blocks"].items() if v),
}

(RUN / "metrics").mkdir(exist_ok=True)
(RUN / "metrics/comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- tablas markdown
L = []
L.append("# Tablas comparativas · Turbo vs large-v3\n")
L.append("Generado por `compare-all.py`. Turbo = resultado historico sellado; large-v3 = rescoring de sensibilidad.\n")


def table(title, rows, metrics, keyname="Condicion"):
    if not rows:
        return
    L.append(f"\n## {title}\n")
    heads = [keyname]
    for m in metrics:
        heads += [f"{m} turbo", f"{m} large-v3", "Δ"]
    L.append("| " + " | ".join(heads) + " |")
    L.append("|" + "---|" * len(heads))
    for r in rows:
        cells = [str(r["key"])]
        for m in metrics:
            if m in r:
                cells += [f'{r[m]["turbo"]:.4f}', f'{r[m]["largev3"]:.4f}', f'{r[m]["delta"]:+.4f}']
            else:
                cells += ["", "", ""]
        L.append("| " + " | ".join(cells) + " |")


table("Fase 1 · FLEURS (referencia humana)", out["blocks"].get("phase1_fleurs", []), ("wer_mean", "cer_mean"))
table("Fase 1 · MInDS-14 (intencion; WER auxiliar)", out["blocks"].get("phase1_minds14", []), ("intent_accuracy", "wer_vs_dataset_text_mean"))
table("2B-Lite · accuracy de intencion y WER FLEURS por brazo y condicion", out["blocks"].get("phase2b", []), ("accuracy_mean_over_seeds", "wer_fleurs_mean"), "Brazo/Condicion")
table("2C · accuracy de intencion y WER FLEURS por brazo y condicion", out["blocks"].get("phase2c", []), ("accuracy_mean_over_seeds", "wer_fleurs_mean"), "Brazo/Condicion")

if out["blocks"].get("phase1_gates"):
    L.append("\n## Fase 1 · puertas del receptor\n")
    L.append("| Puerta | Turbo | large-v3 | Δ | Pasa turbo | Pasa large-v3 |")
    L.append("|---|---|---|---|---|---|")
    for g, v in out["blocks"]["phase1_gates"].items():
        L.append(f'| {g} | {v["turbo"]:.4f} | {v["largev3"]:.4f} | {v["delta"]:+.4f} | {v["passed_turbo"]} | {v["passed_largev3"]} |')

if out["blocks"].get("phase2a_sealed"):
    L.append("\n## 2A · evaluacion sellada con la politica congelada\n")
    L.append("| Magnitud | Turbo | large-v3 | Δ |")
    L.append("|---|---|---|---|")
    for k, v in out["blocks"]["phase2a_sealed"].items():
        d = "" if v["delta"] is None else f'{v["delta"]:+.4f}'
        L.append(f'| {k} | {v["turbo"]} | {v["largev3"]} | {d} |')

L.append("\n## Conclusiones comprobadas\n")
L.append("| Comprobacion | Turbo | large-v3 | Se sostiene (turbo) | Se sostiene (large-v3) | Cambia |")
L.append("|---|---|---|---|---|---|")
for k, v in out["conclusions"].items():
    L.append(f'| {k} | {v["turbo"]} | {v["largev3"]} | {v["holds_turbo"]} | {v["holds_largev3"]} | {"**SI**" if v["changed"] else "no"} |')

(RUN / "report").mkdir(exist_ok=True)
(RUN / "report/tablas-comparativas.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
print("escrito metrics/comparison.json y report/tablas-comparativas.md")
