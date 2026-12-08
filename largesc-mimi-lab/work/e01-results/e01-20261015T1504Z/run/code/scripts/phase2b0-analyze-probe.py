"""Fase 2B-0 · Análisis local de la sonda: puertas, métricas de frontera por método, WER/intención de los WAV producidos.

Entradas: ``run/probe/probe_report.json``, ``run/asr/probe.jsonl`` (1 repetición), ``run/asr/probe_spot3.jsonl`` (comprobación
de determinismo), manifiesto y clasificador de Fase 1. Salidas: ``analysis.json``, ``ANALYSIS.md`` y tablas CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run/ descargado de la VM")
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    import joblib

    run, r1, out = Path(args.run), Path(args.phase1_run), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((run / "probe" / "probe_report.json").read_text(encoding="utf-8"))
    manifest = {r["sample_id"]: r for r in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl")}
    model = joblib.load(r1 / "receiver" / "model.joblib")
    asr = {r["job_id"]: r for r in p1.read_jsonl(run / "asr" / "probe.jsonl")}
    spot = defaultdict(list)
    for r in p1.read_jsonl(run / "asr" / "probe_spot3.jsonl"):
        spot[r["job_id"]].append(p1.normalize_text(r["text"] or ""))
    determinism = {job: len(set(texts)) == 1 for job, texts in spot.items()}

    gate1_rows, locality_rows, method_rows = [], [], []
    for s in report["samples"]:
        for k, g in s.get("gate1_equivalence", {}).items():
            gate1_rows.append({"sample_id": s["sample_id"], "K": k, "max_abs_diff": g["max_abs_diff"], "exact": g["exact"]})
        loc = s.get("decode_latent_frame_local", {})
        locality_rows.append({"sample_id": s["sample_id"], "max_abs_diff": loc.get("max_abs_diff"), "passed_1e-6": loc.get("passed"), "slice": loc.get("slice")})
        ref_norm = manifest[s["sample_id"]]["reference_text_normalized"]
        truth = manifest[s["sample_id"]].get("intent")
        for kind, sched in s.get("schedules", {}).items():
            for method, m in sched["methods"].items():
                job = f"{s['sample_id']}__{kind}__{method}"
                text = p1.normalize_text((asr.get(job) or {}).get("text") or "")
                wc = p1.wer_cer(ref_norm, text)
                pred = str(model.predict([text or " "])[0]) if truth else None
                method_rows.append({"sample_id": s["sample_id"], "dataset": s["dataset"], "schedule": kind, "method": method, "n_transitions": m.get("n_transitions"), "lsd_boundary_db": m.get("lsd_boundary_mean_db"), "lsd_interior_db": m.get("lsd_interior_mean_db"), "lsd_boundary_excess_db": m.get("lsd_boundary_excess_db"), "energy_jump_out_db": m.get("energy_jump_output_db_mean"), "energy_jump_ref_db": m.get("energy_jump_reference_db_mean"), "si_sdr_vs_k8_db": m.get("si_sdr_vs_k8_db"), "hole_lsd_db": (m.get("hole") or {}).get("lsd_in_hole_vs_k8_db"), "hole_si_sdr_db": (m.get("hole") or {}).get("si_sdr_in_hole_vs_k8_db"), "spillover_ms": (m.get("hole") or {}).get("spillover_after_hole_ms"), "max_abs_diff_before_hole": (m.get("hole") or {}).get("max_abs_diff_before_hole"), "exact_equal_k4": m.get("exact_equal_k4"), "wer": wc["wer"], "cer": wc["cer"], "intent_pred": pred, "intent_correct": (pred == truth) if truth else None, "hypothesis": text[:120]})
        for k in (1, 2, 4, 8):
            job = f"{s['sample_id']}__k{k}"
            text = p1.normalize_text((asr.get(job) or {}).get("text") or "")
            wc = p1.wer_cer(ref_norm, text)
            pred = str(model.predict([text or " "])[0]) if truth else None
            method_rows.append({"sample_id": s["sample_id"], "dataset": s["dataset"], "schedule": f"fixed_k{k}", "method": "decode", "wer": wc["wer"], "cer": wc["cer"], "intent_pred": pred, "intent_correct": (pred == truth) if truth else None, "hypothesis": text[:120]})
    # Propagación temporal tras el hueco o la transición: LSD frente a K=8 (o al K vigente) por ventanas después del evento
    import soundfile as sf

    spec = __import__("importlib.util").util.spec_from_file_location("probe_helpers", ROOT / "scripts" / "phase2b0-latent-mix-probe.py")
    helpers = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    windows = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)]
    propagation_rows = []
    for s in report["samples"]:
        sample_dir = run / "probe" / s["sample_id"]
        if not (sample_dir / "k8.wav").is_file():
            continue
        k8, _ = sf.read(str(sample_dir / "k8.wav"), dtype="float32")
        for kind, sched in s.get("schedules", {}).items():
            if kind not in ("hole_mid", "hole_start", "half_2_8"):
                continue
            segs = sched["schedule_summary"]["segments"]
            event_end_frame = next((e for st, e, k in segs if k == 0), None) if "hole" in kind else sched["schedule_summary"]["transitions"][0]
            event_end = event_end_frame * helpers.FRAME
            for method in sched["methods"]:
                path = sample_dir / f"{kind}__{method}.wav"
                if not path.is_file():
                    continue
                y, _ = sf.read(str(path), dtype="float32")
                n = min(len(y), len(k8))
                row = {"sample_id": s["sample_id"], "schedule": kind, "method": method}
                for w0, w1 in windows:
                    a, b = event_end + int(w0 * helpers.SR), event_end + int(w1 * helpers.SR)
                    if b <= n:
                        row[f"lsd_after_{w0:g}-{w1:g}s_db"] = helpers.log_spectral_distance(y[a:b], k8[a:b])
                        row[f"maxdiff_after_{w0:g}-{w1:g}s"] = float(np.max(np.abs(y[a:b] - k8[a:b])))
                propagation_rows.append(row)
    _csv(out / "propagation_after_event.csv", propagation_rows)
    propagation_agg: dict[str, Any] = {}
    for kind in ("hole_mid", "hole_start", "half_2_8"):
        propagation_agg[kind] = {}
        for method in sorted({r["method"] for r in propagation_rows if r["schedule"] == kind}):
            rows = [r for r in propagation_rows if r["schedule"] == kind and r["method"] == method]
            propagation_agg[kind][method] = {f"{w0:g}-{w1:g}s": {"lsd_db": _mean([r.get(f"lsd_after_{w0:g}-{w1:g}s_db") for r in rows]), "max_abs_diff": _mean([r.get(f"maxdiff_after_{w0:g}-{w1:g}s") for r in rows])} for w0, w1 in windows}
    _csv(out / "gate1_equivalence.csv", gate1_rows)
    _csv(out / "decode_latent_locality.csv", locality_rows)
    _csv(out / "schedule_methods.csv", method_rows)

    # agregados por schedule × método
    agg: dict[str, Any] = {}
    for kind in sorted({r["schedule"] for r in method_rows}):
        agg[kind] = {}
        for method in sorted({r["method"] for r in method_rows if r["schedule"] == kind}):
            rows = [r for r in method_rows if r["schedule"] == kind and r["method"] == method]
            agg[kind][method] = {"n": len(rows), **{key: _mean([r.get(key) for r in rows]) for key in ("lsd_boundary_db", "lsd_interior_db", "lsd_boundary_excess_db", "energy_jump_out_db", "energy_jump_ref_db", "si_sdr_vs_k8_db", "hole_lsd_db", "hole_si_sdr_db", "spillover_ms", "max_abs_diff_before_hole", "wer", "cer")}, "intent_accuracy_minds": _mean([1.0 if r["intent_correct"] else 0.0 for r in rows if r["intent_correct"] is not None]), "exact_equal_k4_all": all(r.get("exact_equal_k4") for r in rows) if any(r.get("exact_equal_k4") is not None for r in rows) else None}
    analysis = {
        "kind": "phase2b0-analysis",
        "created_utc": p1.utc_now_iso(),
        "gate1": {"all_within_1e-6": all(r["max_abs_diff"] <= 1e-6 for r in gate1_rows), "all_exact": all(r["exact"] for r in gate1_rows), "max_abs_diff_max": max(r["max_abs_diff"] for r in gate1_rows)},
        "decode_latent_locality": {"passed_1e-6": sum(1 for r in locality_rows if r["passed_1e-6"]), "n": len(locality_rows), "max_abs_diff_max": max(r["max_abs_diff"] for r in locality_rows), "max_abs_diff_values": sorted(r["max_abs_diff"] for r in locality_rows)},
        "const4_exact_all": report.get("const4_exact_all"),
        "codes8_identical_to_phase1": all(s.get("codes8_identical_to_phase1") for s in report["samples"]),
        "asr_determinism_spot": {"jobs": len(determinism), "identical_3_reps": sum(determinism.values())},
        "model": report.get("model"),
        "silence_latent": report.get("silence_latent"),
        "aggregates": agg,
        "propagation_after_event": propagation_agg,
    }
    p1.write_json(out / "analysis.json", analysis)
    (out / "ANALYSIS.md").write_text(render(analysis), encoding="utf-8")
    print(json.dumps({k: analysis[k] for k in ("gate1", "decode_latent_locality", "const4_exact_all", "codes8_identical_to_phase1", "asr_determinism_spot")}, indent=2, default=str))
    for kind, methods in agg.items():
        for method, m in methods.items():
            print(f"{kind:12s} {method:22s} n={m['n']} lsdB={_f(m['lsd_boundary_db'])} lsdI={_f(m['lsd_interior_db'])} excess={_f(m['lsd_boundary_excess_db'])} jumpOut={_f(m['energy_jump_out_db'])} jumpRef={_f(m['energy_jump_ref_db'])} sisdr8={_f(m['si_sdr_vs_k8_db'])} holeLSD={_f(m['hole_lsd_db'])} spill={_f(m['spillover_ms'])} preHole={_f(m['max_abs_diff_before_hole'], 5)} wer={_f(m['wer'])} acc={_f(m['intent_accuracy_minds'])}")
    return 0


def _f(v: Any, d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def _mean(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.mean(clean)) if clean else None


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render(a: dict[str, Any]) -> str:
    lines = ["# Fase 2B-0 · análisis de la sonda", "", f"- Puerta 1 (equivalencia K constante): dentro de 1e-6 en todos: {a['gate1']['all_within_1e-6']}; bit a bit: {a['gate1']['all_exact']}; máx |Δ| {a['gate1']['max_abs_diff_max']:.2e}", f"- Localidad por frame de `decode_latent` (recorte temporal): {a['decode_latent_locality']['passed_1e-6']}/{a['decode_latent_locality']['n']} dentro de 1e-6; máx |Δ| {a['decode_latent_locality']['max_abs_diff_max']:.2e}", f"- Schedule constante K=4 vía mezcla de latentes idéntico a `decode(codes_4)`: {a['const4_exact_all']}", f"- Tokens K=8 idénticos a los de Fase 1: {a['codes8_identical_to_phase1']}", f"- Determinismo ASR (5 trabajos × 3 repeticiones): {a['asr_determinism_spot']['identical_3_reps']}/{a['asr_determinism_spot']['jobs']} idénticos", "", "| Schedule | Método | n | LSD frontera (dB) | LSD interior | Exceso | Salto energía salida / ref (dB) | SI-SDR vs K8 | LSD en hueco | Propagación tras hueco (ms) | WER | Acc. intención (MInDS) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for kind, methods in a["aggregates"].items():
        for method, m in methods.items():
            lines.append(f"| {kind} | {method} | {m['n']} | {_f(m['lsd_boundary_db'])} | {_f(m['lsd_interior_db'])} | {_f(m['lsd_boundary_excess_db'])} | {_f(m['energy_jump_out_db'])} / {_f(m['energy_jump_ref_db'])} | {_f(m['si_sdr_vs_k8_db'], 1)} | {_f(m['hole_lsd_db'])} | {_f(m['spillover_ms'], 0)} | {_f(m['wer'])} | {_f(m['intent_accuracy_minds'])} |")
    lines += ["", "## Propagación tras el evento: LSD frente a K=8 (dB) por ventana posterior", "", "| Schedule | Método | 0–0,25 s | 0,25–0,5 s | 0,5–1 s | 1–2 s | 2–4 s |", "|---|---|---|---|---|---|---|"]
    for kind, methods in a.get("propagation_after_event", {}).items():
        for method, w in methods.items():
            lines.append(f"| {kind} | {method} | " + " | ".join(_f((w.get(key) or {}).get("lsd_db")) for key in ("0-0.25s", "0.25-0.5s", "0.5-1s", "1-2s", "2-4s")) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
