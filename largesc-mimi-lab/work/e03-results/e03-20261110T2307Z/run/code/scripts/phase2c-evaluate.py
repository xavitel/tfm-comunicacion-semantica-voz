"""Fase 2C · Evaluación local de la campaña de protección del tier 1 (plan v1.2 §9–§10; protocolo congelado en
``work/phase2c-prep/protocol.json``).

Entradas: ``run/`` descargado (``generation_report_{diagnostic,main}.json``, ``asr/diagnostic.jsonl``, ``asr/main.jsonl``,
``asr/main_spot3.jsonl``), run local de 2B-Lite (``eval/rows.csv`` con los brazos históricos F8 = k8, A0 = adaptive,
O6 = opus_6k y las etapas k2/k4; ``plan/masks.jsonl``), run de Fase 1 (manifiesto, receptor) y la política 2A congelada.
Brazos nuevos: R8, U8, X8, T1P (diagnóstico), AR y AX (política 2A sobre las etapas protegidas, con su propia confianza),
Opus-FEC. Contabilidad ``MIMI-LAYERED-v3`` para todos los brazos MIMI (F8 y A0 recontados con v3 para comparar en igualdad).
Estadística: diferencias pareadas por audio (promediando las 3 semillas) y bootstrap por audio arrastrando las semillas.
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
from largesc_mimi_lab import phase2 as p2  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402
from largesc_mimi_lab import phase2c as pc  # noqa: E402

COND_ORDER = ("iid05", "iid10", "ge05", "ge10")
HIST_ARMS = {"F8": "k8", "A0": "adaptive", "O6": "opus_6k", "A0_k2": "k2", "A0_k4": "k4"}
NEW_FIXED = {"R8": "r8", "U8": "u8", "X8": "x8", "T1P": "t1p", "OFEC": "opus6k_fec"}
SCHEME_OF = {"F8": "none", "R8": "repeat", "U8": "uniform", "X8": "xor", "AR": "repeat", "AX": "xor", "A0": "none"}
REPORT_ARMS = ("F8", "R8", "U8", "X8", "T1P", "A0", "AR", "AX", "O6", "OFEC")
CONTRASTS = [("R8", "U8"), ("R8", "F8"), ("X8", "U8"), ("X8", "F8"), ("X8", "R8"), ("T1P", "F8"), ("AR", "A0"), ("AX", "A0"), ("AR", "O6"), ("R8", "O6"), ("OFEC", "O6"), ("AR", "R8")]
WIRE = pb.WIRE_OVERHEAD["ipv4_udp_rtp"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run/ descargado de 2C")
    parser.add_argument("--phase2b-run", required=True, help="directorio local del run 2B-Lite (eval/rows.csv, plan/masks.jsonl)")
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-manifest", required=True)
    parser.add_argument("--protocol", required=True, help="work/phase2c-prep/protocol.json")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--skip-missing-arms", action="store_true", help="cierre reducido: ignora brazos sin ASR")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    import joblib

    run, p2b, r1, out = Path(args.run).resolve(), Path(args.phase2b_run).resolve(), Path(args.phase1_run).resolve(), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    policy_manifest = json.loads(Path(args.policy_manifest).read_text(encoding="utf-8"))
    policy_sha = p1.sha256_file(Path(args.policy))
    if policy_sha != policy_manifest["policy_sha256"]:
        raise SystemExit("policy.json no coincide con su manifiesto")
    rule = p2.PolicyRule.from_dict(json.loads(Path(args.policy).read_text(encoding="utf-8"))["rule"])
    masks_path = p2b / "plan" / "masks.jsonl"
    masks_sha = p1.sha256_file(masks_path)
    if masks_sha != protocol["sources"]["masks"]["sha256"]:
        raise SystemExit("masks.jsonl no coincide con el protocolo congelado")
    masks = {(m["sample_id"], m["condition"], m["seed"]): m for m in p1.read_jsonl(masks_path) if m["condition"] != "clean"}
    manifest = {r["sample_id"]: r for r in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"}
    samples = sorted(manifest)
    minds = [s for s in samples if manifest[s]["dataset"] == "minds14"]
    fleurs = [s for s in samples if manifest[s]["dataset"] == "fleurs"]
    codes = {s: np.load(r1 / "variants" / s / "mimi_codes8.npy") for s in samples}
    model = joblib.load(r1 / "receiver" / "model.joblib")
    classes = [str(c) for c in model.classes_]
    gen_diag = json.loads((run / "generation_report_diagnostic.json").read_text(encoding="utf-8"))
    gen_main_path = run / "generation_report_main.json"
    gen_main = json.loads(gen_main_path.read_text(encoding="utf-8")) if gen_main_path.is_file() else None
    asr_new: dict[str, dict[str, Any]] = {}
    for name in ("diagnostic.jsonl", "main.jsonl"):
        path = run / "asr" / name
        if path.is_file():
            asr_new.update({r["job_id"]: r for r in p1.read_jsonl(path) if r.get("text") is not None})
    spot = defaultdict(list)
    spot_path = run / "asr" / "main_spot3.jsonl"
    if spot_path.is_file():
        for r in p1.read_jsonl(spot_path):
            spot[r["job_id"]].append(p1.normalize_text(r["text"] or ""))
    determinism = {"jobs": len(spot), "identical_3_reps": sum(1 for t in spot.values() if len(set(t)) == 1), "main_vs_spot_identical": sum(1 for j, t in spot.items() if j in asr_new and p1.normalize_text(asr_new[j]["text"] or "") == t[0])}
    hist_rows = {(r["sample_id"], r["condition"], int(r["seed"]), r["arm"]): r for r in csv.DictReader((p2b / "eval" / "rows.csv").open(encoding="utf-8")) if r["condition"] != "clean"}

    def receiver(sample: str, text_raw: str | None, signals: dict[str, Any], stage_k: int) -> tuple[dict[str, Any], str]:
        text = p1.normalize_text(text_raw or "")
        probs = np.asarray(model.predict_proba([text if text else " "])[0], dtype=np.float64)
        pred = classes[int(np.argmax(probs))]
        outcome = p1.intent_outcome([pred], [text], manifest[sample]["intent"])
        return p2.receiver_features(probs, text, signals, stage_k=stage_k), outcome["prediction"]

    def account(sample: str, arm: str, final_k: int, cond: str, seed: int, feedback_messages: int) -> dict[str, Any]:
        scheme = SCHEME_OF[arm]
        stream = pc.build_stream(codes[sample], final_k=final_k, scheme=scheme, sample_id=sample)
        lost = masks[(sample, cond, seed)]["tier_lost_slots"]
        _, closing_lost = pc.extend_base_mask_with_closing(sample, cond, seed, stream.total_slots)
        arrived = pc.apply_loss(stream, tier_lost_slots=lost, closing_lost=closing_lost)
        acc = pc.account_stream(stream, arrived=arrived, duration_seconds=float(manifest[sample]["duration_seconds"]), feedback_messages=feedback_messages)
        app = acc.session_header_bytes + acc.header_bytes + acc.payload_bytes + acc.redundancy_bytes + acc.feedback_bytes
        packets = acc.data_packets + acc.closing_packets
        return {"app_bytes_sent": app, "wire_bytes_sent": app + WIRE * (packets + acc.feedback_messages), "wire_bytes_sent_rohc": app + 4 * (packets + acc.feedback_messages), "app_bytes_received": acc.app_bytes_received, "packets_sent": packets, "packets_lost": acc.packets_lost, "redundancy_bytes": acc.redundancy_bytes, "feedback_messages": acc.feedback_messages, "messages": feedback_messages}

    def opus_account(sample: str, cond: str, seed: int, sizes: list[int]) -> dict[str, Any]:
        d = pb.account_opus(sizes, masks[(sample, cond, seed)]["tier_lost_slots"]["1"], duration_seconds=float(manifest[sample]["duration_seconds"]))
        return {"app_bytes_sent": d["app_bytes_sent"], "wire_bytes_sent": d["wire_bytes_sent"], "wire_bytes_sent_rohc": d["wire_bytes_sent_rohc"], "app_bytes_received": d["app_bytes_received"], "packets_sent": d["packets_sent"], "packets_lost": d["packets_lost"], "redundancy_bytes": 0, "feedback_messages": 0, "messages": 1}

    gen_main_samples = {s["sample_id"]: s for s in (gen_main or {"samples": []})["samples"]}
    gen_diag_samples = {s["sample_id"]: s for s in gen_diag["samples"]}
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    seeds = sorted({k[2] for k in masks})
    for cond in COND_ORDER:
        for seed in seeds:
            tag = f"{cond}__s{seed}"
            for idx, sample in enumerate(samples):
                m = manifest[sample]
                truth, ref, dur = m.get("intent"), m["reference_text_normalized"], float(m["duration_seconds"])
                base = {"sample_id": sample, "dataset": m["dataset"], "condition": cond, "seed": seed, "duration_seconds": dur, "intent_truth": truth}
                stage_feats: dict[str, dict[int, dict[str, Any]]] = {"AR": {}, "AX": {}}
                stage_preds: dict[str, dict[int, str]] = {"AR": {}, "AX": {}}

                def add_row(arm: str, text_raw: str | None, signals: dict[str, Any], final_k: int | None, acc: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
                    text = p1.normalize_text(text_raw or "")
                    wc = p1.wer_cer(ref, text)
                    row = {**base, "arm": arm, "final_k": final_k, "text": text, "wer": wc["wer"], "cer": wc["cer"], **acc, **(extra or {})}
                    if truth:
                        feats, pred = receiver(sample, text_raw, signals, final_k or 8)
                        row.update({"intent_pred": pred, "intent_correct": pred == truth, "p_max": feats["p_max"]})
                    rows.append(row)
                    return row

                # históricos (2B-Lite) recontados con v3
                for arm, hist in (("F8", "k8"), ("O6", "opus_6k")):
                    h = hist_rows.get((sample, cond, seed, hist))
                    if h is None:
                        missing.append(f"{sample}:{tag}:{arm}")
                        continue
                    if arm == "F8":
                        acc = account(sample, "F8", 8, cond, seed, 0)
                    else:
                        sizes = gen_diag_samples.get(sample, {}).get("opus_packet_sizes", {}).get("opus_6k") if "opus_packet_sizes" in gen_diag_samples.get(sample, {}) else None
                        acc = {k: (int(float(h[k])) if h.get(k) not in (None, "") else None) for k in ("app_bytes_sent", "wire_bytes_sent", "wire_bytes_sent_rohc", "app_bytes_received", "packets_sent", "packets_lost")} | {"redundancy_bytes": 0, "feedback_messages": 0, "messages": 1}
                    add_row(arm, h["text"], {}, 8 if arm == "F8" else None, acc, {"source": "2b-lite"} if arm == "F8" else {"source": "2b-lite"})
                a0 = hist_rows.get((sample, cond, seed, "adaptive"))
                if a0 is not None:
                    fk = int(a0["final_k"])
                    add_row("A0", a0["text"], {}, fk, account(sample, "A0", fk, cond, seed, (2, 4, 8).index(fk) + 1), {"source": "2b-lite", "stop_reason": a0.get("stop_reason")})
                elif truth:
                    missing.append(f"{sample}:{tag}:A0")
                # nuevos brazos fijos
                for arm, job_arm in NEW_FIXED.items():
                    r = asr_new.get(f"{sample}__{tag}__{job_arm}")
                    if r is None:
                        if arm == "OFEC":
                            continue  # sensibilidad opcional: omitida si el smoke R5 no confirmó LBRR
                        if not (args.skip_missing_arms and arm in ("R8", "U8", "X8")):
                            missing.append(f"{sample}:{tag}:{arm}")
                        continue
                    signals = {k: r.get(k) for k in ("avg_logprob_mean", "no_speech_prob_mean", "compression_ratio_mean")}
                    if arm == "OFEC":
                        info = gen_main_samples.get(sample, {}).get("realizations", {}).get(tag, {}).get("arms", {}).get("opus6k_fec", {})
                        total = info.get("packet_bytes_total")
                        n_frames = None
                        sizes = [15] * int(round(total / 15)) if total else []
                        acc = opus_account(sample, cond, seed, sizes) if sizes else {"app_bytes_sent": total, "wire_bytes_sent": None, "wire_bytes_sent_rohc": None, "app_bytes_received": None, "packets_sent": None, "packets_lost": None, "redundancy_bytes": 0, "feedback_messages": 0, "messages": 1}
                        acc["app_bytes_sent"] = total if total is not None else acc["app_bytes_sent"]
                        row = add_row(arm, r["text"], signals, None, acc, {"fec_frames": info.get("fec_frames"), "plc_frames": info.get("plc_frames")})
                    elif arm == "T1P":
                        # diagnóstico: tier 1 perfecto; contabilidad = F8 (no es un brazo de coste real)
                        add_row(arm, r["text"], signals, 8, account(sample, "F8", 8, cond, seed, 0), {"diagnostic": True, "k_hist": json.dumps(gen_diag_samples.get(sample, {}).get("realizations", {}).get(tag, {}).get("arms", {}).get("t1p", {}).get("k_hist"))})
                    else:
                        recep = gen_main_samples.get(sample, {}).get("realizations", {}).get(tag, {}).get("arms", {}).get(job_arm, {}).get("reception", {})
                        row = add_row(arm, r["text"], signals, 8, account(sample, arm, 8, cond, seed, 0), {"hole_slots_after_protection": recep.get("hole_slots_after_protection"), "base_slots_lost": recep.get("base_slots_lost"), "base_slots_recovered_in_time": recep.get("base_slots_recovered_in_time"), "frames_in_hole": recep.get("frames_in_hole")})
                        if truth and arm in ("R8", "X8"):
                            feats, pred = receiver(sample, r["text"], signals, 8)
                            key = "AR" if arm == "R8" else "AX"
                            stage_feats[key][8], stage_preds[key][8] = feats, pred
                # adaptativas protegidas
                if truth and not args.skip_missing_arms:
                    for key, prefix, fixed in (("AR", "ar", "R8"), ("AX", "ax", "X8")):
                        ok = 8 in stage_feats[key]
                        for k in (2, 4):
                            r = asr_new.get(f"{sample}__{tag}__{prefix}_k{k}")
                            if r is None:
                                ok = False
                                missing.append(f"{sample}:{tag}:{key}_k{k}")
                                continue
                            feats, pred = receiver(sample, r["text"], {kk: r.get(kk) for kk in ("avg_logprob_mean", "no_speech_prob_mean", "compression_ratio_mean")}, k)
                            stage_feats[key][k], stage_preds[key][k] = feats, pred
                        if not ok:
                            continue
                        sim = p2.simulate_policy(rule, stage_feats[key], stage_preds[key])
                        fk = sim["final_k"]
                        src_job = f"{sample}__{tag}__{prefix}_k{fk}" if fk < 8 else f"{sample}__{tag}__{'r8' if key == 'AR' else 'x8'}"
                        r = asr_new[src_job]
                        add_row(key, r["text"], {}, fk, account(sample, key, fk, cond, seed, (2, 4, 8).index(fk) + 1), {"stop_reason": sim["stop_reason"], "path": json.dumps([(p["k"], p["accept"], round(p["confidence"], 4) if p["confidence"] is not None else None) for p in sim["path"]])})
    _csv(out / "rows.csv", rows)

    # ---------------- agregados
    def rows_of(cond: str, arm: str, dataset: str | None = None, seed: int | None = None) -> list[dict[str, Any]]:
        return [r for r in rows if r["condition"] == cond and r["arm"] == arm and (dataset is None or r["dataset"] == dataset) and (seed is None or r["seed"] == seed)]

    agg: dict[str, dict[str, Any]] = {}
    table: list[dict[str, Any]] = []
    for cond in COND_ORDER:
        agg[cond] = {}
        for arm in REPORT_ARMS:
            mr = rows_of(cond, arm, "minds14")
            if not mr:
                continue
            allr = rows_of(cond, arm)
            fl = rows_of(cond, arm, "fleurs")
            dur_total = sum(r["duration_seconds"] for r in allr)
            per_seed = [float(np.mean([r["intent_correct"] for r in rows_of(cond, arm, "minds14", s)])) for s in seeds if rows_of(cond, arm, "minds14", s)]
            wire_ok = all(r.get("wire_bytes_sent") is not None for r in allr)
            e = {
                "n_minds_rows": len(mr),
                "accuracy_mean_over_seeds": float(np.mean(per_seed)),
                "accuracy_per_seed": per_seed,
                "macro_f1_pooled": p1.macro_f1([r["intent_truth"] for r in mr], [r["intent_pred"] for r in mr], sorted(set(r["intent_truth"] for r in mr))),
                "wer_fleurs_mean": float(np.mean([r["wer"] for r in fl])) if fl else None,
                "wer_minds_mean": float(np.mean([r["wer"] for r in mr])),
                "mean_final_k": float(np.mean([r["final_k"] for r in mr])) if all(r.get("final_k") is not None for r in mr) else None,
                "k_distribution": {str(k): int(sum(1 for r in mr if r["final_k"] == k)) for k in (2, 4, 8)} if arm in ("A0", "AR", "AX") else None,
                "messages_mean": float(np.mean([r["messages"] for r in allr])),
                "app_bytes_sent_mean_minds": float(np.mean([r["app_bytes_sent"] for r in mr])) if all(r.get("app_bytes_sent") is not None for r in mr) else None,
                "wire_bytes_sent_mean_minds": float(np.mean([r["wire_bytes_sent"] for r in mr])) if wire_ok else None,
                "app_bps_aggregate": (sum(r["app_bytes_sent"] for r in allr) * 8 / dur_total) if all(r.get("app_bytes_sent") is not None for r in allr) else None,
                "wire_bps_aggregate": (sum(r["wire_bytes_sent"] for r in allr) * 8 / dur_total) if wire_ok else None,
                "hole_slots_after_protection_mean": _mean([r.get("hole_slots_after_protection") for r in allr]),
                "base_slots_recovered_in_time_mean": _mean([r.get("base_slots_recovered_in_time") for r in allr]),
            }
            agg[cond][arm] = e
            table.append({"condition": cond, "arm": arm, **{k: v for k, v in e.items() if not isinstance(v, (dict, list))}})
    _csv(out / "by_condition_arm.csv", table)

    # ---------------- contrastes pareados con bootstrap por audio
    rng = np.random.default_rng(args.seed)
    contrasts: dict[str, Any] = {}
    for cond in COND_ORDER:
        contrasts[cond] = {}
        for a, b in CONTRASTS:
            for dataset, metric in (("minds14", "intent_correct"), ("fleurs", "wer")):
                if dataset == "fleurs" and (a in ("A0", "AR", "AX") or b in ("A0", "AR", "AX")):
                    continue
                ra = {(r["sample_id"], r["seed"]): r for r in rows_of(cond, a, dataset)}
                rb = {(r["sample_id"], r["seed"]): r for r in rows_of(cond, b, dataset)}
                ids = sorted({k[0] for k in ra} & {k[0] for k in rb})
                if not ids:
                    continue
                per_audio = []
                for s in ids:
                    da = [float(ra[(s, sd)][metric]) for sd in seeds if (s, sd) in ra and (s, sd) in rb]
                    db = [float(rb[(s, sd)][metric]) for sd in seeds if (s, sd) in ra and (s, sd) in rb]
                    if da:
                        per_audio.append(np.mean(da) - np.mean(db))
                per_audio_arr = np.asarray(per_audio)
                boots = np.array([per_audio_arr[rng.integers(0, len(per_audio_arr), len(per_audio_arr))].mean() for _ in range(args.n_boot)])
                per_seed = {str(sd): float(np.mean([float(ra[(s, sd)][metric]) - float(rb[(s, sd)][metric]) for s in ids if (s, sd) in ra and (s, sd) in rb])) for sd in seeds}
                bytes_ratio = None
                if dataset == "minds14" and all(ra[k].get("wire_bytes_sent") is not None for k in ra) and all(rb[k].get("wire_bytes_sent") is not None for k in rb):
                    bytes_ratio = {"app": float(sum(ra[k]["app_bytes_sent"] for k in ra) / max(1, sum(rb[k]["app_bytes_sent"] for k in rb))), "wire": float(sum(ra[k]["wire_bytes_sent"] for k in ra) / max(1, sum(rb[k]["wire_bytes_sent"] for k in rb)))}
                contrasts[cond][f"{a}-{b}|{dataset}"] = {"metric": metric, "n_audio": len(ids), "diff_mean": float(per_audio_arr.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "fraction_le_0": float(np.mean(boots <= 0)), "per_seed": per_seed, "bytes_ratio_a_over_b": bytes_ratio, "excludes_zero": bool(np.percentile(boots, 2.5) > 0 or np.percentile(boots, 97.5) < 0)}
    p1.write_json(out / "contrasts.json", contrasts)

    # ---------------- puertas del protocolo
    gates_spec = protocol["scientific_gates"]
    refs = protocol.get("reference_values_2b_lite", {})
    gates: dict[str, Any] = {"protocol_sha256": p1.sha256_file(Path(args.protocol)), "uep_specific_value": {}, "engineering": {}, "r3_diagnostic": {}}
    for cond in ("iid10", "ge10"):
        c = contrasts[cond].get("R8-U8|minds14")
        gates["uep_specific_value"][cond] = {"R8_minus_U8": c["diff_mean"] if c else None, "ci95": c["ci95"] if c else None, "mean_favors_uep": bool(c and c["diff_mean"] > 0), "interval_excludes_zero": bool(c and c["excludes_zero"]), "verdict": ("favorable" if c and c["diff_mean"] > 0 and c["excludes_zero"] else "inconcluso" if c and c["diff_mean"] > 0 else "desfavorable") if c else "sin datos"}
    for cond in COND_ORDER:
        a0, ar, o6, t1p, f8 = (agg[cond].get(k) for k in ("A0", "AR", "O6", "T1P", "F8"))
        g: dict[str, Any] = {}
        if a0 and ar and o6:
            denom = o6["accuracy_mean_over_seeds"] - a0["accuracy_mean_over_seeds"]
            g["recovered_fraction"] = ((ar["accuracy_mean_over_seeds"] - a0["accuracy_mean_over_seeds"]) / denom) if denom > 0 else None
            g["AR_minus_A0_pp"] = (ar["accuracy_mean_over_seeds"] - a0["accuracy_mean_over_seeds"]) * 100
            g["AR_wire_over_O6"] = ar["wire_bytes_sent_mean_minds"] / o6["wire_bytes_sent_mean_minds"] if ar.get("wire_bytes_sent_mean_minds") and o6.get("wire_bytes_sent_mean_minds") else None
            if cond in ("iid10", "ge10"):
                g["gate_recover_50pct"] = bool(g["recovered_fraction"] is not None and g["recovered_fraction"] >= 0.5)
                g["gate_wire_minus_20pct"] = bool(g["AR_wire_over_O6"] is not None and g["AR_wire_over_O6"] <= 0.80)
            else:
                g["gate_not_worse_than_A0_by_2pp"] = bool(ar["accuracy_mean_over_seeds"] >= a0["accuracy_mean_over_seeds"] - 0.02)
        g["gate_wait_le_320ms"] = True  # por construcción del receptor (plazo = 2 slots)
        gates["engineering"][cond] = g
        if t1p and f8:
            gates["r3_diagnostic"][cond] = {"T1P_accuracy": t1p["accuracy_mean_over_seeds"], "F8_accuracy": f8["accuracy_mean_over_seeds"], "target": {"iid10": 0.8452380952380952, "ge10": 0.880952380952381}.get(cond)}
    eng10 = [gates["engineering"].get(c, {}) for c in ("iid10", "ge10")]
    eng05 = [gates["engineering"].get(c, {}) for c in ("iid05", "ge05")]
    gates["engineering_all_passed"] = all(g.get("gate_recover_50pct") and g.get("gate_wire_minus_20pct") for g in eng10) and all(g.get("gate_not_worse_than_A0_by_2pp") for g in eng05) if all(eng10) and all(eng05) else None
    gates["uep_all_favorable"] = all(v["verdict"] == "favorable" for v in gates["uep_specific_value"].values())
    # selección 2H-1 según protocolo
    sel = "R"
    x_better = all(agg[c].get("X8") and agg[c].get("R8") and agg[c]["X8"]["accuracy_mean_over_seeds"] - agg[c]["R8"]["accuracy_mean_over_seeds"] >= 0.02 for c in ("iid10", "ge10"))
    gates["selection_for_2h1"] = {"candidate": "X" if x_better else "R", "engineering_gates_passed": gates["engineering_all_passed"], "note": "R es la candidata principal; X solo la sustituye si mejora ≥ 2 pp la media de IID10/GE10 sin superar bytes ni plazo (mismos bytes por construcción)", "status": "selección sobre desarrollo" if gates["engineering_all_passed"] else "variante principal R como prueba de resultado negativo/inconcluso"}
    p1.write_json(out / "gates.json", gates)

    summary = {
        "kind": "phase2c-evaluation",
        "title": "Fase 2C · Protección desigual del tier 1 de MIMI bajo pérdidas",
        "created_utc": p1.utc_now_iso(),
        "inputs": {"policy_sha256": policy_sha, "masks_sha256": masks_sha, "protocol_sha256": gates["protocol_sha256"], "asr_main_sha256": p1.sha256_file(run / "asr" / "main.jsonl") if (run / "asr" / "main.jsonl").is_file() else None, "asr_diagnostic_sha256": p1.sha256_file(run / "asr" / "diagnostic.jsonl"), "rows_2b_lite_sha256": p1.sha256_file(p2b / "eval" / "rows.csv"), "identity_gates_diagnostic": gen_diag.get("identity_gates"), "identity_gates_main": (gen_main or {}).get("identity_gates"), "opus_fec_smoke": None},
        "n_samples": len(samples),
        "rows": len(rows),
        "missing": missing[:50],
        "n_missing": len(missing),
        "asr_determinism_spot": determinism,
        "aggregates": agg,
        "contrasts": contrasts,
        "gates": gates,
    }
    if not args.no_figures:
        try:
            summary["figures"] = make_figures(out, agg)
        except Exception as exc:  # noqa: BLE001
            summary["figures_error"] = f"{type(exc).__name__}: {exc}"
    p1.write_json(out / "summary.json", summary)
    (out / "SUMMARY.md").write_text(render(summary), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "missing": len(missing), "determinism": determinism, "uep": gates["uep_specific_value"], "engineering": gates["engineering"], "selection": gates["selection_for_2h1"], "figures_error": summary.get("figures_error")}, ensure_ascii=False, indent=1, default=str))
    for cond in COND_ORDER:
        for arm in REPORT_ARMS:
            e = agg[cond].get(arm)
            if e:
                print(f"{cond:6s} {arm:4s} acc={e['accuracy_mean_over_seeds']:.3f} seeds={['%.3f' % v for v in e['accuracy_per_seed']]} werF={_f(e['wer_fleurs_mean'])} K={_f(e['mean_final_k'], 2)} app={_f(e['app_bytes_sent_mean_minds'], 0)} wire={_f(e['wire_bytes_sent_mean_minds'], 0)} wire_bps={_f(e['wire_bps_aggregate'], 0)} holes={_f(e['hole_slots_after_protection_mean'], 2)}")
    return 0 if not missing else 1


def _f(v: Any, d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def _mean(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None and v != ""]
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


def make_figures(out: Path, agg: dict[str, dict[str, Any]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [c for c in COND_ORDER if c in agg]
    x = np.arange(len(conds))
    styles = {"F8": ("tab:blue", "s", "K=8 sin protección (F8)"), "R8": ("tab:red", "o", "K=8 repetición tier 1 (R8)"), "U8": ("tab:gray", "^", "K=8 uniforme (U8)"), "X8": ("tab:purple", "x", "K=8 XOR (X8)"), "T1P": ("black", "*", "diag. tier 1 perfecto"), "A0": ("tab:orange", "v", "adaptativa (A0)"), "AR": ("darkred", "D", "adaptativa protegida (AR)"), "AX": ("violet", "D", "adaptativa XOR (AX)"), "O6": ("tab:green", "P", "Opus 6k"), "OFEC": ("darkgreen", "P", "Opus 6k FEC")}
    files = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for arm, (color, marker, label) in styles.items():
        ys = [agg[c][arm]["accuracy_mean_over_seeds"] if arm in agg[c] else np.nan for c in conds]
        axes[0].plot(x, ys, marker=marker, color=color, label=label)
        ws = [agg[c][arm]["wer_fleurs_mean"] if arm in agg[c] and agg[c][arm]["wer_fleurs_mean"] is not None else np.nan for c in conds]
        axes[1].plot(x, ws, marker=marker, color=color, label=label)
    for ax, title, ylabel in ((axes[0], "Accuracy de intención (MInDS, media de 3 semillas)", "accuracy"), (axes[1], "WER FLEURS (brazos fijos)", "WER")):
        ax.set_xticks(x)
        ax.set_xticklabels(conds)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_accuracy_wer_vs_condition.png", dpi=130)
    plt.close(fig)
    files.append("fig_accuracy_wer_vs_condition.png")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for arm, (color, marker, label) in styles.items():
        if arm == "T1P":
            continue
        for c, alpha in (("iid10", 1.0), ("ge10", 0.45)):
            e = agg.get(c, {}).get(arm)
            if e and e.get("wire_bps_aggregate"):
                ax.scatter(e["wire_bps_aggregate"], e["accuracy_mean_over_seeds"], color=color, marker=marker, alpha=alpha, s=70, label=f"{label} ({c})" if alpha == 1.0 else None)
    ax.set_xscale("log")
    ax.set_xlabel("tráfico en red agregado, IPv4+UDP+RTP (bit/s)")
    ax.set_ylabel("accuracy de intención (10 % de pérdidas; opaco IID, claro Gilbert)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_accuracy_vs_wire_10pct.png", dpi=130)
    plt.close(fig)
    files.append("fig_accuracy_vs_wire_10pct.png")
    return files


def render(s: dict[str, Any]) -> str:
    lines = [f"# {s['title']}", "", f"Política `{s['inputs']['policy_sha256'][:8]}…`, máscaras `{s['inputs']['masks_sha256'][:8]}…`, protocolo `{s['inputs']['protocol_sha256'][:8]}…` · {s['n_samples']} audios · determinismo ASR {s['asr_determinism_spot']['identical_3_reps']}/{s['asr_determinism_spot']['jobs']} · filas {s['rows']} · faltantes {s['n_missing']}", "", "| Cond. | Brazo | Accuracy (media 3 semillas; por semilla) | Macro-F1 | WER FLEURS | K medio | Bytes app / wire por audio (MInDS) | bit/s wire agregado | Slots hueco tras protección |", "|---|---|---|---|---|---|---|---|---|"]
    for cond, arms in s["aggregates"].items():
        for arm, e in arms.items():
            lines.append(f"| {cond} | {arm} | {e['accuracy_mean_over_seeds']:.3f} ({' / '.join(f'{v:.3f}' for v in e['accuracy_per_seed'])}) | {e['macro_f1_pooled']:.3f} | {_f(e['wer_fleurs_mean'])} | {_f(e['mean_final_k'], 2)} | {_f(e['app_bytes_sent_mean_minds'], 0)} / {_f(e['wire_bytes_sent_mean_minds'], 0)} | {_f(e['wire_bps_aggregate'], 0)} | {_f(e['hole_slots_after_protection_mean'], 2)} |")
    lines += ["", "## Contrastes pareados (bootstrap por audio, 3 semillas arrastradas)", "", "| Cond. | Contraste | Métrica | Δ media | IC 95 % | fracción ≤ 0 | por semilla | bytes wire A/B |", "|---|---|---|---|---|---|---|---|"]
    for cond, cs in s["contrasts"].items():
        for name, c in cs.items():
            lines.append(f"| {cond} | {name} | {c['metric']} | {c['diff_mean']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['fraction_le_0']:.3f} | {' / '.join(f'{v:+.3f}' for v in c['per_seed'].values())} | {_f((c['bytes_ratio_a_over_b'] or {}).get('wire'), 2)} |")
    g = s["gates"]
    lines += ["", "## Puertas del protocolo", "", f"- Valor específico de UEP (R8 − U8, mismo tráfico y plazo): {json.dumps(g['uep_specific_value'], ensure_ascii=False)}", f"- Puertas de ingeniería: {json.dumps(g['engineering'], ensure_ascii=False)}", f"- Diagnóstico R3 (tier 1 perfecto): {json.dumps(g['r3_diagnostic'], ensure_ascii=False)}", f"- Selección para 2H-1: {json.dumps(g['selection_for_2h1'], ensure_ascii=False)}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
