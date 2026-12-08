"""Fase 2B-Lite · Evaluación local de la campaña bajo pérdidas.

Entradas: ``run/`` descargado de la VM (``variants/asr_jobs.jsonl``, ``asr/lossy.jsonl``, ``asr/lossy_spot3.jsonl``,
``generation_report.json``, ``plan/``), run de Fase 1 (manifiesto, ASR limpio, receptor, ``mimi_codes8.npy``) y la política
congelada de 2A (hash verificado; no se modifica). Por realización (condición × semilla) y audio: brazos k2/k4/k8/k8wp,
Opus 6/12/24 y adaptativa (política sobre las señales del audio recibido con pérdidas en cada etapa; feedback perfecto).
Contabilidad ``MIMI-LAYERED-v2`` (application/wire) y Opus bajo la misma máscara base. Baseline igualado en bytes por
realización. Hipótesis a priori del plan evaluadas al final.
"""

from __future__ import annotations

import argparse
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

MIMI_ARMS = ("k2", "k4", "k8")
OPUS_ARMS = ("opus_6k", "opus_12k", "opus_24k")
ALL_ARMS = ("adaptive",) + MIMI_ARMS + ("k8wp",) + OPUS_ARMS
COND_ORDER = ("clean", "iid05", "iid10", "ge05", "ge10")
PROCESSING = {"mimi_decode_seconds": 0.02, "asr_seconds_per_call": 0.28, "classifier_seconds": 0.002}
PHASE1_COND = {"k2": "mimi_k2", "k4": "mimi_k4", "k8": "mimi_k8", "k8wp": "mimi_k8", "opus_6k": "opus_6k", "opus_12k": "opus_12k", "opus_24k": "opus_24k"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run/ descargado")
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-assign", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--no-figures", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    import joblib

    run, r1, out = Path(args.run).resolve(), Path(args.phase1_run).resolve(), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    policy_path, manifest_path = Path(args.policy), Path(args.policy_manifest)
    policy_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    policy_sha = p1.sha256_file(policy_path)
    if policy_sha != policy_manifest["policy_sha256"]:
        raise SystemExit("policy.json no coincide con su manifiesto: evaluación abortada")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    rule = p2.PolicyRule.from_dict(policy["rule"])
    plan = json.loads((run / "plan" / "plan.json").read_text(encoding="utf-8"))
    masks_sha = p1.sha256_file(run / "plan" / "masks.jsonl")
    gen = json.loads((run / "generation_report.json").read_text(encoding="utf-8"))
    if masks_sha != plan["masks_sha256"] or masks_sha != gen["masks_sha256"]:
        raise SystemExit("masks.jsonl no coincide con plan/generación")
    manifest = {r["sample_id"]: r for r in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"}
    samples = sorted(manifest)
    minds = [s for s in samples if manifest[s]["dataset"] == "minds14"]
    fleurs = [s for s in samples if manifest[s]["dataset"] == "fleurs"]
    model = joblib.load(r1 / "receiver" / "model.joblib")
    classes = [str(c) for c in model.classes_]
    masks: dict[tuple[str, str, int], dict[str, Any]] = {(m["sample_id"], m["condition"], m["seed"]): m for m in p1.read_jsonl(run / "plan" / "masks.jsonl")}
    realizations = sorted({(c, s) for (_, c, s) in masks}, key=lambda cs: (COND_ORDER.index(cs[0]), cs[1]))
    gen_samples = {s["sample_id"]: s for s in gen["samples"]}
    codes = {s: np.load(r1 / "variants" / s / "mimi_codes8.npy") for s in samples}
    # ASR
    asr_lossy = {r["job_id"]: r for r in p1.read_jsonl(run / "asr" / "lossy.jsonl") if r.get("text") is not None}
    asr_clean: dict[tuple[str, str], dict[str, Any]] = {}
    for r in p1.read_jsonl(r1 / "asr" / "campaign.jsonl"):
        if int(r["rep"]) == 1 and r["sample_id"] in manifest:
            asr_clean[(r["sample_id"], r["condition"])] = r
    spot = defaultdict(list)
    for r in p1.read_jsonl(run / "asr" / "lossy_spot3.jsonl"):
        spot[r["job_id"]].append(p1.normalize_text(r["text"] or ""))
    determinism = {"jobs": len(spot), "identical_3_reps": sum(1 for t in spot.values() if len(set(t)) == 1), "lossy_vs_spot_identical": sum(1 for j, t in spot.items() if j in asr_lossy and p1.normalize_text(asr_lossy[j]["text"] or "") == t[0])}

    def asr_row(sample: str, cond: str, seed: int, arm: str) -> dict[str, Any] | None:
        if cond == "clean":
            return asr_clean.get((sample, PHASE1_COND[arm]))
        return asr_lossy.get(f"{sample}__{cond}__s{seed}__{arm}")

    def receiver(sample: str, row: dict[str, Any], stage_k: int) -> tuple[dict[str, Any], str, list[float]]:
        text = p1.normalize_text(row.get("text") or "")
        probs = np.asarray(model.predict_proba([text if text else " "])[0], dtype=np.float64)
        pred = classes[int(np.argmax(probs))]
        outcome = p1.intent_outcome([pred], [text], manifest[sample]["intent"])
        signals = {k: row.get(k) for k in ("avg_logprob_mean", "no_speech_prob_mean", "compression_ratio_mean")}
        feats = p2.receiver_features(probs, text, signals, stage_k=stage_k)
        return feats, outcome["prediction"], probs.tolist()

    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for cond, seed in realizations:
        for idx, sample in enumerate(samples):
            m = manifest[sample]
            lost = masks[(sample, cond, seed)]["tier_lost_slots"]
            truth = m.get("intent")
            ref = m["reference_text_normalized"]
            dur = float(m["duration_seconds"])
            arm_rows: dict[str, dict[str, Any]] = {}
            stage_feats: dict[int, dict[str, Any]] = {}
            stage_preds: dict[int, str] = {}
            ok = True
            for arm in MIMI_ARMS + ("k8wp",) + OPUS_ARMS:
                r = asr_row(sample, cond, seed, arm)
                if r is None:
                    missing.append(f"{sample}:{cond}:{seed}:{arm}")
                    ok = False
                    continue
                text = p1.normalize_text(r.get("text") or "")
                wc = p1.wer_cer(ref, text)
                base = {"sample_id": sample, "dataset": m["dataset"], "condition": cond, "seed": seed, "arm": arm, "duration_seconds": dur, "text": text, "wer": wc["wer"], "cer": wc["cer"], "intent_truth": truth}
                if truth:
                    k = int(arm[1]) if arm in MIMI_ARMS else 8
                    feats, pred, _ = receiver(sample, r, k)
                    base.update({"intent_pred": pred, "intent_correct": pred == truth, "p_max": feats["p_max"]})
                    if arm in MIMI_ARMS:
                        stage_feats[k], stage_preds[k] = feats, pred
                if arm in MIMI_ARMS or arm == "k8wp":
                    k = int(arm[1])
                    acc, kpf = pb.account_fixed(codes[sample], k, lost, duration_seconds=dur, segment_id=idx)
                    d = acc.to_dict()
                    base.update({"final_k": k, "messages": d["messages"], "feedback_messages": 0, "packets_sent": d["packets_sent"], "packets_lost": d["packets_lost"], "app_bytes_sent": d["app_bytes_sent"], "app_bytes_received": d["app_bytes_received"], "wire_bytes_sent": d["wire_bytes_sent"], "wire_bytes_received": d["wire_bytes_received"], "wire_bytes_sent_rohc": d["wire_bytes_sent_rohc"], "raw_token_bits_sent": d["raw_token_bits_sent"], "hole_frames": sum(1 for v in kpf if v == 0), "n_frames": len(kpf), "mean_k_received": float(np.mean(kpf))})
                else:
                    sizes = gen_samples[sample]["opus_packet_sizes"][arm]
                    d = pb.account_opus(sizes, lost["1"], duration_seconds=dur)
                    base.update({"final_k": None, "messages": 1, "feedback_messages": 0, "packets_sent": d["packets_sent"], "packets_lost": d["packets_lost"], "app_bytes_sent": d["app_bytes_sent"], "app_bytes_received": d["app_bytes_received"], "wire_bytes_sent": d["wire_bytes_sent"], "wire_bytes_received": d["wire_bytes_received"], "wire_bytes_sent_rohc": d["wire_bytes_sent_rohc"], "raw_token_bits_sent": None, "hole_frames": d["frames_lost"] // 4, "n_frames": None})
                arm_rows[arm] = base
            if ok and truth and len(stage_feats) == 3:
                sim = p2.simulate_policy(rule, stage_feats, stage_preds)
                fk = sim["final_k"]
                acc, kpf = pb.account_transmission(codes[sample], fk, lost, duration_seconds=dur, segment_id=idx)
                d = acc.to_dict()
                src = arm_rows[f"k{fk}"]
                arm_rows["adaptive"] = {**{k: v for k, v in src.items()}, "arm": "adaptive", "final_k": fk, "stop_reason": sim["stop_reason"], "messages": d["messages"], "feedback_messages": d["feedback_messages"], "app_bytes_sent": d["app_bytes_sent"], "app_bytes_received": d["app_bytes_received"], "wire_bytes_sent": d["wire_bytes_sent"], "wire_bytes_received": d["wire_bytes_received"], "wire_bytes_sent_rohc": d["wire_bytes_sent_rohc"], "raw_token_bits_sent": d["raw_token_bits_sent"], "packets_sent": d["packets_sent"], "packets_lost": d["packets_lost"], "path": json.dumps([(p["k"], p["accept"], round(p["confidence"], 4) if p["confidence"] is not None else None) for p in sim["path"]])}
            rows.extend(arm_rows.values())
    _csv(out / "rows.csv", rows)

    # ---------------- agregados por condición × brazo
    def rows_of(cond: str, arm: str, dataset: str | None = None, seed: int | None = None) -> list[dict[str, Any]]:
        return [r for r in rows if r["condition"] == cond and r["arm"] == arm and (dataset is None or r["dataset"] == dataset) and (seed is None or r["seed"] == seed)]

    seeds_by_cond = {c: sorted({s for (cc, s) in realizations if cc == c}) for c in COND_ORDER}
    clean_pred: dict[tuple[str, str], str | None] = {(r["sample_id"], r["arm"]): r.get("intent_pred") for r in rows if r["condition"] == "clean"}
    agg: dict[str, dict[str, Any]] = {}
    table_rows: list[dict[str, Any]] = []
    for cond in COND_ORDER:
        agg[cond] = {}
        for arm in ALL_ARMS:
            mr = rows_of(cond, arm, "minds14")
            if not mr:
                continue
            per_seed_acc = [float(np.mean([r["intent_correct"] for r in rows_of(cond, arm, "minds14", s)])) for s in seeds_by_cond[cond]]
            correct = [bool(r["intent_correct"]) for r in mr]
            all_rows = rows_of(cond, arm)
            fl = rows_of(cond, arm, "fleurs")
            dur_total = sum(r["duration_seconds"] for r in all_rows)
            entry = {
                "n_minds_rows": len(mr),
                "n_seeds": len(seeds_by_cond[cond]),
                "accuracy_mean_over_seeds": float(np.mean(per_seed_acc)),
                "accuracy_per_seed": per_seed_acc,
                "accuracy_pooled": float(np.mean(correct)),
                "wilson_pooled_note": "filas agrupadas de 3 semillas no independientes; IC orientativo",
                "wilson_pooled": p2.wilson_interval(int(sum(correct)), len(correct)),
                "macro_f1_pooled": p1.macro_f1([r["intent_truth"] for r in mr], [r["intent_pred"] for r in mr], sorted(set(r["intent_truth"] for r in mr))),
                "intent_flips_vs_clean_fraction": float(np.mean([r.get("intent_pred") != clean_pred.get((r["sample_id"], arm if arm != "adaptive" else "adaptive")) for r in mr])) if cond != "clean" else 0.0,
                "wer_fleurs_mean": float(np.mean([r["wer"] for r in fl])) if fl else None,
                "wer_minds_mean": float(np.mean([r["wer"] for r in mr])),
                "mean_final_k": float(np.mean([r["final_k"] for r in mr])) if arm == "adaptive" or arm in MIMI_ARMS else None,
                "k_distribution": {str(k): int(sum(1 for r in mr if r["final_k"] == k)) for k in (2, 4, 8)} if arm == "adaptive" else None,
                "messages_mean": float(np.mean([r["messages"] for r in all_rows])),
                "app_bytes_sent_mean": float(np.mean([r["app_bytes_sent"] for r in all_rows])),
                "app_bytes_received_mean": float(np.mean([r["app_bytes_received"] for r in all_rows])),
                "wire_bytes_sent_mean": float(np.mean([r["wire_bytes_sent"] for r in all_rows])),
                "app_bps_aggregate": sum(r["app_bytes_sent"] for r in all_rows) * 8 / dur_total,
                "wire_bps_aggregate": sum(r["wire_bytes_sent"] for r in all_rows) * 8 / dur_total,
                "wire_bps_aggregate_rohc": sum(r["wire_bytes_sent_rohc"] for r in all_rows) * 8 / dur_total,
                "raw_token_bps_aggregate": (sum(r["raw_token_bits_sent"] for r in all_rows) / dur_total) if all(r.get("raw_token_bits_sent") is not None for r in all_rows) else None,
                "packets_lost_fraction": float(sum(r["packets_lost"] for r in all_rows) / max(1, sum(r["packets_sent"] for r in all_rows))),
                "hole_frames_fraction": float(sum(r["hole_frames"] for r in all_rows) / max(1, sum(r["n_frames"] or 0 for r in all_rows))) if arm != "adaptive" and arm not in OPUS_ARMS else None,
            }
            agg[cond][arm] = entry
            table_rows.append({"condition": cond, "arm": arm, **{k: v for k, v in entry.items() if not isinstance(v, (dict, list))}})
    _csv(out / "by_condition_arm.csv", table_rows)

    # ---------------- comparaciones pareadas adaptativa vs K8 y vs Opus 6k (por sample × semilla)
    paired: dict[str, Any] = {}
    for cond in COND_ORDER:
        paired[cond] = {}
        ad = {(r["sample_id"], r["seed"]): r for r in rows_of(cond, "adaptive", "minds14")}
        for other in ("k8", "k4", "opus_6k", "opus_12k"):
            ot = {(r["sample_id"], r["seed"]): r for r in rows_of(cond, other, "minds14")}
            keys = sorted(set(ad) & set(ot))
            b = sum(1 for k in keys if ad[k]["intent_correct"] and not ot[k]["intent_correct"])
            c = sum(1 for k in keys if not ad[k]["intent_correct"] and ot[k]["intent_correct"])
            paired[cond][f"adaptive_vs_{other}"] = {"n_pairs": len(keys), "adaptive_only_correct": b, "other_only_correct": c, "mcnemar": p2.mcnemar_exact(b, c), "accuracy_diff": float(np.mean([ad[k]["intent_correct"] for k in keys]) - np.mean([ot[k]["intent_correct"] for k in keys])) if keys else None, "app_bytes_ratio": float(sum(ad[k]["app_bytes_sent"] for k in keys) / max(1, sum(ot[k]["app_bytes_sent"] for k in keys))) if keys else None, "wire_bytes_ratio": float(sum(ad[k]["wire_bytes_sent"] for k in keys) / max(1, sum(ot[k]["wire_bytes_sent"] for k in keys))) if keys else None}
        k8 = {(r["sample_id"], r["seed"]): r for r in rows_of(cond, "k8", "minds14")}
        wp = {(r["sample_id"], r["seed"]): r for r in rows_of(cond, "k8wp", "minds14")}
        keys = sorted(set(k8) & set(wp))
        paired[cond]["k8_repeat_latent_vs_k8_wave_patch"] = {"n_pairs": len(keys), "acc_k8": float(np.mean([k8[k]["intent_correct"] for k in keys])) if keys else None, "acc_k8wp": float(np.mean([wp[k]["intent_correct"] for k in keys])) if keys else None, "wer_fleurs_k8": agg[cond]["k8"]["wer_fleurs_mean"] if "k8" in agg[cond] else None, "wer_fleurs_k8wp": agg[cond]["k8wp"]["wer_fleurs_mean"] if "k8wp" in agg[cond] else None}

    # ---------------- baseline igualado en bytes por realización
    bytes_matched: dict[str, Any] = {}
    for cond, seed in realizations:
        if cond == "clean":
            continue
        ad = {r["sample_id"]: r for r in rows_of(cond, "adaptive", "minds14", seed)}
        ids = [s for s in minds if s in ad]
        final_ks = [ad[s]["final_k"] for s in ids]
        durations = [float(manifest[s]["duration_seconds"]) for s in ids]
        bits_by_k = []
        correct_by_k = []
        for idx, s in enumerate(ids):
            lost = masks[(s, cond, seed)]["tier_lost_slots"]
            bits_by_k.append({k: pb.account_transmission(codes[s], k, lost, duration_seconds=durations[idx], segment_id=idx, verify=False)[0].app_bytes_sent * 8 for k in p2.STAGE_ORDER})
            correct_by_k.append({k: bool(next(r for r in rows_of(cond, f"k{k}", "minds14", seed) if r["sample_id"] == s)["intent_correct"]) for k in p2.STAGE_ORDER})
        target = float(sum(ad[s]["app_bytes_sent"] * 8 for s in ids))
        adaptive_acc = float(np.mean([ad[s]["intent_correct"] for s in ids]))
        assign = p2.bytes_matched_assignments(final_ks, durations, bits_by_k, target_bits_total=target, tolerance=0.01, n_assign=args.n_assign, seed=args.seed + seed, n_strata=4)
        ev = p2.evaluate_assignments(assign["assignments"], correct_by_k, bits_by_k, semantic_accuracy=adaptive_acc)
        bytes_matched[f"{cond}__s{seed}"] = {"n": len(ids), "adaptive_accuracy": adaptive_acc, "adaptive_total_bits": target, "assignments": ev | {"rejection_rate": assign.get("rejection_rate"), "k_duration_correlation_mean": assign.get("k_duration_correlation_mean"), "k_multiset_mean_counts": assign.get("k_multiset_mean_counts"), "method": assign.get("method")}}
    p1.write_json(out / "bytes_matched.json", bytes_matched)

    # ---------------- coste e hipótesis
    cost: dict[str, Any] = {}
    for cond in COND_ORDER:
        ad = rows_of(cond, "adaptive", "minds14")
        if not ad:
            continue
        msgs = np.array([r["messages"] for r in ad])
        per_stage = PROCESSING["mimi_decode_seconds"] + PROCESSING["asr_seconds_per_call"] + PROCESSING["classifier_seconds"]
        cost[cond] = {"mimi_decodes_mean": float(msgs.mean()), "asr_calls_1_rep_mean": float(msgs.mean()), "feedback_messages_mean": float(np.mean([r["feedback_messages"] for r in ad])), "round_trips_extra_mean": float((msgs - 1).mean()), "latency_added_seconds_mean_by_rtt": {str(rtt): float(((msgs - 1) * rtt / 1000 + msgs * per_stage).mean()) for rtt in (20, 50, 100)}, "fixed_k8_processing_seconds": per_stage}
    hyp: dict[str, Any] = {"a_priori": plan["a_priori"], "G0": {"passed": gen.get("gate_G0_all_passed"), "samples": len(gen["samples"])}, "H1": {}, "H2": {}, "H3": {}}
    for cond in COND_ORDER[1:]:
        a, k8 = agg[cond].get("adaptive"), agg[cond].get("k8")
        if a and k8:
            hyp["H1"][cond] = {"adaptive_acc": a["accuracy_mean_over_seeds"], "k8_acc": k8["accuracy_mean_over_seeds"], "drop_pp": (k8["accuracy_mean_over_seeds"] - a["accuracy_mean_over_seeds"]) * 100, "fewer_app_bytes": a["app_bytes_sent_mean"] < k8["app_bytes_sent_mean"], "passed": (k8["accuracy_mean_over_seeds"] - a["accuracy_mean_over_seeds"]) <= 0.05 + 1e-12 and a["app_bytes_sent_mean"] < k8["app_bytes_sent_mean"]}
        pcts = [bytes_matched[f"{cond}__s{s}"]["assignments"].get("semantic_percentile") for s in seeds_by_cond[cond] if f"{cond}__s{s}" in bytes_matched]
        hyp["H2"][cond] = {"semantic_percentile_per_seed": pcts, "passed_per_seed": [p is not None and p >= 95 for p in pcts], "passed": all(p is not None and p >= 95 for p in pcts) if pcts else None}
        hyp["H3"][cond] = {arm: {"acc": agg[cond][arm]["accuracy_mean_over_seeds"], "wer_fleurs": agg[cond][arm]["wer_fleurs_mean"], "wire_bps": agg[cond][arm]["wire_bps_aggregate"], "app_bps": agg[cond][arm]["app_bps_aggregate"]} for arm in ("k8", "adaptive") + OPUS_ARMS if arm in agg[cond]}
    hyp["H1"]["all_passed"] = all(v["passed"] for k, v in hyp["H1"].items() if k != "all_passed")
    hyp["H2"]["all_passed"] = all(v["passed"] for k, v in hyp["H2"].items() if k != "all_passed" and v["passed"] is not None)
    hyp["success_2b_lite"] = bool(hyp["G0"]["passed"]) and hyp["H1"]["all_passed"] and hyp["H2"]["all_passed"]
    p1.write_json(out / "hypotheses.json", hyp)

    summary = {
        "kind": "phase2b-lite-evaluation",
        "title": "Fase 2B-Lite · Transmisión adaptativa MIMI bajo pérdidas de paquetes (máscara temporal común con Opus)",
        "created_utc": p1.utc_now_iso(),
        "run_id": plan["run_id"],
        "inputs": {"policy_sha256": policy_sha, "policy_frozen_utc": policy_manifest["frozen_utc"], "masks_sha256": masks_sha, "asr_lossy_sha256": p1.sha256_file(run / "asr" / "lossy.jsonl"), "phase1_campaign_asr_sha256": p1.sha256_file(r1 / "asr" / "campaign.jsonl"), "model_sha256": p1.sha256_file(r1 / "receiver" / "model.joblib"), "generation_status": gen["status"]},
        "n_samples": len(samples),
        "n_minds": len(minds),
        "n_fleurs": len(fleurs),
        "realizations": [f"{c}__s{s}" for c, s in realizations],
        "rows": len(rows),
        "missing": missing,
        "asr_determinism_spot": determinism,
        "container": pb.CONTAINER_SPEC_DOC,
        "aggregates": agg,
        "paired": paired,
        "bytes_matched": {k: {"adaptive_accuracy": v["adaptive_accuracy"], "assign_mean": v["assignments"].get("accuracy_mean"), "assign_ci95": v["assignments"].get("accuracy_ci95"), "assign_min": v["assignments"].get("accuracy_min"), "assign_max": v["assignments"].get("accuracy_max"), "semantic_percentile": v["assignments"].get("semantic_percentile"), "rejection_rate": v["assignments"].get("rejection_rate")} for k, v in bytes_matched.items()},
        "cost": cost,
        "hypotheses": hyp,
        "processing_constants": PROCESSING,
    }
    if not args.no_figures:
        try:
            summary["figures"] = make_figures(out, agg)
        except Exception as exc:  # noqa: BLE001
            summary["figures_error"] = f"{type(exc).__name__}: {exc}"
    p1.write_json(out / "summary.json", summary)
    (out / "SUMMARY.md").write_text(render(summary), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "missing": len(missing), "determinism": determinism, "H1": {k: (v["passed"] if isinstance(v, dict) else v) for k, v in hyp["H1"].items()}, "H2": {k: (v["passed"] if isinstance(v, dict) else v) for k, v in hyp["H2"].items()}, "success": hyp["success_2b_lite"], "figures_error": summary.get("figures_error")}, ensure_ascii=False, indent=2, default=str))
    for cond in COND_ORDER:
        for arm in ALL_ARMS:
            e = agg.get(cond, {}).get(arm)
            if e:
                print(f"{cond:6s} {arm:9s} acc={e['accuracy_mean_over_seeds']:.3f} seeds={['%.3f' % v for v in e['accuracy_per_seed']]} werF={_f(e['wer_fleurs_mean'])} werM={e['wer_minds_mean']:.3f} K={_f(e['mean_final_k'], 2)} app={e['app_bytes_sent_mean']:.0f}B wire={e['wire_bytes_sent_mean']:.0f}B app_bps={e['app_bps_aggregate']:.0f} wire_bps={e['wire_bps_aggregate']:.0f} flips={e['intent_flips_vs_clean_fraction']:.3f}")
    return 0 if not missing else 1


def _f(v: Any, d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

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
    styles = {"adaptive": ("tab:red", "o", "Adaptativa 2→4→8"), "k8": ("tab:blue", "s", "MIMI K=8"), "k4": ("tab:cyan", "^", "MIMI K=4"), "k2": ("tab:gray", "v", "MIMI K=2"), "k8wp": ("tab:purple", "x", "K=8 parche onda"), "opus_6k": ("tab:green", "D", "Opus 6k"), "opus_12k": ("tab:olive", "D", "Opus 12k"), "opus_24k": ("darkgreen", "D", "Opus 24k")}
    files = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for arm, (color, marker, label) in styles.items():
        ys = [agg[c][arm]["accuracy_mean_over_seeds"] if arm in agg[c] else np.nan for c in conds]
        axes[0].plot(x, ys, marker=marker, color=color, label=label)
        ws = [agg[c][arm]["wer_fleurs_mean"] if arm in agg[c] and agg[c][arm]["wer_fleurs_mean"] is not None else np.nan for c in conds]
        axes[1].plot(x, ws, marker=marker, color=color, label=label)
    for ax, title, ylabel in ((axes[0], "Accuracy de intención (MInDS, media de 3 semillas)", "accuracy"), (axes[1], "WER FLEURS (referencia humana)", "WER")):
        ax.set_xticks(x)
        ax.set_xticklabels(conds)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_accuracy_wer_vs_condition.png", dpi=130)
    plt.close(fig)
    files.append("fig_accuracy_wer_vs_condition.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, key, title in ((axes[0], "app_bps_aggregate", "Tráfico de aplicación agregado (bit/s)"), (axes[1], "wire_bps_aggregate", "Tráfico en red agregado, IPv4+UDP+RTP (bit/s)")):
        for arm, (color, marker, label) in styles.items():
            if arm == "k8wp":
                continue
            for c, alpha in (("iid10", 1.0), ("ge10", 0.45)):
                if arm in agg.get(c, {}):
                    ax.scatter(agg[c][arm][key], agg[c][arm]["accuracy_mean_over_seeds"], color=color, marker=marker, alpha=alpha, s=60, label=f"{label} ({c})" if alpha == 1.0 else None)
        ax.set_xscale("log")
        ax.set_xlabel(title)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("accuracy de intención (10 % de pérdidas; opaco IID, claro Gilbert)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_accuracy_vs_bitrate_10pct.png", dpi=130)
    plt.close(fig)
    files.append("fig_accuracy_vs_bitrate_10pct.png")
    return files


def render(s: dict[str, Any]) -> str:
    lines = [f"# {s['title']}", "", f"Run `{s['run_id']}` · política `{s['inputs']['policy_sha256'][:8]}…` congelada el {s['inputs']['policy_frozen_utc']} · máscaras `{s['inputs']['masks_sha256'][:8]}…` · {s['n_samples']} audios ({s['n_minds']} MInDS-14, {s['n_fleurs']} FLEURS) · {len(s['realizations'])} realizaciones · determinismo ASR {s['asr_determinism_spot']['identical_3_reps']}/{s['asr_determinism_spot']['jobs']}", "", "| Condición | Brazo | Accuracy (media 3 semillas) | por semilla | Macro-F1 | WER FLEURS | WER MInDS | K medio | Bytes app / wire por audio | bit/s app / wire (agregado) | Cambios de intención vs limpio |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond, arms in s["aggregates"].items():
        for arm, e in arms.items():
            lines.append(f"| {cond} | {arm} | {e['accuracy_mean_over_seeds']:.3f} | {' / '.join(f'{v:.3f}' for v in e['accuracy_per_seed'])} | {e['macro_f1_pooled']:.3f} | {_f(e['wer_fleurs_mean'])} | {e['wer_minds_mean']:.3f} | {_f(e['mean_final_k'], 2)} | {e['app_bytes_sent_mean']:.0f} / {e['wire_bytes_sent_mean']:.0f} | {e['app_bps_aggregate']:.0f} / {e['wire_bps_aggregate']:.0f} | {e['intent_flips_vs_clean_fraction']:.3f} |")
    lines += ["", "## Hipótesis a priori", "", f"- G0 (clean bit a bit = Fase 1): {s['hypotheses']['G0']['passed']}", f"- H1 (adaptativa ≥ K8 − 5 pp con menos bytes): {json.dumps({k: (v['passed'] if isinstance(v, dict) else v) for k, v in s['hypotheses']['H1'].items()})}", f"- H2 (percentil ≥ 95 frente a asignaciones igualadas en bytes): {json.dumps({k: (v['passed'] if isinstance(v, dict) else v) for k, v in s['hypotheses']['H2'].items()})}", f"- Éxito 2B-Lite: {s['hypotheses']['success_2b_lite']}", "", "## Baseline igualado en bytes por realización", "", "| Realización | Adaptativa | Asignaciones: media [IC 95 %] mín–máx | Percentil de la adaptativa | Rechazo |", "|---|---|---|---|---|"]
    for k, v in s["bytes_matched"].items():
        ci = v["assign_ci95"] or [float("nan"), float("nan")]
        lines.append(f"| {k} | {v['adaptive_accuracy']:.3f} | {_f(v['assign_mean'])} [{ci[0]:.3f}, {ci[1]:.3f}] {_f(v['assign_min'])}–{_f(v['assign_max'])} | {_f(v['semantic_percentile'], 1)} | {_f(v['rejection_rate'])} |")
    lines += ["", "## Pareado adaptativa frente a K=8 (McNemar exacto, pares audio × semilla)", ""]
    for cond, comp in s["paired"].items():
        c = comp.get("adaptive_vs_k8")
        if c:
            lines.append(f"- {cond}: Δacc {c['accuracy_diff']:+.3f}, solo adaptativa {c['adaptive_only_correct']} / solo K8 {c['other_only_correct']}, p={c['mcnemar']['p_value']:.3f}; bytes app ratio {c['app_bytes_ratio']:.2f}, wire ratio {c['wire_bytes_ratio']:.2f}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
