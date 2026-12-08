"""E01 · Evaluación local (una sola ejecución) según el protocolo congelado ``work/e01-prep/protocol.json``.

Entradas, en la raíz del run E01 descargado (los WAV no hacen falta): ``corpus/corpus_manifest.jsonl``,
``variants/<sample>/mimi_codes8.npy``, ``lossy/plan/{masks.jsonl,plan.json}``, ``lossy/generation_report.json``,
``protect/generation_report_{diagnostic,main}.json``, ``asr/main.jsonl``, ``asr/spot3.jsonl``.

Comprueba antes de nada que el protocolo está congelado y que este script y ``e01.py`` coinciden con los hashes
registrados. Puertas de validez: G0 de 2B-Lite, identidades de 2C (canal limpio y receptor v3 frente a la ruta sin
protección), bytes y calendario idénticos R8/U8 por audio, cobertura completa del ASR y determinismo en la muestra.
Un fallo invalida los brazos afectados. Estadística: WER por audio promediando las tres semillas, bootstrap por audio
(2000 réplicas), p bilateral del bootstrap y Holm sobre H1 en iid10 y ge10.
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

from largesc_mimi_lab import e01  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402
from largesc_mimi_lab import phase2c as pc  # noqa: E402

WIRE = pb.WIRE_OVERHEAD["ipv4_udp_rtp"]
LOSSY_ARMS = ("F8", "K2", "K4", "O6")
PROTECT_ARMS = ("R8", "U8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser


def verify_frozen(protocol_path: Path) -> tuple[dict[str, Any], str]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not str(protocol.get("status", "")).startswith("FROZEN"):
        raise SystemExit("protocolo no congelado")
    sums = {line.split()[-1].lstrip("*"): line.split()[0] for line in (protocol_path.parent / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if line.strip()}
    sha = p1.sha256_file(protocol_path)
    if sums.get("protocol.json") != sha:
        raise SystemExit("protocol.json no coincide con SHA256SUMS")
    for rel, expected in protocol["code_sha256"].items():
        if p1.sha256_file(ROOT / rel) != expected:
            raise SystemExit(f"{rel} no coincide con el hash congelado en el protocolo")
    return protocol, sha


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    run, out = Path(args.run_dir).resolve(), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    protocol, protocol_sha = verify_frozen(Path(args.protocol))
    plan = json.loads((run / "lossy" / "plan" / "plan.json").read_text(encoding="utf-8"))
    masks_path = run / "lossy" / "plan" / "masks.jsonl"
    masks_sha = p1.sha256_file(masks_path)
    if masks_sha != plan["masks_sha256"] or plan["protocol_sha256"] != protocol_sha:
        raise SystemExit("máscaras o plan no corresponden al protocolo congelado")
    masks = {(m["sample_id"], m["condition"], int(m["seed"])): m for m in p1.read_jsonl(masks_path) if m["condition"] != "clean"}
    manifest = {r["sample_id"]: r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"}
    samples = sorted(manifest)
    codes = {s: np.load(run / "variants" / s / "mimi_codes8.npy") for s in samples}
    gen_lossy = json.loads((run / "lossy" / "generation_report.json").read_text(encoding="utf-8"))
    gen_diag = json.loads((run / "protect" / "generation_report_diagnostic.json").read_text(encoding="utf-8"))
    gen_main = json.loads((run / "protect" / "generation_report_main.json").read_text(encoding="utf-8"))
    lossy_samples = {s["sample_id"]: s for s in gen_lossy["samples"]}
    main_samples = {s["sample_id"]: s for s in gen_main["samples"]}
    asr = {r["job_id"]: r for r in p1.read_jsonl(run / "asr" / "main.jsonl") if r.get("text") is not None}
    spot: dict[str, list[str]] = defaultdict(list)
    for r in p1.read_jsonl(run / "asr" / "spot3.jsonl"):
        spot[r["job_id"]].append(p1.normalize_text(r.get("text") or ""))

    def account_mimi(sample: str, arm: str, cond: str, seed: int) -> dict[str, Any]:
        scheme, final_k = e01.SCHEME_OF[arm]
        stream = pc.build_stream(codes[sample], final_k=final_k, scheme=scheme, sample_id=sample)
        lost = masks[(sample, cond, seed)]["tier_lost_slots"]
        _, closing_lost = pc.extend_base_mask_with_closing(sample, cond, seed, stream.total_slots)
        arrived = pc.apply_loss(stream, tier_lost_slots=lost, closing_lost=closing_lost)
        acc = pc.account_stream(stream, arrived=arrived, duration_seconds=float(manifest[sample]["duration_seconds"]), feedback_messages=0)
        app = acc.session_header_bytes + acc.header_bytes + acc.payload_bytes + acc.redundancy_bytes + acc.feedback_bytes
        packets = acc.data_packets + acc.closing_packets
        return {"app_bytes_sent": app, "wire_bytes_sent": app + WIRE * (packets + acc.feedback_messages), "packets_sent": packets, "packets_lost": acc.packets_lost, "redundancy_bytes": acc.redundancy_bytes, "schedule": json.dumps(sorted((t, s, len(b), stream.schedule_ms()[(t, s)]) for (t, s), b in stream.packets.items()))}

    def account_o6(sample: str, cond: str, seed: int) -> dict[str, Any]:
        sizes = lossy_samples[sample]["opus_packet_sizes"]["opus_6k"]
        d = pb.account_opus(sizes, masks[(sample, cond, seed)]["tier_lost_slots"]["1"], duration_seconds=float(manifest[sample]["duration_seconds"]))
        return {"app_bytes_sent": d["app_bytes_sent"], "wire_bytes_sent": d["wire_bytes_sent"], "packets_sent": d["packets_sent"], "packets_lost": d["packets_lost"], "redundancy_bytes": 0}

    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for sample in samples:
        m = manifest[sample]
        ref = m["reference_text_normalized"]
        for arm in e01.CLEAN_ARMS:
            r = asr.get(f"{sample}__clean__{arm}")
            if r is None:
                missing.append(f"{sample}__clean__{arm}")
                continue
            wc = p1.wer_cer(ref, r["text"])
            rows.append({"sample_id": sample, "gender": m.get("gender"), "condition": "clean", "seed": None, "arm": arm, "duration_seconds": m["duration_seconds"], "text": p1.normalize_text(r["text"]), "wer": wc["wer"], "cer": wc["cer"]})
        for cond in e01.CONDITIONS:
            for seed in e01.MASK_SEEDS:
                tag = e01.job_tag(cond, seed)
                for arm, (_, suffix) in e01.ARMS.items():
                    job = f"{sample}__{tag}__{suffix}"
                    r = asr.get(job)
                    if r is None:
                        missing.append(job)
                        continue
                    wc = p1.wer_cer(ref, r["text"])
                    acc = account_o6(sample, cond, seed) if arm == "O6" else account_mimi(sample, arm, cond, seed)
                    extra: dict[str, Any] = {}
                    if arm in PROTECT_ARMS:
                        recep = main_samples.get(sample, {}).get("realizations", {}).get(tag, {}).get("arms", {}).get(suffix, {}).get("reception", {})
                        extra = {k: recep.get(k) for k in ("hole_slots_after_protection", "base_slots_lost", "base_slots_recovered_in_time")}
                    rows.append({"sample_id": sample, "gender": m.get("gender"), "condition": cond, "seed": seed, "arm": arm, "duration_seconds": m["duration_seconds"], "text": p1.normalize_text(r["text"]), "wer": wc["wer"], "cer": wc["cer"], **acc, **extra})
    _csv(out / "rows.csv", rows)
    by = {(r["sample_id"], r["condition"], r["seed"], r["arm"]): r for r in rows}

    # ---------------- puertas de validez
    n = len(samples)
    ig = gen_diag.get("identity_gates", {})
    gates = {
        "lossy_G0": bool(gen_lossy.get("status") == "passed" and gen_lossy.get("gate_G0_all_passed")),
        "protect_diagnostic_identities": bool(gen_diag.get("status") == "passed" and ig.get("clean_protected_all_k8") and ig.get("clean_repeat_wav_equals_phase1_k8") == n and ig.get("f8_a0_wav_equals_2b_lite") == n * 36 and ig.get("f8_a0_kpf_equals_2b_rule") == n * 36),
        "protect_main_generation": gen_main.get("status") == "passed",
        "r8_u8_same_bytes_and_schedule": all(by[(s, c, sd, "R8")]["app_bytes_sent"] == by[(s, c, sd, "U8")]["app_bytes_sent"] and by[(s, c, sd, "R8")]["packets_sent"] == by[(s, c, sd, "U8")]["packets_sent"] and by[(s, c, sd, "R8")]["schedule"] == by[(s, c, sd, "U8")]["schedule"] for s in samples for c in e01.CONDITIONS for sd in e01.MASK_SEEDS if (s, c, sd, "R8") in by and (s, c, sd, "U8") in by),
        "asr_coverage_complete": not missing,
        "asr_determinism_spot": bool(spot) and all(len(t) == 3 and len(set(t)) == 1 and t[0] == p1.normalize_text(asr.get(j, {}).get("text") or "") for j, t in spot.items()),
    }
    invalid: set[str] = set()
    if not gates["lossy_G0"]:
        invalid |= set(LOSSY_ARMS)
    if not gates["protect_diagnostic_identities"]:
        invalid |= {"T1P", "R8", "U8"}
    if not (gates["protect_main_generation"] and gates["r8_u8_same_bytes_and_schedule"]):
        invalid |= set(PROTECT_ARMS)
    if not gates["asr_determinism_spot"]:
        invalid |= set(e01.ARMS)
    invalid |= {mj.rsplit("__", 1)[-1] for mj in missing}
    suffix_to_arm = {suffix: arm for arm, (_, suffix) in e01.ARMS.items()}
    invalid = {suffix_to_arm.get(a, a) for a in invalid}

    # ---------------- agregados
    agg: dict[str, dict[str, Any]] = {}
    for cond in ("clean",) + e01.CONDITIONS:
        agg[cond] = {}
        arms = e01.CLEAN_ARMS if cond == "clean" else e01.ARMS
        for arm in arms:
            rr = [r for r in rows if r["condition"] == cond and r["arm"] == arm]
            if not rr:
                continue
            e = {"n_rows": len(rr), "wer_mean": float(np.mean([r["wer"] for r in rr])), "cer_mean": float(np.mean([r["cer"] for r in rr]))}
            if cond != "clean":
                e["wer_per_seed"] = {str(sd): float(np.mean([r["wer"] for r in rr if r["seed"] == sd])) for sd in e01.MASK_SEEDS}
                dur = sum(r["duration_seconds"] for r in rr)
                e.update({"app_bytes_sent_mean": float(np.mean([r["app_bytes_sent"] for r in rr])), "wire_bytes_sent_mean": float(np.mean([r["wire_bytes_sent"] for r in rr])), "wire_bps_aggregate": sum(r["wire_bytes_sent"] for r in rr) * 8 / dur, "hole_slots_after_protection_mean": _mean([r.get("hole_slots_after_protection") for r in rr])})
            agg[cond][arm] = e
    _csv(out / "by_condition_arm.csv", [{"condition": c, "arm": a, **{k: v for k, v in e.items() if not isinstance(v, dict)}} for c, arms in agg.items() for a, e in arms.items()])

    # ---------------- contrastes
    def contrast(cond: str, a: str, b: str) -> dict[str, Any]:
        ra = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == a}
        rb = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == b}
        _, diffs = e01.per_audio_differences(ra, rb)
        rng = np.random.default_rng(int(p1.stable_key(e01.BOOTSTRAP_SEED, cond, a, b)[:16], 16))
        res = e01.bootstrap_mean(diffs, n_boot=e01.N_BOOT, rng=rng)
        wa = [by[(s, cond, sd, a)]["wire_bytes_sent"] for s in samples for sd in e01.MASK_SEEDS if (s, cond, sd, a) in by]
        wb = [by[(s, cond, sd, b)]["wire_bytes_sent"] for s in samples for sd in e01.MASK_SEEDS if (s, cond, sd, b) in by]
        res["wire_bytes_ratio_a_over_b"] = float(sum(wa) / sum(wb)) if wa and wb else None
        res["valid"] = a not in invalid and b not in invalid
        return res

    contrasts: dict[str, dict[str, Any]] = {}
    for cond in e01.CONDITIONS:
        contrasts[cond] = {}
        family = [e01.PRIMARY_CONTRAST, *e01.SECONDARY_CONTRASTS, *e01.EXPLORATORY_CONTRASTS]
        for a, b in dict.fromkeys(family):
            key = f"{a}-{b}"
            role = "primaria" if (a, b) == e01.PRIMARY_CONTRAST and cond in e01.PRIMARY_CONDITIONS else "exploratoria" if (a, b) in e01.EXPLORATORY_CONTRASTS else "secundaria"
            contrasts[cond][key] = {"role": role, **contrast(cond, a, b)}
    pa, pb_ = e01.PRIMARY_CONTRAST
    primary = {c: contrasts[c][f"{pa}-{pb_}"] for c in e01.PRIMARY_CONDITIONS}
    adjusted = e01.holm({c: v["p_two_sided"] for c, v in primary.items()})
    h1 = {}
    for c, v in primary.items():
        verdict = e01.h1_verdict(v["diff_mean"], adjusted[c]) if v["valid"] else "no válida (fallo técnico)"
        h1[c] = {"WER_U8_minus_R8": v["diff_mean"], "ci95": v["ci95"], "p_two_sided": v["p_two_sided"], "p_holm": adjusted[c], "n_audio": v["n_audio"], "verdict": verdict}
    p1.write_json(out / "contrasts.json", contrasts)

    summary = {
        "kind": "e01-evaluation",
        "protocol_id": e01.PROTOCOL_ID,
        "created_utc": p1.utc_now_iso(),
        "inputs": {"protocol_sha256": protocol_sha, "masks_sha256": masks_sha, "asr_main_sha256": p1.sha256_file(run / "asr" / "main.jsonl"), "code_sha256": protocol["code_sha256"]},
        "n_samples": n,
        "by_gender": {g: sum(1 for s in samples if manifest[s].get("gender") == g) for g in ("female", "male")},
        "rows": len(rows),
        "n_missing": len(missing),
        "missing": missing[:50],
        "validity_gates": gates,
        "invalid_arms": sorted(invalid),
        "H1": h1,
        "aggregates": agg,
        "contrasts": contrasts,
        "framing": "evaluación automática independiente de desarrollo sobre FLEURS es_419 test; solo WER en brazos fijos; sin política adaptativa ni intención; unidad de análisis el audio (sin identificador de hablante)",
    }
    p1.write_json(out / "summary.json", summary)
    (out / "SUMMARY.md").write_text(render(summary), encoding="utf-8")
    print(json.dumps({"n_samples": n, "rows": len(rows), "missing": len(missing), "gates": gates, "invalid": sorted(invalid), "H1": h1}, ensure_ascii=False, indent=1))
    return 0 if not missing and all(gates.values()) else 1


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
        writer.writerows(rows)


def _f(v: Any, d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def render(s: dict[str, Any]) -> str:
    lines = [f"# E01 · FLEURS es_419 test ({s['protocol_id']})", "", f"Protocolo `{s['inputs']['protocol_sha256'][:12]}…` · máscaras `{s['inputs']['masks_sha256'][:12]}…` · {s['n_samples']} audios ({s['by_gender']}) · filas {s['rows']} · faltantes {s['n_missing']}", "", "## Puertas de validez", ""]
    lines += [f"- {k}: {'superada' if v else 'NO superada'}" for k, v in s["validity_gates"].items()]
    lines += [f"- Brazos invalidados: {', '.join(s['invalid_arms']) or 'ninguno'}", "", "## H1 · WER(U8) − WER(R8), Holm sobre iid10 y ge10", "", "| Cond. | Δ media | IC 95 % | p bootstrap | p Holm | n | Veredicto |", "|---|---|---|---|---|---|---|"]
    for c, v in s["H1"].items():
        lines.append(f"| {c} | {v['WER_U8_minus_R8']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_two_sided']:.4f} | {v['p_holm']:.4f} | {v['n_audio']} | {v['verdict']} |")
    lines += ["", "## WER por condición y brazo (media sobre audios y semillas)", "", "| Cond. | Brazo | WER | CER | WER por semilla | Bytes app / red por audio | bit/s red agregado | Huecos tras protección |", "|---|---|---|---|---|---|---|---|"]
    for c, arms in s["aggregates"].items():
        for a, e in arms.items():
            seeds = " / ".join(f"{v:.3f}" for v in e.get("wer_per_seed", {}).values()) or "—"
            lines.append(f"| {c} | {a} | {e['wer_mean']:.3f} | {e['cer_mean']:.3f} | {seeds} | {_f(e.get('app_bytes_sent_mean'), 0)} / {_f(e.get('wire_bytes_sent_mean'), 0)} | {_f(e.get('wire_bps_aggregate'), 0)} | {_f(e.get('hole_slots_after_protection_mean'), 2)} |")
    lines += ["", "## Contrastes (a − b en WER; bootstrap por audio, 3 semillas promediadas)", "", "| Cond. | Contraste | Papel | Δ media | IC 95 % | p | bytes red a/b | válido |", "|---|---|---|---|---|---|---|---|"]
    for c, cs in s["contrasts"].items():
        for k, v in cs.items():
            lines.append(f"| {c} | {k} | {v['role']} | {v['diff_mean']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_two_sided']:.4f} | {_f(v['wire_bytes_ratio_a_over_b'], 2)} | {'sí' if v['valid'] else 'no'} |")
    lines += ["", f"Lectura: {s['framing']}. Un IC que incluye cero es inconcluso y no indica equivalencia; la comparación con Opus es exploratoria y sin margen de no inferioridad."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
