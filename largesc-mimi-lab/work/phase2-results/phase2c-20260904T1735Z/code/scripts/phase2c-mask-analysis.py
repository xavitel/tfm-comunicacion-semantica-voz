#!/usr/bin/env python
"""Fase 2C · L4: recuperación antes del plazo sobre las máscaras reales de 2B-Lite.

Recorre las realizaciones congeladas de ``plan/masks.jsonl`` (100 audios × 12 realizaciones con pérdidas + 1 limpia)
y, para cada brazo del bloque A (F8 sin protección, R8 repetición, U8 control uniforme, X8 paridad XOR), simula el
contenedor ``MIMI-LAYERED-v3`` byte a byte con tokens sintéticos deterministas y mide:

- recuperación **exacta** (igualdad de bytes) del tier 1 antes del plazo (320 ms principal y 160 ms sensibilidad);
- huecos residuales (slots con K=0 al vencer el plazo) y su longitud en frames;
- recuperación tardía (recuperada después del plazo: registrada, no usada);
- K desbloqueado por slot y su instante;
- cobertura esperada de Opus-FEC (≈20 ms de LBRR por hueco) sobre la misma máscara base.

Es **expectativa preregistrada de entrega**, no de accuracy: no decodifica MIMI, no ejecuta ASR y no toca la VM ni S3.
Los tokens sintéticos solo sirven para comprobar que los bytes recuperados coinciden con los emitidos.

Uso:
  python scripts/phase2c-mask-analysis.py \
      --masks work/phase2-results/phase2b-lite-20260902T2150Z/plan/masks.jsonl \
      --plan  work/phase2-results/phase2b-lite-20260902T2150Z/plan/plan.json \
      --out-dir work/phase2c-prep/mask-analysis
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from largesc_mimi_lab import phase2b as pb  # noqa: E402
from largesc_mimi_lab import phase2c as pc  # noqa: E402

ARMS = {"F8": "none", "R8": "repeat", "U8": "uniform", "X8": "xor"}
TIMINGS = {"main_320ms": pc.DEADLINE_SLOTS_MAIN, "sensitivity_160ms": pc.DEADLINE_SLOTS_SENSITIVITY}
CARDINALITY = 1 << pc.BITS_PER_INDEX


def synthetic_codes(sample_id: str, n_frames: int) -> np.ndarray:
    """Tokens deterministas por audio: solo se usan para verificar igualdad de bytes, nunca calidad."""
    seed = int.from_bytes(hashlib.sha256(f"phase2c-synth|{sample_id}".encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    return rng.integers(0, CARDINALITY, size=(pc.MIMI_TOTAL_CODEBOOKS, n_frames), dtype=np.int64)


def realization_metrics(rec: pc.Reception, *, codes: np.ndarray, closing_lost: bool) -> dict[str, Any]:
    slots = rec.slots
    base_lost = [r for r in slots if 1 not in r.tiers_received]
    recovered = [r for r in base_lost if 1 in r.tiers_recovered]
    in_time = [r for r in recovered if r.recovery_ms[1] <= rec.timing.deadline_ms(r.slot)]
    in_time_slots = {r.slot for r in in_time}
    late = [r for r in recovered if r.slot not in in_time_slots]
    holes = [r for r in slots if r.k_deadline == 0]
    delays = [r.recovery_ms[1] - rec.timing.availability_ms(r.slot) for r in in_time]
    usable = [r for r in slots if r.k_deadline > 0]
    exact = all(
        np.array_equal(
            rec.codes[: r.k_deadline, r.slot * pb.SLOT_FRAMES : r.slot * pb.SLOT_FRAMES + r.n_frames_in_slot],
            codes[: r.k_deadline, r.slot * pb.SLOT_FRAMES : r.slot * pb.SLOT_FRAMES + r.n_frames_in_slot],
        )
        for r in usable
    )
    no_leak = all(rec.codes[:, r.slot * pb.SLOT_FRAMES : r.slot * pb.SLOT_FRAMES + r.n_frames_in_slot].min() == -1 for r in holes)
    return {
        "n_slots": len(slots),
        "base_lost": len(base_lost),
        "recovered_in_time": len(in_time),
        "recovered_late": len(late),
        "unrecovered": len(base_lost) - len(recovered),
        "hole_slots": len(holes),
        "hole_frames": sum(b - a for a, b in rec.holes),
        "hole_run_lengths": [b - a for a, b in rec.holes],
        "k_deadline_hist": dict(Counter(r.k_deadline for r in slots)),
        "k_unlocked_recovered_hist": dict(Counter(r.k_deadline for r in in_time)),
        "recovery_delay_ms": delays,
        "closing_lost": bool(closing_lost),
        "exact_bytes": bool(exact),
        "holes_have_no_tokens": bool(no_leak),
        "invalid_packets": rec.invalid_packets,
        "k_per_frame_direct_equals_2b": None,  # se rellena solo para F8
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Análisis de máscaras reales para la Fase 2C (L4)")
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--masks", type=Path, default=root / "work/phase2-results/phase2b-lite-20260902T2150Z/plan/masks.jsonl")
    ap.add_argument("--plan", type=Path, default=root / "work/phase2-results/phase2b-lite-20260902T2150Z/plan/plan.json")
    ap.add_argument("--out-dir", type=Path, default=root / "work/phase2c-prep/mask-analysis")
    ap.add_argument("--limit", type=int, default=0, help="solo las primeras N líneas (depuración)")
    args = ap.parse_args()

    t0 = time.time()
    masks_bytes = args.masks.read_bytes()
    masks_sha = hashlib.sha256(masks_bytes).hexdigest()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("masks_sha256") and plan["masks_sha256"] != masks_sha:
        print(f"ATENCIÓN: masks.jsonl no coincide con plan.json ({masks_sha[:16]} vs {plan['masks_sha256'][:16]})", file=sys.stderr)
        return 2

    lines = [json.loads(l) for l in masks_bytes.decode("utf-8").splitlines() if l.strip()]
    if args.limit:
        lines = lines[: args.limit]

    gates = {"masks_reproduced": 0, "masks_total": 0, "closing_prefix_ok": 0, "exact_bytes": 0, "holes_clean": 0, "f8_matches_2b_rule": 0, "f8_checks": 0, "clean_lossless": 0, "clean_checks": 0, "arm_realizations": 0}
    per_realization: list[dict[str, Any]] = []
    by_cond_arm: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_cond_arm_dataset: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    opus_by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    streams: dict[tuple[str, str], pc.SentStream] = {}

    for row in lines:
        sid, cond, seed = row["sample_id"], row["condition"], int(row["seed"])
        n_frames, total = int(row["n_frames"]), int(row["n_slots"])
        gates["masks_total"] += 1
        # 1. las máscaras congeladas se reproducen exactamente desde el generador de 2B-Lite
        again = pb.plan_masks(sid, n_frames, cond, seed)
        if again["tier_lost_slots"] == row["tier_lost_slots"] and again["n_slots"] == total:
            gates["masks_reproduced"] += 1
        # 2. continuación determinista del generador base para el paquete de cierre (§6)
        base_prefix, closing_lost = pc.extend_base_mask_with_closing(sid, cond, seed, total)
        if base_prefix == [int(s) for s in row["tier_lost_slots"]["1"]]:
            gates["closing_prefix_ok"] += 1
        codes = synthetic_codes(sid, n_frames)
        lost = {int(t): [int(s) for s in v] for t, v in row["tier_lost_slots"].items()}

        opus = pc.opus_fec_coverage(lost[1], total)
        if cond != "clean":
            opus_by_cond[cond].append(opus)

        for arm, scheme in ARMS.items():
            key = (sid, scheme)
            if key not in streams:
                streams[key] = pc.build_stream(codes, final_k=8, scheme=scheme, sample_id=sid)
            stream = streams[key]
            arrived = pc.apply_loss(stream, tier_lost_slots=lost, closing_lost=closing_lost)
            for tname, dslots in TIMINGS.items():
                timing = pc.TimingModel(deadline_slots=dslots)
                rec = pc.receive(arrived, session=stream.session, timing=timing)
                m = realization_metrics(rec, codes=codes, closing_lost=closing_lost)
                gates["arm_realizations"] += 1
                gates["exact_bytes"] += int(m["exact_bytes"])
                gates["holes_clean"] += int(m["holes_have_no_tokens"])
                if arm == "F8" and dslots == pc.DEADLINE_SLOTS_MAIN:
                    same = rec.k_per_frame == pb.received_k_per_frame({str(k): v for k, v in lost.items()}, 8, n_frames)
                    m["k_per_frame_direct_equals_2b"] = same
                    gates["f8_checks"] += 1
                    gates["f8_matches_2b_rule"] += int(same)
                if cond == "clean":
                    gates["clean_checks"] += 1
                    gates["clean_lossless"] += int(m["hole_slots"] == 0 and m["exact_bytes"])
                    continue
                per_realization.append({"sample_id": sid, "dataset": row.get("dataset"), "condition": cond, "seed": seed, "arm": arm, "timing": tname, **{k: v for k, v in m.items() if k != "recovery_delay_ms"}, "recovery_delay_ms_mean": (statistics.fmean(m["recovery_delay_ms"]) if m["recovery_delay_ms"] else None), "recovery_delay_ms_max": (max(m["recovery_delay_ms"]) if m["recovery_delay_ms"] else None)})
                by_cond_arm[(cond, arm, tname)].append(m)
                by_cond_arm_dataset[(cond, arm, tname, str(row.get("dataset")))].append(m)

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        base = sum(r["base_lost"] for r in rows)
        slots = sum(r["n_slots"] for r in rows)
        in_time = sum(r["recovered_in_time"] for r in rows)
        late = sum(r["recovered_late"] for r in rows)
        holes = sum(r["hole_slots"] for r in rows)
        runs = Counter(l for r in rows for l in r["hole_run_lengths"])
        kh: Counter[int] = Counter()
        ku: Counter[int] = Counter()
        for r in rows:
            kh.update({int(k): v for k, v in r["k_deadline_hist"].items()})
            ku.update({int(k): v for k, v in r["k_unlocked_recovered_hist"].items()})
        delays = [d for r in rows for d in r["recovery_delay_ms"]]
        return {
            "realizations": len(rows),
            "slots_total": slots,
            "base_slots_lost": base,
            "recovered_in_time": in_time,
            "recovered_in_time_rate": (in_time / base) if base else None,
            "recovered_late": late,
            "recovered_late_rate": (late / base) if base else None,
            "unrecovered": base - in_time - late,
            "unrecovered_rate": ((base - in_time - late) / base) if base else None,
            "hole_slots": holes,
            "hole_slot_rate": (holes / slots) if slots else None,
            "hole_slot_reduction_vs_lost": (1 - holes / base) if base else None,
            "hole_frames": sum(r["hole_frames"] for r in rows),
            "hole_run_length_frames_hist": {str(k): v for k, v in sorted(runs.items())},
            "hole_run_length_frames_mean": (statistics.fmean([l for r in rows for l in r["hole_run_lengths"]]) if runs else None),
            "k_at_deadline_hist": {str(k): v for k, v in sorted(kh.items())},
            "k_unlocked_recovered_hist": {str(k): v for k, v in sorted(ku.items())},
            "recovery_delay_ms_mean": (statistics.fmean(delays) if delays else None),
            "recovery_delay_ms_max": (max(delays) if delays else None),
            "closing_lost_realizations": sum(1 for r in rows if r["closing_lost"]),
            "exact_bytes_all": all(r["exact_bytes"] for r in rows),
        }

    agg = {f"{c}|{a}|{t}": aggregate(rows) for (c, a, t), rows in sorted(by_cond_arm.items())}
    agg_ds = {f"{c}|{a}|{t}|{d}": aggregate(rows) for (c, a, t, d), rows in sorted(by_cond_arm_dataset.items())}

    def agg_opus(rows: list[dict[str, Any]]) -> dict[str, Any]:
        lost_ms = sum(r["lost_ms"] for r in rows)
        rec_ms = sum(r["fec_recovered_ms"] for r in rows)
        return {
            "realizations": len(rows),
            "lost_slots": sum(r["lost_slots"] for r in rows),
            "lost_ms": lost_ms,
            "gaps": sum(r["gaps"] for r in rows),
            "gaps_with_following_packet": sum(r["gaps_with_following_packet"] for r in rows),
            "gap_length_slots_hist": {str(k): v for k, v in sorted(Counter(l for r in rows for l in r["gap_lengths_slots"]).items())},
            "fec_recovered_ms": rec_ms,
            "fec_recovered_fraction_of_lost_ms": (rec_ms / lost_ms) if lost_ms else None,
            "plc_ms": lost_ms - rec_ms,
        }

    opus_agg = {c: agg_opus(rows) for c, rows in sorted(opus_by_cond.items())}

    out = {
        "kind": "phase2c-mask-analysis",
        "purpose": "expectativa preregistrada de ENTREGA (recuperación, huecos, retardo, K desbloqueado). No es expectativa de accuracy.",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": {"masks": str(args.masks), "masks_sha256": masks_sha, "plan": str(args.plan), "plan_masks_sha256": plan.get("masks_sha256")},
        "container": pc.CONTAINER_SPEC,
        "arms": ARMS,
        "timings": {k: pc.TimingModel(deadline_slots=v).to_dict() for k, v in TIMINGS.items()},
        "tokens": "sintéticos deterministas por sample_id (solo para verificar igualdad exacta de bytes)",
        "gates": gates,
        "by_condition_arm_timing": agg,
        "by_condition_arm_timing_dataset": agg_ds,
        "opus_fec_expectation": opus_agg,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "mask_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    cols = ["sample_id", "dataset", "condition", "seed", "arm", "timing", "n_slots", "base_lost", "recovered_in_time", "recovered_late", "unrecovered", "hole_slots", "hole_frames", "closing_lost", "exact_bytes", "recovery_delay_ms_mean", "recovery_delay_ms_max"]
    csv_lines = [",".join(cols)] + [",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) for r in per_realization]
    (args.out_dir / "per_realization.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8", newline="\n")
    (args.out_dir / "mask_analysis.md").write_text(render_md(out), encoding="utf-8", newline="\n")
    print(f"OK · {gates['arm_realizations']} simulaciones de brazo · {out['elapsed_seconds']} s · salida en {args.out_dir}")
    return 0


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def render_md(out: dict[str, Any]) -> str:
    g = out["gates"]
    L: list[str] = []
    L.append("# Fase 2C · L4 · Recuperación antes del plazo sobre las máscaras reales de 2B-Lite")
    L.append("")
    L.append(f"- Generado: {out['created_utc']} · contenedor `{out['container']}` · script `scripts/phase2c-mask-analysis.py`")
    L.append(f"- Máscaras: `{out['inputs']['masks']}` sha256 `{out['inputs']['masks_sha256'][:16]}…` (coincide con `plan.json`)")
    L.append(f"- {out['purpose']}")
    L.append(f"- Tokens: {out['tokens']}. Sin GPU, sin ASR, sin S3, sin VM.")
    L.append("")
    L.append("## 0. Puertas de consistencia")
    L.append("")
    L.append("| Puerta | Resultado |")
    L.append("|---|---|")
    L.append(f"| Máscaras congeladas reproducidas desde el generador de 2B-Lite | {g['masks_reproduced']}/{g['masks_total']} |")
    L.append(f"| Continuación determinista para el cierre conserva el prefijo base | {g['closing_prefix_ok']}/{g['masks_total']} |")
    L.append(f"| Recuperación con igualdad **exacta** de bytes en todo slot utilizable | {g['exact_bytes']}/{g['arm_realizations']} |")
    L.append(f"| Slots en hueco sin ningún token (sin fuga de la verdad) | {g['holes_clean']}/{g['arm_realizations']} |")
    L.append(f"| F8 reproduce la regla de prefijo de 2B-Lite (`received_k_per_frame`) | {g['f8_matches_2b_rule']}/{g['f8_checks']} |")
    L.append(f"| Canal limpio sin huecos y bit a bit exacto (4 brazos × 2 plazos) | {g['clean_lossless']}/{g['clean_checks']} |")
    L.append("")
    for tname in out["timings"]:
        L.append(f"## 1. Plazo {tname} ({out['timings'][tname]['deadline_ms']:.0f} ms)")
        L.append("")
        L.append("| Cond. | Brazo | Slots base perdidos | Recuperados a tiempo | Tardíos (no usados) | Sin recuperar | Huecos residuales (slots) | Reducción de huecos | Frames en hueco | Retardo medio/máx de recuperación | K al vencer el plazo (0/2/4/8) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for cond in ("iid05", "iid10", "ge05", "ge10"):
            for arm in ARMS:
                a = out["by_condition_arm_timing"].get(f"{cond}|{arm}|{tname}")
                if not a:
                    continue
                kh = a["k_at_deadline_hist"]
                khs = " / ".join(str(kh.get(k, 0)) for k in ("0", "2", "4", "8"))
                dm = "—" if a["recovery_delay_ms_mean"] is None else f"{a['recovery_delay_ms_mean']:.0f} / {a['recovery_delay_ms_max']:.0f} ms"
                L.append(f"| {cond} | {arm} | {a['base_slots_lost']} | {a['recovered_in_time']} ({_pct(a['recovered_in_time_rate'])}) | {a['recovered_late']} ({_pct(a['recovered_late_rate'])}) | {a['unrecovered']} ({_pct(a['unrecovered_rate'])}) | {a['hole_slots']} ({_pct(a['hole_slot_rate'])} de slots) | {_pct(a['hole_slot_reduction_vs_lost'])} | {a['hole_frames']} | {dm} | {khs} |")
        L.append("")
    L.append("## 2. Longitud de los huecos residuales (frames, plazo principal)")
    L.append("")
    L.append("| Cond. | Brazo | Histograma de longitud de hueco (frames: nº) | Media |")
    L.append("|---|---|---|---|")
    for cond in ("iid05", "iid10", "ge05", "ge10"):
        for arm in ARMS:
            a = out["by_condition_arm_timing"].get(f"{cond}|{arm}|main_320ms")
            if not a:
                continue
            hist = ", ".join(f"{k}: {v}" for k, v in a["hole_run_length_frames_hist"].items()) or "—"
            mean = "—" if a["hole_run_length_frames_mean"] is None else f"{a['hole_run_length_frames_mean']:.2f}"
            L.append(f"| {cond} | {arm} | {hist} | {mean} |")
    L.append("")
    L.append("## 3. K desbloqueado en los slots recuperados a tiempo (plazo principal)")
    L.append("")
    L.append("| Cond. | Brazo | K desbloqueado (2 / 4 / 8) | Nota |")
    L.append("|---|---|---|---|")
    for cond in ("iid05", "iid10", "ge05", "ge10"):
        for arm in ARMS:
            a = out["by_condition_arm_timing"].get(f"{cond}|{arm}|main_320ms")
            if not a:
                continue
            ku = a["k_unlocked_recovered_hist"]
            L.append(f"| {cond} | {arm} | {ku.get('2', 0)} / {ku.get('4', 0)} / {ku.get('8', 0)} | recuperar tier 1 no implica K=8: si falta tier 2, un tier 3 en búfer no desbloquea |")
    L.append("")
    L.append("## 4. Expectativa Opus-FEC (LBRR) sobre la misma máscara base")
    L.append("")
    L.append("Predicción condicional del plan §7, pendiente del smoke R5 (modo SILK/LBRR, agrupamiento, `decode_fec`, estado del decoder y plazo). ")
    L.append("Cada hueco de la máscara base son 8 frames Opus de 20 ms; si el primer paquete recibido tras el hueco lleva LBRR del frame inmediatamente anterior, recupera 20 ms.")
    L.append("")
    L.append("| Cond. | Huecos | Con paquete posterior | ms perdidos | ms recuperables por FEC | Fracción | ms con PLC |")
    L.append("|---|---|---|---|---|---|---|")
    for cond, o in out["opus_fec_expectation"].items():
        L.append(f"| {cond} | {o['gaps']} | {o['gaps_with_following_packet']} | {o['lost_ms']:.0f} | {o['fec_recovered_ms']:.0f} | {_pct(o['fec_recovered_fraction_of_lost_ms'])} | {o['plc_ms']:.0f} |")
    L.append("")
    L.append("## 5. Límites de este análisis")
    L.append("")
    L.append("- Mide **entrega** (bytes recuperados a tiempo, huecos, retardo, K), no accuracy ni WER: nada aquí predice el resultado del receptor.")
    L.append("- Tokens sintéticos: la igualdad exacta de bytes es independiente del contenido, pero ninguna cifra de calidad puede derivarse de aquí.")
    L.append("- Las máscaras de tiers 2 y 3 son las congeladas; R8 y X8 no protegen esas franjas, así que su K al vencer el plazo sigue limitado por ellas.")
    L.append("- La pérdida del paquete de cierre proviene de la continuación determinista del generador base, no de un cierre infalible.")
    L.append("- La cobertura Opus-FEC es una expectativa de diseño calculada sobre máscaras; no se ha ejecutado libopus.")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
