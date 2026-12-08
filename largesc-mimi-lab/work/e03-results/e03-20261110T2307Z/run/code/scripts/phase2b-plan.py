"""Fase 2B-Lite · Plan de la campaña bajo pérdidas (local, sin GPU): máscaras de pérdida reproducibles por audio ×
condición × semilla × franja, criterios a priori e hipótesis, y especificación del contenedor ``MIMI-LAYERED-v2``.

Las máscaras se fijan aquí, antes de decodificar nada, y se suben a la VM como entrada; el mismo archivo se usa en la
evaluación local (hash registrado). El stream ``base`` (tier 1) es la máscara temporal común con Opus.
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
from largesc_mimi_lab import phase2b as pb  # noqa: E402

ARMS = {
    "adaptive": "política congelada de 2A (p_max ≥ 0,20 en K=2; ≥ 0,15 en K=4; K=8 acepta) aplicada sobre el audio recibido con pérdidas en cada etapa; feedback perfecto",
    "k2": "MIMI K=2 fijo (tier 1) con ocultación repetir-último-latente",
    "k4": "MIMI K=4 fijo (tiers 1-2)",
    "k8": "MIMI K=8 fijo (tiers 1-3): techo de calidad",
    "k8wp": "diagnóstico: K=8 con los huecos parcheados en forma de onda (repetir audio anterior con crossfade de 20 ms) en lugar de repetir el latente",
    "bytes_matched": "asignación no semántica de K por audio con el mismo tráfico de aplicación (±1 %) que la adaptativa, estratificada por duración, definida sin mirar aciertos (2 000 asignaciones por realización)",
    "opus_6k": "Opus CBR 6 kbit/s con PLC nativo bajo la máscara base (slots de 160 ms = 2 paquetes de 80 ms)",
    "opus_12k": "Opus CBR 12 kbit/s, ídem",
    "opus_24k": "Opus CBR 24 kbit/s, ídem",
}

A_PRIORI = {
    "gate_G0": "Ruta con pérdidas en canal limpio (clean) bit a bit igual a las variantes de la Fase 1 (MIMI K=2/4/8 y Opus 6/12/24) para los 100 audios; si falla, la campaña no es válida.",
    "H1_primary": "En cada condición con pérdidas (iid05, iid10, ge05, ge10), la accuracy de intención de la adaptativa (media de 3 semillas, n=70 por semilla) es ≥ accuracy de K=8 fijo − 5 pp bajo las mismas máscaras, con menos application_bytes que K=8.",
    "H2": "En cada realización (condición × semilla), la accuracy de la adaptativa está en el percentil ≥ 95 de la distribución de asignaciones aleatorias factibles igualadas en bytes; se informa la fracción de realizaciones que lo cumplen.",
    "H3_exploratory": "Sin dirección a priori: MIMI K=8 (repetir latente) frente a Opus 6k/12k/24k en accuracy de intención y WER bajo la misma máscara base, con wire_bytes por audio; se informa como comparación descriptiva.",
    "secondary": ["WER en FLEURS (referencia humana, n=30) y MInDS (n=70) por brazo y condición", "cambios de intención respecto al canal limpio por brazo", "K medio, rondas, bytes enviados/recibidos, latencia simulada con RTT 20/50/100 ms", "k8wp frente a k8 como diagnóstico de la ocultación"],
    "success_2b_lite": "G0 superada y H1 y H2 cumplidas en las cuatro condiciones con pérdidas; si alguna falla se documenta como resultado, no se recalibra la política.",
    "not_done": ["corpus privado bajo pérdidas (requiere un trabajo privado aparte; queda fuera de 2B-Lite)", "pérdida/retraso del feedback", "FEC/UEP (Fase 2C)"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1-run", required=True)
    parser.add_argument("--out-dir", required=True, help="directorio del run local (se crea plan/ dentro)")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--conditions", nargs="+", default=["iid05", "iid10", "ge05", "ge10"])
    parser.add_argument("--policy", required=True, help="policy.json congelado de 2A")
    parser.add_argument("--policy-manifest", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    r1 = Path(args.phase1_run).resolve()
    out = Path(args.out_dir) / "plan"
    out.mkdir(parents=True, exist_ok=True)
    manifest = [r for r in p1.read_jsonl(r1 / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"]
    manifest.sort(key=lambda r: r["sample_id"])
    policy_sha = p1.sha256_file(Path(args.policy))
    policy_manifest = json.loads(Path(args.policy_manifest).read_text(encoding="utf-8"))
    if policy_sha != policy_manifest["policy_sha256"]:
        raise SystemExit("policy.json no coincide con su manifiesto")
    rows: list[dict[str, Any]] = []
    realized: dict[str, list[float]] = defaultdict(list)
    bursts: dict[str, list[int]] = defaultdict(list)
    for row in manifest:
        codes = np.load(r1 / "variants" / row["sample_id"] / "mimi_codes8.npy")
        n_frames = int(codes.shape[1])
        for condition in ["clean"] + list(args.conditions):
            for seed in ([args.seeds[0]] if condition == "clean" else args.seeds):
                plan = pb.plan_masks(row["sample_id"], n_frames, condition, seed)
                plan["dataset"] = row["dataset"]
                plan["duration_seconds"] = row["duration_seconds"]
                rows.append(plan)
                if condition != "clean":
                    realized[condition].append(plan["realized_loss"]["1"])
                    bursts[condition] += pb.burst_lengths(plan["tier_lost_slots"]["1"])
    masks_path = out / "masks.jsonl"
    p1.write_jsonl(masks_path, rows)
    summary = {
        "kind": "phase2b-lite-plan",
        "run_id": args.run_id,
        "created_utc": p1.utc_now_iso(),
        "phase1_run": str(r1),
        "n_samples": len(manifest),
        "by_dataset": {d: sum(1 for r in manifest if r["dataset"] == d) for d in sorted({r["dataset"] for r in manifest})},
        "seeds": args.seeds,
        "conditions": {c: pb.LOSS_CONDITIONS[c] | ({"gilbert_p_g2b_r_b2g": list(pb.gilbert_params(pb.LOSS_CONDITIONS[c]["loss"], pb.LOSS_CONDITIONS[c]["mean_burst_slots"]))} if pb.LOSS_CONDITIONS[c]["model"] == "gilbert" else {}) for c in ["clean"] + list(args.conditions)},
        "realizations": len(rows),
        "realized_loss_base_by_condition": {c: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for c, v in realized.items()},
        "burst_length_base_by_condition": {c: {"mean": float(np.mean(v)) if v else None, "max": int(np.max(v)) if v else None, "hist": {str(k): int(sum(1 for b in v if b == k)) for k in range(1, 7)}} for c, v in bursts.items()},
        "mask_streams": {str(t): s for t, s in pb.MASK_STREAMS.items()},
        "masks_sha256": p1.sha256_file(masks_path),
        "container": pb.CONTAINER_SPEC_DOC,
        "wire_overhead_bytes": pb.WIRE_OVERHEAD,
        "arms": ARMS,
        "policy": {"path": str(Path(args.policy)), "sha256": policy_sha, "frozen_utc": policy_manifest["frozen_utc"], "rule": json.loads(Path(args.policy).read_text(encoding="utf-8"))["rule"]},
        "receiver": "faster-whisper large-v3-turbo (1 repetición; determinismo comprobado en 2B-0 y con comprobación puntual en este run) + clasificador TF-IDF de Fase 1",
        "a_priori": A_PRIORI,
    }
    p1.write_json(out / "plan.json", summary)
    print(json.dumps({k: summary[k] for k in ("n_samples", "realizations", "realized_loss_base_by_condition", "burst_length_base_by_condition", "masks_sha256")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
