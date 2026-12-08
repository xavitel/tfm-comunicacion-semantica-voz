"""E01 · Anexo 01 · Evaluación local (una sola ejecución, después de la evaluación principal de E01).

Entradas, en la raíz del run E01 descargado (sin WAV): ``corpus/corpus_manifest.jsonl``, ``lossy/plan/{masks.jsonl,
plan.json}``, ``asr/main.jsonl`` (Whisper), ``eval/summary.json`` y ``eval/contrasts.json`` (evaluación principal ya
hecha), ``asr/<key>/main.jsonl`` y ``asr/<key>/spot3.jsonl`` (segundo receptor) y sus ``.report.json``.

Antes de calcular nada comprueba que el anexo está congelado, que su ``SHA256SUMS`` y su ``code.sha256`` coinciden y que
el código coincide con los hashes registrados; que ``protocol.json`` principal coincide con su SHA congelado y con el del
anexo (y su código con el suyo); y que el run es el mismo que evaluó E01 (mismo ``protocol_sha256``, mismo
``masks_sha256`` y mismo ``asr/main.jsonl``). Si algo de esto falla, se niega y no escribe nada.

Puertas: cobertura completa de los trabajos del anexo, determinismo de la muestra y aptitud del receptor (WER media del
original limpio ≤ 0,30). Contrastes a − b en WER (U8−R8, F8−R8, F8−O6, R8−O6 en las cuatro condiciones) con el bootstrap
de E01 y un generador propio; sin Holm ni veredicto. Concordancia con los contrastes de Whisper de ``eval/contrasts.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01, e01a1  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--amendment", required=True, help="work/e01-prep/amendment-01/amendment.json")
    parser.add_argument("--protocol", required=True, help="work/e01-prep/protocol.json (protocolo principal)")
    parser.add_argument("--main-eval-dir", default=None, help="evaluación principal de E01 (por defecto <run>/eval)")
    parser.add_argument("--out-dir", default=None, help=f"por defecto <run>/{e01a1.EVAL_SUBDIR}")
    return parser


def _sums(path: Path) -> dict[str, str]:
    return {line.split()[-1].lstrip("*"): line.split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def verify_frozen(amendment_path: Path, protocol_path: Path) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    """Anexo congelado y código sin cambios; protocolo principal congelado y padre del anexo."""
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    if not str(amendment.get("status", "")).startswith("FROZEN"):
        raise SystemExit("anexo no congelado")
    if amendment.get("amendment_id") != e01a1.AMENDMENT_ID:
        raise SystemExit("identificador de anexo distinto del del código")
    sums = _sums(amendment_path.parent / "SHA256SUMS")
    amendment_sha = p1.sha256_file(amendment_path)
    if sums.get("amendment.json") != amendment_sha:
        raise SystemExit("amendment.json no coincide con SHA256SUMS")
    code_file = amendment_path.parent / "code.sha256"
    if sums.get("code.sha256") != p1.sha256_file(code_file) or _sums(code_file) != amendment["code_sha256"]:
        raise SystemExit("code.sha256 no coincide con SHA256SUMS o con amendment.json")
    for rel, expected in amendment["code_sha256"].items():
        if p1.sha256_file(ROOT / rel) != expected:
            raise SystemExit(f"{rel} no coincide con el hash congelado en el anexo")
    receiver = amendment.get("receiver", {})
    if receiver.get("repo_id") != e01a1.RECEIVER["repo_id"] or receiver.get("revision") != e01a1.RECEIVER["revision"]:
        raise SystemExit("receptor del anexo distinto del del código")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not str(protocol.get("status", "")).startswith("FROZEN"):
        raise SystemExit("protocolo principal no congelado")
    protocol_sha = p1.sha256_file(protocol_path)
    if _sums(protocol_path.parent / "SHA256SUMS").get("protocol.json") != protocol_sha:
        raise SystemExit("protocol.json no coincide con su SHA256SUMS")
    if protocol_sha != amendment.get("parent_protocol_sha256"):
        raise SystemExit("protocol.json no es el protocolo padre del anexo")
    for rel, expected in protocol["code_sha256"].items():
        if p1.sha256_file(ROOT / rel) != expected:
            raise SystemExit(f"{rel} no coincide con el hash congelado en el protocolo principal")
    return amendment, amendment_sha, protocol, protocol_sha


def verify_same_run(run: Path, main_eval: Path, protocol_sha: str) -> dict[str, Any]:
    """El run y la evaluación principal corresponden al protocolo congelado; si no, se niega sin escribir nada."""
    for name in ("summary.json", "contrasts.json"):
        if not (main_eval / name).is_file():
            raise SystemExit(f"falta {main_eval / name}: la evaluación principal de E01 (paso 9) debe hacerse antes")
    plan = json.loads((run / "lossy" / "plan" / "plan.json").read_text(encoding="utf-8"))
    masks_sha = p1.sha256_file(run / "lossy" / "plan" / "masks.jsonl")
    if masks_sha != plan["masks_sha256"] or plan["protocol_sha256"] != protocol_sha:
        raise SystemExit("máscaras o plan no corresponden al protocolo congelado")
    summary = json.loads((main_eval / "summary.json").read_text(encoding="utf-8"))
    contrasts = json.loads((main_eval / "contrasts.json").read_text(encoding="utf-8"))
    inputs = summary.get("inputs", {})
    asr_main_sha = p1.sha256_file(run / "asr" / "main.jsonl")
    checks = {
        "protocol_id": summary.get("protocol_id") == e01.PROTOCOL_ID,
        "protocol_sha256": inputs.get("protocol_sha256") == protocol_sha,
        "masks_sha256": inputs.get("masks_sha256") == masks_sha,
        "asr_main_sha256": inputs.get("asr_main_sha256") == asr_main_sha,
        "contrasts_present": all(f"{a}-{b}" in contrasts.get(c, {}) for c in e01.CONDITIONS for a, b in e01a1.CONTRASTS),
    }
    if not all(checks.values()):
        raise SystemExit(f"el run no es el mismo que evaluó E01: {checks}")
    return {"summary": summary, "contrasts": contrasts, "masks_sha256": masks_sha, "asr_main_sha256": asr_main_sha, "checks": checks, "main_summary_sha256": p1.sha256_file(main_eval / "summary.json"), "main_contrasts_sha256": p1.sha256_file(main_eval / "contrasts.json")}


def _receiver_identity(report_path: Path) -> dict[str, Any] | None:
    if not report_path.is_file():
        return None
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    model = rep.get("model", {})
    env = rep.get("environment", {})
    return {
        "status": rep.get("status"),
        "revision": model.get("revision"),
        "revision_as_pinned": model.get("revision") == e01a1.RECEIVER["revision"] and bool(model.get("snapshot", {}).get("ok")),
        "files_sha256": {k: v.get("sha256") for k, v in model.get("snapshot", {}).get("files", {}).items()},
        "modules": {k: v.get("version") for k, v in env.get("modules", {}).items()},
        "runtime": env.get("runtime"),
        "timing": rep.get("timing"),
        "counts": rep.get("counts"),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    run = Path(args.run_dir).resolve()
    main_eval = Path(args.main_eval_dir) if args.main_eval_dir else run / "eval"
    out = Path(args.out_dir) if args.out_dir else run / e01a1.EVAL_SUBDIR
    amendment, amendment_sha, _, protocol_sha = verify_frozen(Path(args.amendment), Path(args.protocol))
    same = verify_same_run(run, main_eval, protocol_sha)
    main_summary, main_contrasts = same["summary"], same["contrasts"]
    whisper_invalid = set(main_summary.get("invalid_arms", []))

    asr_dir = run / e01a1.ASR_SUBDIR
    manifest = {r["sample_id"]: r for r in p1.read_jsonl(run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"}
    samples = sorted(manifest)
    expected = e01a1.expected_job_ids(samples)
    asr = {r["job_id"]: r for r in p1.read_jsonl(asr_dir / "main.jsonl") if r.get("text") is not None}
    spot: dict[str, dict[int, str]] = defaultdict(dict)
    if (asr_dir / "spot3.jsonl").is_file():
        for r in p1.read_jsonl(asr_dir / "spot3.jsonl"):
            if r.get("text") is not None:
                spot[r["job_id"]][int(r["rep"])] = p1.normalize_text(r["text"])
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- filas
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for sample in samples:
        m = manifest[sample]
        ref = m["reference_text_normalized"]
        keys = [(f"{sample}__clean__{arm}", "clean", None, arm) for arm in e01a1.CLEAN_ARMS]
        keys += [(f"{sample}__{e01.job_tag(c, sd)}__{e01.ARMS[arm][1]}", c, sd, arm) for c in e01.CONDITIONS for sd in e01.MASK_SEEDS for arm in e01a1.LOSSY_ARMS]
        for job, cond, seed, arm in keys:
            r = asr.get(job)
            if r is None:
                missing.append(job)
                continue
            wc = p1.wer_cer(ref, r["text"])
            rows.append({"sample_id": sample, "gender": m.get("gender"), "condition": cond, "seed": seed, "arm": arm, "duration_seconds": m["duration_seconds"], "text": p1.normalize_text(r["text"]), "wer": wc["wer"], "cer": wc["cer"], "word_errors": wc["word_errors"], "reference_words": wc["reference_words"], "hypothesis_words": wc["hypothesis_words"], "empty_hypothesis": wc["empty_hypothesis"]})
    _csv(out / "rows.csv", rows)
    unexpected = sorted(set(asr) - expected)

    # ---------------- puertas
    spot_ids = e01a1.spot_job_ids(expected)
    determinism = e01a1.determinism_check(spot, {j: p1.normalize_text(r["text"]) for j, r in asr.items()}, spot_ids)
    fitness = e01a1.fitness_gate([r["wer"] for r in rows if r["condition"] == "clean" and r["arm"] == "original"], n_expected=len(samples))
    gates = {
        "same_run_as_main_e01": True,
        "asr_coverage_complete": not missing,
        "asr_determinism_spot": determinism["passed"],
        "receiver_fitness_original_wer": fitness["passed"],
    }
    invalid = {e01a1.parse_job_id(j)[0] for j in missing}
    if not determinism["passed"]:
        invalid |= set(e01a1.CLEAN_ARMS) | set(e01a1.LOSSY_ARMS)

    # ---------------- agregados
    agg: dict[str, dict[str, Any]] = {}
    for cond in ("clean",) + e01.CONDITIONS:
        agg[cond] = {}
        for arm in e01a1.CLEAN_ARMS if cond == "clean" else e01a1.LOSSY_ARMS:
            rr = [r for r in rows if r["condition"] == cond and r["arm"] == arm]
            if not rr:
                continue
            e = {"n_rows": len(rr), "wer_mean": float(np.mean([r["wer"] for r in rr])), "cer_mean": float(np.mean([r["cer"] for r in rr])), "empty_hypothesis_rate": float(np.mean([bool(r["empty_hypothesis"]) for r in rr]))}
            if cond != "clean":
                e["wer_per_seed"] = {str(sd): float(np.mean([r["wer"] for r in rr if r["seed"] == sd])) for sd in e01.MASK_SEEDS if any(r["seed"] == sd for r in rr)}
            agg[cond][arm] = e
    _csv(out / "by_condition_arm.csv", [{"condition": c, "arm": a, **{k: v for k, v in e.items() if not isinstance(v, dict)}} for c, arms in agg.items() for a, e in arms.items()])

    # ---------------- contrastes y concordancia
    label = e01a1.RECEIVER["label"]
    contrasts: dict[str, dict[str, Any]] = {}
    for cond in e01.CONDITIONS:
        contrasts[cond] = {}
        for a, b in e01a1.CONTRASTS:
            key = f"{a}-{b}"
            ra = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == a}
            rb = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == b}
            _, diffs = e01.per_audio_differences(ra, rb)
            res: dict[str, Any] = e01.bootstrap_mean(diffs, n_boot=e01a1.N_BOOT, rng=e01a1.bootstrap_rng(cond, a, b)) if diffs.size else {"n_audio": 0, "diff_mean": None, "ci95": None, "p_two_sided": None, "excludes_zero": False}
            w = main_contrasts[cond][key]
            valid_receiver = a not in invalid and b not in invalid and diffs.size > 0
            valid_whisper = bool(w.get("valid")) and a not in whisper_invalid and b not in whisper_invalid
            res.update({
                "valid_receiver": valid_receiver,
                "valid_whisper": valid_whisper,
                "whisper": {k: w.get(k) for k in ("role", "n_audio", "diff_mean", "ci95", "p_two_sided", "excludes_zero", "valid")},
                "concordance": e01a1.classify_concordance(w["ci95"], res["ci95"] or [0.0, 0.0], valid=valid_receiver and valid_whisper, receiver_fit=fitness["passed"]),
            })
            contrasts[cond][key] = res
    p1.write_json(out / "contrasts.json", contrasts)
    counts = Counter(v["concordance"] for cs in contrasts.values() for v in cs.values())

    summary = {
        "kind": "e01a1-evaluation",
        "amendment_id": e01a1.AMENDMENT_ID,
        "parent_protocol_id": e01.PROTOCOL_ID,
        "created_utc": p1.utc_now_iso(),
        "receiver": {"repo_id": e01a1.RECEIVER["repo_id"], "revision": e01a1.RECEIVER["revision"], "label": label, "decoding": e01a1.RECEIVER["decoding"]["type"], "main_pass": _receiver_identity(asr_dir / "main.report.json"), "spot": _receiver_identity(asr_dir / "spot3.report.json")},
        "inputs": {
            "amendment_sha256": amendment_sha,
            "protocol_sha256": protocol_sha,
            "masks_sha256": same["masks_sha256"],
            "asr_main_whisper_sha256": same["asr_main_sha256"],
            "main_eval_summary_sha256": same["main_summary_sha256"],
            "main_eval_contrasts_sha256": same["main_contrasts_sha256"],
            "asr_receiver_main_sha256": p1.sha256_file(asr_dir / "main.jsonl"),
            "asr_receiver_spot_sha256": p1.sha256_file(asr_dir / "spot3.jsonl") if (asr_dir / "spot3.jsonl").is_file() else None,
            "code_sha256": amendment["code_sha256"],
        },
        "same_run_checks": same["checks"],
        "n_samples": len(samples),
        "by_gender": {g: sum(1 for s in samples if manifest[s].get("gender") == g) for g in ("female", "male")},
        "rows": len(rows),
        "n_expected": len(expected),
        "n_missing": len(missing),
        "missing": missing[:50],
        "n_unexpected": len(unexpected),
        "gates": gates,
        "fitness": fitness,
        "determinism": determinism,
        "invalid_arms_receiver": sorted(invalid),
        "invalid_arms_whisper": sorted(whisper_invalid),
        "aggregates": agg,
        "contrasts": contrasts,
        "concordance_counts": {k: counts.get(k, 0) for k in e01a1.CONCORDANCE_LABELS},
        "framing": "anexo secundario y descriptivo: segundo receptor de otra familia (codificador autosupervisado + CTC, sin modelo de lenguaje) como evaluador de sensibilidad; no cambia H1, Holm, veredicto, puertas ni brazos de E01, que se juzgan con Whisper; la WER absoluta no es comparable con la de Whisper y no se compara",
    }
    p1.write_json(out / "summary.json", summary)
    (out / "SUMMARY.md").write_text(render(summary), encoding="utf-8")
    print(json.dumps({"n_samples": len(samples), "rows": len(rows), "missing": len(missing), "gates": gates, "fitness_wer_original": fitness["wer_mean_original"], "invalid_receiver": sorted(invalid), "concordance": summary["concordance_counts"]}, ensure_ascii=False, indent=1))
    return 0 if gates["asr_coverage_complete"] and gates["asr_determinism_spot"] else 1


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _ci(ci: Any) -> str:
    return "—" if not ci else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _d(v: Any, fmt: str = "+.4f") -> str:
    return "—" if v is None else format(v, fmt)


def render(s: dict[str, Any]) -> str:
    label = s["receiver"]["label"]
    fit = s["fitness"]
    lines = [
        f"# E01 · Anexo 01 · Segundo receptor ASR ({s['amendment_id']})",
        "",
        f"Receptor `{s['receiver']['repo_id']}` @ `{s['receiver']['revision'][:12]}…` (CTC voraz, sin modelo de lenguaje) · anexo `{s['inputs']['amendment_sha256'][:12]}…` · protocolo `{s['inputs']['protocol_sha256'][:12]}…` · máscaras `{s['inputs']['masks_sha256'][:12]}…` · {s['n_samples']} audios ({s['by_gender']}) · filas {s['rows']} de {s['n_expected']} · faltantes {s['n_missing']}",
        "",
        "Evaluador de sensibilidad, secundario y descriptivo. H1, Holm, veredicto, puertas y brazos de E01 se juzgan con Whisper en `eval/`; aquí no hay Holm ni veredicto.",
        "",
        "## Puertas",
        "",
    ]
    lines += [f"- {k}: {'superada' if v else 'NO superada'}" for k, v in s["gates"].items()]
    lines += [
        f"- Aptitud: WER media del original limpio {_d(fit['wer_mean_original'], '.3f')} (umbral {fit['threshold']:.2f}; n {fit['n']} de {fit['n_expected']}): {'apto' if fit['passed'] else 'NO apto: agregados y contrastes solo descriptivos, sin clasificación de concordancia'}",
        f"- Determinismo: {s['determinism']['n_present']} de {s['determinism']['n_expected']} trabajos de la muestra con {s['determinism']['repetitions']} repeticiones; fallos {len(s['determinism']['failures'])}",
        f"- Brazos invalidados ({label}): {', '.join(s['invalid_arms_receiver']) or 'ninguno'} · en E01 (Whisper): {', '.join(s['invalid_arms_whisper']) or 'ninguno'}",
        "",
        f"## WER por condición y brazo ({label}; media sobre audios y semillas; no comparable en absoluto con Whisper)",
        "",
        "| Cond. | Brazo | WER | CER | WER por semilla | Hipótesis vacías |",
        "|---|---|---|---|---|---|",
    ]
    for c, arms in s["aggregates"].items():
        for a, e in arms.items():
            seeds = " / ".join(f"{v:.3f}" for v in e.get("wer_per_seed", {}).values()) or "—"
            lines.append(f"| {c} | {a} | {e['wer_mean']:.3f} | {e['cer_mean']:.3f} | {seeds} | {e['empty_hypothesis_rate']:.3f} |")
    lines += [
        "",
        "## Contrastes (a − b en WER; bootstrap por audio, 3 semillas promediadas) y concordancia con Whisper",
        "",
        f"| Cond. | Contraste | Δ {label} | IC 95 % | p | Δ Whisper | IC 95 % Whisper | Concordancia |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, cs in s["contrasts"].items():
        for k, v in cs.items():
            w = v["whisper"]
            lines.append(f"| {c} | {k} | {_d(v['diff_mean'])} | {_ci(v['ci95'])} | {_d(v['p_two_sided'], '.4f')} | {_d(w.get('diff_mean'))} | {_ci(w.get('ci95'))} | {v['concordance']} |")
    lines += ["", "Recuento: " + " · ".join(f"{k} {n}" for k, n in s["concordance_counts"].items()), ""]
    lines += [f"Lectura: {s['framing']}. «concordante»: ambos IC excluyen 0 con el mismo signo; «discordante»: con signo opuesto; «solo_…»: solo uno lo excluye; un IC que incluye 0 es inconcluso y no indica equivalencia."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
