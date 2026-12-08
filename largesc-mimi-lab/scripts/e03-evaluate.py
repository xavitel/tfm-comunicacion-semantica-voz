"""E03 · Evaluación local (una sola ejecución) según el protocolo congelado ``work/e03-prep/protocol.json``.

Antes de calcular nada, y sin escribir nada si falla:

1. el protocolo de E03 está congelado, coincide con su ``SHA256SUMS`` y su ``code.sha256``, y todo el código listado
   coincide con los hashes registrados;
2. los ficheros congelados de E01 y de su anexo no han cambiado (``work/e01-prep/code.sha256``,
   ``amendment-01/code.sha256`` y sus ``SHA256SUMS``);
3. los valores por audio de español que se leen de la evaluación de E01 coinciden con su sello: SHA-256 de
   ``eval/{rows.csv,summary.json,contrasts.json}`` y ``eval_w2v/…`` fijados en el protocolo de E03, cadena con el
   ``SHA256SUMS`` del run de E01 (manifiesto y ``asr/*main.jsonl``) y con los hashes que registran sus ``summary.json``.

Análisis A (réplica en inglés, estadística de E01 con las funciones de ``e01``): filas por audio y realización, puertas
de validez de E01 (G0, identidades de 2C, bytes y calendario R8/U8, cobertura, determinismo) más la del idioma de
Whisper, agregados, contrastes por audio promediando semillas con bootstrap de 2000 réplicas, H1-en con Holm sobre iid10
y ge10. Segundo receptor inglés como en el anexo 01 de E01 (cobertura, determinismo, aptitud, concordancia).

Paso condicional (capas en limpio en español): filas de K2 y K4 limpios de E01 transcritos en el run de E03, solo si el
paso fue elegible y su cobertura y determinismo se cumplen.

Análisis B (contraste entre lenguas): por frase emparejada (``sentence_id`` en E01 y en E03), el mismo contraste dentro
de cada audio en cada lengua, promediando sus semillas, y la diferencia español − inglés; bootstrap por frase, p
bilateral y Holm sobre la familia primaria de cinco (Whisper, WER); secundarios, CER y segundo receptor, descriptivos.

Salidas en ``--out-dir`` (por defecto ``<run>/eval``): ``SUMMARY.md``, ``summary.json``, ``contrasts.json``,
``rows.csv``, ``by_condition_arm.csv`` (A, Whisper); ``w2v_rows.csv``, ``w2v_by_condition_arm.csv``,
``w2v_contrasts.json`` (A, segundo receptor); ``es_clean_rows.csv``; ``lang_contrasts.json`` y ``lang_by_sentence.csv``
(B). Se niega si ya existe ``summary.json`` en ``--out-dir``.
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

from largesc_mimi_lab import e01, e03, e03a1  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402
from largesc_mimi_lab import phase2b as pb  # noqa: E402
from largesc_mimi_lab import phase2c as pc  # noqa: E402

csv.field_size_limit(1 << 30)
WIRE = pb.WIRE_OVERHEAD["ipv4_udp_rtp"]
LOSSY_ARMS = ("F8", "K2", "K4", "O6")
PROTECT_ARMS = ("R8", "U8")
DEFAULT_E01_RUN = ROOT / "work" / "e01-results" / e03.E01_RUN_ID / "run"
E01_FROZEN = (("work/e01-prep/code.sha256", None), ("work/e01-prep/SHA256SUMS", "work/e01-prep"), ("work/e01-prep/amendment-01/code.sha256", None), ("work/e01-prep/amendment-01/SHA256SUMS", "work/e01-prep/amendment-01"))
E01_EVAL_FILES = ("eval/rows.csv", "eval/summary.json", "eval/contrasts.json", "eval_w2v/rows.csv", "eval_w2v/summary.json", "eval_w2v/contrasts.json")
E01_SEALED_FILES = ("corpus/corpus_manifest.jsonl", "asr/main.jsonl", "asr/w2v/main.jsonl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--e01-run", default=str(DEFAULT_E01_RUN), help="run de E01 local (con eval/ y eval_w2v/)")
    parser.add_argument("--out-dir", default=None, help="por defecto <run>/eval")
    return parser


# --------------------------------------------------------------------------- #
# Comprobaciones previas (bloqueantes)
# --------------------------------------------------------------------------- #
def _sums(path: Path) -> dict[str, str]:
    return e03.parse_sums(path.read_text(encoding="utf-8"))


def verify_frozen(protocol_path: Path, root: Path = ROOT) -> tuple[dict[str, Any], str]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not str(protocol.get("status", "")).startswith("FROZEN"):
        raise SystemExit("protocolo E03 no congelado")
    if protocol.get("protocol_id") != e03.PROTOCOL_ID:
        raise SystemExit("identificador de protocolo distinto del del código")
    sums = _sums(protocol_path.parent / "SHA256SUMS")
    sha = p1.sha256_file(protocol_path)
    if sums.get("protocol.json") != sha:
        raise SystemExit("protocol.json no coincide con SHA256SUMS")
    code_file = protocol_path.parent / "code.sha256"
    if sums.get("code.sha256") != p1.sha256_file(code_file) or _sums(code_file) != protocol["code_sha256"]:
        raise SystemExit("code.sha256 no coincide con SHA256SUMS o con protocol.json")
    for rel, expected in protocol["code_sha256"].items():
        if p1.sha256_file(root / rel) != expected:
            raise SystemExit(f"{rel} no coincide con el hash congelado en el protocolo")
    params = {
        "seeds": tuple(protocol["losses"]["seeds"]) == e03.MASK_SEEDS,
        "selection": protocol["selection"]["seed"] == e03.CORPUS_SEED,
        "bootstrap": protocol["analysis"]["bootstrap_seed"] == e03.BOOTSTRAP_SEED and protocol["analysis"]["n_boot"] == e03.N_BOOT,
        "receiver_2": protocol["receiver_2"]["repo_id"] == e03a1.RECEIVER["repo_id"] and protocol["receiver_2"]["revision"] == e03a1.RECEIVER["revision"],
        "primary_family": tuple(protocol["analysis_B"]["primary_family"]) == e03.LANG_PRIMARY_IDS,
    }
    if not all(params.values()):
        raise SystemExit(f"parámetros del protocolo distintos de los del código: {params}")
    return protocol, sha


def verify_e01_frozen(root: Path = ROOT) -> dict[str, Any]:
    """``sha256sum -c`` de los dos ``code.sha256`` y los dos ``SHA256SUMS`` congelados de E01 y su anexo."""
    result: dict[str, Any] = {}
    for listing, base in E01_FROZEN:
        entries = _sums(root / listing)
        base_dir = root / base if base else root
        bad = [rel for rel, sha in entries.items() if not (base_dir / rel).is_file() or p1.sha256_file(base_dir / rel) != sha]
        result[listing] = {"entries": len(entries), "failed": bad, "ok": bool(entries) and not bad}
    if not all(v["ok"] for v in result.values()):
        raise SystemExit(f"ficheros congelados de E01 modificados: { {k: v['failed'] for k, v in result.items() if not v['ok']} }")
    return result


def verify_e01_inputs(e01_run: Path, pins: dict[str, Any]) -> dict[str, Any]:
    """Sello de la evaluación de E01 (valores por audio de español) y cadena con el SHA256SUMS de su run."""
    checks: dict[str, bool] = {}
    sums_path = e01_run / "SHA256SUMS"
    checks["run_sha256sums"] = sums_path.is_file() and p1.sha256_file(sums_path) == pins["run_sha256sums"]
    sums = _sums(sums_path) if sums_path.is_file() else {}
    actual = {rel: (p1.sha256_file(e01_run / rel) if (e01_run / rel).is_file() else None) for rel in E01_SEALED_FILES + E01_EVAL_FILES}
    for rel in E01_SEALED_FILES:
        checks[rel] = actual[rel] is not None and actual[rel] == sums.get(rel) == pins["files"].get(rel)
    for rel in E01_EVAL_FILES:
        checks[rel] = actual[rel] is not None and actual[rel] == pins["files"].get(rel)
    if all(checks.values()):
        s = json.loads((e01_run / "eval" / "summary.json").read_text(encoding="utf-8"))
        w = json.loads((e01_run / "eval_w2v" / "summary.json").read_text(encoding="utf-8"))
        checks["eval_protocol"] = s.get("protocol_id") == e01.PROTOCOL_ID and s["inputs"].get("protocol_sha256") == e03.E01_PROTOCOL_SHA256 == pins["protocol_sha256"]
        checks["eval_asr_main"] = s["inputs"].get("asr_main_sha256") == sums.get("asr/main.jsonl")
        checks["eval_w2v_chain"] = w["inputs"].get("main_eval_summary_sha256") == actual["eval/summary.json"] and w["inputs"].get("main_eval_contrasts_sha256") == actual["eval/contrasts.json"] and w["inputs"].get("asr_receiver_main_sha256") == sums.get("asr/w2v/main.jsonl") and w["inputs"].get("amendment_sha256") == e03.E01_AMENDMENT_SHA256 == pins["amendment_sha256"]
    if not all(checks.values()):
        raise SystemExit(f"la evaluación de E01 no coincide con su sello: { {k: v for k, v in checks.items() if not v} }")
    return {"checks": checks, "sha256": actual}


# --------------------------------------------------------------------------- #
# Análisis A · Whisper (réplica de E01 con las semillas y brazos limpios de E03)
# --------------------------------------------------------------------------- #
def evaluate_whisper(run: Path, protocol_sha: str) -> dict[str, Any]:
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
    languages = {}
    for name in ("main", "spot3"):
        path = run / "asr" / f"{name}.report.json"
        rep = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        languages[name] = {"config_language": rep.get("config", {}).get("language"), "wrapper_language": rep.get("e03_wrapper", {}).get("language"), "kind": rep.get("kind")}

    def account_mimi(sample: str, arm: str, cond: str, seed: int) -> dict[str, Any]:
        scheme, final_k = e03.SCHEME_OF[arm]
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
        for arm in e03.CLEAN_ARMS:
            r = asr.get(f"{sample}__clean__{arm}")
            if r is None:
                missing.append(f"{sample}__clean__{arm}")
                continue
            wc = p1.wer_cer(ref, r["text"])
            rows.append({"sample_id": sample, "sentence_id": m.get("sentence_id"), "gender": m.get("gender"), "condition": "clean", "seed": None, "arm": arm, "duration_seconds": m["duration_seconds"], "text": p1.normalize_text(r["text"]), "wer": wc["wer"], "cer": wc["cer"]})
        for cond in e03.CONDITIONS:
            for seed in e03.MASK_SEEDS:
                tag = e03.job_tag(cond, seed)
                for arm, (_, suffix) in e03.ARMS.items():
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
                    rows.append({"sample_id": sample, "sentence_id": m.get("sentence_id"), "gender": m.get("gender"), "condition": cond, "seed": seed, "arm": arm, "duration_seconds": m["duration_seconds"], "text": p1.normalize_text(r["text"]), "wer": wc["wer"], "cer": wc["cer"], **acc, **extra})
    by = {(r["sample_id"], r["condition"], r["seed"], r["arm"]): r for r in rows}

    n = len(samples)
    ig = gen_diag.get("identity_gates", {})
    gates = {
        "lossy_G0": bool(gen_lossy.get("status") == "passed" and gen_lossy.get("gate_G0_all_passed")),
        "protect_diagnostic_identities": bool(gen_diag.get("status") == "passed" and ig.get("clean_protected_all_k8") and ig.get("clean_repeat_wav_equals_phase1_k8") == n and ig.get("f8_a0_wav_equals_2b_lite") == n * 36 and ig.get("f8_a0_kpf_equals_2b_rule") == n * 36),
        "protect_main_generation": gen_main.get("status") == "passed",
        "r8_u8_same_bytes_and_schedule": all(by[(s, c, sd, "R8")]["app_bytes_sent"] == by[(s, c, sd, "U8")]["app_bytes_sent"] and by[(s, c, sd, "R8")]["packets_sent"] == by[(s, c, sd, "U8")]["packets_sent"] and by[(s, c, sd, "R8")]["schedule"] == by[(s, c, sd, "U8")]["schedule"] for s in samples for c in e03.CONDITIONS for sd in e03.MASK_SEEDS if (s, c, sd, "R8") in by and (s, c, sd, "U8") in by),
        "asr_coverage_complete": not missing,
        "asr_determinism_spot": bool(spot) and all(len(t) == 3 and len(set(t)) == 1 and t[0] == p1.normalize_text(asr.get(j, {}).get("text") or "") for j, t in spot.items()),
        "asr_language_en": all(v["config_language"] == e03.LANGUAGE and v["wrapper_language"] == e03.LANGUAGE for v in languages.values()),
    }
    invalid: set[str] = set()
    if not gates["lossy_G0"]:
        invalid |= set(LOSSY_ARMS)
    if not gates["protect_diagnostic_identities"]:
        invalid |= {"T1P", "R8", "U8"}
    if not (gates["protect_main_generation"] and gates["r8_u8_same_bytes_and_schedule"]):
        invalid |= set(PROTECT_ARMS)
    if not gates["asr_determinism_spot"]:
        invalid |= set(e03.ARMS)
    if not gates["asr_language_en"]:
        invalid |= set(e03.ARMS) | set(e03.CLEAN_ARMS)
    suffix_to_arm = {suffix: arm for arm, (_, suffix) in e03.ARMS.items()}
    invalid |= {suffix_to_arm.get(mj.rsplit("__", 1)[-1], mj.rsplit("__", 1)[-1]) for mj in missing}

    agg: dict[str, dict[str, Any]] = {}
    for cond in ("clean",) + e03.CONDITIONS:
        agg[cond] = {}
        for arm in (e03.CLEAN_ARMS if cond == "clean" else e03.ARMS):
            rr = [r for r in rows if r["condition"] == cond and r["arm"] == arm]
            if not rr:
                continue
            e = {"n_rows": len(rr), "wer_mean": float(np.mean([r["wer"] for r in rr])), "cer_mean": float(np.mean([r["cer"] for r in rr]))}
            if cond != "clean":
                e["wer_per_seed"] = {str(sd): float(np.mean([r["wer"] for r in rr if r["seed"] == sd])) for sd in e03.MASK_SEEDS if any(r["seed"] == sd for r in rr)}
                dur = sum(r["duration_seconds"] for r in rr)
                e.update({"app_bytes_sent_mean": float(np.mean([r["app_bytes_sent"] for r in rr])), "wire_bytes_sent_mean": float(np.mean([r["wire_bytes_sent"] for r in rr])), "wire_bps_aggregate": sum(r["wire_bytes_sent"] for r in rr) * 8 / dur, "hole_slots_after_protection_mean": _mean([r.get("hole_slots_after_protection") for r in rr])})
            agg[cond][arm] = e

    def contrast(cond: str, a: str, b: str) -> dict[str, Any]:
        seeds = (None,) if cond == "clean" else e03.MASK_SEEDS
        ra = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == a}
        rb = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == b}
        _, diffs = e01.per_audio_differences(ra, rb, seeds)
        res: dict[str, Any] = e01.bootstrap_mean(diffs, n_boot=e03.N_BOOT, rng=e03.a_rng(cond, a, b)) if diffs.size else {"n_audio": 0, "diff_mean": None, "ci95": None, "p_two_sided": None, "excludes_zero": False}
        wa = [by[(s, cond, sd, a)].get("wire_bytes_sent") for s in samples for sd in seeds if (s, cond, sd, a) in by]
        wb = [by[(s, cond, sd, b)].get("wire_bytes_sent") for s in samples for sd in seeds if (s, cond, sd, b) in by]
        res["wire_bytes_ratio_a_over_b"] = float(sum(wa) / sum(wb)) if wa and wb and None not in wa and None not in wb else None
        res["valid"] = a not in invalid and b not in invalid and diffs.size > 0
        return res

    contrasts: dict[str, dict[str, Any]] = {}
    for cond in e03.CONDITIONS:
        contrasts[cond] = {}
        for a, b in dict.fromkeys([e03.PRIMARY_CONTRAST, *e03.SECONDARY_CONTRASTS, *e03.EXPLORATORY_CONTRASTS]):
            role = "primaria" if (a, b) == e03.PRIMARY_CONTRAST and cond in e03.PRIMARY_CONDITIONS else "exploratoria" if (a, b) in e03.EXPLORATORY_CONTRASTS else "secundaria"
            contrasts[cond][f"{a}-{b}"] = {"role": role, **contrast(cond, a, b)}
    contrasts["clean"] = {f"{a}-{b}": {"role": "descriptiva", **contrast("clean", a, b)} for a, b in e03.CLEAN_CONTRASTS}
    pa, pb_ = e03.PRIMARY_CONTRAST
    primary = {c: contrasts[c][f"{pa}-{pb_}"] for c in e03.PRIMARY_CONDITIONS}
    adjusted = e01.holm({c: v["p_two_sided"] for c, v in primary.items()})
    h1 = {c: {"WER_U8_minus_R8": v["diff_mean"], "ci95": v["ci95"], "p_two_sided": v["p_two_sided"], "p_holm": adjusted[c], "n_audio": v["n_audio"], "verdict": e01.h1_verdict(v["diff_mean"], adjusted[c]) if v["valid"] else "no válida (fallo técnico)"} for c, v in primary.items()}
    return {"manifest": manifest, "samples": samples, "rows": rows, "missing": missing, "gates": gates, "invalid": sorted(invalid), "aggregates": agg, "contrasts": contrasts, "H1": h1, "masks_sha256": masks_sha, "asr_main_sha256": p1.sha256_file(run / "asr" / "main.jsonl"), "languages": languages}


# --------------------------------------------------------------------------- #
# Análisis A · segundo receptor inglés (como el anexo 01 de E01)
# --------------------------------------------------------------------------- #
def evaluate_receiver2(run: Path, whisper: dict[str, Any]) -> dict[str, Any]:
    asr_dir = run / e03a1.ASR_SUBDIR
    if not (asr_dir / "main.jsonl").is_file():
        return {"available": False, "reason": f"falta {e03a1.ASR_SUBDIR}/main.jsonl"}
    manifest, samples = whisper["manifest"], whisper["samples"]
    expected = e03a1.expected_job_ids(samples)
    asr = {r["job_id"]: r for r in p1.read_jsonl(asr_dir / "main.jsonl") if r.get("text") is not None}
    spot: dict[str, dict[int, str]] = defaultdict(dict)
    if (asr_dir / "spot3.jsonl").is_file():
        for r in p1.read_jsonl(asr_dir / "spot3.jsonl"):
            if r.get("text") is not None:
                spot[r["job_id"]][int(r["rep"])] = p1.normalize_text(r["text"])
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for sample in samples:
        m = manifest[sample]
        keys = [(f"{sample}__clean__{arm}", "clean", None, arm) for arm in e03a1.CLEAN_ARMS]
        keys += [(f"{sample}__{e03.job_tag(c, sd)}__{e03.ARMS[arm][1]}", c, sd, arm) for c in e03.CONDITIONS for sd in e03.MASK_SEEDS for arm in e03a1.LOSSY_ARMS]
        for job, cond, seed, arm in keys:
            r = asr.get(job)
            if r is None:
                missing.append(job)
                continue
            wc = p1.wer_cer(m["reference_text_normalized"], r["text"])
            rows.append({"sample_id": sample, "sentence_id": m.get("sentence_id"), "gender": m.get("gender"), "condition": cond, "seed": seed, "arm": arm, "duration_seconds": m["duration_seconds"], "text": p1.normalize_text(r["text"]), "wer": wc["wer"], "cer": wc["cer"], "word_errors": wc["word_errors"], "reference_words": wc["reference_words"], "hypothesis_words": wc["hypothesis_words"], "empty_hypothesis": wc["empty_hypothesis"]})
    spot_ids = e03a1.spot_job_ids(expected)
    determinism = e03a1.determinism_check(spot, {j: p1.normalize_text(r["text"]) for j, r in asr.items()}, spot_ids)
    fitness = e03a1.fitness_gate([r["wer"] for r in rows if r["condition"] == "clean" and r["arm"] == "original"], n_expected=len(samples))
    report = json.loads((asr_dir / "main.report.json").read_text(encoding="utf-8")) if (asr_dir / "main.report.json").is_file() else {}
    model = report.get("model", {})
    identity_ok = model.get("revision") == e03a1.RECEIVER["revision"] and bool(model.get("snapshot", {}).get("ok"))
    gates = {"asr_coverage_complete": not missing, "asr_determinism_spot": determinism["passed"], "receiver_identity": identity_ok, "receiver_fitness_original_wer": fitness["passed"]}
    invalid = {e03a1.parse_job_id(j)[0] for j in missing}
    if not determinism["passed"] or not identity_ok:
        invalid |= set(e03a1.CLEAN_ARMS) | set(e03a1.LOSSY_ARMS)
    agg: dict[str, dict[str, Any]] = {}
    for cond in ("clean",) + e03.CONDITIONS:
        agg[cond] = {}
        for arm in e03a1.CLEAN_ARMS if cond == "clean" else e03a1.LOSSY_ARMS:
            rr = [r for r in rows if r["condition"] == cond and r["arm"] == arm]
            if rr:
                agg[cond][arm] = {"n_rows": len(rr), "wer_mean": float(np.mean([r["wer"] for r in rr])), "cer_mean": float(np.mean([r["cer"] for r in rr])), "empty_hypothesis_rate": float(np.mean([bool(r["empty_hypothesis"]) for r in rr]))}
    whisper_invalid = set(whisper["invalid"])
    contrasts: dict[str, dict[str, Any]] = {}
    for cond in e03.CONDITIONS:
        contrasts[cond] = {}
        for a, b in e03a1.CONTRASTS:
            ra = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == a}
            rb = {(r["sample_id"], r["seed"]): r["wer"] for r in rows if r["condition"] == cond and r["arm"] == b}
            _, diffs = e01.per_audio_differences(ra, rb, e03.MASK_SEEDS)
            res: dict[str, Any] = e01.bootstrap_mean(diffs, n_boot=e03.N_BOOT, rng=e03a1.bootstrap_rng(cond, a, b)) if diffs.size else {"n_audio": 0, "diff_mean": None, "ci95": None, "p_two_sided": None, "excludes_zero": False}
            w = whisper["contrasts"][cond][f"{a}-{b}"]
            valid_receiver = a not in invalid and b not in invalid and diffs.size > 0
            valid_whisper = bool(w.get("valid")) and a not in whisper_invalid and b not in whisper_invalid
            res.update({"valid_receiver": valid_receiver, "valid_whisper": valid_whisper, "whisper": {k: w.get(k) for k in ("role", "n_audio", "diff_mean", "ci95", "p_two_sided", "excludes_zero", "valid")}, "concordance": e03a1.classify_concordance(w["ci95"] or [0.0, 0.0], res["ci95"] or [0.0, 0.0], valid=valid_receiver and valid_whisper, receiver_fit=fitness["passed"])})
            contrasts[cond][f"{a}-{b}"] = res
    counts = Counter(v["concordance"] for cs in contrasts.values() for v in cs.values())
    return {"available": True, "rows": rows, "missing": missing, "n_expected": len(expected), "gates": gates, "fitness": fitness, "determinism": determinism, "invalid": sorted(invalid), "aggregates": agg, "contrasts": contrasts, "concordance_counts": {k: counts.get(k, 0) for k in e03a1.CONCORDANCE_LABELS}, "asr_main_sha256": p1.sha256_file(asr_dir / "main.jsonl"), "identity": {"revision": model.get("revision"), "snapshot_ok": model.get("snapshot", {}).get("ok"), "kind": report.get("kind")}}


# --------------------------------------------------------------------------- #
# Paso condicional · capas en limpio en español (WAV de E01 transcritos en el run de E03)
# --------------------------------------------------------------------------- #
def evaluate_es_clean(run: Path, e01_run: Path, e01_manifest: dict[str, dict[str, Any]]) -> dict[str, Any]:
    d = run / "asr" / "es_clean"
    elig_path = d / "eligibility.json"
    if not elig_path.is_file():
        return {"available": False, "reason": "paso no ejecutado (falta asr/es_clean/eligibility.json)"}
    elig = json.loads(elig_path.read_text(encoding="utf-8"))
    if not elig.get("eligible"):
        return {"available": False, "reason": f"paso saltado: {elig.get('reason')}", "eligibility": {k: v for k, v in elig.items() if k != "wav_sha256"}}
    samples = sorted(e01_manifest)
    sums = _sums(e01_run / "SHA256SUMS")
    seal_ok = elig.get("wav_sha256") == {rel: sums.get(rel) for rel in e03.es_clean_expected(samples)}
    expected = {f"{s}__clean__{arm}" for s in samples for arm in e03.ES_CLEAN_ARMS}
    asr = {r["job_id"]: r for r in p1.read_jsonl(d / "main.jsonl") if r.get("text") is not None} if (d / "main.jsonl").is_file() else {}
    spot: dict[str, dict[int, str]] = defaultdict(dict)
    if (d / "spot3.jsonl").is_file():
        for r in p1.read_jsonl(d / "spot3.jsonl"):
            if r.get("text") is not None:
                spot[r["job_id"]][int(r["rep"])] = p1.normalize_text(r["text"])
    langs = []
    for name in ("main", "spot3"):
        rp = d / f"{name}.report.json"
        rep = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
        langs.append(rep.get("config", {}).get("language") == e03.ES_CLEAN_LANGUAGE and rep.get("e03_wrapper", {}).get("language") == e03.ES_CLEAN_LANGUAGE)
    rows, missing = [], []
    for s in samples:
        for arm in e03.ES_CLEAN_ARMS:
            r = asr.get(f"{s}__clean__{arm}")
            if r is None:
                missing.append(f"{s}__clean__{arm}")
                continue
            wc = p1.wer_cer(e01_manifest[s]["reference_text_normalized"], r["text"])
            rows.append({"sample_id": s, "sentence_id": e01_manifest[s].get("sentence_id"), "condition": "clean", "seed": None, "arm": arm, "text": p1.normalize_text(r["text"]), "wer": wc["wer"], "cer": wc["cer"]})
    determinism = e03a1.determinism_check(spot, {j: p1.normalize_text(r["text"]) for j, r in asr.items()}, e03.spot_job_ids(expected, n=e03.ES_CLEAN_SPOT_N, label=e03.ES_CLEAN_SPOT_LABEL))
    gates = {"eligible_and_sealed": seal_ok, "asr_coverage_complete": not missing, "asr_determinism_spot": determinism["passed"], "asr_language_es": all(langs)}
    return {"available": all(gates.values()), "reason": None if all(gates.values()) else f"puertas no superadas: {[k for k, v in gates.items() if not v]}", "gates": gates, "rows": rows, "n_missing": len(missing), "determinism": determinism}


# --------------------------------------------------------------------------- #
# Análisis B · contraste entre lenguas
# --------------------------------------------------------------------------- #
def _read_rows_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [{"sample_id": r["sample_id"], "condition": r["condition"], "seed": int(float(r["seed"])) if r.get("seed") not in (None, "") else None, "arm": r["arm"], "wer": float(r["wer"]), "cer": float(r["cer"])} for r in csv.DictReader(handle)]


def _values(rows: list[dict[str, Any]], metric: str) -> dict[tuple[str, str, int | None, str], float]:
    return {(r["sample_id"], r["condition"], r["seed"], r["arm"]): float(r[metric]) for r in rows}


def evaluate_lang(whisper: dict[str, Any], receiver2: dict[str, Any], es_clean: dict[str, Any], e01_run: Path, e01_manifest: dict[str, dict[str, Any]]) -> dict[str, Any]:
    es_summary = json.loads((e01_run / "eval" / "summary.json").read_text(encoding="utf-8"))
    es_w2v_summary = json.loads((e01_run / "eval_w2v" / "summary.json").read_text(encoding="utf-8"))
    es_rows = {"whisper": _read_rows_csv(e01_run / "eval" / "rows.csv"), "w2v": _read_rows_csv(e01_run / "eval_w2v" / "rows.csv")}
    if es_clean.get("available"):
        es_rows["whisper"] = es_rows["whisper"] + [{k: r[k] for k in ("sample_id", "condition", "seed", "arm", "wer", "cer")} for r in es_clean["rows"]]
    en_rows = {"whisper": whisper["rows"], "w2v": receiver2.get("rows", []) if receiver2.get("available") else []}
    es_sentence = {s: int(r["sentence_id"]) for s, r in e01_manifest.items()}
    en_sentence = {s: int(r["sentence_id"]) for s, r in whisper["manifest"].items()}
    invalid = {"whisper": (set(es_summary.get("invalid_arms", [])), set(whisper["invalid"])), "w2v": (set(es_w2v_summary.get("invalid_arms_receiver", [])), set(receiver2.get("invalid", [])))}
    fit = {"es": bool(es_w2v_summary.get("fitness", {}).get("passed")), "en": bool(receiver2.get("fitness", {}).get("passed"))}
    pairing = e03.shared_sentences(en_sentence.values(), es_sentence.values())
    results: dict[str, dict[str, Any]] = {"whisper": {}, "w2v": {}}
    by_sentence: list[dict[str, Any]] = []
    for receiver in ("whisper", "w2v"):
        if receiver == "w2v" and not receiver2.get("available"):
            continue
        vals = {m: (_values(es_rows[receiver], m), _values(en_rows[receiver], m)) for m in e03.LANG_METRICS}
        for c in e03.LANG_CONTRASTS:
            arms = e03.contrast_arms(c)
            entry: dict[str, Any] = {"role": c["role"], "family": c["family"], "a": list(c["a"]), "b": list(c["b"])}
            if receiver == "w2v" and not arms <= e03.RECEIVER2_ARMS:
                continue
            if c["family"] == "layers" and not es_clean.get("available"):
                results[receiver][c["id"]] = {**entry, "status": "omitida", "reason": es_clean.get("reason")}
                continue
            inv_es, inv_en = invalid[receiver]
            for metric in e03.LANG_METRICS:
                es_vals, en_vals = vals[metric]
                d_es = e03.within_audio_contrast(es_vals, tuple(c["a"]), tuple(c["b"]), e03.E01_MASK_SEEDS)
                d_en = e03.within_audio_contrast(en_vals, tuple(c["a"]), tuple(c["b"]), e03.MASK_SEEDS)
                shared, diffs, info = e03.pair_by_sentence(d_es, d_en, es_sentence, en_sentence)
                res = e03.bootstrap_lang(diffs, e03.lang_rng(receiver, c["id"]))
                res.update(info)
                res["valid"] = not (arms & inv_es) and not (arms & inv_en) and diffs.size > 0
                entry[metric] = res
                es_by = {es_sentence[s]: v for s, v in d_es.items()}
                en_by = {en_sentence[s]: v for s, v in d_en.items()}
                by_sentence += [{"receiver": receiver, "metric": metric, "contrast": c["id"], "sentence_id": k, "within_es": es_by[k], "within_en": en_by[k], "es_minus_en": es_by[k] - en_by[k]} for k in shared]
            entry["status"] = "calculada"
            results[receiver][c["id"]] = entry
    prim = {cid: results["whisper"][cid]["wer"] for cid in e03.LANG_PRIMARY_IDS}
    adjusted = e01.holm({cid: (v["p_two_sided"] if v["p_two_sided"] is not None else 1.0) for cid, v in prim.items()})
    primary = {}
    for cid, v in prim.items():
        results["whisper"][cid]["wer"]["p_holm"] = adjusted[cid]
        primary[cid] = {"es_minus_en": v["diff_mean"], "ci95": v["ci95"], "p_two_sided": v["p_two_sided"], "p_holm": adjusted[cid], "n_sentences": v["n_sentences"], "mean_within_es": v["mean_es"], "mean_within_en": v["mean_en"], "verdict": e03.lang_verdict(adjusted[cid], v["valid"])}
    for cid, entry in results["w2v"].items():
        w = results["whisper"].get(cid, {})
        if entry.get("status") == "calculada" and w.get("status") == "calculada":
            for metric in e03.LANG_METRICS:
                entry[metric]["concordance_with_whisper"] = e03a1.classify_concordance(w[metric]["ci95"] or [0.0, 0.0], entry[metric]["ci95"] or [0.0, 0.0], valid=bool(w[metric]["valid"] and entry[metric]["valid"]), receiver_fit=fit["es"] and fit["en"])
    return {"pairing": {k: v for k, v in pairing.items() if not isinstance(v, list)}, "only_en_sentences": pairing["only_this"], "only_es_sentences": pairing["only_other"], "primary": primary, "contrasts": results, "receiver2_fit": fit, "invalid_arms": {r: {"es": sorted(a), "en": sorted(b)} for r, (a, b) in invalid.items()}, "by_sentence": by_sentence}


# --------------------------------------------------------------------------- #
# Principal
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    run = Path(args.run_dir).resolve()
    out = Path(args.out_dir) if args.out_dir else run / "eval"
    e01_run = Path(args.e01_run).resolve()
    if (out / "summary.json").exists():
        raise SystemExit(f"{out / 'summary.json'} ya existe: la evaluación se ejecuta una sola vez")
    protocol, protocol_sha = verify_frozen(Path(args.protocol))
    e01_frozen = verify_e01_frozen()
    e01_inputs = verify_e01_inputs(e01_run, protocol["e01_inputs"])
    e01_manifest = {r["sample_id"]: r for r in p1.read_jsonl(e01_run / "corpus" / "corpus_manifest.jsonl") if r["role"] == "eval"}

    whisper = evaluate_whisper(run, protocol_sha)
    receiver2 = evaluate_receiver2(run, whisper)
    es_clean = evaluate_es_clean(run, e01_run, e01_manifest)
    lang = evaluate_lang(whisper, receiver2, es_clean, e01_run, e01_manifest)

    out.mkdir(parents=True, exist_ok=True)
    _csv(out / "rows.csv", whisper["rows"])
    _csv(out / "by_condition_arm.csv", [{"condition": c, "arm": a, **{k: v for k, v in e.items() if not isinstance(v, dict)}} for c, arms in whisper["aggregates"].items() for a, e in arms.items()])
    p1.write_json(out / "contrasts.json", whisper["contrasts"])
    if receiver2.get("available"):
        _csv(out / "w2v_rows.csv", receiver2["rows"])
        _csv(out / "w2v_by_condition_arm.csv", [{"condition": c, "arm": a, **e} for c, arms in receiver2["aggregates"].items() for a, e in arms.items()])
        p1.write_json(out / "w2v_contrasts.json", receiver2["contrasts"])
    if es_clean.get("rows"):
        _csv(out / "es_clean_rows.csv", es_clean["rows"])
    p1.write_json(out / "lang_contrasts.json", lang["contrasts"])
    _csv(out / "lang_by_sentence.csv", lang["by_sentence"])

    manifest, samples = whisper["manifest"], whisper["samples"]
    summary = {
        "kind": "e03-evaluation",
        "protocol_id": e03.PROTOCOL_ID,
        "created_utc": p1.utc_now_iso(),
        "inputs": {"protocol_sha256": protocol_sha, "masks_sha256": whisper["masks_sha256"], "asr_main_sha256": whisper["asr_main_sha256"], "asr_w2v_main_sha256": receiver2.get("asr_main_sha256"), "code_sha256": protocol["code_sha256"], "e01_inputs_sha256": e01_inputs["sha256"]},
        "e01_frozen_files": e01_frozen,
        "e01_inputs_checks": e01_inputs["checks"],
        "n_samples": len(samples),
        "by_gender": {g: sum(1 for s in samples if manifest[s].get("gender") == g) for g in ("female", "male")},
        "rows": len(whisper["rows"]),
        "n_missing": len(whisper["missing"]),
        "missing": whisper["missing"][:50],
        "validity_gates": whisper["gates"],
        "asr_languages": whisper["languages"],
        "invalid_arms": whisper["invalid"],
        "H1_en": whisper["H1"],
        "aggregates": whisper["aggregates"],
        "contrasts": whisper["contrasts"],
        "receiver_2": {k: v for k, v in receiver2.items() if k not in ("rows",)},
        "es_clean": {k: v for k, v in es_clean.items() if k not in ("rows",)},
        "lang": {k: v for k, v in lang.items() if k not in ("by_sentence",)},
        "framing": "E03, control de lengua: réplica de E01 sobre FLEURS en_us test y contraste entre lenguas emparejado por frase; diseñado después de conocer los resultados de E01 (solo los datos de inglés son nuevos); se comparan diferencias dentro de cada lengua, no la WER absoluta; hablantes distintos en cada lengua; unidad de análisis el audio en A y la frase en B",
    }
    p1.write_json(out / "summary.json", summary)
    (out / "SUMMARY.md").write_text(render(summary), encoding="utf-8")
    print(json.dumps({"n_samples": len(samples), "rows": len(whisper["rows"]), "missing": len(whisper["missing"]), "gates": whisper["gates"], "invalid": whisper["invalid"], "receiver_2_gates": receiver2.get("gates"), "es_clean": es_clean.get("available"), "pairing": lang["pairing"]}, ensure_ascii=False, indent=1))
    return 0 if not whisper["missing"] and all(whisper["gates"].values()) else 1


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


def _ci(ci: Any) -> str:
    return "—" if not ci else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _d(v: Any, fmt: str = "+.4f") -> str:
    return "—" if v is None else format(v, fmt)


def render(s: dict[str, Any]) -> str:
    lines = [f"# E03 · FLEURS en_us test, control de lengua ({s['protocol_id']})", "", f"Protocolo `{s['inputs']['protocol_sha256'][:12]}…` · máscaras `{s['inputs']['masks_sha256'][:12]}…` · {s['n_samples']} audios ({s['by_gender']}) · filas {s['rows']} · faltantes {s['n_missing']}", "", "## Puertas de validez (Whisper, run inglés)", ""]
    lines += [f"- {k}: {'superada' if v else 'NO superada'}" for k, v in s["validity_gates"].items()]
    lines += [f"- Ficheros congelados de E01 y del anexo sin cambios: {'sí' if all(v['ok'] for v in s['e01_frozen_files'].values()) else 'NO'}; evaluación de E01 conforme a su sello: sí", f"- Brazos invalidados: {', '.join(s['invalid_arms']) or 'ninguno'}", "", "## A · H1-en · WER(U8) − WER(R8), Holm sobre iid10 y ge10", "", "| Cond. | Δ media | IC 95 % | p bootstrap | p Holm | n | Veredicto |", "|---|---|---|---|---|---|---|"]
    for c, v in s["H1_en"].items():
        lines.append(f"| {c} | {_d(v['WER_U8_minus_R8'])} | {_ci(v['ci95'])} | {_d(v['p_two_sided'], '.4f')} | {v['p_holm']:.4f} | {v['n_audio']} | {v['verdict']} |")
    lines += ["", "## A · WER por condición y brazo (media sobre audios y semillas)", "", "| Cond. | Brazo | WER | CER | WER por semilla | Bytes app / red por audio | bit/s red agregado | Huecos tras protección |", "|---|---|---|---|---|---|---|---|"]
    for c, arms in s["aggregates"].items():
        for a, e in arms.items():
            seeds = " / ".join(f"{v:.3f}" for v in e.get("wer_per_seed", {}).values()) or "—"
            lines.append(f"| {c} | {a} | {e['wer_mean']:.3f} | {e['cer_mean']:.3f} | {seeds} | {_f(e.get('app_bytes_sent_mean'), 0)} / {_f(e.get('wire_bytes_sent_mean'), 0)} | {_f(e.get('wire_bps_aggregate'), 0)} | {_f(e.get('hole_slots_after_protection_mean'), 2)} |")
    lines += ["", "## A · Contrastes (a − b en WER; bootstrap por audio, 3 semillas promediadas)", "", "| Cond. | Contraste | Papel | Δ media | IC 95 % | p | bytes red a/b | válido |", "|---|---|---|---|---|---|---|---|"]
    for c, cs in s["contrasts"].items():
        for k, v in cs.items():
            lines.append(f"| {c} | {k} | {v['role']} | {_d(v['diff_mean'])} | {_ci(v['ci95'])} | {_d(v['p_two_sided'], '.4f')} | {_f(v['wire_bytes_ratio_a_over_b'], 2)} | {'sí' if v['valid'] else 'no'} |")
    r2 = s["receiver_2"]
    lines += ["", "## A · Segundo receptor inglés (descriptivo, sin Holm)", ""]
    if not r2.get("available"):
        lines.append(f"No disponible: {r2.get('reason')}.")
    else:
        fit = r2["fitness"]
        lines += [f"- {k}: {'superada' if v else 'NO superada'}" for k, v in r2["gates"].items()]
        lines += [f"- Aptitud: WER media del original limpio {_d(fit['wer_mean_original'], '.3f')} (umbral {fit['threshold']:.2f}; n {fit['n']} de {fit['n_expected']}): {'apto' if fit['passed'] else 'NO apto: contrastes solo descriptivos, sin clasificación de concordancia'}", f"- Brazos invalidados: {', '.join(r2['invalid']) or 'ninguno'}", "", "| Cond. | Contraste | Δ w2v | IC 95 % | Δ Whisper | IC 95 % Whisper | Concordancia |", "|---|---|---|---|---|---|---|"]
        for c, cs in r2["contrasts"].items():
            for k, v in cs.items():
                lines.append(f"| {c} | {k} | {_d(v['diff_mean'])} | {_ci(v['ci95'])} | {_d(v['whisper'].get('diff_mean'))} | {_ci(v['whisper'].get('ci95'))} | {v['concordance']} |")
        lines += ["", "Recuento: " + " · ".join(f"{k} {n}" for k, n in r2["concordance_counts"].items())]
    es = s["es_clean"]
    lines += ["", "## Capas en limpio en español (paso condicional)", "", f"{'Disponible' if es.get('available') else 'No disponible'}{'' if es.get('available') else ': ' + str(es.get('reason'))}."]
    lang = s["lang"]
    pr = lang["pairing"]
    lines += ["", "## B · Contraste entre lenguas (español − inglés del contraste dentro del audio; bootstrap por frase)", "", f"Frases: {pr['n_other']} en E01, {pr['n_this']} en E03, {pr['n_shared']} emparejadas ({pr['n_only_other']} solo en español, {pr['n_only_this']} solo en inglés).", "", "### Familia primaria (Whisper, WER; Holm sobre cinco)", "", "| Contraste | Δ es − en | IC 95 % | p | p Holm | n frases | dentro es | dentro en | Veredicto |", "|---|---|---|---|---|---|---|---|---|"]
    for cid, v in lang["primary"].items():
        lines.append(f"| {cid} | {_d(v['es_minus_en'])} | {_ci(v['ci95'])} | {_d(v['p_two_sided'], '.4f')} | {v['p_holm']:.4f} | {v['n_sentences']} | {_d(v['mean_within_es'])} | {_d(v['mean_within_en'])} | {v['verdict']} |")
    for receiver in ("whisper", "w2v"):
        cs = lang["contrasts"].get(receiver, {})
        if not cs:
            continue
        lines += ["", f"### Todos los contrastes · {receiver} (descriptivos salvo la familia primaria)", "", "| Contraste | Papel | Δ WER es − en | IC 95 % | Δ CER es − en | IC 95 % | n | válido | Concordancia WER/CER |", "|---|---|---|---|---|---|---|---|---|"]
        for cid, v in cs.items():
            if v.get("status") != "calculada":
                lines.append(f"| {cid} | {v['role']} | omitida: {v.get('reason')} | | | | | | |")
                continue
            w, c = v["wer"], v["cer"]
            conc = f"{w.get('concordance_with_whisper', '—')} / {c.get('concordance_with_whisper', '—')}" if receiver == "w2v" else "—"
            lines.append(f"| {cid} | {v['role']} | {_d(w['diff_mean'])} | {_ci(w['ci95'])} | {_d(c['diff_mean'])} | {_ci(c['ci95'])} | {w['n_sentences']} | {'sí' if w['valid'] and c['valid'] else 'no'} | {conc} |")
    lines += ["", f"Lectura: {s['framing']}. Un IC que incluye cero es inconcluso y no indica igualdad ni equivalencia (no hay margen fijado); la comparación con Opus es un control, no una prueba de no inferioridad."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
