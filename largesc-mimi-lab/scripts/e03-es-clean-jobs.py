"""E03 · Paso condicional: trabajos Whisper (``language="es"``) para K2 y K4 en canal limpio del run de E01.

Solo lectura sobre el run de E01. Comprueba que su ``SHA256SUMS`` es el sellado (hash fijado en el protocolo de E03) y
que su ``corpus/corpus_manifest.jsonl`` coincide con él y con el protocolo; después, que **todos** los WAV
``variants/<sample>/mimi_k2.wav`` y ``mimi_k4.wav`` de los audios de E01 siguen en el disco y tienen el SHA-256 de ese
sello. Si se cumple, escribe en el run de E03 ``asr/es_clean/jobs_main.jsonl`` (rutas absolutas a los WAV de E01, que no
se copian ni se modifican) y ``jobs_spot.jsonl`` (8 trabajos para 3 repeticiones). Si no, no escribe trabajos y deja
registrado el motivo: el paso se salta y la comparación de capas en limpio entre lenguas se omite.

Siempre escribe ``asr/es_clean/eligibility.json`` y sale con 0 (elegible) o 2 (paso saltado); 1 solo ante un fallo del
propio script. No imprime transcripciones ni WER.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e03  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

OUT_SUBDIR = "asr/es_clean"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="run de E03 (salidas)")
    parser.add_argument("--e01-run", required=True, help="run de E01 en la VM (solo lectura)")
    parser.add_argument("--protocol", required=True, help="work/e03-prep/protocol.json")
    args = parser.parse_args(argv)
    run, e01_run = Path(args.run_dir).resolve(), Path(args.e01_run).resolve()
    if e01_run == run or e01_run in run.parents or run in e01_run.parents:
        raise SystemExit("el run de E03 no puede estar dentro del de E01 ni al revés")
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    pins = protocol["e01_inputs"]
    out = run / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {"kind": "e03-es-clean-eligibility", "protocol_id": e03.PROTOCOL_ID, "created_utc": p1.utc_now_iso(), "e01_run": str(e01_run), "language": e03.ES_CLEAN_LANGUAGE, "arms": e03.ES_CLEAN_ARMS}
    sums_path = e01_run / "SHA256SUMS"
    manifest_path = e01_run / "corpus" / "corpus_manifest.jsonl"
    if not sums_path.is_file() or not manifest_path.is_file():
        result.update({"eligible": False, "reason": "run de E01 ausente del disco (SHA256SUMS o manifiesto)"})
    elif p1.sha256_file(sums_path) != pins["run_sha256sums"]:
        result.update({"eligible": False, "reason": "SHA256SUMS del run de E01 distinto del sellado"})
    else:
        sums = e03.parse_sums(sums_path.read_text(encoding="utf-8"))
        manifest_sha = p1.sha256_file(manifest_path)
        if manifest_sha != sums.get("corpus/corpus_manifest.jsonl") or manifest_sha != pins["files"]["corpus/corpus_manifest.jsonl"]:
            result.update({"eligible": False, "reason": "manifiesto de E01 distinto del sellado"})
        else:
            manifest = [r for r in p1.read_jsonl(manifest_path) if r["role"] == "eval"]
            samples = sorted(r["sample_id"] for r in manifest)
            actual = {rel: (p1.sha256_file(e01_run / rel) if (e01_run / rel).is_file() else None) for rel in e03.es_clean_expected(samples)}
            check = e03.es_clean_eligibility(samples, sums, actual)
            result.update({"n_samples": len(samples), **check})
            if check["eligible"]:
                jobs = e03.clean_jobs(manifest, arms=e03.ES_CLEAN_ARMS, wav_root=str(e01_run / "variants"))
                for j in jobs:
                    j["dataset"] = "fleurs_es419_e01"
                spot = e03.spot_jobs(jobs, n=e03.ES_CLEAN_SPOT_N, label=e03.ES_CLEAN_SPOT_LABEL)
                p1.write_jsonl(out / "jobs_main.jsonl", jobs)
                p1.write_jsonl(out / "jobs_spot.jsonl", spot)
                result.update({"jobs": len(jobs), "spot": {"n": len(spot), "label": e03.ES_CLEAN_SPOT_LABEL, "repetitions": 3}, "wav_sha256": {rel: actual[rel] for rel in sorted(actual)}})
    result.setdefault("eligible", False)
    p1.write_json(out / "eligibility.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("wav_sha256",)}, ensure_ascii=False))
    return 0 if result["eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
