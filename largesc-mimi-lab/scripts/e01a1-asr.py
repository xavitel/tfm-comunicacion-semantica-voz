"""E01 · Anexo 01 · Transcripción con el segundo receptor ASR (sin red, entorno aislado ``requirements-e01a1-w2v.txt``).

Receptor, revisión, preprocesado y decodificación fijados en ``e01a1.RECEIVER``. La única parte de este script que
depende del modelo es el adaptador (``ADAPTERS``); el bucle de trabajos, el esquema de salida y el informe son comunes.

Adaptador ``hf-wav2vec2-ctc-greedy``: audio mono, remuestreo a 16 kHz con soxr VHQ, normalización del
``Wav2Vec2FeatureExtractor`` de la revisión fijada, un audio por lote (sin padding), ``torch.no_grad()``, fp32 estricto
(TF32 desactivado), atención ``eager``, cuDNN determinista y sin benchmark; argmax por trama y decodificación CTC voraz
(``e01a1.ctc_greedy_decode``), sin el modelo de lenguaje del repositorio.

Entrada: JSONL de trabajos (``asr/<key>/jobs_main.jsonl`` o ``jobs_spot.jsonl``, rutas wav relativas a ``--run-dir``).
Salida: JSONL con el mismo esquema que ``phase1-asr.py`` (reanudable: se omiten los pares ``(job_id, rep)`` ya
presentes), repeticiones en pasadas completas, y ``<salida>.report.json`` con entorno, dispositivo, revisión, SHA-256
de los ficheros del modelo y tiempos. Fuerza ``HF_HUB_OFFLINE=1`` y ``TRANSFORMERS_OFFLINE=1``. torch y transformers
solo se importan dentro del adaptador, de modo que el módulo se puede importar en pruebas sin ellos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01a1  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402

ROW_FIELDS = ("job_id", "sample_id", "condition", "role", "dataset", "arm", "loss_condition", "seed")


# --------------------------------------------------------------------------- #
# Adaptador del receptor (única parte dependiente del modelo)
# --------------------------------------------------------------------------- #
class HFWav2Vec2CtcGreedy:
    """wav2vec 2.0 + CTC de Hugging Face, decodificación voraz, sin modelo de lenguaje."""

    name = "hf-wav2vec2-ctc-greedy"
    modules = ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "numpy", "soundfile", "soxr")

    def __init__(self, receiver: dict[str, Any], *, device: str, cache_dir: str | None = None, model_dir: str | None = None) -> None:
        self.receiver = receiver
        self.device = device
        self.cache_dir = cache_dir
        self.model_dir = model_dir

    def load(self) -> dict[str, Any]:
        import numpy as np
        import soundfile as sf
        import soxr
        import torch
        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        rec, pre, inf, dec = self.receiver, self.receiver["preprocessing"], self.receiver["inference"], self.receiver["decoding"]
        torch.backends.cudnn.deterministic = bool(inf["cudnn_deterministic"])
        torch.backends.cudnn.benchmark = bool(inf["cudnn_benchmark"])
        torch.backends.cudnn.allow_tf32 = bool(inf["tf32"])
        torch.backends.cuda.matmul.allow_tf32 = bool(inf["tf32"])
        torch.set_float32_matmul_precision("highest")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("torch no ve ningún dispositivo CUDA en este entorno")
        if self.model_dir:
            snapshot = Path(self.model_dir)
        else:
            from huggingface_hub import snapshot_download

            snapshot = Path(snapshot_download(repo_id=rec["repo_id"], revision=rec["revision"], allow_patterns=rec["allow_patterns"], ignore_patterns=rec["ignore_patterns"], cache_dir=self.cache_dir, local_files_only=True))
        t0 = time.perf_counter()
        check = e01a1.verify_snapshot(snapshot, rec)
        hash_seconds = time.perf_counter() - t0
        if not check["ok"]:
            raise RuntimeError(f"instantánea del modelo distinta de la fijada: {json.dumps(check['files'])[:400]}")
        t0 = time.perf_counter()
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(str(snapshot), local_files_only=True)
        self.tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        model, loading = Wav2Vec2ForCTC.from_pretrained(str(snapshot), local_files_only=True, use_safetensors=False, torch_dtype=torch.float32, attn_implementation=inf["attn_implementation"], output_loading_info=True)
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError(f"pesos no cargados por completo: {json.dumps({k: list(map(str, v))[:10] for k, v in loading.items()})[:600]}")
        self.model = model.eval().to(self.device)
        load_seconds = time.perf_counter() - t0
        vocab = json.loads((snapshot / "vocab.json").read_text(encoding="utf-8"))
        self.id_to_token = {int(i): t for t, i in vocab.items()}
        self.blank_id = int(vocab[dec["blank_token"]])
        if int(self.model.config.pad_token_id) != self.blank_id or int(self.model.config.vocab_size) != len(vocab):
            raise RuntimeError("vocabulario del modelo incoherente con vocab.json")
        if int(self.fe.sampling_rate) != int(pre["sample_rate"]) or bool(self.fe.do_normalize) != bool(pre["do_normalize"]):
            raise RuntimeError("preprocessor_config.json distinto del preprocesado fijado")
        if self.model.dtype != torch.float32:
            raise RuntimeError(f"dtype {self.model.dtype}, se esperaba float32")
        self._np, self._sf, self._soxr, self._torch = np, sf, soxr, torch
        return {
            "repo_id": rec["repo_id"],
            "revision": rec["revision"],
            "snapshot": check,
            "hash_seconds": hash_seconds,
            "load_seconds": load_seconds,
            "loading_info": {k: list(map(str, v)) for k, v in loading.items()},
            "parameters": int(sum(p.numel() for p in self.model.parameters())),
            "dtype": str(self.model.dtype),
            "attn_implementation": getattr(self.model.config, "_attn_implementation", None),
            "blank_id": self.blank_id,
            "feature_extractor": {"sampling_rate": int(self.fe.sampling_rate), "do_normalize": bool(self.fe.do_normalize), "return_attention_mask": bool(self.fe.return_attention_mask)},
        }

    def runtime_info(self) -> dict[str, Any]:
        torch = self._torch
        cuda = torch.cuda.is_available()
        return {
            "device": self.device,
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if cuda else None,
            "cuda_available": cuda,
            "cuda_device_name": torch.cuda.get_device_name(0) if cuda else None,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "torch_num_threads": torch.get_num_threads(),
            "soxr_version": getattr(self._soxr, "__version__", None),
        }

    def transcribe(self, wav: Path) -> dict[str, Any]:
        np, torch = self._np, self._torch
        pre, dec = self.receiver["preprocessing"], self.receiver["decoding"]
        x, sr = self._sf.read(str(wav), dtype="float32", always_2d=True)
        channels = int(x.shape[1])
        x = x.mean(axis=1).astype(np.float32)
        duration = x.shape[0] / float(sr)
        if sr != pre["sample_rate"]:
            x = np.asarray(self._soxr.resample(x, sr, pre["sample_rate"], quality=pre["resampler_quality"]), dtype=np.float32)
        feats = self.fe(x, sampling_rate=pre["sample_rate"], return_tensors="pt", padding=False)
        kwargs = {"attention_mask": feats["attention_mask"].to(self.device)} if "attention_mask" in feats else {}
        with torch.no_grad():
            logits = self.model(feats["input_values"].to(self.device), **kwargs).logits
        ids = torch.argmax(logits[0], dim=-1).cpu().tolist()
        text = e01a1.ctc_greedy_decode(ids, self.id_to_token, blank_id=self.blank_id, word_delimiter=dec["word_delimiter"], drop_tokens=dec["drop_tokens"])
        hf_text = self.tokenizer.decode(ids)
        return {"text": text, "audio_duration_seconds": duration, "source_sample_rate": int(sr), "source_channels": channels, "logit_frames": len(ids), "hf_decode_equal": p1.normalize_text(hf_text) == p1.normalize_text(text)}


ADAPTERS: dict[str, type] = {HFWav2Vec2CtcGreedy.name: HFWav2Vec2CtcGreedy}


# --------------------------------------------------------------------------- #
# Bucle común (independiente del modelo)
# --------------------------------------------------------------------------- #
def load_jobs(run_dir: Path, paths: Iterable[str], limit: int | None = None) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for path in paths:
        jobs += p1.read_jsonl(Path(path) if Path(path).is_absolute() else run_dir / path)
    jobs.sort(key=lambda j: j["job_id"])
    return jobs[:limit] if limit else jobs


def done_pairs(output: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if output.exists():
        for row in p1.read_jsonl(output):
            if row.get("text") is not None:
                done.add((row["job_id"], int(row["rep"])))
    return done


def run_jobs(jobs: list[dict[str, Any]], transcribe: Callable[[Path], dict[str, Any]], *, run_dir: Path, output: Path, repetitions: int, model_label: str, done: set[tuple[str, int]], errors: list[Any]) -> tuple[dict[str, int], list[float]]:
    """Pasadas completas: todos los trabajos en la repetición 1, luego en la 2…; una fila por (job_id, rep)."""
    counts = {"transcribed": 0, "skipped": 0, "errors": 0}
    durations: list[float] = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as sink:
        for rep in range(1, repetitions + 1):
            for job in jobs:
                key = (job["job_id"], rep)
                if key in done:
                    counts["skipped"] += 1
                    continue
                wav = Path(job["wav"]) if Path(job["wav"]).is_absolute() else run_dir / job["wav"]
                row: dict[str, Any] = {**{k: job.get(k) for k in ROW_FIELDS}, "rep": rep, "wav": job["wav"], "model": model_label, "utc": p1.utc_now_iso()}
                try:
                    t1 = time.perf_counter()
                    result = transcribe(wav)
                    elapsed = time.perf_counter() - t1
                    row.update({**result, "seconds": elapsed})
                    durations.append(elapsed)
                    counts["transcribed"] += 1
                except Exception as exc:  # noqa: BLE001
                    row.update({"text": None, "error": f"{type(exc).__name__}: {exc}"[:300]})
                    counts["errors"] += 1
                    errors.append({"job_id": job["job_id"], "rep": rep, "error": row["error"]})
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                done.add(key)
    return counts, durations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--jobs", action="append", required=True, help="JSONL de trabajos (repetible)")
    parser.add_argument("--output", required=True, help="JSONL de resultados (relativo a run-dir si no es absoluto)")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", default=None, help="caché del Hub (por defecto la del usuario)")
    parser.add_argument("--model-dir", default=None, help="instantánea local explícita (por defecto, la de la caché en la revisión fijada)")
    parser.add_argument("--limit", type=int, default=None, help="máximo de trabajos (humo)")
    parser.add_argument("--forbidden-path-fragment", action="append", default=["/opt/largesc-web/site-packages"], help="fragmentos de ruta que NO deben aparecer en módulos cargados (sombreado)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    receiver = e01a1.RECEIVER
    run_dir = Path(args.run_dir).resolve()
    output = Path(args.output) if Path(args.output).is_absolute() else run_dir / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path = output.with_suffix(".report.json")
    model_label = f"{receiver['repo_id']}@{receiver['revision']}"
    started = time.perf_counter()
    report: dict[str, Any] = {
        "kind": "e01a1-asr",
        "amendment_id": e01a1.AMENDMENT_ID,
        "started_utc": p1.utc_now_iso(),
        "config": {"receiver": receiver, "device": args.device, "repetitions": args.repetitions, "pass_order": "todas las muestras por repetición (pasadas completas)"},
        "jobs_files": args.jobs,
        "output": output.relative_to(run_dir).as_posix() if output.is_relative_to(run_dir) else str(output),
        "status": "not_started",
        "errors": [],
    }
    exit_code = 0
    try:
        jobs = load_jobs(run_dir, args.jobs, args.limit)
        done = done_pairs(output)
        report["jobs_total"] = len(jobs)
        report["already_done_pairs"] = len(done)
        adapter = ADAPTERS[receiver["adapter"]](receiver, device=args.device, cache_dir=args.cache_dir, model_dir=args.model_dir)
        report["model"] = adapter.load()
        report["environment"] = p1.environment_snapshot(adapter.modules, forbidden_path_fragments=tuple(args.forbidden_path_fragment))
        report["environment"]["runtime"] = adapter.runtime_info()
        if not report["environment"]["shadowing_check"]["ok"]:
            raise RuntimeError(f"Sombreado detectado: {report['environment']['shadowing_check']['modules_loaded_from_forbidden_paths']}")
        counts, durations = run_jobs(jobs, adapter.transcribe, run_dir=run_dir, output=output, repetitions=args.repetitions, model_label=model_label, done=done, errors=report["errors"])
        report["counts"] = counts
        report["timing"] = {"transcriptions": len(durations), "seconds_total": sum(durations), "seconds_mean": (sum(durations) / len(durations)) if durations else None}
        report["status"] = "passed" if counts["errors"] == 0 else "completed_with_errors"
        exit_code = 0 if counts["errors"] == 0 else 1
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc(limit=6)
        exit_code = 1
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(report_path, report)
    print(json.dumps({"status": report["status"], "counts": report.get("counts"), "timing": report.get("timing"), "errors": report["errors"][:5]}, ensure_ascii=False, indent=2, default=str))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
