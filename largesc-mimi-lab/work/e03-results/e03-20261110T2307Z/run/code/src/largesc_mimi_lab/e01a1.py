"""E01 · Anexo 01 (``work/e01-prep/amendment-01/amendment.json``): segundo receptor ASR de otra familia.

Evaluador de sensibilidad, secundario y descriptivo. No cambia nada del protocolo principal
(``work/e01-prep/protocol.json``): H1, Holm, veredicto, puertas y brazos siguen siendo los de E01, juzgados con
Whisper. Este anexo transcribe un subconjunto de brazos con un receptor codificador autosupervisado + CTC (sin
decodificador autorregresivo ni modelo de lenguaje) y comprueba si el signo y el intervalo de cuatro contrastes de E01
se mantienen. Sin Holm ni veredicto confirmatorio.

Funciones puras (sin torch ni red): constantes del anexo y del receptor, filtrado de trabajos, ids esperados, muestra de
determinismo, decodificación CTC voraz sobre ids ya calculados, verificación de la instantánea del modelo, clasificación
de concordancia y puerta de aptitud. Reutiliza ``e01`` y ``phase1`` sin modificarlos.

Todo lo que depende del modelo concreto está en ``RECEIVER``; el adaptador de ``scripts/e01a1-asr.py`` y
``requirements-e01a1-w2v.txt`` son las otras dos piezas que cambiarían con el receptor.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import e01
from . import phase1 as p1

AMENDMENT_ID = "e01-fleurs-es419-test-v1-amendment-01"
PARENT_PROTOCOL_ID = e01.PROTOCOL_ID
PARENT_PROTOCOL_SHA256 = "2de8f15f55b8f1adab2890631769bb27018c95cda64406100794934f8b7bcd51"

# --------------------------------------------------------------------------- #
# Receptor: único sitio con la identidad del modelo, su preprocesado y su decodificación
# --------------------------------------------------------------------------- #
RECEIVER: dict[str, Any] = {
    "key": "w2v",  # subdirectorio asr/<key>/ del run y eval_<key>/ de la evaluación
    "label": "wav2vec2",  # etiqueta de la clasificación de concordancia (solo_<label>)
    "adapter": "hf-wav2vec2-ctc-greedy",  # clase de scripts/e01a1-asr.py
    "requirements": "requirements-e01a1-w2v.txt",
    "repo_id": "jonatasgrosman/wav2vec2-xls-r-1b-spanish",
    "revision": "c5a0ece512e3402ce25690ef70d6df66b8fd1ba3",
    "license": "Apache-2.0",
    "family": "codificador autosupervisado wav2vec 2.0 (XLS-R 1B, 48 capas) con cabeza CTC de caracteres; sin decodificador autorregresivo ni modelo de lenguaje",
    "pretraining": "facebook/wav2vec2-xls-r-1b: VoxPopuli, Multilingual LibriSpeech, Common Voice, VoxLingua107 y BABEL",
    "finetuning": "español, particiones train y validation de Common Voice 8.0, MediaSpeech, Multilingual TEDx, Multilingual LibriSpeech y VoxPopuli (ficha del modelo en la revisión fijada)",
    "fleurs_independence": "pytorch_model.bin se subió el 3/2/2022 (commit c87916b2cba8, 'add model') y no ha cambiado desde entonces; FLEURS se publicó el 25/5/2022 (arXiv 2205.12446), así que el modelo no pudo ver FLEURS",
    "declared_wer_greedy": {"common_voice_8_0_es_test": 9.97, "robust_speech_event_dev_es": 24.79, "source": "model-index de la ficha (README.md) en la revisión fijada; sin modelo de lenguaje"},
    "files": {
        "pytorch_model.bin": {"size": 3850517681, "sha256": "8ebf5dc11c60b16d84f1e517809f852bc1126a7e8316d43b52b7a7ffd5c1ca32"},
        "vocab.json": {"size": 370, "sha256": "2f545d7eba83b6eca087b9332cc49b91ba3a9ceed49aa0de4a61a43cec983348"},
        "config.json": {"size": 2037, "sha256": "697bbf838c1bfa1088d695b0730aad85715ebcaf5df0acd77072d60fde0ec1a0"},
        "preprocessor_config.json": {"size": 260, "sha256": "8f9f560daa144e525174a9ce159ac4d168e010006d6c3e46cad02cae72a6c5ad"},
        "tokenizer_config.json": {"size": 314, "sha256": "c336d057ac2bc5072533dfc15dda77bfb082329c9d8bc4f32e78e82a721cae56"},
        "special_tokens_map.json": {"size": 85, "sha256": "bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675"},
    },
    "files_source": "SHA-256 de pytorch_model.bin = oid LFS del Hub; los demás, de los ficheros de la revisión fijada, cuyo id de blob git coincide con el del Hub (consulta del 14/10/2026)",
    "allow_patterns": ["config.json", "preprocessor_config.json", "vocab.json", "tokenizer_config.json", "special_tokens_map.json", "pytorch_model.bin"],
    "ignore_patterns": ["language_model/*", "alphabet.json", "*.msgpack", "flax_model*", "tf_model*", "*.safetensors", "*.h5"],
    "decoding": {
        "type": "ctc_greedy",
        "rule": "argmax por trama; se funden repeticiones consecutivas; se elimina el blanco CTC; se descartan los demás tokens especiales; el delimitador de palabra pasa a espacio",
        "blank_token": "<pad>",
        "word_delimiter": "|",
        "drop_tokens": ["<s>", "</s>", "<unk>"],
        "language_model": None,
        "note": "sin pyctcdecode ni kenlm: language_model/ y alphabet.json no se descargan",
    },
    "preprocessing": {
        "channels": "mono (media de canales)",
        "sample_rate": 16000,
        "resampler": "soxr",
        "resampler_quality": "VHQ",
        "feature_extractor": "Wav2Vec2FeatureExtractor de la revisión fijada (preprocessor_config.json)",
        "do_normalize": True,
        "batch_size": 1,
        "padding": False,
        "chunking": None,
    },
    "inference": {
        "dtype": "float32",
        "tf32": False,
        "grad": "torch.no_grad()",
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "attn_implementation": "eager",
        "weights_format": "pytorch_model.bin (use_safetensors=False)",
        "device": "cuda (L4) en la VM",
    },
}

ASR_SUBDIR = f"asr/{RECEIVER['key']}"
EVAL_SUBDIR = f"eval_{RECEIVER['key']}"

# --------------------------------------------------------------------------- #
# Diseño del anexo
# --------------------------------------------------------------------------- #
CLEAN_ARMS: tuple[str, ...] = ("original", "K8_clean", "O6_clean")
LOSSY_ARMS: tuple[str, ...] = ("F8", "R8", "U8", "O6")
EXCLUDED_ARMS: tuple[str, ...] = ("T1P", "K2", "K4")
CONTRASTS: tuple[tuple[str, str], ...] = (("U8", "R8"), ("F8", "R8"), ("F8", "O6"), ("R8", "O6"))
SPOT_SEED = e01.CORPUS_SEED
SPOT_LABEL = "e01a1-spot"
SPOT_N = 24
SPOT_REPETITIONS = 3
BOOTSTRAP_SEED = e01.BOOTSTRAP_SEED
BOOTSTRAP_LABEL = "e01a1"
N_BOOT = e01.N_BOOT
FITNESS_MAX_ORIGINAL_WER = 0.30
CONCORDANCE_LABELS: tuple[str, ...] = ("concordante", "discordante", "solo_whisper", f"solo_{RECEIVER['label']}", "ambos_inconclusos", "no_valido", "sin_clasificar")

if not (set(CLEAN_ARMS) <= set(e01.CLEAN_ARMS) and set(LOSSY_ARMS) | set(EXCLUDED_ARMS) == set(e01.ARMS)):
    raise RuntimeError("brazos del anexo incoherentes con e01")
_SUFFIX_TO_ARM = {suffix: arm for arm, (_, suffix) in e01.ARMS.items()}


# --------------------------------------------------------------------------- #
# Trabajos
# --------------------------------------------------------------------------- #
def parse_job_id(job_id: str) -> tuple[str, str, int | None]:
    """``(brazo, condición, semilla)`` de un job_id de E01; ``ValueError`` si no sigue el esquema de ``e01-jobs.py``."""
    parts = str(job_id).split("__")
    if len(parts) == 3 and parts[1] == "clean" and parts[2] in e01.CLEAN_ARMS:
        return parts[2], "clean", None
    if len(parts) == 4 and parts[1] in e01.CONDITIONS and parts[2].startswith("s") and parts[2][1:].isdigit() and int(parts[2][1:]) in e01.MASK_SEEDS and parts[3] in _SUFFIX_TO_ARM:
        return _SUFFIX_TO_ARM[parts[3]], parts[1], int(parts[2][1:])
    raise ValueError(f"job_id inesperado para E01: {job_id}")


def filter_jobs(jobs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Conserva de ``asr/jobs_main.jsonl`` solo los brazos del anexo, sin tocar el trabajo (mismo job_id y wav)."""
    keep = set(CLEAN_ARMS) | set(LOSSY_ARMS)
    out = []
    for job in jobs:
        arm, _, _ = parse_job_id(job["job_id"])
        if job.get("arm") is not None and job["arm"] != arm:
            raise ValueError(f"brazo incoherente en {job['job_id']}: {job['arm']} frente a {arm}")
        if arm in keep:
            out.append(dict(job))
    return out


def expected_job_ids(sample_ids: Sequence[str]) -> set[str]:
    ids = {f"{s}__clean__{arm}" for s in sample_ids for arm in CLEAN_ARMS}
    ids |= {f"{s}__{e01.job_tag(c, sd)}__{e01.ARMS[arm][1]}" for s in sample_ids for c in e01.CONDITIONS for sd in e01.MASK_SEEDS for arm in LOSSY_ARMS}
    return ids


def _spot_key(job_id: str) -> str:
    return p1.stable_key(SPOT_SEED, SPOT_LABEL, job_id)


def spot_jobs(jobs: Sequence[Mapping[str, Any]], n: int = SPOT_N) -> list[Mapping[str, Any]]:
    """Muestra determinista para la comprobación de determinismo (3 repeticiones)."""
    return sorted(jobs, key=lambda j: _spot_key(j["job_id"]))[:n]


def spot_job_ids(job_ids: Iterable[str], n: int = SPOT_N) -> list[str]:
    return sorted(job_ids, key=_spot_key)[:n]


# --------------------------------------------------------------------------- #
# Receptor: decodificación y verificación de la instantánea (sin torch)
# --------------------------------------------------------------------------- #
def ctc_greedy_decode(ids: Sequence[int], id_to_token: Mapping[int, str], *, blank_id: int, word_delimiter: str = "|", drop_tokens: Iterable[str] = ()) -> str:
    """Decodificación CTC voraz sobre los argmax por trama: funde repeticiones, quita el blanco y los especiales."""
    drop = set(drop_tokens)
    out: list[str] = []
    prev: int | None = None
    for raw in ids:
        i = int(raw)
        if i != prev and i != blank_id:
            token = id_to_token[i]
            if token not in drop:
                out.append(" " if token == word_delimiter else token)
        prev = i
    return re.sub(r"\s+", " ", "".join(out)).strip()


def verify_snapshot(snapshot_dir: str | Path, receiver: Mapping[str, Any] = RECEIVER) -> dict[str, Any]:
    """Tamaño y SHA-256 de los ficheros fijados del receptor en una instantánea local del Hub."""
    root = Path(snapshot_dir)
    files: dict[str, Any] = {}
    for name, pin in receiver["files"].items():
        path = root / name
        if not path.is_file():
            files[name] = {"present": False, "ok": False}
            continue
        size = path.stat().st_size
        sha = p1.sha256_file(path)
        files[name] = {"present": True, "size": size, "sha256": sha, "ok": size == pin["size"] and sha == pin["sha256"]}
    extra = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.relative_to(root).as_posix() not in receiver["files"])
    return {"snapshot_dir": str(root), "snapshot_name": root.name, "revision_matches": root.name == receiver["revision"], "files": files, "extra_files": extra, "ok": root.name == receiver["revision"] and all(f["ok"] for f in files.values())}


# --------------------------------------------------------------------------- #
# Estadística, concordancia y puertas
# --------------------------------------------------------------------------- #
def bootstrap_rng(condition: str, a: str, b: str) -> np.random.Generator:
    """Generador por contraste, distinto del de E01 por la etiqueta ``e01a1``."""
    return np.random.default_rng(int(p1.stable_key(BOOTSTRAP_SEED, BOOTSTRAP_LABEL, condition, a, b)[:16], 16))


def ci_sign(ci95: Sequence[float]) -> int:
    """+1 si el IC excluye 0 por arriba, −1 si lo excluye por abajo, 0 si lo incluye."""
    lo, hi = float(ci95[0]), float(ci95[1])
    return 1 if lo > 0 else -1 if hi < 0 else 0


def classify_concordance(whisper_ci95: Sequence[float], receiver_ci95: Sequence[float], *, valid: bool, receiver_fit: bool) -> str:
    """Concordancia de un contraste entre Whisper (E01 principal) y el segundo receptor."""
    if not valid:
        return "no_valido"
    if not receiver_fit:
        return "sin_clasificar"
    sw, sr = ci_sign(whisper_ci95), ci_sign(receiver_ci95)
    if sw and sr:
        return "concordante" if sw == sr else "discordante"
    if sw:
        return "solo_whisper"
    if sr:
        return f"solo_{RECEIVER['label']}"
    return "ambos_inconclusos"


def fitness_gate(original_wers: Sequence[float], n_expected: int, threshold: float = FITNESS_MAX_ORIGINAL_WER) -> dict[str, Any]:
    """Puerta de aptitud fijada a priori: WER media del original limpio ≤ umbral, con cobertura completa del original."""
    values = [float(v) for v in original_wers]
    mean = float(np.mean(values)) if values else None
    complete = len(values) == n_expected
    return {"threshold": threshold, "rule": "no apto si la WER media del original limpio supera el umbral", "wer_mean_original": mean, "n": len(values), "n_expected": n_expected, "complete": complete, "passed": bool(complete and mean is not None and mean <= threshold)}


def determinism_check(spot: Mapping[str, Mapping[int, str]], main_text: Mapping[str, str], expected_ids: Sequence[str], repetitions: int = SPOT_REPETITIONS) -> dict[str, Any]:
    """Muestra completa, repeticiones idénticas entre sí y con la pasada principal (texto normalizado)."""
    failures = []
    for job_id in expected_ids:
        reps = spot.get(job_id, {})
        texts = [reps.get(r) for r in range(1, repetitions + 1)]
        if any(t is None for t in texts) or len(set(texts)) != 1 or job_id not in main_text or texts[0] != main_text[job_id]:
            failures.append(job_id)
    return {"n_expected": len(expected_ids), "n_present": sum(1 for j in expected_ids if j in spot), "repetitions": repetitions, "failures": failures, "passed": bool(expected_ids) and not failures}
