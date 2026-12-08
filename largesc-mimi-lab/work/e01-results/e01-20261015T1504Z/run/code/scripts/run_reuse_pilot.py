"""Run the reproducible Mimi/Opus pilot and prepare RE-USE inputs.

The script deliberately separates generation from enhancement: the GPU run
creates all codec/channel artifacts, then the official NVIDIA RE-USE repository
is invoked over ``reuse_inputs`` on the VM. A second invocation with
``--summarize`` scores the generated outputs and records provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from largesc_mimi_lab.audio import read_audio, write_wav
from largesc_mimi_lab.benchmark import si_sdr
from largesc_mimi_lab.evaluation import campaign_conditions, provenance
from largesc_mimi_lab.network import canonical_loss_mask
from largesc_mimi_lab.opus import run_opus_variant
from largesc_mimi_lab.runner import MimiRunner
from largesc_mimi_lab.types import ChannelConfig, TestConfig


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(manifest: Path) -> list[dict]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return [case for case in payload["cases"] if source_path(manifest, case).exists()]


def source_path(manifest: Path, case: dict) -> Path:
    path = Path(case["source_audio"])
    if path.exists():
        return path
    remote = Path(case.get("remote_audio", ""))
    return manifest.parent.parent / remote


def run_generation(manifest: Path, output: Path, device: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    cases = load_cases(manifest)
    if not cases:
        raise RuntimeError("El manifiesto no contiene audios de origen accesibles.")
    runner = MimiRunner(device=device, config=TestConfig(sample_rate=24_000, codebooks=8), load_mimi=True)
    rows: list[dict] = []
    for case in cases:
        raw, info = read_audio(source_path(manifest, case).read_bytes(), source_path(manifest, case).name, 24_000)
        case_dir = output / case["script_id"] / "source"
        case_dir.mkdir(parents=True, exist_ok=True)
        original = case_dir / "original.wav"
        write_wav(original, raw, 24_000)
        result = runner.run(original.read_bytes(), original.name, case_dir, source="reuse-pilot", include_asr=False)
        codes = np.load(result.codes_path)
        np.save(case_dir / "tokens.npy", codes)
        rows.append({"script_id": case["script_id"], "slug": case["slug"], "voice_origin": case.get("voice_origin"), "transcript": case.get("transcript"), "critical_tokens": case.get("critical_tokens", []), "original": str(original), "mimi_clean": result.reconstruction_path, "tokens": str(case_dir / "tokens.npy"), "sha256_original": sha256(original)})
        for condition in campaign_conditions():
            model = condition["model"]
            loss_rate = float(condition["loss_rate"])
            if model == "iid":
                mask, loss_meta = canonical_loss_mask(int(codes.shape[-1] + 1) // 2, model=model, loss_rate=loss_rate, seed=int(condition["seed"]))
            else:
                mask, loss_meta = canonical_loss_mask(int(codes.shape[-1] + 1) // 2, model=model, loss_rate=loss_rate, seed=int(condition["seed"]), mean_burst_packets=float(condition["mean_burst_packets"]))
            missing = {frame for packet, lost in enumerate(mask) if lost for frame in range(packet * 2, min(codes.shape[-1], packet * 2 + 2))}
            if not missing:
                degraded = np.asarray(result.reconstruction_path and read_audio(Path(result.reconstruction_path).read_bytes(), "mimi.wav")[0], dtype=np.float32)
            else:
                degraded = runner.decode_token_frames(codes, missing, concealment="repeat")[: len(raw)]
            cond_dir = output / case["script_id"] / condition["id"]
            cond_dir.mkdir(parents=True, exist_ok=True)
            degraded_path = cond_dir / "mimi-loss.wav"
            write_wav(degraded_path, degraded, 24_000)
            (cond_dir / "loss.json").write_text(json.dumps(loss_meta, indent=2), encoding="utf-8")
            reuse_input = output / "reuse_inputs" / f"{case['script_id']}__{condition['id']}.wav"
            reuse_input.parent.mkdir(parents=True, exist_ok=True)
            write_wav(reuse_input, degraded, 24_000)
            rows.append({"script_id": case["script_id"], "slug": case["slug"], "voice_origin": case.get("voice_origin"), "condition": condition["id"], "loss": loss_meta, "original": str(original), "mimi_clean": result.reconstruction_path, "mimi_loss": str(degraded_path), "reuse_input": str(reuse_input), "critical_tokens": case.get("critical_tokens", []), "transcript": case.get("transcript"), "provenance": provenance(stage="mimi_loss_concealed", model="Mimi", input_path=str(original), loss_metadata=loss_meta)})
            for bitrate in (6000, 12000, 24000):
                opus_dir = cond_dir / f"opus-{bitrate}"
                opus_dir.mkdir(parents=True, exist_ok=True)
                decoded, metrics, _ = run_opus_variant(raw, ChannelConfig(loss_rate=loss_rate, burst_length=1, seed=int(condition["seed"]), concealment="native", packet_duration_ms=160), bitrate, 24_000)
                opus_path = opus_dir / "opus.wav"
                write_wav(opus_path, decoded, 24_000)
                rows.append({"script_id": case["script_id"], "condition": condition["id"], "codec": f"opus-{bitrate}", "audio": str(opus_path), "metrics": metrics.__dict__, "loss": loss_meta, "provenance": provenance(stage="opus_plc", model="Opus", input_path=str(original), loss_metadata=loss_meta)})
    (output / "generation.json").write_text(json.dumps({"schema_version": 2, "campaign": "reuse-pilot-20260814", "case_count": len(cases), "conditions": campaign_conditions(), "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


def run_summary(output: Path) -> None:
    payload = json.loads((output / "generation.json").read_text(encoding="utf-8"))
    rows = []
    for item in payload["rows"]:
        path = item.get("mimi_loss")
        reuse = output / "reuse_outputs" / (Path(item["reuse_input"]).stem + ".flac") if item.get("reuse_input") else None
        if not path or reuse is None or not reuse.exists():
            continue
        reference, _ = read_audio(Path(item["original"]).read_bytes(), "original.wav", 24_000)
        degraded, _ = read_audio(Path(path).read_bytes(), "mimi-loss.wav", 24_000)
        restored, _ = read_audio(reuse.read_bytes(), reuse.name, 24_000)
        count = min(len(reference), len(degraded), len(restored))
        ref = reference[:count]
        mimi = degraded[:count]
        reuse_audio = restored[:count]
        ref_rms = float(np.sqrt(np.mean(ref * ref)))
        rows.append({
            "script_id": item["script_id"],
            "condition": item["condition"],
            "si_sdr_mimi_db": si_sdr(ref, mimi),
            "si_sdr_reuse_db": si_sdr(ref, reuse_audio),
            "waveform_corr_mimi": float(np.corrcoef(ref, mimi)[0, 1]),
            "waveform_corr_reuse": float(np.corrcoef(ref, reuse_audio)[0, 1]),
            "rms_ratio_mimi": float(np.sqrt(np.mean(mimi * mimi)) / ref_rms) if ref_rms else None,
            "rms_ratio_reuse": float(np.sqrt(np.mean(reuse_audio * reuse_audio)) / ref_rms) if ref_rms else None,
            "provenance": provenance(stage="reuse_restored", model="nvidia/RE-USE", input_path=str(path), loss_metadata=item.get("loss")),
        })
    (output / "summary.json").write_text(json.dumps({"schema_version": 2, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"restored_rows": len(rows), "summary": str(output / "summary.json")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    if args.summarize:
        run_summary(args.output)
    else:
        run_generation(args.manifest, args.output, args.device)
    print(f"elapsed_seconds={time.perf_counter() - start:.3f}")
