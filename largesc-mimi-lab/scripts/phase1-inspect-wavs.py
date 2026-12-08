"""Fase 1 · Inspección de WAV (entorno auxiliar): forma de onda, espectrograma y descriptores por condición.

Para cada audio indicado genera una lámina PNG con las ocho condiciones (forma de onda + espectrograma)
y un JSON con duración, RMS, pico, centroide espectral, frecuencia de corte al 95 % de energía y fracción de
energía por encima de 4 kHz (útil para ver el límite de banda del audio de 8 kHz y del Opus NB). Sirve para
escuchar/mirar los WAV del smoke y de la galería, no como métrica de calidad.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import phase1 as p1  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--sample-id", action="append", default=[], help="Repetible; por defecto todos los de variants/")
    parser.add_argument("--max-samples", type=int, default=6)
    parser.add_argument("--out", default=None, help="Por defecto <run-dir>/inspection")
    return parser


def descriptors(x: np.ndarray, sr: int) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"samples": 0}
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    total = float(spectrum.sum()) or 1e-20
    cumulative = np.cumsum(spectrum) / total
    return {
        "samples": int(x.size),
        "duration_seconds": x.size / sr,
        "rms_dbfs": p1.rms_dbfs(x),
        "peak_abs": float(np.max(np.abs(x))),
        "spectral_centroid_hz": float((freqs * spectrum).sum() / total),
        "rolloff_95_hz": float(freqs[int(np.searchsorted(cumulative, 0.95))]),
        "energy_fraction_above_4khz": float(spectrum[freqs > 4000].sum() / total),
        "energy_fraction_above_8khz": float(spectrum[freqs > 8000].sum() / total),
        "finite": bool(np.all(np.isfinite(x))),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _utf8_stdout()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(args.run_dir).resolve()
    out = Path(args.out) if args.out else run_dir / "inspection"
    out.mkdir(parents=True, exist_ok=True)
    variants = run_dir / "variants"
    sample_ids = args.sample_id or sorted(p.name for p in variants.iterdir() if p.is_dir())[: args.max_samples]
    report: dict[str, Any] = {"kind": "phase1-wav-inspection", "created_utc": p1.utc_now_iso(), "samples": {}}
    for sid in sample_ids:
        sample_dir = variants / sid
        entry: dict[str, Any] = {}
        fig, axes = plt.subplots(len(p1.CONDITIONS), 2, figsize=(14, 2.1 * len(p1.CONDITIONS)), dpi=110, facecolor="#fcfcfb")
        for row, condition in enumerate(p1.CONDITIONS):
            path = sample_dir / f"{condition}.wav"
            ax_w, ax_s = axes[row]
            if not path.is_file():
                entry[condition] = {"missing": True}
                ax_w.text(0.5, 0.5, "missing", ha="center")
                continue
            x, sr = sf.read(str(path), dtype="float32")
            entry[condition] = {"file": path.relative_to(run_dir).as_posix(), "sample_rate": sr, **descriptors(x, sr)}
            t = np.arange(x.size) / sr
            ax_w.plot(t, x, linewidth=0.5, color="#2a78d6" if condition.startswith("mimi") else "#eb6834" if condition.startswith("opus") else "#52514e")
            ax_w.set_ylim(-1, 1)
            ax_w.set_ylabel(condition, fontsize=9)
            ax_w.tick_params(labelsize=7)
            ax_s.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-120, vmax=-20)
            ax_s.set_ylim(0, sr / 2)
            ax_s.tick_params(labelsize=7)
            if row == 0:
                ax_w.set_title("forma de onda", fontsize=9, loc="left")
                ax_s.set_title("espectrograma (Hz)", fontsize=9, loc="left")
        fig.suptitle(f"{sid} · 8 condiciones (original = canónico 24 kHz)", fontsize=11, x=0.01, ha="left")
        fig.tight_layout()
        png = out / f"{sid}.png"
        fig.savefig(png)
        plt.close(fig)
        entry["_figure"] = png.relative_to(run_dir).as_posix()
        report["samples"][sid] = entry
    p1.write_json(out / "inspection.json", report)
    print(json.dumps({"samples": list(report["samples"]), "out": str(out)}, ensure_ascii=False, indent=2))
    return 0


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
