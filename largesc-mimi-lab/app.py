from __future__ import annotations

import json
import os
import sys
import base64
import importlib.util
import mimetypes
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab.catalog import VOICEEXP_CASES, local_case_path
from largesc_mimi_lab.analysis import acoustic_centroid
from largesc_mimi_lab.audio import energy_correlation, read_audio, rms_dbfs, write_wav
from largesc_mimi_lab.benchmark import run_mimi_loss_variant, si_sdr
from largesc_mimi_lab.identity import (
    IdentityMode,
    IdentityUnavailableError,
    SUPPORTED_SOURCE_AUDIO_SUFFIXES,
    prepare_temporary_source_upload,
    run_seedvc_variant,
    seedvc_available,
)
from largesc_mimi_lab.meanvc2 import (
    MEANVC2_MAX_DURATION_SECONDS,
    MeanVC2UnavailableError,
    check_meanvc2_health,
    meanvc2_available,
    meanvc2_feature_enabled,
    run_meanvc2_variant,
)
from largesc_mimi_lab.opus import OpusUnavailableError, run_opus_variant
from largesc_mimi_lab.reuse import ReuseUnavailableError, reuse_available, run_reuse_variant
from largesc_mimi_lab.runner import MimiRunner, MimiUnavailableError
from largesc_mimi_lab.storage import save_with_consent
from largesc_mimi_lab.types import AudioInfo, ChannelConfig, MimiTestResult, StageEvent, TestMetrics
from largesc_mimi_lab.vad import detect_voice, metric_applicability


st.set_page_config(page_title="LargeSC · Laboratorio MIMI", page_icon="◌", layout="wide")
VOICEEXP_DATA = Path(os.getenv("VOICEEXP_AUDIO_DIR", ROOT.parent / "voice-manifold-explorer" / "data"))
RUNS_DIR = Path(os.getenv("LARGESC_WEB_RUNS_DIR", ROOT / ".runs"))
SAVED_DIR = Path(os.getenv("LARGESC_WEB_LIBRARY_DIR", ROOT / "saved-tests"))
PREPARED_DIR = Path(os.getenv("LARGESC_PREPARED_DIR", ROOT / "prepared"))
REUSE_MODEL_DIR = Path(os.getenv("LARGESC_REUSE_MODEL_DIR", "/opt/largesc-web/models/RE-USE"))
REUSE_SITE_PACKAGES = Path(os.getenv("LARGESC_REUSE_SITE_PACKAGES", "/opt/largesc-web/reuse-site"))
REUSE_PYTHON = Path(os.getenv("LARGESC_REUSE_PYTHON", sys.executable))
SEEDVC_MODEL_DIR = Path(os.getenv("LARGESC_SEEDVC_MODEL_DIR", "/opt/largesc-web/models/seed-vc"))
SEEDVC_SITE_PACKAGES = Path(os.getenv("LARGESC_SEEDVC_SITE_PACKAGES", "/opt/largesc-web/seed-vc-site"))
SEEDVC_PYTHON = Path(os.getenv("LARGESC_SEEDVC_PYTHON", "/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python"))
MEANVC2_MODEL_DIR = Path(os.getenv("LARGESC_MEANVC2_MODEL_DIR", "/opt/largesc-web/models/meanvc2"))
MEANVC2_SITE_PACKAGES = Path(os.getenv("LARGESC_MEANVC2_SITE_PACKAGES", "/opt/largesc-web/meanvc2-site"))
MEANVC2_PYTHON = Path(os.getenv("LARGESC_MEANVC2_PYTHON", "/opt/largesc-web/meanvc2-venv/bin/python"))

PREPARED_METRICS = {
    "jorge1": (0.887926, 0.975704, 0.142857),
    "luis1": (0.820323, 0.965277, 0.0625),
    "sara1": (0.835016, 0.986815, 0.126984),
    "javier-prueba": (0.737461, 0.678119, 0.0),
}


def dependency_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def runtime_capabilities() -> dict[str, bool]:
    """Describe what this deployment can truthfully offer before enabling actions."""
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except ImportError:
        cuda = False
    prepared = all(
        (PREPARED_DIR / slug / filename).exists()
        for slug in PREPARED_METRICS
        for filename in ("input.wav", "mimi.wav")
    )
    meanvc2_flag = meanvc2_feature_enabled()
    meanvc2 = meanvc2_available(MEANVC2_MODEL_DIR, MEANVC2_PYTHON, enabled=meanvc2_flag) if meanvc2_flag else False
    return {
        "mimi": dependency_available("moshi"),
        "whisper": dependency_available("faster_whisper"),
        "ecapa": dependency_available("speechbrain"),
        "cuda": cuda,
        "prepared": prepared,
        "reuse": reuse_available(REUSE_MODEL_DIR, REUSE_SITE_PACKAGES),
        "seedvc": seedvc_available(SEEDVC_MODEL_DIR) and SEEDVC_PYTHON.exists() and (SEEDVC_SITE_PACKAGES / ".installed").exists(),
        "meanvc2": meanvc2,
    }


CAPABILITIES = runtime_capabilities()
CAN_RUN_MIMI = CAPABILITIES["mimi"] and CAPABILITIES["cuda"]
CAN_OPEN_PREPARED = CAPABILITIES["prepared"]
CAN_RUN_REUSE = CAN_RUN_MIMI and CAPABILITIES["reuse"]
CAN_RUN_IDENTITY = (CAPABILITIES["seedvc"] or CAPABILITIES["meanvc2"]) and CAPABILITIES["cuda"]


@st.cache_data(show_spinner=False)
def can_analyze_local_audio(filename: str) -> bool:
    """Avoid listing local files that this deployment cannot decode for ECAPA."""
    path = VOICEEXP_DATA / filename
    try:
        read_audio(path.read_bytes(), path.name)
        return True
    except (OSError, ValueError):
        return False


def prepared_result(case) -> MimiTestResult | None:
    if not CAN_OPEN_PREPARED:
        return None
    values = PREPARED_METRICS.get(case.slug)
    if values is None:
        return None
    cosine, energy, wer = values
    base = PREPARED_DIR / case.slug
    # The source paths are intentionally local-only: the published web never exposes a storage URL.
    input_file = PREPARED_DIR / case.slug / "input.wav"
    output_file = PREPARED_DIR / case.slug / "mimi.wav"
    info = AudioInfo(case.source_filename, 0.0, 24_000, 1)
    input_samples = output_samples = None
    if input_file.exists() and output_file.exists():
        try:
            input_samples, info = read_audio(input_file.read_bytes(), input_file.name)
            output_samples, output_info = read_audio(output_file.read_bytes(), output_file.name)
        except (OSError, ValueError):
            output_info = AudioInfo("mimi.wav", 0.0, 24_000, 1)
    else:
        output_info = AudioInfo("mimi.wav", 0.0, 24_000, 1)
    matched_path = PREPARED_DIR / case.slug / "mimi-loudness-matched.wav"
    if output_samples is not None and not matched_path.exists():
        input_rms = float(np.sqrt(np.mean(np.square(input_samples)))) if len(input_samples) else 0.0
        output_rms = float(np.sqrt(np.mean(np.square(output_samples)))) if len(output_samples) else 0.0
        matched = np.clip(output_samples * (input_rms / max(output_rms, 1e-8)), -1.0, 1.0).astype(np.float32)
        write_wav(matched_path, matched, 24_000)
    duration = info.duration_seconds
    output_duration = output_info.duration_seconds
    token_count = int(round(duration * 12.5 * 8)) if duration else 0
    result = MimiTestResult(
        run_id=f"spanish-{case.slug}-20260812",
        source="caso preparado y validado",
        input_info=info,
        output_info=output_info,
        metrics=TestMetrics(1105.8, token_count, 0.0, 0.0, 0.0, rms_dbfs(input_samples) if input_samples is not None else 0.0, rms_dbfs(output_samples) if output_samples is not None else 0.0, energy_correlation(input_samples, output_samples, 24_000) if input_samples is not None and output_samples is not None else energy, cosine),
        input_path=str(base / "input.wav"),
        reconstruction_path=str(base / "mimi.wav"),
        wer_pseudoreference=wer,
        notes=[case.observation, "Resultados validados en la comparación española del 12 de agosto de 2026."],
        loudness_matched_path=str(matched_path) if matched_path.exists() else None,
    )
    transcript_file = PREPARED_DIR / "transcriptions.json"
    if transcript_file.exists():
        try:
            payload = json.loads(transcript_file.read_text(encoding="utf-8"))
            speakers = payload.get("speakers", payload)
            record = speakers.get(case.slug) or speakers.get(case.source_filename) or speakers.get(Path(case.source_filename).stem)
            if record is None:
                for candidate_key, candidate in speakers.items():
                    if Path(str(candidate_key)).stem.casefold() == Path(case.source_filename).stem.casefold():
                        record = candidate
                        break
            if record and "normalized" in record:
                record = {
                    "input": record["normalized"].get("text", ""),
                    "reconstructed": record.get("mimi", {}).get("text", ""),
                }
            if record:
                result.transcript_input = record.get("input") or record.get("reference")
                result.transcript_output = record.get("reconstructed") or record.get("output")
                if result.transcript_input and result.transcript_output:
                    from largesc_mimi_lab.analysis import compare_transcripts
                    result.transcript_comparison = compare_transcripts(result.transcript_input, result.transcript_output)
                    result.wer_pseudoreference = result.transcript_comparison.wer
        except (OSError, ValueError, TypeError):
            result.notes.append("No se pudo cargar la transcripción preparada; puedes recalcularla.")
    input_file, output_file = Path(result.input_path), Path(result.reconstruction_path)
    if input_file.exists() and output_file.exists():
        try:
            input_samples, input_info = read_audio(input_file.read_bytes(), input_file.name)
            output_samples, _ = read_audio(output_file.read_bytes(), output_file.name)
            result.acoustic_centroid = acoustic_centroid(input_samples, output_samples, input_info.sample_rate)
            try:
                analysis_runner = portrait_runner()
                result.speaker_portrait = analysis_runner._speaker_portrait(input_samples, output_samples)
                if result.metrics.embedding_cosine is None:
                    result.metrics = TestMetrics(result.metrics.bitrate_bps, result.metrics.token_count, result.metrics.encode_seconds, result.metrics.decode_seconds, result.metrics.rtf, result.metrics.rms_input_dbfs, result.metrics.rms_output_dbfs, result.metrics.energy_correlation, analysis_runner._embedding_cosine(input_samples, output_samples))
            except (MimiUnavailableError, RuntimeError) as exc:
                result.notes.append(f"Retrato ECAPA no disponible: {exc}")
            result.process_trace = [
                StageEvent("prepared", "Cargar resultado validado", "complete", output="Audio y métricas precalculadas"),
                StageEvent("acoustic", "Medir centroide acústico", "complete", output="Calculado sobre los WAV preparados"),
                StageEvent("ecapa", "Comparar identidad vocal", "complete" if result.speaker_portrait and not result.speaker_portrait.warning else "warning", output="PCA compartido calculada" if result.speaker_portrait and not result.speaker_portrait.warning else "No disponible", warning=result.speaker_portrait.warning if result.speaker_portrait else None),
            ]
        except (OSError, ValueError) as exc:
            result.notes.append(f"No se pudo calcular el centroide acústico preparado: {exc}")
    return result


@st.cache_resource(show_spinner="Cargando MIMI en la GPU…")
def runner() -> MimiRunner:
    return MimiRunner(device=os.getenv("LARGESC_DEVICE", "cuda:0"))


@st.cache_resource(show_spinner="Cargando ECAPA para el retrato…")
def portrait_runner() -> MimiRunner:
    # ECAPA is useful in local exploration too; unlike MIMI it can fall back to CPU.
    device = os.getenv("LARGESC_DEVICE")
    if not device:
        device = "cuda:0" if CAPABILITIES["cuda"] else "cpu"
    return MimiRunner(device=device, load_mimi=False)


def audio_player(path: str, label: str) -> None:
    file = Path(path)
    st.caption(label)
    if file.exists():
        st.audio(file.read_bytes(), format="audio/wav")
    else:
        st.info("El audio preparado se montará desde el bundle privado al desplegar el laboratorio.")


def synchronized_player(result: MimiTestResult) -> None:
    first, second = Path(result.input_path), Path(result.loudness_matched_path or result.reconstruction_path)
    if not first.exists() or not second.exists():
        return
    first_uri = "data:audio/wav;base64," + base64.b64encode(first.read_bytes()).decode("ascii")
    second_uri = "data:audio/wav;base64," + base64.b64encode(second.read_bytes()).decode("ascii")
    st.html(f"""
    <div style="font-family:system-ui;color:#e8eaf0;background:#101218;padding:14px;border-radius:10px">
      <strong>A/B sincronizado · cambia de versión sin perder la posición</strong>
      <div style="display:flex;gap:8px;margin:10px 0"><button id="a">A · Entrada</button><button id="b">B · Reconstrucción igualada</button></div>
      <audio id="player" controls style="width:100%" src="{first_uri}"></audio>
    </div>
    <script>
      const p=document.getElementById('player'), a=document.getElementById('a'), b=document.getElementById('b');
      const sources={{a:"{first_uri}",b:"{second_uri}"}};
      function swap(key){{const t=p.currentTime, playing=!p.paused;p.src=sources[key];p.currentTime=t;p.load();if(playing)p.play();}}
      a.onclick=()=>swap('a'); b.onclick=()=>swap('b');
    </script>
    """, unsafe_allow_javascript=True)


def show_trace(result: MimiTestResult) -> None:
    if not result.process_trace:
        return
    with st.expander("Proceso paso a paso", expanded=True):
        for event in result.process_trace:
            icon = {"complete": "✅", "running": "🔄", "failed": "❌", "warning": "⚠️"}.get(event.status, "•")
            duration = "" if event.duration_seconds is None else f" · {event.duration_seconds:.2f} s"
            st.markdown(f"{icon} **{event.title}**{duration}")
            if event.explanation:
                st.caption(event.explanation)
            if event.output:
                st.caption(event.output)
            if event.warning:
                st.warning(event.warning)
            if event.details:
                with st.expander("Datos de esta etapa", expanded=False):
                    st.json(event.details)


def show_signal_comparison(result: MimiTestResult) -> None:
    first, second = Path(result.input_path), Path(result.reconstruction_path)
    if not first.exists() or not second.exists():
        return
    try:
        input_samples, info = read_audio(first.read_bytes(), first.name)
        output_samples, _ = read_audio(second.read_bytes(), second.name)
    except (OSError, ValueError):
        return
    limit = min(len(input_samples), len(output_samples))
    if limit == 0:
        return
    points = min(5000, limit)
    indices = np.linspace(0, limit - 1, points).astype(int)
    times = indices / info.sample_rate
    fig = go.Figure()
    fig.add_scatter(x=times, y=input_samples[indices], mode="lines", name="Entrada", line=dict(color="#61d5a5", width=1))
    fig.add_scatter(x=times, y=output_samples[indices], mode="lines", name="Reconstrucción MIMI", line=dict(color="#8d7bff", width=1))
    fig.update_layout(title="Forma de onda · la misma voz antes y después del códec", xaxis_title="Tiempo (s)", yaxis_title="Amplitud", height=300, margin=dict(l=20, r=20, t=55, b=20))
    st.plotly_chart(fig, width="stretch", key=f"waveform-{result.run_id}")

    def spectrogram(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        frame = min(1024, max(128, 2 ** int(np.log2(max(info.sample_rate // 10, 128)))))
        hop = max(1, frame // 4)
        if len(signal) < frame:
            signal = np.pad(signal, (0, frame - len(signal)))
        starts = np.arange(0, len(signal) - frame + 1, hop)
        window = np.hanning(frame).astype(np.float32)
        matrix = np.stack([np.abs(np.fft.rfft(signal[start:start + frame] * window)) for start in starts])
        frequencies = np.fft.rfftfreq(frame, 1 / info.sample_rate)
        keep = frequencies <= min(8000, info.sample_rate / 2)
        return starts / info.sample_rate, frequencies[keep], 20 * np.log10(np.maximum(matrix[:, keep], 1e-7)).T

    input_time, frequency, input_spec = spectrogram(input_samples[:limit])
    output_time, _, output_spec = spectrogram(output_samples[:limit])
    heatmaps = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("Entrada", "Reconstrucción MIMI"))
    for row, times_, values in ((1, input_time, input_spec), (2, output_time, output_spec)):
        heatmaps.add_trace(go.Heatmap(x=times_, y=frequency, z=values, colorscale="Magma", zmin=-80, zmax=0, showscale=row == 1, colorbar=dict(title="dB") if row == 1 else None), row=row, col=1)
    heatmaps.update_yaxes(title_text="Hz")
    heatmaps.update_xaxes(title_text="Tiempo (s)", row=2)
    heatmaps.update_layout(title="Espectrograma A/B · dónde se concentra la energía", height=560, margin=dict(l=20, r=20, t=70, b=30))
    st.plotly_chart(heatmaps, width="stretch", key=f"spectrogram-{result.run_id}")


def show_tokens(result: MimiTestResult) -> None:
    if not result.codes_path or not Path(result.codes_path).exists():
        st.info("Este resultado preparado conserva las métricas, pero no la matriz de tokens. Ejecuta una carga nueva para inspeccionar cada codebook.")
        return
    try:
        codes = np.load(result.codes_path)
    except (OSError, ValueError):
        return
    codes = np.asarray(codes)
    if codes.ndim == 1:
        codes = codes[None, :]
    if codes.ndim > 2:
        codes = codes.reshape(codes.shape[-2], codes.shape[-1])
    fig = go.Figure(go.Heatmap(z=codes, colorscale="Viridis", colorbar=dict(title="Índice")))
    fig.update_layout(title="Mapa de tokens MIMI · codebook × tiempo", xaxis_title="Frame temporal", yaxis_title="Codebook", height=330, margin=dict(l=20, r=20, t=55, b=20))
    st.plotly_chart(fig, width="stretch", key=f"tokens-{result.run_id}")
    st.caption(f"{codes.shape[0]} codebooks · {codes.shape[1]} frames · cada columna describe unos 80 ms de audio.")


def show_comparison(result: MimiTestResult) -> None:
    comparison = result.transcript_comparison
    if comparison is None:
        return
    st.markdown("#### Transcripción y WER")
    if result.wer_uses_edited_transcript:
        st.caption("WER revisado: se calcula con los textos editados manualmente. Las transcripciones automáticas originales siguen disponibles abajo.")
    else:
        st.caption("Pseudorreferencia automática: se compara Whisper de la entrada contra Whisper de la reconstrucción.")
    cards = st.columns(4)
    cards[0].metric("WER", f"{comparison.wer:.1%}")
    cards[1].metric("Sustituciones", comparison.substitutions)
    cards[2].metric("Borrados", comparison.deletions)
    cards[3].metric("Inserciones", comparison.insertions)
    def token_html(op):
        if op["kind"] == "equal":
            return f"<span>{op['hypothesis']}</span>"
        color = {"substitution":"#f2b84b","deletion":"#ed6a76","insertion":"#61d5a5"}[op["kind"]]
        return f"<mark style='background:{color};padding:2px 4px;border-radius:4px'>{op['reference']} → {op['hypothesis']}</mark>"
    st.caption("Leyenda: amarillo = sustitución; rojo = palabra que falta en la reconstrucción; verde = palabra añadida. `∅` significa «sin palabra correspondiente».")
    st.markdown(" ".join(token_html(op) for op in comparison.operations), unsafe_allow_html=True)


def show_transcript_editor(result: MimiTestResult) -> None:
    if result.transcript_input is None or result.transcript_output is None:
        return
    with st.expander("Transcripciones automáticas y revisión manual", expanded=False):
        st.caption("Puedes corregir nombres propios, puntuación o errores de ASR. Al recalcular, el WER se etiqueta como revisado y no sustituye los textos automáticos originales.")
        input_text = st.text_area("Texto de referencia (entrada)", value=result.transcript_input_edited or result.transcript_input, key=f"edited-input-{result.run_id}", height=110)
        output_text = st.text_area("Texto a comparar (reconstrucción)", value=result.transcript_output_edited or result.transcript_output, key=f"edited-output-{result.run_id}", height=110)
        if st.button("Recalcular WER con textos revisados", key=f"recompute-wer-{result.run_id}"):
            from largesc_mimi_lab.analysis import compare_transcripts
            result.transcript_input_edited = input_text.strip()
            result.transcript_output_edited = output_text.strip()
            result.transcript_comparison = compare_transcripts(result.transcript_input_edited, result.transcript_output_edited)
            result.wer_pseudoreference = result.transcript_comparison.wer
            result.wer_uses_edited_transcript = True
            st.session_state.largesc_result = result
            st.rerun()
        if result.wer_uses_edited_transcript and st.button("Restaurar WER automático", key=f"restore-wer-{result.run_id}"):
            from largesc_mimi_lab.analysis import compare_transcripts
            result.transcript_input_edited = None
            result.transcript_output_edited = None
            result.transcript_comparison = compare_transcripts(result.transcript_input, result.transcript_output)
            result.wer_pseudoreference = result.transcript_comparison.wer
            result.wer_uses_edited_transcript = False
            st.session_state.largesc_result = result
            st.rerun()


def show_acoustic(result: MimiTestResult) -> None:
    data = result.acoustic_centroid
    if data is None or not data.times_seconds:
        return
    fig = go.Figure()
    fig.add_scatter(x=data.times_seconds, y=data.input_hz, mode="lines", name="Entrada")
    fig.add_scatter(x=data.times_seconds, y=data.output_hz, mode="lines", name="Reconstrucción MIMI")
    fig.update_layout(title="Centroide acústico · brillo espectral", xaxis_title="Tiempo (s)", yaxis_title="Hz", height=360, margin=dict(l=20,r=20,t=55,b=20))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Mediana: entrada {data.input_median_hz or 0:.0f} Hz · reconstrucción {data.output_median_hz or 0:.0f} Hz · desplazamiento {data.median_delta_hz or 0:+.0f} Hz")


def show_portrait(result: MimiTestResult) -> None:
    portrait = result.speaker_portrait
    if portrait is None or portrait.warning:
        if portrait and portrait.warning:
            st.info(portrait.warning)
        return
    fig = go.Figure()
    for surface, name, color in ((portrait.input_surface, "Entrada · elipsoide", "#61d5a5"), (portrait.output_surface, "Reconstrucción MIMI · elipsoide", "#8d7bff")):
        if surface:
            fig.add_surface(x=surface["x"], y=surface["y"], z=surface["z"], opacity=0.18, showscale=False, colorscale=[[0, color], [1, color]], name=name, hoverinfo="skip", showlegend=False)
    for coords, name, color, symbol in ((portrait.input_coordinates, "Entrada", "#61d5a5", "circle"), (portrait.output_coordinates, "Reconstrucción MIMI", "#8d7bff", "diamond")):
        if coords:
            array = np.asarray(coords)
            fig.add_scatter3d(x=array[:,0], y=array[:,1], z=array[:,2], mode="lines+markers", name=name, marker=dict(size=5, color=color, symbol=symbol), line=dict(color=color, width=4))
    for center, name, color in ((portrait.input_center, "Centro entrada", "#b8f2d0"), (portrait.output_center, "Centro reconstrucción", "#c6bfff")):
        if len(center) == 3:
            fig.add_scatter3d(x=[center[0]], y=[center[1]], z=[center[2]], mode="markers+text", text=[name], textposition="top center", name=name, marker=dict(size=13, color=color, symbol="diamond", line=dict(color="#ffffff", width=2)))
    if len(portrait.input_center) == 3 and len(portrait.output_center) == 3:
        centers = np.asarray([portrait.input_center, portrait.output_center])
        fig.add_scatter3d(x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="lines", name="Conexión visual entre centros", line=dict(color="#e7edf5", width=3, dash="dot"), hoverinfo="skip")
    for points, outliers, name, color in ((portrait.input_coordinates, portrait.input_outliers, "Outliers entrada", "#ffbd69"), (portrait.output_coordinates, portrait.output_outliers, "Outliers reconstrucción", "#ff8fa3")):
        if outliers:
            values = np.asarray(points)[outliers]
            fig.add_scatter3d(x=values[:,0], y=values[:,1], z=values[:,2], mode="markers", name=name, marker=dict(size=8, color=color, symbol="x"))
    fig.update_layout(title="Retrato de identidad vocal · PCA compartido", height=520, margin=dict(l=0,r=0,t=55,b=0), scene=dict(xaxis_title="PC1",yaxis_title="PC2",zaxis_title="PC3"))
    st.plotly_chart(fig, width="stretch")
    variance = sum(portrait.explained_variance[:3]) if portrait.explained_variance else 0.0
    st.caption(f"Distancia entre centros globales en 3D: {portrait.center_distance_3d or 0:.3f} · varianza mostrada: {variance:.1%}. Es una vista exploratoria; la similitud ECAPA completa es la métrica independiente.")
    if portrait.times_seconds:
        selected = st.slider("Ventana ECAPA para inspeccionar", 0, len(portrait.times_seconds) - 1, 0, key=f"portrait-window-{result.run_id}")
        input_sim = portrait.input_similarity[selected] if selected < len(portrait.input_similarity) else None
        output_sim = portrait.output_similarity[selected] if selected < len(portrait.output_similarity) else None
        window_cols = st.columns(3)
        window_cols[0].metric("Centro temporal", f"{portrait.times_seconds[selected]:.2f} s")
        window_cols[1].metric("Coseno entrada", "n/d" if input_sim is None else f"{input_sim:.3f}")
        window_cols[2].metric("Coseno reconstrucción", "n/d" if output_sim is None else f"{output_sim:.3f}")
        st.caption("La ventana seleccionada es un ancla temporal para relacionar la nube ECAPA con la escucha A/B.")


def show_multi_portrait(records: list[tuple[str, np.ndarray]], labels: list[str]) -> None:
    if len(records) < 2:
        st.info("Añade al menos dos audios para abrir el retrato multigrabación.")
        return
    try:
        portrait = portrait_runner().build_multi_portrait(records)
    except (MimiUnavailableError, RuntimeError) as exc:
        st.info(f"El retrato multigrabación requiere ECAPA: {exc}")
        return
    if portrait.warning:
        st.info(portrait.warning)
        return
    fig = go.Figure()
    colors = ["#61d5a5", "#8d7bff", "#f2b84b", "#ed6a76"]
    for index, (label, coords, surface) in enumerate(zip(portrait.labels, portrait.coordinates, portrait.surfaces)):
        color = colors[index % len(colors)]
        if surface:
            fig.add_surface(x=surface["x"], y=surface["y"], z=surface["z"], opacity=0.16, showscale=False, colorscale=[[0, color], [1, color]], hoverinfo="skip", showlegend=False)
        array = np.asarray(coords)
        fig.add_scatter3d(x=array[:, 0], y=array[:, 1], z=array[:, 2], mode="lines+markers", name=label, line=dict(color=color, width=4), marker=dict(size=5, color=color))
        center = portrait.centers[index]
        fig.add_scatter3d(x=[center[0]], y=[center[1]], z=[center[2]], mode="markers+text", text=[label], textposition="top center", showlegend=False, marker=dict(size=12, symbol="diamond", color=color, line=dict(color="#fff", width=2)))
    if len(portrait.centers) >= 2:
        centers = np.asarray(portrait.centers)
        fig.add_scatter3d(x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="lines", name="Conexión entre centros", line=dict(color="#e7edf5", dash="dot", width=3), hoverinfo="skip")
    fig.update_layout(title="Retrato vocal multigrabación · PCA compartido", height=650, margin=dict(l=0, r=0, t=55, b=0), scene=dict(xaxis_title="Dimensión latente 1", yaxis_title="Dimensión latente 2", zaxis_title="Dimensión latente 3"))
    st.plotly_chart(fig, width="stretch", key="multi-portrait")
    st.caption(f"{len(portrait.labels)} series · varianza mostrada: {sum(portrait.explained_variance[:3]):.1%}. Las superficies muestran dispersión, no identidad certificada.")


def show_benchmark() -> None:
    st.subheader("Benchmark limpio y pérdidas reproducibles")
    st.write("Compara el mismo audio con Opus PLC, MIMI con pérdidas y RE-USE aplicado a la salida degradada de MIMI. La máscara se fija con una semilla para repetir exactamente el experimento.")
    st.caption("Opus usa su PLC nativo. RE-USE es un restaurador posterior: recibe el audio MIMI degradado, no los paquetes ni los tokens.")
    st.caption("En esta fase medimos el payload y una estimación de tráfico con 50 bytes de cabecera por paquete lógico. No es todavía una llamada WebRTC completa.")
    selected_title = st.selectbox("Audio del benchmark", [case.title for case in VOICEEXP_CASES], key="benchmark-case")
    selected_case = next(case for case in VOICEEXP_CASES if case.title == selected_title)
    source_path = (PREPARED_DIR / selected_case.slug / "input.wav") if selected_case.prepared and CAN_OPEN_PREPARED else local_case_path(selected_case, VOICEEXP_DATA)
    if not source_path.exists():
        st.warning("Este audio no está montado en esta instancia.")
        return
    try:
        samples, info = read_audio(source_path.read_bytes(), source_path.name)
    except (OSError, ValueError) as exc:
        st.error(f"No se pudo leer el audio: {exc}")
        return
    vad = detect_voice(samples, info.sample_rate)
    applicability = metric_applicability(vad)
    st.caption(f"{info.duration_seconds:.2f} s · VAD energético de reserva ({vad.method}) · actividad vocal {vad.speech_ratio:.1%}")
    controls = st.columns(4)
    bitrate = controls[0].selectbox("Opus", [6000, 12000, 24000], index=1, format_func=lambda value: f"{value // 1000} kbps", key="benchmark-bitrate")
    loss_rate = controls[1].selectbox("Pérdida", [0.0, 0.01, 0.03, 0.05, 0.10, 0.20], format_func=lambda value: f"{value:.0%}", key="benchmark-loss")
    burst = controls[2].selectbox("Ráfaga", [1, 2, 3], index=0, format_func=lambda value: "independiente" if value == 1 else f"{value} paquetes", key="benchmark-burst")
    seed = controls[3].number_input("Semilla", min_value=0, value=42, step=1, key="benchmark-seed")
    concealment = st.selectbox("Ocultación de MIMI", ["zero", "repeat"], format_func=lambda value: "Ceros" if value == "zero" else "Repetir último frame", key="benchmark-concealment")
    channel = ChannelConfig(float(loss_rate), int(burst), int(seed), concealment, 80)
    benchmark_signature = (selected_case.slug, int(bitrate), float(loss_rate), int(burst), int(seed), concealment)
    if st.session_state.get("benchmark_signature") not in (None, benchmark_signature):
        st.session_state.pop("benchmark_opus", None)
        st.session_state.pop("benchmark_mimi", None)
        st.session_state.pop("benchmark_reuse", None)
        st.session_state.pop("benchmark_signature", None)
        st.info("Has cambiado la configuración: ejecuta de nuevo para obtener resultados comparables con estos parámetros.")
    if not applicability["wer"]:
        st.info("Este caso no tiene suficiente habla estable para interpretar WER como contenido lingüístico.")
    if not applicability["ecapa"]:
        st.info("ECAPA no se usará como identidad en este caso: la actividad vocal no alcanza el umbral del benchmark.")
    else:
        st.caption("La actividad vocal permite interpretar WER/ECAPA, pero esta pestaña todavía no los calcula; aquí se comparan audio, pérdidas, energía y SI-SDR.")
    source_mime = mimetypes.guess_type(source_path.name)[0] or "audio/wav"
    st.audio(source_path.read_bytes(), format=source_mime)
    st.caption("Entrada común del benchmark · escucha esta referencia antes de comparar cada reconstrucción.")
    action_cols = st.columns(3)
    if action_cols[0].button("Ejecutar Opus PLC", type="primary", key="benchmark-opus"):
        try:
            with st.spinner("Codificando y simulando pérdidas con Opus…"):
                decoded, metrics, packets = run_opus_variant(samples, channel, int(bitrate), info.sample_rate)
            metrics.energy_correlation = energy_correlation(samples, decoded, info.sample_rate)
            metrics.si_sdr_db = si_sdr(samples, decoded)
            metrics.vad = vad
            output = RUNS_DIR / "benchmark-opus.wav"
            write_wav(output, decoded, info.sample_rate)
            st.session_state.benchmark_opus = (decoded, metrics, str(output), packets)
            st.session_state.benchmark_signature = benchmark_signature
        except OpusUnavailableError as exc:
            st.error(str(exc))
    if action_cols[1].button("Ejecutar MIMI + pérdida", disabled=not CAN_RUN_MIMI, key="benchmark-mimi"):
        try:
            with st.spinner("Codificando MIMI y aplicando la máscara de pérdidas…"):
                decoded, metrics, mask = run_mimi_loss_variant(runner(), samples, source_path.name, RUNS_DIR / "benchmark-mimi", channel=channel)
            output = RUNS_DIR / "benchmark-mimi-degraded.wav"
            write_wav(output, decoded, info.sample_rate)
            st.session_state.benchmark_mimi = (decoded, metrics, str(output), mask)
            st.session_state.benchmark_signature = benchmark_signature
        except (MimiUnavailableError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    if action_cols[2].button("Ejecutar MIMI + RE-USE", disabled=not CAN_RUN_REUSE, key="benchmark-reuse"):
        try:
            with st.spinner("Generando MIMI con pérdida y restaurando con RE-USE…"):
                mimi_decoded, mimi_metrics, mask = run_mimi_loss_variant(runner(), samples, source_path.name, RUNS_DIR / "benchmark-mimi", channel=channel)
                mimi_output = RUNS_DIR / "benchmark-mimi-degraded.wav"
                write_wav(mimi_output, mimi_decoded, 24_000)
                reuse_result = run_reuse_variant(
                    mimi_decoded,
                    RUNS_DIR / "benchmark-reuse",
                    model_root=REUSE_MODEL_DIR,
                    site_packages=REUSE_SITE_PACKAGES,
                    python_executable=REUSE_PYTHON,
                )
            restored = reuse_result.samples[:len(samples)]
            st.session_state.benchmark_mimi = (mimi_decoded, mimi_metrics, str(mimi_output), mask)
            st.session_state.benchmark_reuse = {
                "samples": restored,
                "output_path": reuse_result.output_path,
                "inference_seconds": reuse_result.inference_seconds,
                "si_sdr_before": mimi_metrics.si_sdr_db,
                "si_sdr_after": si_sdr(samples, restored),
                "energy_before": mimi_metrics.energy_correlation,
                "energy_after": energy_correlation(samples, restored, 24_000),
            }
            st.session_state.benchmark_signature = benchmark_signature
        except (MimiUnavailableError, ReuseUnavailableError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    if not CAPABILITIES["reuse"]:
        st.caption("RE-USE no está instalado en este entorno; la acción sólo se habilita en la VM GPU preparada.")
    for key, label in (("benchmark_opus", "Opus PLC"), ("benchmark_mimi", "MIMI")):
        value = st.session_state.get(key)
        if not value:
            continue
        decoded, metrics, output_path, loss_info = value
        st.markdown(f"#### Resultado {label}")
        st.audio(Path(output_path).read_bytes(), format="audio/wav")
        cols = st.columns(7)
        cols[0].metric("Payload", f"{metrics.bitrate_payload_bps:,.0f} bps")
        cols[1].metric("Tráfico estimado", f"{metrics.bitrate_effective_bps:,.0f} bps")
        cols[2].metric("Paquetes", metrics.packet_count)
        cols[3].metric("Perdidos", metrics.lost_packets)
        cols[4].metric("Pérdida efectiva", f"{metrics.lost_packets / max(metrics.packet_count, 1):.1%}")
        cols[5].metric("Energía", "n/d" if metrics.energy_correlation is None else f"{metrics.energy_correlation:.3f}")
        cols[6].metric("SI-SDR", "n/d" if metrics.si_sdr_db is None else f"{metrics.si_sdr_db:.1f} dB")
        codec_label = f"{bitrate // 1000} kbps Opus PLC" if label == "Opus PLC" else f"MIMI · {metrics.bitrate_payload_bps:,.0f} bps de payload"
        st.caption(f"Configuración: {info.duration_seconds:.2f} s · {codec_label} · pérdida solicitada {loss_rate:.0%} · ráfaga {burst} · semilla {seed} · ocultación {concealment}. La pérdida efectiva puede ser mayor con ráfagas.")
        if label == "Opus PLC":
            st.caption("Opus usa PLC nativo cuando falta un paquete lógico. MIMI usa la ocultación seleccionada sobre frames de tokens.")
    reuse_value = st.session_state.get("benchmark_reuse")
    if reuse_value:
        st.markdown("#### Resultado RE-USE sobre MIMI con pérdida")
        st.audio(Path(reuse_value["output_path"]).read_bytes(), format="audio/flac")
        before, after = reuse_value["si_sdr_before"], reuse_value["si_sdr_after"]
        delta = None if before is None or after is None else after - before
        cols = st.columns(6)
        cols[0].metric("SI-SDR MIMI", "n/d" if before is None else f"{before:.1f} dB")
        cols[1].metric("SI-SDR RE-USE", "n/d" if after is None else f"{after:.1f} dB", None if delta is None else f"{delta:+.2f} dB")
        cols[2].metric("Energía MIMI", "n/d" if reuse_value["energy_before"] is None else f"{reuse_value['energy_before']:.3f}")
        cols[3].metric("Energía RE-USE", "n/d" if reuse_value["energy_after"] is None else f"{reuse_value['energy_after']:.3f}")
        cols[4].metric("Inferencia", f"{reuse_value['inference_seconds']:.2f} s")
        cols[5].metric("RTF RE-USE", f"{reuse_value['inference_seconds'] / max(info.duration_seconds, 1e-9):.2f}×")
        st.caption("RE-USE no modifica el bitrate transmitido: restaura después de decodificar MIMI. Una mejora positiva de SI-SDR no sustituye la escucha ni WER/ECAPA.")


def show_identity() -> None:
    st.subheader("Identidad vocal configurable")
    st.write("Aplica una transformación local después del transporte. La identidad no viaja en el bitrate: se conserva, se anonimiza o se sustituye sólo con una referencia autorizada.")
    st.caption("Seed-VC V2 es el baseline por defecto. MeanVC2 es experimental, sólo offline por archivo y español pendiente de validación. Ningún motor envía audio privado a servicios externos.")
    engine_label = st.selectbox(
        "Motor de conversión",
        ["Seed-VC V2 (baseline)", "MeanVC2 (experimental · español pendiente de validación)"],
        key="identity-engine",
    )
    use_meanvc2 = engine_label.startswith("MeanVC2")
    if use_meanvc2:
        st.warning(
            "MeanVC2 está limitado a conversión offline por archivo con referencia autorizada "
            f"(hasta {MEANVC2_MAX_DURATION_SECONDS:g} s por ejecución). "
            "No se ofrece streaming ni se afirma soporte para español."
        )
        if not meanvc2_feature_enabled():
            st.info("MeanVC2 está deshabilitado por feature flag; Seed-VC V2 permanece disponible como motor por defecto.")
        elif not CAPABILITIES["meanvc2"]:
            health = check_meanvc2_health(MEANVC2_MODEL_DIR, MEANVC2_PYTHON)
            st.error(f"MeanVC2 no está listo y no puede ejecutarse: {health.reason}")
    elif not CAPABILITIES["seedvc"]:
        st.warning("Seed-VC V2 no está instalado en esta instancia. Selecciona MeanVC2 sólo cuando su health check sea verde.")
    if not CAPABILITIES["cuda"]:
        st.info("La conversión de identidad requiere la GPU remota; no se ejecutará en modo local.")
        return
    if use_meanvc2 and not CAPABILITIES["meanvc2"]:
        return
    if not use_meanvc2 and not CAPABILITIES["seedvc"]:
        return

    source_kind = st.radio("Fuente de contenido", ["Biblioteca preparada", "Subir audio fuente"], horizontal=True, key="identity-source-kind")
    source_path: Path | None = None
    source_origin: str
    source_key: str
    if source_kind == "Biblioteca preparada":
        selected_title = st.selectbox("Audio fuente", [case.title for case in VOICEEXP_CASES], key="identity-case")
        selected_case = next(case for case in VOICEEXP_CASES if case.title == selected_title)
        source_path = (PREPARED_DIR / selected_case.slug / "input.wav") if selected_case.prepared and CAN_OPEN_PREPARED else local_case_path(selected_case, VOICEEXP_DATA)
        if not source_path.exists():
            st.warning("Este audio no está montado en la instancia.")
            return
        source_payload, source_filename = source_path.read_bytes(), source_path.name
        source_origin = f"biblioteca preparada · {selected_case.title}"
        source_key = f"library:{selected_case.slug}"
    else:
        source_upload = st.file_uploader(
            "Audio fuente de contenido (WAV/FLAC/OGG/M4A/MP3)",
            type=[suffix.removeprefix(".") for suffix in sorted(SUPPORTED_SOURCE_AUDIO_SUFFIXES)],
            key="identity-source-upload",
        )
        source_authorized = st.checkbox(
            "Confirmo que tengo autorización para procesar esta voz en este laboratorio.",
            key="identity-source-authorized",
        )
        st.caption("La carga se procesa sólo en el almacenamiento temporal local de esta sesión; no se añade al corpus, a la biblioteca ni se envía a S3.")
        if source_upload is None:
            st.info("Carga un audio fuente para habilitar esta ruta.")
            return
        try:
            temporary_source = prepare_temporary_source_upload(
                source_upload.getvalue(), source_upload.name, authorized=source_authorized
            )
        except ValueError as exc:
            st.warning(str(exc))
            return
        source_payload, source_filename = temporary_source.payload, temporary_source.filename
        source_origin = "carga temporal local autorizada"
        source_key = f"upload:{temporary_source.fingerprint}"
    try:
        source_samples, source_info = read_audio(source_payload, source_filename)
    except (OSError, ValueError) as exc:
        st.error(f"No se pudo leer el audio fuente: {exc}")
        return
    st.audio(source_payload, format=mimetypes.guess_type(source_filename)[0] or "audio/wav")
    st.caption(f"Fuente: {source_info.duration_seconds:.2f} s · {source_info.sample_rate:,} Hz · {source_origin} · conserva este audio como referencia de contenido.")

    mode_label = st.radio("Modo de identidad", ["Anonimizar localmente", "Convertir a voz autorizada de Javier"], horizontal=True, key="identity-mode")
    mode = IdentityMode.ANONYMIZE if mode_label.startswith("Anon") else IdentityMode.AUTHORIZED_TARGET
    if use_meanvc2 and mode is IdentityMode.ANONYMIZE:
        st.warning("MeanVC2 necesita una referencia objetivo autorizada; la anonimización no está disponible con este motor.")
    target_path: Path | None = None
    target_samples: np.ndarray | None = None
    if mode is IdentityMode.AUTHORIZED_TARGET:
        target_upload = st.file_uploader("Referencia autorizada de Javier (WAV/FLAC/OGG/M4A)", type=["wav", "flac", "ogg", "m4a"], key="identity-target-upload")
        target_authorized = st.checkbox(
            "Confirmo que tengo autorización para usar esta referencia objetivo en el laboratorio.",
            key="identity-target-authorized",
        )
        prepared_target = PREPARED_DIR / "javier-prueba" / "input.wav"
        library_target = VOICEEXP_DATA / "Grabación (2).m4a"
        if target_upload and not target_authorized:
            st.info("Confirma la autorización de la referencia objetivo para habilitarla.")
            return
        if target_upload:
            target_path = RUNS_DIR / "identity-target-reference.wav"
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(target_upload.getvalue())
        elif library_target.exists():
            target_path = library_target
            st.caption("Se usa como referencia el audio autorizado de Javier de la biblioteca privada. Puedes sustituirlo cargando una toma más limpia.")
        elif prepared_target.exists():
            target_path = prepared_target
            st.caption("Se usa como referencia el audio autorizado de Javier ya preparado en la VM. Puedes sustituirlo cargando una toma más limpia.")
        if target_path is None:
            st.warning("Carga una referencia local de Javier para habilitar la conversión autorizada.")
            return
        try:
            target_samples, target_info = read_audio(target_path.read_bytes(), target_path.name)
            st.caption(f"Referencia: {target_info.duration_seconds:.2f} s · consentimiento: uso privado VoiceExp.")
            if target_info.duration_seconds < 15.0:
                st.warning("Esta referencia dura menos de 15 s: sirve para un smoke test, pero no debe usarse como referencia definitiva de la puerta de identidad.")
        except (OSError, ValueError) as exc:
            st.error(f"No se pudo leer la referencia autorizada: {exc}")
            return

    input_flow = st.radio(
        "Flujo de entrada",
        ["Audio original — sin transporte ni pérdidas", "Salida del transporte"],
        horizontal=True,
        key="identity-flow",
    )
    bitrate = 6000
    loss_rate = 0.0
    burst = 1
    if input_flow.startswith("Audio original"):
        input_variant = "Audio original"
        st.info(f"{engine_label} recibe el audio fuente directamente. No se aplican Opus, MIMI, RE-USE, pérdida de paquetes ni ráfagas.")
        seed = st.number_input(f"Semilla {engine_label.split(' ')[0]}", min_value=0, value=42, step=1, key="identity-seed")
    else:
        input_variant = st.selectbox("Ruta del transporte", ["Opus PLC", "MIMI + RE-USE"], key="identity-input")
        controls = st.columns(4)
        bitrate = controls[0].selectbox("Opus", [6000, 12000, 24000], index=0, format_func=lambda value: f"{value // 1000} kbps", key="identity-bitrate")
        loss_rate = controls[1].selectbox("Pérdida", [0.0, 0.01, 0.03, 0.05, 0.10, 0.20], index=3, format_func=lambda value: f"{value:.0%}", key="identity-loss")
        burst = controls[2].selectbox("Ráfaga", [1, 2, 3], index=0, format_func=lambda value: "independiente" if value == 1 else f"{value} paquetes", key="identity-burst")
        seed = controls[3].number_input("Semilla", min_value=0, value=42, step=1, key="identity-seed")
        st.caption("La conversión de identidad ocurre después de esta ruta. La pérdida y la ráfaga se aplican a Opus PLC o a MIMI antes de RE-USE; 0 % permite medir sólo el códec/restaurador.")
    signature = (engine_label, source_key, mode.value, input_flow, input_variant, int(bitrate), float(loss_rate), int(burst), int(seed), target_path.as_posix() if target_path else None)
    if st.session_state.get("identity_signature") not in (None, signature):
        st.session_state.pop("identity_result", None)
        st.session_state.pop("identity_signature", None)
        st.info("Has cambiado la configuración: ejecuta de nuevo para comparar esta variante.")
    engine_available = CAPABILITIES["meanvc2"] if use_meanvc2 else CAPABILITIES["seedvc"]
    can_run = engine_available and (not use_meanvc2 or mode is IdentityMode.AUTHORIZED_TARGET) and (mode is IdentityMode.ANONYMIZE or target_path is not None)
    if st.button("Ejecutar transformación de identidad", type="primary", disabled=not can_run, key="identity-run"):
        try:
            with st.spinner(f"Preparando la entrada y ejecutando {engine_label}…"):
                input_samples = source_samples
                transport_label = "audio original"
                if input_variant == "Opus PLC":
                    channel = ChannelConfig(float(loss_rate), int(burst), int(seed), "none", 80)
                    input_samples, _, _ = run_opus_variant(source_samples, channel, int(bitrate), source_info.sample_rate)
                    transport_label = f"Opus PLC {bitrate // 1000} kbps"
                elif input_variant == "MIMI + RE-USE":
                    channel = ChannelConfig(float(loss_rate), int(burst), int(seed), "zero", 80)
                    mimi_samples, _, _ = run_mimi_loss_variant(runner(), source_samples, source_filename, RUNS_DIR / "identity-mimi", channel=channel)
                    reuse_result = run_reuse_variant(mimi_samples, RUNS_DIR / "identity-reuse", model_root=REUSE_MODEL_DIR, site_packages=REUSE_SITE_PACKAGES, python_executable=REUSE_PYTHON)
                    input_samples = reuse_result.samples[:len(source_samples)]
                    transport_label = "MIMI + RE-USE"
                if use_meanvc2:
                    identity_result = run_meanvc2_variant(
                        input_samples,
                        RUNS_DIR / "identity-meanvc2",
                        model_root=MEANVC2_MODEL_DIR,
                        target_reference=target_path,
                        python_executable=MEANVC2_PYTHON,
                        site_packages=MEANVC2_SITE_PACKAGES,
                        seed=int(seed),
                    )
                else:
                    identity_result = run_seedvc_variant(input_samples, RUNS_DIR / "identity", model_root=SEEDVC_MODEL_DIR, mode=mode, target_reference=target_path, python_executable=SEEDVC_PYTHON, site_packages=SEEDVC_SITE_PACKAGES, seed=int(seed))
            identity_record = {
                "engine": engine_label,
                "mode": identity_result.mode,
                "model": identity_result.model,
                "model_revision": getattr(identity_result, "model_revision", None),
                "transport": transport_label,
                "source": source_origin,
                "source_kind": source_kind,
                "target_reference": identity_result.target_reference,
                "seed": identity_result.seed,
                "inference_seconds": identity_result.inference_seconds,
                "duration_seconds": source_info.duration_seconds,
                "output_path": identity_result.output_path,
                "rtf": getattr(identity_result, "rtf", identity_result.inference_seconds / max(source_info.duration_seconds, 1e-9)),
            }
            if target_samples is not None and CAPABILITIES["ecapa"]:
                identity_record["target_ecapa"] = portrait_runner()._embedding_cosine(target_samples, identity_result.samples)
            if CAPABILITIES["ecapa"]:
                identity_record["source_ecapa"] = portrait_runner()._embedding_cosine(source_samples, identity_result.samples)
            identity_record["energy_correlation"] = energy_correlation(source_samples, identity_result.samples, 24_000)
            st.session_state.identity_result = identity_record
            st.session_state.identity_signature = signature
        except (IdentityUnavailableError, MeanVC2UnavailableError, OpusUnavailableError, ReuseUnavailableError, MimiUnavailableError, RuntimeError, ValueError) as exc:
            st.error(str(exc))

    identity_record = st.session_state.get("identity_result")
    if identity_record:
        st.markdown("#### Resultado de identidad")
        output_path = Path(identity_record["output_path"])
        if output_path.exists():
            st.audio(output_path.read_bytes(), format="audio/wav")
        metrics = st.columns(5)
        metrics[0].metric("Modo", "Anónimo" if identity_record["mode"] == IdentityMode.ANONYMIZE.value else "Identidad convertida")
        metrics[1].metric("Transporte", identity_record["transport"])
        metrics[2].metric(f"RTF {identity_record['engine'].split(' ')[0]}", f"{identity_record['rtf']:.2f}×")
        metrics[3].metric("ECAPA fuente", "n/d" if identity_record.get("source_ecapa") is None else f"{identity_record['source_ecapa']:.3f}")
        metrics[4].metric("ECAPA Javier", "n/d" if identity_record.get("target_ecapa") is None else f"{identity_record['target_ecapa']:.3f}")
        identity_label = "identidad anonimizada" if identity_record["mode"] == IdentityMode.ANONYMIZE.value else f"identidad convertida por {identity_record['engine']} hacia una referencia autorizada"
        st.caption(f"Fuente: {identity_record['source']} · correlación de energía frente a la fuente: {identity_record['energy_correlation'] if identity_record['energy_correlation'] is not None else 'n/d'} · la salida está etiquetada como {identity_label}.")


def show_result(result: MimiTestResult) -> None:
    st.subheader("Resultado de la prueba")
    st.caption("MIMI es un códec neuronal. Esta pantalla mide una reconstrucción; no es una prueba de identidad ni el sistema LargeSC completo.")
    playback = st.columns(2)
    with playback[0]:
        audio_player(result.input_path, "Entrada a MIMI · WAV mono 24 kHz")
    with playback[1]:
        audio_player(result.reconstruction_path, "Reconstrucción MIMI · 8 codebooks")
    synchronized_player(result)
    show_trace(result)

    metrics = result.metrics
    columns = st.columns(4)
    columns[0].metric("Bitrate del payload", f"{metrics.bitrate_bps:,.0f} bps", "8 codebooks · 12,5 Hz")
    columns[1].metric("Correlación de energía", "n/d" if metrics.energy_correlation is None else f"{metrics.energy_correlation:.3f}")
    columns[2].metric("Similitud ECAPA", "pendiente" if metrics.embedding_cosine is None else f"{metrics.embedding_cosine:.3f}")
    columns[3].metric("RTF", "n/d" if not metrics.rtf else f"{metrics.rtf:.2f}×")
    if result.wer_pseudoreference is not None:
        label = "WER revisado" if result.wer_uses_edited_transcript else "Desacuerdo ASR (WER)"
        explanation = "Se calcula con los textos revisados manualmente." if result.wer_uses_edited_transcript else "Se compara la transcripción de MIMI con la de la entrada, no con una verdad humana."
        st.info(f"{label} · {result.wer_pseudoreference:.1%}. {explanation}")
    st.markdown("#### Cómo leerlo")
    st.write("Una envolvente parecida indica que los cambios de volumen siguen un patrón similar. ECAPA contrasta la representación de hablante de entrada y salida. Ninguna métrica por sí sola sustituye la escucha.")
    with st.expander("Detalle técnico y trazabilidad"):
        st.json(result.to_dict())
    show_comparison(result)
    with st.expander("Señal y tokens · qué viaja por el códec", expanded=True):
        show_signal_comparison(result)
        show_tokens(result)
    with st.expander("Centroide acústico", expanded=True):
        show_acoustic(result)
    with st.expander("Retrato ECAPA · PCA compartido", expanded=False):
        show_portrait(result)
    if result.transcript_input is None and Path(result.input_path).exists():
        if st.button("Calcular transcripción y desacuerdo ASR", type="secondary"):
            try:
                with st.status("Transcribiendo entrada y reconstrucción con Whisper…", expanded=False) as status:
                    st.session_state.largesc_result = runner().transcribe(result)
                    status.update(label="Transcripción completada", state="complete")
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))
    elif result.transcript_input is not None:
        show_transcript_editor(result)
    if not result.saved_with_consent and Path(result.input_path).exists():
        if st.button("Guardar esta prueba en mi biblioteca", type="secondary"):
            destination = save_with_consent(result, SAVED_DIR)
            st.success(f"Prueba guardada en {destination.name}. Solo se conserva porque lo has solicitado.")


st.title("LargeSC · Laboratorio MIMI")
st.markdown("### Un experimento para observar qué cambia cuando una voz se convierte en tokens")
st.write("LargeSC investiga comunicación de voz robusta y eficiente. Esta vista aísla un paso verificable: MIMI comprime una grabación en índices discretos, la reconstruye y permite escuchar, medir y comparar lo que se conserva.")

overview = st.columns(3)
with overview[0]:
    st.markdown("**1 · Transformación**")
    st.caption("Audio → mono/24 kHz → 8 codebooks → tokens → audio reconstruido.")
with overview[1]:
    st.markdown("**2 · Pregunta del experimento**")
    st.caption("¿Se mantienen inteligibilidad, energía, brillo espectral y representación vocal al bajar a ~1,1 kbps?")
with overview[2]:
    st.markdown("**3 · Cómo se interpreta**")
    st.caption("Escucha A/B primero; después usa WER, centroide acústico y ECAPA como señales complementarias, no como veredicto biométrico.")

if CAN_RUN_MIMI:
    st.success("Modo GPU remoto disponible: puedes ejecutar una reconstrucción MIMI nueva en esta instancia.")
elif CAN_OPEN_PREPARED:
    st.info("Modo exploración: puedes abrir resultados ya calculados. La ejecución MIMI nueva requiere la instancia GPU remota.")
else:
    st.info("Modo local de exploración: puedes cargar audio y preparar comparaciones; esta máquina no contiene los resultados preparados ni el motor MIMI/GPU. No se ofrecerá una ejecución que no pueda completarse.")

with st.expander("Alcance de este laboratorio", expanded=False):
    st.markdown("**Sí prueba:** codificación/decodificación limpia con MIMI, escucha A/B, payload de tokens, energía, brillo espectral, desacuerdo ASR y representación ECAPA.")
    st.markdown("**En esta entrega añade:** baseline Opus, tráfico estimado y pérdidas reproducibles con ocultación simple.")
    st.markdown("**Aún no prueba:** Moshi conversacional, LoRA, UEP, jitter, reordenación ni control adaptativo LargeSC. Son experimentos posteriores.")

tab_understand, tab_try, tab_benchmark, tab_identity, tab_compare, tab_saved = st.tabs(["Entender", "Probar MIMI", "Benchmark y pérdidas", "Identidad vocal", "Comparar retratos", "Mis pruebas"])

with tab_understand:
    st.subheader("Qué responde cada medición")
    explain = st.columns(3)
    with explain[0]:
        st.markdown("**Escucha A/B y WER**")
        st.caption("Sirven para detectar si el contenido cambia. El WER compara dos transcripciones automáticas y no sustituye un texto humano de referencia.")
    with explain[1]:
        st.markdown("**Energía y centroide acústico**")
        st.caption("Muestran si cambia la dinámica de volumen o el brillo de la señal. No miden identidad de hablante.")
    with explain[2]:
        st.markdown("**ECAPA y retrato PCA**")
        st.caption("ECAPA compara representaciones de voz; la PCA y los elipsoides sólo ayudan a explorar estabilidad y dispersión visualmente.")
    st.subheader("Resultados ya calculados en español")
    st.dataframe(pd.DataFrame([
        {"Caso": case.title, "ECAPA entrada→MIMI": PREPARED_METRICS[case.slug][0], "Correlación de energía": PREPARED_METRICS[case.slug][1], "WER ASR*": PREPARED_METRICS[case.slug][2]}
        for case in VOICEEXP_CASES if case.slug in PREPARED_METRICS
    ]), hide_index=True, width="stretch")
    st.caption("*Pseudorreferencia: desacuerdo entre dos transcripciones automáticas, no una evaluación con texto humano de verdad terreno.")
    st.markdown("La lectura responsable combina las tres capas: escucha humana para percepción, transcripción para contenido y métricas acústicas/ECAPA para localizar qué parte de la señal cambió.")

with tab_try:
    st.subheader("Prepara una prueba")
    if CAN_RUN_MIMI:
        st.caption("Esta instancia puede ejecutar MIMI. El resultado incluirá la escucha A/B, tokens, métricas y, si está disponible, Whisper.")
    else:
        st.warning("La ejecución MIMI está desactivada en este modo local: faltan el modelo `moshi` y una GPU CUDA. Puedes escuchar el audio, usar el retrato multigrabación si ECAPA está disponible o abrir esta misma vista desde la VM GPU.")
    source = st.radio("Elige el origen", ["Biblioteca VoiceExp", "Cargar audio"], horizontal=True)
    selected_case = None
    payload = None
    filename = None
    selection_key = None
    if source == "Biblioteca VoiceExp":
        selected_title = st.selectbox("Grabación", [case.title for case in VOICEEXP_CASES])
        selected_case = next(case for case in VOICEEXP_CASES if case.title == selected_title)
        selection_key = f"library:{selected_case.slug}"
        if st.session_state.get("largesc_result_key") not in (None, selection_key):
            st.session_state.pop("largesc_result", None)
            st.session_state.pop("largesc_result_key", None)
        st.caption(selected_case.observation)
        local_path = (PREPARED_DIR / selected_case.slug / "input.wav") if selected_case.prepared and CAN_OPEN_PREPARED else local_case_path(selected_case, VOICEEXP_DATA)
        if local_path.exists():
            payload, filename = local_path.read_bytes(), local_path.name
            st.audio(payload)
            st.success("Audio listo para explorar." if not CAN_RUN_MIMI else "Audio listo para ejecutar en MIMI.")
        else:
            if selected_case.prepared:
                st.info("Este caso tiene métricas históricas, pero sus dos audios reconstruidos no están instalados en esta instancia local. No se abrirá como resultado validado sin sus artefactos.")
            else:
                st.warning("Esta grabación no está disponible en el catálogo local. Puedes cargarla desde tu equipo para explorarla o ejecutarla desde la VM GPU.")
        if selected_case.prepared and CAN_OPEN_PREPARED:
            if st.button("Abrir resultado validado", type="primary"):
                loaded = prepared_result(selected_case)
                if loaded is not None:
                    st.session_state.largesc_result = loaded
                    st.session_state.largesc_result_key = selection_key
    else:
        upload = st.file_uploader("Audio propio", type=["wav", "flac", "ogg", "mp3", "m4a"])
        if upload:
            payload, filename = upload.getvalue(), upload.name
            selection_key = f"upload:{filename}:{len(payload)}"
            st.audio(payload)
            if st.session_state.get("largesc_result_key") not in (None, selection_key):
                st.session_state.pop("largesc_result", None)
                st.session_state.pop("largesc_result_key", None)
    include_asr = st.checkbox("Transcribir con Whisper para calcular WER", value=CAPABILITIES["whisper"], disabled=not CAPABILITIES["whisper"], help="Añade unos segundos de proceso y permite comparar palabras.")
    if not CAPABILITIES["whisper"]:
        st.caption("Whisper no está instalado aquí; el WER sólo aparecerá en resultados ya transcritos o en la VM GPU.")
    # A prepared library case has a real input.wav on the GPU deployment, so
    # it must remain executable; the validated artifact button is a separate
    # fast path for inspecting the historical result.
    can_run = bool(payload) and CAN_RUN_MIMI
    if st.button("Ejecutar reconstrucción MIMI", type="primary", disabled=not can_run, help=None if CAN_RUN_MIMI else "No disponible en esta instancia local: se requiere moshi y una GPU CUDA."):
        try:
            with st.status("Preparando y ejecutando la reconstrucción…", expanded=True) as status:
                def render_progress(event: StageEvent) -> None:
                    status.write(f"{'✅' if event.status == 'complete' else '🔄'} {event.title}: {event.output or event.warning or event.status}")
                status.write("La prueba irá rellenando cada etapa con datos medidos.")
                result = runner().run(payload, filename or "audio.wav", RUNS_DIR, source="biblioteca" if selected_case else "carga propia", include_asr=include_asr, progress_callback=render_progress)
                status.update(label="Reconstrucción terminada", state="complete")
            st.session_state.largesc_result = result
            st.session_state.largesc_result_key = selection_key
        except (ValueError, MimiUnavailableError, RuntimeError) as exc:
            st.error(str(exc))
    if st.session_state.get("largesc_result"):
        show_result(st.session_state.largesc_result)

with tab_benchmark:
    show_benchmark()

with tab_identity:
    show_identity()

with tab_compare:
    st.subheader("Retrato vocal multigrabación")
    st.write("Compara hasta cuatro audios en una única PCA. Es una vista de exploración: compara dispersión y trayectoria de sus ventanas ECAPA, no certifica identidad.")
    if not CAPABILITIES["ecapa"]:
        st.warning("ECAPA no está instalado en esta instancia; el retrato multigrabación no se puede calcular aquí.")
    library_choices = [case for case in VOICEEXP_CASES if local_case_path(case, VOICEEXP_DATA).exists() and can_analyze_local_audio(case.source_filename)]
    unavailable_count = len([case for case in VOICEEXP_CASES if local_case_path(case, VOICEEXP_DATA).exists()]) - len(library_choices)
    if unavailable_count:
        st.caption(f"{unavailable_count} archivo(s) de la biblioteca no se muestran aquí porque esta instalación local no dispone del decodificador requerido para analizarlos.")
    selected_titles = st.multiselect("Audios de la biblioteca local", [case.title for case in library_choices], max_selections=4, disabled=not CAPABILITIES["ecapa"])
    records: list[tuple[str, np.ndarray]] = []
    for title in selected_titles:
        case = next(case for case in library_choices if case.title == title)
        path = local_case_path(case, VOICEEXP_DATA)
        try:
            samples, _ = read_audio(path.read_bytes(), path.name)
            records.append((case.title, samples))
        except (OSError, ValueError):
            st.warning(f"No se pudo leer {case.title}.")
    current = st.session_state.get("largesc_result")
    if current and Path(current.input_path).exists():
        if st.checkbox("Añadir la entrada de la prueba actual", value=False):
            try:
                samples, _ = read_audio(Path(current.input_path).read_bytes(), Path(current.input_path).name)
                records.append((f"Prueba actual · {current.run_id}", samples))
            except (OSError, ValueError):
                st.warning("La prueba actual no tiene una entrada legible.")
    uploads = st.file_uploader("Añadir audios nuevos para comparar", type=["wav", "flac", "ogg", "mp3", "m4a"], accept_multiple_files=True, disabled=not CAPABILITIES["ecapa"])
    for upload in uploads or []:
        try:
            samples, _ = read_audio(upload.getvalue(), upload.name)
            records.append((upload.name, samples))
        except (OSError, ValueError) as exc:
            st.warning(f"No se pudo leer {upload.name}: {exc}")
    if len(records) > 4:
        st.warning("El retrato muestra como máximo cuatro series; se usarán las cuatro primeras.")
        records = records[:4]
    signature = tuple((label, len(samples), float(np.sum(samples[:100]))) for label, samples in records)
    if st.session_state.get("largesc_multi_signature") not in (None, signature):
        st.session_state.pop("largesc_multi_records", None)
    if records:
        st.caption(f"{len(records)} serie(s) seleccionada(s). Cada una se divide en ventanas de 2 s con salto de 0,5 s antes de proyectarlas juntas.")
    if st.button("Construir retrato compartido", type="primary", disabled=len(records) < 2 or not CAPABILITIES["ecapa"]):
        with st.spinner("Calculando ventanas ECAPA y PCA compartida…"):
            st.session_state.largesc_multi_records = records
            st.session_state.largesc_multi_signature = signature
    if st.session_state.get("largesc_multi_records"):
        show_multi_portrait(st.session_state.largesc_multi_records, [label for label, _ in st.session_state.largesc_multi_records])

with tab_saved:
    st.subheader("Pruebas guardadas con permiso")
    saved = sorted(SAVED_DIR.glob("*/result.json")) if SAVED_DIR.exists() else []
    if not saved:
        st.info("Todavía no has guardado ninguna prueba.")
    for result_path in saved:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        st.write(f"**{data['run_id']}** · {data['source']}")
        st.caption("El bundle incluye entrada, reconstrucción, tokens y métricas de esta ejecución.")

st.divider()
st.caption("¿Buscas el explorador de similitud y trayectorias ECAPA? Abre Voice Manifold Explorer. LargeSC/MIMI trata la transmisión y reconstrucción de audio.")
