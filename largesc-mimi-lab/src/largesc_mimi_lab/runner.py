from __future__ import annotations

import time
import uuid
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from .analysis import acoustic_centroid, compare_transcripts
from .audio import energy_correlation, read_audio, rms_dbfs, write_wav
from .types import AudioInfo, MimiTestResult, MultiSpeakerPortrait, SpeakerPortrait, StageEvent, TestConfig, TestMetrics


class MimiUnavailableError(RuntimeError):
    pass


class MimiRunner:
    """Official Mimi adapter. Kept independent from the VoiceExp ECAPA app."""

    def __init__(self, device: str = "cuda:0", config: TestConfig = TestConfig(), load_mimi: bool = True, weight_path: str | Path | None = None):
        # Moshi expects an indexed CUDA device. Keep accepting the convenient
        # legacy value ``cuda`` from environment variables, but normalize it
        # before passing it to the model loader.
        if device == "cuda":
            device = "cuda:0"
        self.device, self.config = device, config
        try:
            import torch
        except ImportError as exc:
            raise MimiUnavailableError("Falta PyTorch para ejecutar el análisis de audio.") from exc
        self.torch = torch
        self._ecapa = None
        self._last_embedding_error: str | None = None
        self.model = None
        if load_mimi:
            try:
                from moshi.models import loaders
                # An explicit local checkpoint (e.g. staged ahead of time on an
                # AWS instance) always takes precedence and skips the Hub
                # lookup entirely; the default path is unchanged otherwise.
                if weight_path is not None:
                    resolved_weight_path = str(weight_path)
                else:
                    from huggingface_hub import hf_hub_download
                    resolved_weight_path = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)
                self.model = loaders.get_mimi(resolved_weight_path, device=device)
                self.model.set_num_codebooks(config.codebooks)
                self.model.eval()
            except Exception as exc:
                raise MimiUnavailableError(f"No se pudo cargar MIMI en {device}: {exc}") from exc

    def run(self, data: bytes, filename: str, run_dir: Path, source: str = "upload", include_asr: bool = True, progress_callback=None) -> MimiTestResult:
        if self.model is None:
            raise MimiUnavailableError("El adaptador MIMI no está cargado para ejecutar una prueba.")
        if len(data) > self.config.max_bytes:
            raise ValueError("El archivo supera el límite de 50 MB.")
        trace: list[StageEvent] = []

        def notify(event: StageEvent) -> None:
            if not progress_callback:
                return
            snapshot = replace(event, details=dict(event.details))
            try:
                progress_callback(snapshot)
            except TypeError:
                # Compatibility with callers written for the original string callback.
                progress_callback(f"{snapshot.title}: {snapshot.output or snapshot.warning or snapshot.status}")

        def begin(key: str, title: str, explanation: str, details: dict | None = None) -> StageEvent:
            event = StageEvent(key, title, "running", explanation=explanation, started_at=time.time(), details=details or {})
            trace.append(event)
            notify(event)
            return event

        def update(event: StageEvent, *, status: str | None = None, progress: float | None = None, output: str | None = None, warning: str | None = None, details: dict | None = None) -> None:
            if status is not None:
                event.status = status
            if progress is not None:
                event.progress = max(0.0, min(1.0, float(progress)))
            if output is not None:
                event.output = output
            if warning is not None:
                event.warning = warning
            if details:
                event.details.update(details)
            if status in {"complete", "warning", "failed"}:
                event.finished_at = time.time()
                if event.started_at is not None:
                    event.duration_seconds = max(0.0, event.finished_at - event.started_at)
            notify(event)

        def complete(event: StageEvent, output: str = "", warning: str | None = None, details: dict | None = None) -> None:
            update(event, status="warning" if warning else "complete", progress=1.0, output=output, warning=warning, details=details)

        decode_stage = begin("decode", "Decodificar y normalizar", "Convertimos la grabación al formato que espera MIMI: mono, 24 kHz y amplitud segura.")
        samples, info = read_audio(data, filename, self.config.sample_rate)
        if info.duration_seconds > self.config.max_duration_seconds:
            raise ValueError("La prueba inicial admite hasta 60 segundos de audio.")
        run_id = f"web-{uuid.uuid4().hex[:12]}"
        destination = run_dir / run_id
        input_path = destination / "input.wav"
        output_path = destination / "mimi.wav"
        codes_path = destination / "tokens.npy"
        write_wav(input_path, samples, self.config.sample_rate)
        complete(decode_stage, f"{info.duration_seconds:.2f} s · mono · {info.sample_rate:,} Hz", details={"samples": int(len(samples)), "sample_rate": info.sample_rate, "channels": info.channels})
        tensor_stage = begin("tensor", "Preparar el tensor", "La señal se convierte en un tensor [lote, canal, muestras] para entrar en la red neuronal.")
        waveform = self.torch.from_numpy(samples).view(1, 1, -1).to(self.device)
        complete(tensor_stage, f"Forma del tensor: {tuple(waveform.shape)}", details={"shape": list(waveform.shape), "dtype": str(waveform.dtype), "device": str(waveform.device)})
        encode_stage = begin("encode", "Codificar MIMI", "El códec convierte la onda continua en índices discretos: varios codebooks por cada instante.", {"codebooks": self.config.codebooks})
        with self.torch.inference_mode():
            start = time.perf_counter()
            codes = self.model.encode(waveform)
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize()
            encode_seconds = time.perf_counter() - start
            token_count = int(codes.numel())
            bitrate = token_count * 11 / max(info.duration_seconds, 1e-12)
            complete(encode_stage, f"{token_count:,} tokens · {bitrate:,.0f} bit/s · {self.config.codebooks} codebooks", details={"token_count": token_count, "codebooks": self.config.codebooks, "frames": int(codes.shape[-1]), "shape": list(codes.shape), "bitrate_bps": bitrate})
            decode_mimi_stage = begin("decode_mimi", "Reconstruir con MIMI", "Los índices vuelven a pasar por el decodificador para producir una señal de audio escuchable.")
            start = time.perf_counter()
            decoded = self.model.decode(codes)
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize()
            decode_seconds = time.perf_counter() - start
        output = decoded.squeeze().detach().cpu().numpy().astype(np.float32)
        write_wav(output_path, output, self.config.sample_rate)
        np.save(codes_path, codes.squeeze(0).detach().cpu().numpy())
        complete(decode_mimi_stage, f"{len(output) / self.config.sample_rate:.2f} s", details={"decode_seconds": decode_seconds, "samples": int(len(output)), "sample_rate": self.config.sample_rate})
        matched_path = destination / "mimi-loudness-matched.wav"
        input_rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
        output_rms = float(np.sqrt(np.mean(np.square(output)))) if len(output) else 0.0
        matched = output * (input_rms / max(output_rms, 1e-8)) if output_rms else output
        matched = np.clip(matched, -1.0, 1.0).astype(np.float32)
        write_wav(matched_path, matched, self.config.sample_rate)
        acoustic_stage = begin("acoustic", "Medir energía y centroide acústico", "Medimos brillo espectral y envolvente para separar cambios de timbre de cambios de volumen.")
        acoustic = acoustic_centroid(samples, output, self.config.sample_rate)
        complete(acoustic_stage, f"Mediana entrada {acoustic.input_median_hz or 0:.0f} Hz · salida {acoustic.output_median_hz or 0:.0f} Hz", details={"windows": len(acoustic.times_seconds), "input_median_hz": acoustic.input_median_hz, "output_median_hz": acoustic.output_median_hz})
        ecapa_stage = begin("ecapa", "Comparar identidad vocal", "ECAPA resume ventanas de voz; una PCA compartida permite ver si la reconstrucción ocupa una zona parecida.")
        cosine = self._embedding_cosine(samples, output)
        portrait = self._speaker_portrait(samples, output, progress_callback=lambda p, text: update(ecapa_stage, progress=p, output=text))
        complete(ecapa_stage, "ECAPA global y PCA compartido" if portrait and not portrait.warning else "Métrica global disponible", portrait.warning if portrait else None, {"windows": len(portrait.times_seconds) if portrait else 0})
        output_info = AudioInfo("mimi.wav", len(output) / self.config.sample_rate, self.config.sample_rate, 1)
        metrics = TestMetrics(
            bitrate_bps=bitrate,
            token_count=token_count,
            encode_seconds=encode_seconds,
            decode_seconds=decode_seconds,
            rtf=(encode_seconds + decode_seconds) / max(info.duration_seconds, 1e-12),
            rms_input_dbfs=rms_dbfs(samples),
            rms_output_dbfs=rms_dbfs(output),
            energy_correlation=energy_correlation(samples, output, self.config.sample_rate),
            embedding_cosine=cosine,
        )
        result = MimiTestResult(run_id, source, info, output_info, metrics, str(input_path), str(output_path), str(codes_path), process_trace=trace, acoustic_centroid=acoustic, speaker_portrait=portrait, loudness_matched_path=str(matched_path))
        asr_stage = begin("asr", "Transcribir y alinear con Whisper", "Whisper convierte ambas señales en palabras para poder localizar sustituciones, borrados e inserciones.")
        if include_asr:
            try:
                self.transcribe(result)
                complete(asr_stage, f"WER pseudorreferencia {result.wer_pseudoreference:.1%}", details={"input_words": len((result.transcript_input or "").split()), "output_words": len((result.transcript_output or "").split())})
            except RuntimeError as exc:
                complete(asr_stage, warning=str(exc))
                result.notes.append(str(exc))
        else:
            complete(asr_stage, "Desactivado por el usuario")
        return result

    def transcribe(self, result: MimiTestResult, language: str = "es") -> MimiTestResult:
        """Run Whisper only after the user asks; WER remains a pseudoreference."""
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("faster-whisper no está instalado en el laboratorio.") from exc
        model = WhisperModel("large-v3-turbo", device="cuda" if self.device.startswith("cuda") else "cpu", compute_type="float16" if self.device.startswith("cuda") else "int8")
        def text(path: str) -> str:
            segments, _ = model.transcribe(path, language=language, beam_size=5, vad_filter=False)
            return " ".join(segment.text.strip() for segment in segments).strip()
        result.transcript_input = text(result.input_path)
        result.transcript_output = text(result.reconstruction_path)
        comparison = compare_transcripts(result.transcript_input, result.transcript_output)
        result.transcript_comparison = comparison
        result.wer_pseudoreference = comparison.wer
        result.notes.append("WER calculado contra la transcripción automática de la entrada; no es verdad terreno.")
        return result

    def decode_token_frames(self, codes: np.ndarray, missing_frames: set[int] | None = None, concealment: str = "zero") -> np.ndarray:
        """Decode MIMI tokens after applying a reproducible frame loss mask."""
        if self.model is None:
            raise MimiUnavailableError("El adaptador MIMI no está cargado para decodificar tokens.")
        matrix = np.asarray(codes, dtype=np.int64).copy()
        if matrix.ndim == 3:
            matrix = matrix.squeeze(0)
        missing_frames = missing_frames or set()
        for frame in sorted(index for index in missing_frames if 0 <= index < matrix.shape[-1]):
            if concealment == "repeat" and frame > 0:
                matrix[:, frame] = matrix[:, frame - 1]
            else:
                matrix[:, frame] = 0
        tensor = self.torch.from_numpy(matrix).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            decoded = self.model.decode(tensor)
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize()
        return decoded.squeeze().detach().cpu().numpy().astype(np.float32)

    def _embedding_cosine(self, input_samples: np.ndarray, output_samples: np.ndarray) -> float | None:
        first, second = self._embedding(input_samples), self._embedding(output_samples)
        if first is None or second is None:
            return None
        return float(np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1e-12))

    def _speaker_portrait(self, input_samples: np.ndarray, output_samples: np.ndarray, progress_callback=None) -> SpeakerPortrait | None:
        """Build the same shared-PCA exploratory portrait used by VoiceExp."""
        try:
            window, hop = int(self.config.sample_rate * 2.0), int(self.config.sample_rate * 0.5)
            first, second, times = [], [], []
            starts = range(0, max(1, min(len(input_samples), len(output_samples)) - window + 1), hop)
            starts = list(starts)
            for index, start in enumerate(starts):
                a, b = input_samples[start:start + window], output_samples[start:start + window]
                if len(a) < self.config.sample_rate * 0.5:
                    continue
                first.append(self._embedding(a))
                second.append(self._embedding(b))
                times.append((start + window / 2) / self.config.sample_rate)
                if progress_callback:
                    progress_callback((index + 1) / max(len(starts), 1), f"Ventanas ECAPA: {index + 1}/{len(starts)}")
            if len(first) < 2 or any(value is None for value in first + second):
                detail = f" Detalle: {self._last_embedding_error}" if self._last_embedding_error else ""
                return SpeakerPortrait(warning=f"No hay suficientes ventanas ECAPA válidas para una PCA 3D.{detail}")
            a_matrix = np.vstack(first)
            b_matrix = np.vstack(second)
            combined = np.vstack([a_matrix, b_matrix])
            centered = combined - combined.mean(axis=0, keepdims=True)
            _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
            components = vectors[:3]
            coords = centered @ components.T
            input_coords, output_coords = coords[:len(a_matrix)], coords[len(a_matrix):]
            def normalized_global(matrix: np.ndarray) -> np.ndarray:
                value = matrix.mean(axis=0)
                return value / max(np.linalg.norm(value), 1e-12)
            input_embedding = normalized_global(a_matrix)
            output_embedding = normalized_global(b_matrix)
            input_global = (input_embedding - combined.mean(axis=0)) @ components.T
            output_global = (output_embedding - combined.mean(axis=0)) @ components.T
            input_center = input_global
            output_center = output_global

            def covariance_ellipsoid(points: np.ndarray, center: np.ndarray) -> tuple[list[list[float]], dict[str, list[list[float]]]]:
                if len(points) < 2:
                    return [], {}
                covariance = np.cov(points, rowvar=False)
                if np.ndim(covariance) == 0:
                    return [], {}
                values, vectors = np.linalg.eigh(np.atleast_2d(covariance))
                values = np.clip(values[-3:], 1e-12, None)
                vectors = vectors[:, -3:]
                axes = vectors @ np.diag(np.sqrt(values) * 2.0)
                u = np.linspace(0, 2 * np.pi, 24)
                v = np.linspace(0, np.pi, 12)
                sphere = np.stack([np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v))], axis=-1)
                surface = sphere @ axes.T + center
                return axes.tolist(), {"x": surface[:, :, 0].tolist(), "y": surface[:, :, 1].tolist(), "z": surface[:, :, 2].tolist()}

            def outliers(points: np.ndarray) -> list[int]:
                distances = np.linalg.norm(points - points.mean(axis=0), axis=1)
                if len(distances) < 4:
                    return []
                median = np.median(distances)
                mad = np.median(np.abs(distances - median))
                return np.flatnonzero(distances > median + 3.5 * max(mad, 1e-9)).astype(int).tolist()
            explained = (singular[:3] ** 2 / max((singular ** 2).sum(), 1e-12)).tolist()
            input_axes, input_surface = covariance_ellipsoid(input_coords, input_center)
            output_axes, output_surface = covariance_ellipsoid(output_coords, output_center)
            input_similarity = self._cosine_series(a_matrix, input_embedding)
            output_similarity = self._cosine_series(b_matrix, output_embedding)
            return SpeakerPortrait(times_seconds=times, input_coordinates=input_coords.tolist(), output_coordinates=output_coords.tolist(), input_center=input_center.tolist(), output_center=output_center.tolist(), input_global=input_global.tolist(), output_global=output_global.tolist(), input_ellipsoid=input_axes, output_ellipsoid=output_axes, input_surface=input_surface, output_surface=output_surface, input_outliers=outliers(a_matrix), output_outliers=outliers(b_matrix), input_similarity=input_similarity[0], output_similarity=output_similarity[0], input_distance=input_similarity[1], output_distance=output_similarity[1], explained_variance=explained, center_distance_3d=float(np.linalg.norm(input_global - output_global)))
        except Exception as exc:
            return SpeakerPortrait(warning=f"No se pudo construir el retrato ECAPA/PCA: {exc}")

    def build_multi_portrait(self, records: list[tuple[str, np.ndarray]]) -> MultiSpeakerPortrait:
        """Build one shared PCA for several audio series, used by the comparison view."""
        try:
            window = int(self.config.sample_rate * 2.0)
            hop = int(self.config.sample_rate * 0.5)
            labels, times, embeddings = [], [], []
            for label, signal in records:
                signal = np.asarray(signal, dtype=np.float32)
                series, series_times = [], []
                for start in range(0, max(1, len(signal) - window + 1), hop):
                    chunk = signal[start:start + window]
                    if len(chunk) < self.config.sample_rate * 0.5:
                        continue
                    embedding = self._embedding(chunk)
                    if embedding is not None:
                        series.append(embedding)
                        series_times.append((start + min(window, len(chunk)) / 2) / self.config.sample_rate)
                if series:
                    labels.append(label)
                    times.append(series_times)
                    embeddings.append(np.vstack(series))
            if len(embeddings) < 2 or sum(len(item) for item in embeddings) < 3:
                detail = f" Detalle técnico: {self._last_embedding_error}" if self._last_embedding_error else ""
                return MultiSpeakerPortrait(warning=f"No se pudieron obtener al menos tres ventanas ECAPA válidas de dos audios. Usa audios de más de 3 segundos.{detail}")
            matrix = np.vstack(embeddings)
            mean = matrix.mean(axis=0, keepdims=True)
            centered = matrix - mean
            _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
            components = vectors[:3]
            coordinates = (centered @ components.T)
            explained = (singular[:3] ** 2 / max((singular ** 2).sum(), 1e-12)).astype(float).tolist()
            cursor = 0
            all_coordinates, centers, surfaces, outliers = [], [], [], []

            def surface(points: np.ndarray, center: np.ndarray) -> dict[str, list[list[float]]]:
                if len(points) < 2:
                    return {}
                covariance = np.atleast_2d(np.cov(points, rowvar=False))
                values, vectors_ = np.linalg.eigh(covariance)
                order = np.argsort(values)[::-1][:3]
                values, vectors_ = np.clip(values[order], 1e-12, None), vectors_[:, order]
                axes = vectors_ @ np.diag(np.sqrt(values) * 2.0)
                u, v = np.linspace(0, 2 * np.pi, 24), np.linspace(0, np.pi, 12)
                sphere = np.stack([np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v))], axis=-1)
                mesh = sphere @ axes.T + center
                return {"x": mesh[:, :, 0].tolist(), "y": mesh[:, :, 1].tolist(), "z": mesh[:, :, 2].tolist()}

            for item in embeddings:
                count = len(item)
                item_coords = coordinates[cursor:cursor + count]
                global_embedding = item.mean(axis=0)
                global_embedding /= max(np.linalg.norm(global_embedding), 1e-12)
                center = (global_embedding - mean.ravel()) @ components.T
                distances = np.linalg.norm(item - item.mean(axis=0), axis=1)
                median = np.median(distances)
                mad = np.median(np.abs(distances - median))
                flags = np.flatnonzero(distances > median + 3.5 * max(mad, 1e-9)).astype(int).tolist() if count >= 4 else []
                all_coordinates.append(item_coords.tolist())
                centers.append(center.astype(float).tolist())
                surfaces.append(surface(item_coords, center))
                outliers.append(flags)
                cursor += count
            return MultiSpeakerPortrait(labels=labels, times_seconds=times, coordinates=all_coordinates, centers=centers, surfaces=surfaces, outliers=outliers, explained_variance=explained)
        except Exception as exc:
            return MultiSpeakerPortrait(warning=f"No se pudo construir el retrato multigrabación: {exc}")

    @staticmethod
    def _cosine_series(matrix: np.ndarray, center: np.ndarray) -> tuple[list[float], list[float]]:
        norms = np.linalg.norm(matrix, axis=1) * max(float(np.linalg.norm(center)), 1e-12)
        values = np.clip((matrix @ center) / np.maximum(norms, 1e-12), -1.0, 1.0)
        return values.astype(float).tolist(), (1.0 - values).astype(float).tolist()

    def _embedding(self, signal: np.ndarray) -> np.ndarray | None:
        try:
            from speechbrain.inference.classifiers import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy
            import torchaudio.functional as taf
            if self._ecapa is None:
                cache = Path(os.getenv("LARGESC_ECAPA_CACHE", str(Path(".ecapa-cache").resolve())))
                self._ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(cache), run_opts={"device": self.device}, local_strategy=LocalStrategy.COPY)
            waveform = self.torch.from_numpy(signal).view(1, -1)
            waveform = taf.resample(waveform, self.config.sample_rate, 16_000)
            with self.torch.inference_mode():
                value = self._ecapa.encode_batch(waveform.to(self.device), normalize=False).squeeze()
            return value.detach().float().cpu().numpy()
        except Exception as exc:
            self._last_embedding_error = str(exc)
            return None


def _wer(reference: str, hypothesis: str) -> float:
    expected, observed = reference.lower().split(), hypothesis.lower().split()
    previous = list(range(len(observed) + 1))
    for index, word in enumerate(expected, start=1):
        current = [index]
        for other_index, other in enumerate(observed, start=1):
            current.append(min(current[-1] + 1, previous[other_index] + 1, previous[other_index - 1] + (word != other)))
        previous = current
    return previous[-1] / max(len(expected), 1)
