from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class TestConfig:
    sample_rate: int = 24_000
    codebooks: int = 8
    frame_duration_ms: int = 80
    max_duration_seconds: float = 60.0
    max_bytes: int = 50 * 1024 * 1024


class ContentKind(str, Enum):
    SPEECH = "speech"
    VOCALIZATION = "vocalization"
    NOISE = "noise"
    SILENCE = "silence"
    UNKNOWN = "unknown"


class ReferenceStatus(str, Enum):
    HUMAN_VERIFIED = "human_verified"
    ASR_ONLY = "asr_only"
    NONE = "none"


@dataclass(frozen=True)
class CorpusCase:
    slug: str
    path: str
    source: str
    license: str
    speaker: str | None = None
    duration_seconds: float | None = None
    language: str = "es"
    content_kind: ContentKind = ContentKind.UNKNOWN
    transcript: str | None = None
    reference_status: ReferenceStatus = ReferenceStatus.NONE
    sha256: str | None = None
    voice_origin: str = "unknown"
    consent_scope: str | None = None
    consent_recorded: bool = False
    script_id: str | None = None
    critical_tokens: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CodecConfig:
    name: str
    sample_rate: int = 24_000
    frame_duration_ms: int = 20
    bitrate_bps: int | None = None
    codebooks: int | None = None


@dataclass(frozen=True)
class ChannelConfig:
    loss_rate: float = 0.0
    burst_length: int = 1
    seed: int = 42
    concealment: str = "none"
    packet_duration_ms: int = 80


@dataclass
class VadAnalysis:
    method: str
    speech_segments: list[tuple[float, float]] = field(default_factory=list)
    speech_ratio: float = 0.0
    confidence: float | None = None
    warning: str | None = None


@dataclass
class VariantMetrics:
    codec: str
    bitrate_payload_bps: float
    bitrate_effective_bps: float
    packet_count: int
    lost_packets: int = 0
    encode_seconds: float | None = None
    decode_seconds: float | None = None
    rtf: float | None = None
    energy_correlation: float | None = None
    si_sdr_db: float | None = None
    vad: VadAnalysis | None = None
    loss_rate_actual: float | None = None
    wer: float | None = None
    cer: float | None = None
    critical_error_count: int | None = None
    ecapa_cosine: float | None = None
    f0_rmse_semitones: float | None = None
    pause_duration_mae_ms: float | None = None


@dataclass
class VariantResult:
    name: str
    codec: CodecConfig
    channel: ChannelConfig
    metrics: VariantMetrics
    audio_path: str | None = None
    notes: list[str] = field(default_factory=list)
    transformation: str = "codec_reconstruction"
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    schema_version: int
    experiment_id: str
    case: CorpusCase
    variants: list[VariantResult] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)
    artifacts_dir: str | None = None


@dataclass(frozen=True)
class AudioInfo:
    filename: str
    duration_seconds: float
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class TestMetrics:
    __test__ = False
    bitrate_bps: float
    token_count: int
    encode_seconds: float
    decode_seconds: float
    rtf: float
    rms_input_dbfs: float
    rms_output_dbfs: float
    energy_correlation: float | None
    embedding_cosine: float | None


@dataclass
class StageEvent:
    key: str
    title: str
    status: str = "pending"
    phase: str = "process"
    progress: float | None = None
    duration_seconds: float | None = None
    output: str = ""
    warning: str | None = None
    explanation: str = ""
    started_at: float | None = None
    finished_at: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TranscriptComparison:
    input_text: str
    output_text: str
    operations: list[dict[str, str]] = field(default_factory=list)
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    wer: float = 0.0
    cer: float | None = None


@dataclass
class AcousticCentroid:
    window_seconds: float
    hop_seconds: float
    times_seconds: list[float] = field(default_factory=list)
    input_hz: list[float] = field(default_factory=list)
    output_hz: list[float] = field(default_factory=list)
    input_median_hz: float | None = None
    output_median_hz: float | None = None
    median_delta_hz: float | None = None


@dataclass
class SpeakerPortrait:
    method: str = "ECAPA + PCA compartido"
    times_seconds: list[float] = field(default_factory=list)
    input_coordinates: list[list[float]] = field(default_factory=list)
    output_coordinates: list[list[float]] = field(default_factory=list)
    input_center: list[float] = field(default_factory=list)
    output_center: list[float] = field(default_factory=list)
    input_global: list[float] = field(default_factory=list)
    output_global: list[float] = field(default_factory=list)
    input_ellipsoid: list[list[float]] = field(default_factory=list)
    output_ellipsoid: list[list[float]] = field(default_factory=list)
    input_surface: dict[str, list[list[float]]] = field(default_factory=dict)
    output_surface: dict[str, list[list[float]]] = field(default_factory=dict)
    input_outliers: list[int] = field(default_factory=list)
    output_outliers: list[int] = field(default_factory=list)
    input_similarity: list[float] = field(default_factory=list)
    output_similarity: list[float] = field(default_factory=list)
    input_distance: list[float] = field(default_factory=list)
    output_distance: list[float] = field(default_factory=list)
    explained_variance: list[float] = field(default_factory=list)
    center_distance_3d: float | None = None
    warning: str | None = None


@dataclass
class MultiSpeakerPortrait:
    """Shared-PCA portrait for several independent audio series."""

    labels: list[str] = field(default_factory=list)
    times_seconds: list[list[float]] = field(default_factory=list)
    coordinates: list[list[list[float]]] = field(default_factory=list)
    centers: list[list[float]] = field(default_factory=list)
    surfaces: list[dict[str, list[list[float]]]] = field(default_factory=list)
    outliers: list[list[int]] = field(default_factory=list)
    explained_variance: list[float] = field(default_factory=list)
    warning: str | None = None


@dataclass
class MimiTestResult:
    run_id: str
    source: str
    input_info: AudioInfo
    output_info: AudioInfo
    metrics: TestMetrics
    input_path: str
    reconstruction_path: str
    codes_path: str | None = None
    transcript_input: str | None = None
    transcript_output: str | None = None
    transcript_input_edited: str | None = None
    transcript_output_edited: str | None = None
    wer_uses_edited_transcript: bool = False
    wer_pseudoreference: float | None = None
    saved_with_consent: bool = False
    notes: list[str] = field(default_factory=list)
    process_trace: list[StageEvent] = field(default_factory=list)
    transcript_comparison: TranscriptComparison | None = None
    acoustic_centroid: AcousticCentroid | None = None
    speaker_portrait: SpeakerPortrait | None = None
    loudness_matched_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
