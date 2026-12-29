# utils/stt_backends.py
#
# Interfaz agnóstica de backends locales de Speech-to-Text (STT) para Bloque C.
#
# Principios:
#   1. Desacoplada por completo de Discord, MusicPlayer y translator.
#   2. Soporta `openai_whisper` (compatibilidad base) y `faster_whisper` (opcional).
#   3. Resolución explícita (`auto` | `faster_whisper` | `openai_whisper`):
#      - `auto` elige `faster_whisper` si está instalado; si no, `openai_whisper`.
#      - Si se solicita explícitamente un backend ausente, falla cerrado con
#        `STTBackendUnavailableError` (jamás hace fallback silencioso a API externa).
#   4. Carga lazy protegida con threading.Lock; ante fallo de carga no cachea estado roto.
#   5. En `faster_whisper`, consume por completo el generador perezoso de segmentos
#      dentro de `transcribe()` (en el hilo worker), nunca en el event loop.
#   6. Cero audio y cero transcripciones literales en logs.

from __future__ import annotations

import importlib.util
import logging
import math
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from utils.transcript_guard import SegmentMetadata, safe_finite_float

logger = logging.getLogger("musicbot.stt_backends")

SUPPORTED_STT_BACKENDS: tuple[str, ...] = ("auto", "faster_whisper", "openai_whisper")


class STTErrorCode(str, Enum):
    """Códigos controlados y libres de datos sensibles para errores STT."""

    BACKEND_UNAVAILABLE = "stt_backend_unavailable"
    OFFLINE_MODEL_MISSING = "stt_offline_model_missing"
    LOAD_ERROR = "stt_load_error"
    INFERENCE_ERROR = "stt_inference_error"
    CANCELLED = "stt_cancelled"
    QUEUE_FULL = "stt_queue_full"
    QUEUE_STALE = "stt_queue_stale"
    OVERLOADED = "stt_overloaded"
    SHUTDOWN = "stt_shutdown"
    ANOMALOUS_TRANSCRIPT = "stt_anomalous_transcript"


class STTBackendUnavailableError(RuntimeError):
    """Se lanza cuando el backend STT solicitado no está instalado o no está disponible."""

    def __init__(
        self,
        message: str,
        *,
        code: str = STTErrorCode.BACKEND_UNAVAILABLE.value,
        safe_hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.safe_hint = safe_hint


class STTOfflineModelMissingError(STTBackendUnavailableError):
    """Se lanza cuando STT_LOCAL_FILES_ONLY=true y el modelo no existe localmente."""

    def __init__(
        self,
        message: str,
        *,
        safe_hint: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code=STTErrorCode.OFFLINE_MODEL_MISSING.value,
            safe_hint=safe_hint,
        )


class STTInferenceCancelledError(RuntimeError):
    """Error interno de control cuando el trabajo se cancela entre load() e inferencia."""


def sanitize_stt_error(exc: BaseException, *, stage: str = "inference") -> str:
    """Devuelve exclusivamente un código controlado + nombre de clase, jamás str(exc)."""
    if isinstance(exc, STTBackendUnavailableError):
        return f"{exc.code}:{type(exc).__name__}"
    if isinstance(exc, STTInferenceCancelledError):
        return STTErrorCode.CANCELLED.value
    prefix = STTErrorCode.LOAD_ERROR.value if stage == "load" else STTErrorCode.INFERENCE_ERROR.value
    return f"{prefix}:{type(exc).__name__}"


def is_faster_whisper_available() -> bool:
    """Devuelve True si el paquete opcional `faster_whisper` es importable."""
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def is_openai_whisper_available() -> bool:
    """Devuelve True si el paquete `whisper` (`openai-whisper`) es importable."""
    try:
        return importlib.util.find_spec("whisper") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def resolve_stt_backend_name(
    requested: str,
    *,
    faster_whisper_available: bool | None = None,
) -> str:
    """
    Resuelve el nombre efectivo del backend local.

    - `auto`: usa `faster_whisper` si está disponible; si no, `openai_whisper`.
    - `faster_whisper` / `openai_whisper`: devuelve el nombre exacto sin degradación.
    """
    normalized = str(requested or "").strip().lower()
    if normalized not in SUPPORTED_STT_BACKENDS:
        raise ValueError(
            f"Backend STT no soportado: {requested!r}. "
            f"Valores válidos: {', '.join(SUPPORTED_STT_BACKENDS)}."
        )

    if normalized == "auto":
        fw_ok = (
            is_faster_whisper_available()
            if faster_whisper_available is None
            else bool(faster_whisper_available)
        )
        return "faster_whisper" if fw_ok else "openai_whisper"

    return normalized


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _parse_int(value: Any, default: int) -> int:
    if value is None or str(value).strip() == "":
        return default
    return int(value)


def _parse_float(value: Any, default: float) -> float:
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class STTBackendConfig:
    """Configuración validada para los backends STT locales."""

    backend: str = "auto"
    model_size: str = "base"
    model_path: str | None = None
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 2
    torch_num_threads: int = 1
    num_workers: int = 1
    beam_size: int = 1
    best_of: int = 1
    temperature: float = 0.0
    condition_on_previous_text: bool = False
    vad_filter: bool = False
    local_files_only: bool = False
    download_root: str | None = None

    def __post_init__(self) -> None:
        backend_norm = str(self.backend or "").strip().lower()
        if backend_norm not in SUPPORTED_STT_BACKENDS:
            raise ValueError(
                f"backend inválido: {self.backend!r}. "
                f"Valores válidos: {', '.join(SUPPORTED_STT_BACKENDS)}."
            )
        object.__setattr__(self, "backend", backend_norm)

        model_size_norm = str(self.model_size or "").strip()
        model_path_norm = str(self.model_path).strip() if self.model_path else None
        if not model_path_norm and not model_size_norm:
            raise ValueError("Se requiere model_size o model_path no vacío.")
        object.__setattr__(self, "model_size", model_size_norm)
        object.__setattr__(self, "model_path", model_path_norm)

        device_norm = str(self.device or "").strip().lower()
        if not device_norm:
            raise ValueError("device no puede estar vacío.")
        object.__setattr__(self, "device", device_norm)

        compute_norm = str(self.compute_type or "").strip().lower()
        if not compute_norm:
            raise ValueError("compute_type no puede estar vacío.")
        object.__setattr__(self, "compute_type", compute_norm)

        for field_name in ("cpu_threads", "torch_num_threads", "num_workers", "beam_size", "best_of"):
            raw = getattr(self, field_name)
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"{field_name} debe ser un entero >= 1 (recibido: {raw!r}).")

        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ValueError(f"temperature debe ser numérico >= 0.0 (recibido: {self.temperature!r}).")
        temp_val = float(self.temperature)
        if not math.isfinite(temp_val) or temp_val < 0.0:
            raise ValueError(f"temperature debe ser finito y >= 0.0 (recibido: {self.temperature!r}).")
        object.__setattr__(self, "temperature", temp_val)

        if self.download_root is not None:
            dl_norm = str(self.download_root).strip() or None
            object.__setattr__(self, "download_root", dl_norm)

    @classmethod
    def from_config(cls, cfg: Any = None, **overrides: Any) -> "STTBackendConfig":
        """Construye un STTBackendConfig desde el módulo `config` (o un objeto similar)."""
        whisper_size = str(getattr(cfg, "WHISPER_MODEL_SIZE", "base") or "base").strip()
        stt_size = str(getattr(cfg, "STT_MODEL_SIZE", "") or "").strip() or whisper_size

        values: dict[str, Any] = {
            "backend": str(getattr(cfg, "STT_BACKEND", "auto") or "auto").strip().lower(),
            "model_size": stt_size,
            "model_path": getattr(cfg, "STT_MODEL_PATH", None) or None,
            "device": str(getattr(cfg, "STT_DEVICE", "cpu") or "cpu").strip().lower(),
            "compute_type": str(getattr(cfg, "STT_COMPUTE_TYPE", "int8") or "int8").strip().lower(),
            "cpu_threads": _parse_int(getattr(cfg, "STT_CPU_THREADS", 2), 2),
            "torch_num_threads": _parse_int(getattr(cfg, "STT_TORCH_NUM_THREADS", 1), 1),
            "num_workers": _parse_int(getattr(cfg, "STT_NUM_WORKERS", 1), 1),
            "beam_size": _parse_int(getattr(cfg, "STT_BEAM_SIZE", 1), 1),
            "best_of": _parse_int(getattr(cfg, "STT_BEST_OF", 1), 1),
            "temperature": _parse_float(getattr(cfg, "STT_TEMPERATURE", 0.0), 0.0),
            "condition_on_previous_text": _parse_bool(
                getattr(cfg, "STT_CONDITION_ON_PREVIOUS_TEXT", False), False
            ),
            "vad_filter": _parse_bool(getattr(cfg, "STT_VAD_FILTER", False), False),
            "local_files_only": _parse_bool(getattr(cfg, "STT_LOCAL_FILES_ONLY", False), False),
            "download_root": getattr(cfg, "STT_DOWNLOAD_ROOT", None) or None,
        }
        values.update(overrides)
        return cls(**values)


@dataclass
class STTBackendRequest:
    """Solicitud de transcripción enviada a un backend STT."""

    audio_input: Any
    language: str | None = None
    task: str = "transcribe"
    initial_prompt: str | None = None
    vad_filter: bool | None = None
    cancel_event: threading.Event | None = None


@dataclass
class STTBackendResponse:
    """Respuesta normalizada y con tiempos separados devuelta por un backend STT."""

    text: str
    language: str
    confidence: float
    language_probability: float | None = None
    segments_count: int = 0
    avg_logprob: float | None = None
    model_load_s: float = 0.0
    inference_s: float = 0.0
    backend_name: str = ""
    compute_type_effective: str | None = None
    segment_metadata: tuple[SegmentMetadata, ...] = ()


class STTBackend(ABC):
    """Contrato común para backends locales de transcripción."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Nombre canónico del backend."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """True si el modelo está cargado y listo en memoria."""

    @property
    def compute_type_effective(self) -> str | None:
        """Tipo de cómputo efectivo reportado por el motor (si aplica)."""
        return None

    @abstractmethod
    def load(self) -> float:
        """Carga lazy del modelo (idempotente). Devuelve segundos empleados en cargar."""

    @abstractmethod
    def transcribe(self, request: STTBackendRequest) -> STTBackendResponse:
        """Ejecuta la transcripción síncrona (invocar solo desde el hilo worker)."""

    @abstractmethod
    def unload(self) -> None:
        """Libera la referencia al modelo en memoria de forma segura."""


class OpenAIWhisperBackend(STTBackend):
    """Backend local basado en `openai-whisper`."""

    def __init__(
        self,
        backend_config: STTBackendConfig,
        *,
        model_loader: Callable[[], Any] | None = None,
    ):
        self.config = backend_config
        self._model_loader = model_loader
        self._load_lock = threading.Lock()
        self._model: Any = None
        self._threads_configured: bool = False

    @property
    def name(self) -> str:
        return "openai_whisper"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def compute_type_effective(self) -> str | None:
        return "float32" if self._model is not None else None

    def _configure_torch_threads_once(self) -> None:
        if self._threads_configured:
            return
        try:
            import torch

            torch.set_num_threads(self.config.torch_num_threads)
            logger.info(
                "PyTorch num_threads fijado a %d para STT (%s).",
                self.config.torch_num_threads,
                self.name,
            )
        except Exception as exc:
            logger.debug("No se pudo configurar torch.set_num_threads (%s).", type(exc).__name__)
        self._threads_configured = True

    def _resolve_openai_whisper_offline_path(self, whisper_module: Any) -> str:
        """
        Resuelve una ruta local verificada para openai-whisper cuando local_files_only=True.
        Impide cualquier intento de descarga de red en whisper.load_model().
        """
        if self.config.model_path:
            if os.path.isfile(self.config.model_path):
                return self.config.model_path
            raise STTOfflineModelMissingError(
                "Modelo local openai-whisper no encontrado en STT_MODEL_PATH con STT_LOCAL_FILES_ONLY=true.",
                safe_hint="Verifica que STT_MODEL_PATH apunte a un archivo .pt existente.",
            )

        if os.path.isfile(self.config.model_size):
            return self.config.model_size

        default_cache = os.path.join(
            os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
            "whisper",
        )
        root = self.config.download_root or default_cache
        models_map = getattr(whisper_module, "_MODELS", {})
        url = models_map.get(self.config.model_size) if isinstance(models_map, dict) else None
        expected_name = os.path.basename(url) if isinstance(url, str) and url else f"{self.config.model_size}.pt"
        candidate = os.path.join(root, expected_name)
        if os.path.isfile(candidate):
            return candidate
        raise STTOfflineModelMissingError(
            "Modelo openai-whisper no presente en caché local con STT_LOCAL_FILES_ONLY=true.",
            safe_hint="Descarga previamente el modelo o desactiva STT_LOCAL_FILES_ONLY.",
        )

    def load(self) -> float:
        if self._model is not None:
            return 0.0

        with self._load_lock:
            if self._model is not None:
                return 0.0

            self._configure_torch_threads_once()
            t0 = time.perf_counter()

            if self._model_loader is not None:
                loaded = self._model_loader()
            else:
                try:
                    import whisper
                except ImportError as exc:
                    raise STTBackendUnavailableError(
                        "El backend 'openai_whisper' requiere el paquete 'openai-whisper'.",
                        safe_hint="Instala openai-whisper para usar el backend openai_whisper.",
                    ) from exc

                load_kwargs: dict[str, Any] = {}
                if self.config.download_root:
                    load_kwargs["download_root"] = self.config.download_root

                if self.config.local_files_only:
                    model_id = self._resolve_openai_whisper_offline_path(whisper)
                else:
                    model_id = self.config.model_path or self.config.model_size

                logger.info(
                    "Cargando instancia única de openai-whisper '%s' (lazy load, local_files_only=%s)...",
                    model_id,
                    self.config.local_files_only,
                )
                loaded = whisper.load_model(model_id, **load_kwargs)
                logger.info("Instancia única de openai-whisper '%s' lista.", model_id)

            self._model = loaded
            return max(0.0, time.perf_counter() - t0)

    def transcribe(self, request: STTBackendRequest) -> STTBackendResponse:
        model_load_s = self.load()
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise STTInferenceCancelledError("cancelled_before_inference")
        model = self._model
        if model is None:
            raise STTBackendUnavailableError(
                "El modelo openai-whisper no está disponible.",
                safe_hint="Reintenta la carga del backend openai_whisper.",
            )

        kwargs: dict[str, Any] = {
            "task": request.task,
            "fp16": False,
            "verbose": False,
            "temperature": self.config.temperature,
            "condition_on_previous_text": self.config.condition_on_previous_text,
        }
        # En openai-whisper, DecodingOptions lanza AssertionError si se pasa best_of con temperature == 0.0.
        if self.config.temperature > 0.0:
            kwargs["best_of"] = self.config.best_of
        if request.language is not None:
            kwargs["language"] = request.language
        if request.initial_prompt:
            kwargs["initial_prompt"] = request.initial_prompt

        t0 = time.perf_counter()
        raw = model.transcribe(request.audio_input, **kwargs)
        inference_s = max(0.0, time.perf_counter() - t0)

        payload = raw if isinstance(raw, dict) else {}
        text = str(payload.get("text", "") or "").strip()
        lang = str(payload.get("language") or request.language or "unknown")

        raw_segments = payload.get("segments") or []
        segments = list(raw_segments) if not isinstance(raw_segments, list) else raw_segments
        logprobs: list[float] = []
        seg_meta: list[SegmentMetadata] = []
        for seg in segments:
            if isinstance(seg, dict):
                seg_text = str(seg.get("text", "") or "").strip()
                lp = safe_finite_float(seg.get("avg_logprob"))
                comp = safe_finite_float(seg.get("compression_ratio"))
                nsp = safe_finite_float(seg.get("no_speech_prob"))
            else:
                seg_text = str(getattr(seg, "text", "") or "").strip()
                lp = safe_finite_float(getattr(seg, "avg_logprob", None))
                comp = safe_finite_float(getattr(seg, "compression_ratio", None))
                nsp = safe_finite_float(getattr(seg, "no_speech_prob", None))
            if lp is not None:
                logprobs.append(lp)
            seg_meta.append(
                SegmentMetadata(
                    text_len=len(seg_text),
                    compression_ratio=comp,
                    no_speech_prob=nsp,
                    avg_logprob=lp,
                )
            )

        if logprobs:
            avg_logprob: float | None = sum(logprobs) / len(logprobs)
            confidence = _clamp_01(1.0 + avg_logprob)
        elif segments:
            avg_logprob = -1.0
            confidence = 0.0
        else:
            avg_logprob = None
            confidence = 0.7

        return STTBackendResponse(
            text=text,
            language=lang,
            confidence=confidence,
            language_probability=None,
            segments_count=len(segments),
            avg_logprob=avg_logprob,
            model_load_s=model_load_s,
            inference_s=inference_s,
            backend_name=self.name,
            compute_type_effective=self.compute_type_effective,
            segment_metadata=tuple(seg_meta),
        )

    def unload(self) -> None:
        with self._load_lock:
            self._model = None


class FasterWhisperBackend(STTBackend):
    """Backend local opcional basado en `faster-whisper` (CTranslate2)."""

    def __init__(
        self,
        backend_config: STTBackendConfig,
        *,
        model_factory: Callable[..., Any] | None = None,
    ):
        self.config = backend_config
        self._model_factory = model_factory
        self._load_lock = threading.Lock()
        self._model: Any = None
        self._compute_type_effective: str | None = None

    @property
    def name(self) -> str:
        return "faster_whisper"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def compute_type_effective(self) -> str | None:
        return self._compute_type_effective

    def load(self) -> float:
        if self._model is not None:
            return 0.0

        with self._load_lock:
            if self._model is not None:
                return 0.0

            factory = self._model_factory
            if factory is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as exc:
                    raise STTBackendUnavailableError(
                        "El backend 'faster_whisper' no está instalado. "
                        "Instálalo con: pip install -r requirements-faster-whisper.txt",
                        safe_hint="Instala requirements-faster-whisper.txt para usar faster_whisper.",
                    ) from exc
                factory = WhisperModel

            model_id = self.config.model_path or self.config.model_size
            init_kwargs: dict[str, Any] = {
                "device": self.config.device,
                "compute_type": self.config.compute_type,
                "cpu_threads": self.config.cpu_threads,
                "num_workers": self.config.num_workers,
                "local_files_only": self.config.local_files_only,
            }
            if self.config.download_root:
                init_kwargs["download_root"] = self.config.download_root

            t0 = time.perf_counter()
            logger.info(
                "Cargando instancia única de faster-whisper '%s' (device=%s, compute_type=%s, threads=%d)...",
                model_id,
                self.config.device,
                self.config.compute_type,
                self.config.cpu_threads,
            )
            loaded = factory(model_id, **init_kwargs)
            model_load_s = max(0.0, time.perf_counter() - t0)

            inner_model = getattr(loaded, "model", None)
            effective_ct = getattr(inner_model, "compute_type", None) or self.config.compute_type
            self._model = loaded
            self._compute_type_effective = str(effective_ct)
            logger.info(
                "Instancia única de faster-whisper '%s' lista (compute_type_effective=%s, load=%.3fs).",
                model_id,
                self._compute_type_effective,
                model_load_s,
            )
            return model_load_s

    def transcribe(self, request: STTBackendRequest) -> STTBackendResponse:
        model_load_s = self.load()
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise STTInferenceCancelledError("cancelled_before_inference")
        model = self._model
        if model is None:
            raise STTBackendUnavailableError(
                "El modelo faster-whisper no está disponible.",
                safe_hint="Reintenta la carga del backend faster_whisper.",
            )

        vad_filter = self.config.vad_filter if request.vad_filter is None else bool(request.vad_filter)
        kwargs: dict[str, Any] = {
            "task": request.task,
            "beam_size": self.config.beam_size,
            "best_of": self.config.best_of,
            "temperature": self.config.temperature,
            "condition_on_previous_text": self.config.condition_on_previous_text,
            "vad_filter": vad_filter,
        }
        if request.language is not None:
            kwargs["language"] = request.language
        if request.initial_prompt:
            kwargs["initial_prompt"] = request.initial_prompt

        # CRÍTICO: consumir completamente el generador perezoso dentro del hilo worker.
        t0 = time.perf_counter()
        segments_iter, info = model.transcribe(request.audio_input, **kwargs)
        segments = list(segments_iter) if segments_iter is not None else []
        inference_s = max(0.0, time.perf_counter() - t0)

        text_parts: list[str] = []
        logprobs: list[float] = []
        seg_meta: list[SegmentMetadata] = []
        for seg in segments:
            seg_text = str(getattr(seg, "text", "") or "").strip()
            if seg_text:
                text_parts.append(seg_text)
            lp = safe_finite_float(getattr(seg, "avg_logprob", None))
            comp = safe_finite_float(getattr(seg, "compression_ratio", None))
            nsp = safe_finite_float(getattr(seg, "no_speech_prob", None))
            if lp is not None:
                logprobs.append(lp)
            seg_meta.append(
                SegmentMetadata(
                    text_len=len(seg_text),
                    compression_ratio=comp,
                    no_speech_prob=nsp,
                    avg_logprob=lp,
                )
            )

        text = " ".join(text_parts).strip()

        raw_lang = getattr(info, "language", None) if info is not None else None
        detected_lang = str(raw_lang or request.language or "unknown")

        raw_lang_prob = getattr(info, "language_probability", None) if info is not None else None
        lang_prob: float | None = None
        if (
            isinstance(raw_lang_prob, (int, float))
            and not isinstance(raw_lang_prob, bool)
            and math.isfinite(float(raw_lang_prob))
        ):
            lang_prob = _clamp_01(float(raw_lang_prob))

        if logprobs:
            avg_logprob: float | None = sum(logprobs) / len(logprobs)
            confidence = _clamp_01(1.0 + avg_logprob)
        elif lang_prob is not None:
            avg_logprob = None
            confidence = lang_prob
        else:
            avg_logprob = None
            confidence = 0.7

        return STTBackendResponse(
            text=text,
            language=detected_lang,
            confidence=confidence,
            language_probability=lang_prob,
            segments_count=len(segments),
            avg_logprob=avg_logprob,
            model_load_s=model_load_s,
            inference_s=inference_s,
            backend_name=self.name,
            compute_type_effective=self._compute_type_effective,
            segment_metadata=tuple(seg_meta),
        )

    def unload(self) -> None:
        with self._load_lock:
            self._model = None
            self._compute_type_effective = None


def create_stt_backend(
    backend_config: STTBackendConfig | None = None,
    *,
    model_loader: Callable[[], Any] | None = None,
    faster_whisper_factory: Callable[..., Any] | None = None,
    faster_whisper_available: bool | None = None,
) -> STTBackend:
    """Crea la instancia de backend STT correspondiente según la configuración."""
    cfg = backend_config or STTBackendConfig()
    if model_loader is not None:
        return OpenAIWhisperBackend(cfg, model_loader=model_loader)

    resolved_name = resolve_stt_backend_name(
        cfg.backend,
        faster_whisper_available=faster_whisper_available,
    )
    if resolved_name == "faster_whisper":
        return FasterWhisperBackend(cfg, model_factory=faster_whisper_factory)
    return OpenAIWhisperBackend(cfg)
