# translator/stt.py
#
# Speech-to-Text para el modulo de traduccion.
# Usa el administrador centralizado STTQueueManager (instancia única de Whisper compartida
# con musicbot, evitando duplicar ~348 MB de RAM y el KeyError concurrente).

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from utils.audio_utils import pcm_48k_stereo_to_16k_mono_float32
from utils.stt_queue import STTStatus, stt_queue_manager

logger = logging.getLogger("musicbot.translator.stt")

# Frases que Whisper "alucina" con audio de silencio o ruido
HALLUCINATION_PATTERNS = {
    "thank you", "thanks for watching", "suscribete", "gracias",
    "like and subscribe", "see you next time", "bye", "...", ".",
}


async def transcribe(
    audio_data: np.ndarray,
    initial_prompt: str = "",
    is_cancelled_cb: Callable[[], bool] | None = None,
) -> dict:
    """
    Transcribe audio y detecta el idioma automaticamente usando la cola STT compartida.

    Returns:
        dict: {
            "text": str,
            "language": str,
            "confidence": float,
            "status": str
        }
    """
    duration_s = float(len(audio_data)) / 16000.0 if hasattr(audio_data, "__len__") else None
    result = await stt_queue_manager.transcribe(
        audio_data,
        language=None,  # auto-detect
        task="transcribe",
        initial_prompt=initial_prompt or None,
        hallucination_set=HALLUCINATION_PATTERNS,
        min_chars=2,
        audio_duration_s=duration_s,
        is_cancelled_cb=is_cancelled_cb,
        guard_profile="translate",
    )

    if result.status == STTStatus.OK:
        return {
            "text": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "status": result.status.value,
            "backend": result.backend,
            "model_load_s": result.model_load_s,
            "inference_s": result.inference_s,
            "queue_wait_s": result.queue_wait_s,
            "total_s": result.total_s,
        }

    if result.status == STTStatus.DROPPED_ANOMALOUS:
        logger.warning(
            "STT traductor descartado por política de anomalías (code=stt_anomalous_transcript_dropped, reason=%s).",
            result.anomaly_reason or "unknown",
        )
    elif result.status in (
        STTStatus.DROPPED_QUEUE_FULL,
        STTStatus.DROPPED_STALE,
        STTStatus.DROPPED_CANCELLED,
        STTStatus.DROPPED_OVERLOAD,
    ):
        logger.info("STT traductor descartado (%s): %s", result.status.value, result.error or "")
    elif result.status == STTStatus.ERROR:
        logger.error("STT traductor error (%s): %s", result.status.value, result.error or "")

    return {
        "text": "",
        "language": result.language,
        "confidence": 0.0,
        "status": result.status.value,
        "backend": result.backend,
        "model_load_s": result.model_load_s,
        "inference_s": result.inference_s,
        "queue_wait_s": result.queue_wait_s,
        "total_s": result.total_s,
    }


def preprocess_audio(raw_pcm: bytes | bytearray | memoryview, sample_rate: int = 48000) -> np.ndarray:
    """
    Convierte PCM raw de Discord (48kHz stereo int16) a float32 16kHz mono
    reutilizando el pipeline DSP compartido con resample_poly antialiasing.
    """
    return pcm_48k_stereo_to_16k_mono_float32(
        raw_pcm,
        orig_sr=sample_rate,
        target_sr=16000,
        channels=2,
    )
