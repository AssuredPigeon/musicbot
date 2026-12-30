# modules/voice_processor.py
#
# Pipeline de transcripción de audio.
#
# Motor primario : Cola STT centralizada (utils/stt_queue.py) con instancia única lazy de Whisper
# Motor fallback : OpenAI API (activado via WHISPER_USE_API=true en .env)
#
# Flujo:
#   1. smart_record_audio() -> WAV 16kHz mono
#   2. transcribe_audio()   -> STTQueueManager -> texto
#   3. IntentProcessor      -> intent + entities

from __future__ import annotations

import os
import logging
import tempfile
import wave
from typing import Callable

import numpy as np

import config
from utils.audio_utils import save_audio_to_file, zero_numpy_array
from utils.stt_queue import STTStatus, stt_queue_manager
from utils.transcript_guard import evaluate_transcript
from utils.voice_telemetry import UtteranceTelemetryContext, emit_utterance_telemetry
from utils.help_diagnostics import emit_help_diagnostic, is_help_diagnostics_enabled
from modules.intent_processor import IntentProcessor

logger = logging.getLogger('musicbot.voice')

intent_processor = IntentProcessor()

# Prompt musical en español validado para mejorar vocabulario de comandos de voz
_VOICE_COMMANDS_PROMPT = (
    "Pausa, reproduce, detén, continúa la música, reanuda, salta, "
    "pausa la música, siguiente canción, volumen cincuenta, música relajante, cola, ayuda."
)

_INVALID_TRANSCRIPTIONS = {
    "", "gracias", "thank you", "thanks", "música", "music",
    "subtítulos realizados por la comunidad de amara.org",
    "suscríbete al canal", "subtitles by the amara.org community",
}

_openai_client = None


def _load_openai_client():
    """Carga el cliente de OpenAI para la API (solo una vez, bajo demanda)."""
    global _openai_client
    if _openai_client is None:
        api_key = config.OPENAI_API_KEY
        if not api_key:
            logger.warning("OPENAI_API_KEY no definida. El modo API no estará disponible.")
            return None
        try:
            from openai import AsyncOpenAI
            _openai_client = AsyncOpenAI(api_key=api_key)
            logger.info("Cliente OpenAI inicializado.")
        except ImportError:
            logger.error("openai no está instalado. Instálalo con: pip install openai")
        except Exception as e:
            logger.error("No se pudo inicializar el cliente OpenAI (%s).", type(e).__name__)
    return _openai_client


def _probe_wav_duration_s(audio_path: str) -> float | None:
    """Obtiene duración aproximada de un archivo WAV local sin cargar todo en RAM."""
    try:
        with wave.open(audio_path, "rb") as wf:
            rate = wf.getframerate()
            if rate <= 0:
                return None
            return float(wf.getnframes()) / float(rate)
    except Exception:
        return None


async def _transcribe_with_local(
    audio_path: str,
    language: str = "es",
    is_cancelled_cb: Callable[[], bool] | None = None,
    *,
    audio_duration_s: float | None = None,
) -> str | None:
    """
    Transcribe usando el administrador centralizado STTQueueManager (instancia única lazy).
    """
    dur = audio_duration_s if audio_duration_s is not None else _probe_wav_duration_s(audio_path)
    result = await stt_queue_manager.transcribe(
        audio_path,
        language=language,
        task="transcribe",
        initial_prompt=_VOICE_COMMANDS_PROMPT,
        hallucination_set=_INVALID_TRANSCRIPTIONS,
        min_chars=3,
        audio_duration_s=dur,
        is_cancelled_cb=is_cancelled_cb,
        guard_profile="voice",
    )

    if result.status == STTStatus.OK:
        return result.text

    if result.status == STTStatus.DROPPED_ANOMALOUS:
        logger.warning(
            "Transcripción local descartada por política de anomalías (code=stt_anomalous_transcript_dropped, reason=%s).",
            result.anomaly_reason or "unknown",
        )
    elif result.status in (
        STTStatus.DROPPED_QUEUE_FULL,
        STTStatus.DROPPED_STALE,
        STTStatus.DROPPED_CANCELLED,
        STTStatus.DROPPED_OVERLOAD,
    ):
        logger.info("Transcripción descartada por cola STT (%s): %s", result.status.value, result.error or "")
    elif result.status == STTStatus.ERROR:
        logger.error("Error STT local: %s", result.error)
    return None


async def _transcribe_with_api(audio_path: str, language: str = "es") -> str | None:
    """
    Transcribe usando la API de OpenAI Whisper (whisper-1).
    Solo se usa si WHISPER_USE_API=true en .env.
    """
    client = _load_openai_client()
    if client is None:
        return None

    try:
        with open(audio_path, "rb") as audio_file:
            response = await client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language=language,
                prompt=_VOICE_COMMANDS_PROMPT,
            )
        text = response.text.strip()
        return text if text else None
    except Exception as e:
        logger.error("Error en transcripción via OpenAI API (%s).", type(e).__name__)
        return None


async def transcribe_audio(
    audio_path: str,
    language: str = "es",
    is_cancelled_cb: Callable[[], bool] | None = None,
    *,
    audio_duration_s: float | None = None,
) -> str | None:
    """
    Selecciona el motor de transcripción según configuración explícita:
      - WHISPER_USE_API=false -> STTQueueManager local (NUNCA hace fallback a API externa)
      - WHISPER_USE_API=true  -> OpenAI API explícita (fallback API -> local solo si API falla;
        NO hace fallback cuando una transcripción válida técnicamente es rechazada por política P1.22).
    """
    if not os.path.exists(audio_path):
        logger.warning(f"Archivo de audio no encontrado: {audio_path}")
        return None

    dur = audio_duration_s if audio_duration_s is not None else _probe_wav_duration_s(audio_path)

    if config.WHISPER_USE_API:
        logger.debug("Usando OpenAI API para transcripción.")
        text = await _transcribe_with_api(audio_path, language)
        if text:
            guard_dec = evaluate_transcript(text, profile="voice", duration_s=dur)
            if not guard_dec.allowed:
                logger.warning(
                    "Transcripción API descartada por política de anomalías "
                    "(code=stt_anomalous_transcript_dropped, profile=voice, reason=%s, text_len=%d, duration_s=%s).",
                    guard_dec.reason,
                    guard_dec.metrics.get("text_len", 0),
                    guard_dec.metrics.get("duration_s"),
                )
                return None
            return text
        logger.warning("API falló, intentando con cola STT local como fallback...")
        return await _transcribe_with_local(
            audio_path,
            language=language,
            is_cancelled_cb=is_cancelled_cb,
            audio_duration_s=dur,
        )

    logger.debug("Usando STTQueueManager local para transcripción.")
    return await _transcribe_with_local(
        audio_path,
        language=language,
        is_cancelled_cb=is_cancelled_cb,
        audio_duration_s=dur,
    )


def _is_valid_transcription(
    text: str | None, *, duration_s: float | None = None
) -> bool:
    """Filtra transcripciones vacías, alucinaciones comunes o salidas anómalas (P1.22)."""
    if not text:
        return False
    cleaned = text.lower().strip(" .,!?")
    if cleaned in _INVALID_TRANSCRIPTIONS:
        logger.debug("Transcripción filtrada por filtro de alucinación (len=%d)", len(text))
        return False
    if len(cleaned) < 3:
        return False
    guard_dec = evaluate_transcript(text, profile="voice", duration_s=duration_s)
    if not guard_dec.allowed:
        logger.warning(
            "Transcripción rechazada por guarda P1.22 (code=stt_anomalous_transcript_dropped, reason=%s, text_len=%d).",
            guard_dec.reason,
            guard_dec.metrics.get("text_len", 0),
        )
        return False
    return True


async def process_audio_file(
    audio_path: str,
    user_id: int,
    is_cancelled_cb: Callable[[], bool] | None = None,
) -> dict | None:
    """
    Pipeline completo: archivo WAV -> STTQueueManager -> intent + entities.
    """
    if not os.path.exists(audio_path):
        logger.warning(f"Archivo de audio no encontrado: {audio_path}")
        return None

    try:
        audio_duration_s = _probe_wav_duration_s(audio_path)
        try:
            transcription = await transcribe_audio(
                audio_path,
                is_cancelled_cb=is_cancelled_cb,
                audio_duration_s=audio_duration_s,
            )
        finally:
            try:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
            except Exception:
                pass

        if is_cancelled_cb is not None and is_cancelled_cb():
            logger.info("Comando descartado para usuario %s: sesión cancelada.", user_id)
            return None

        if not _is_valid_transcription(transcription, duration_s=audio_duration_s):
            logger.info("Transcripción inválida o vacía para usuario %s.", user_id)
            return None

        logger.info("[Usuario %s] Transcripción recibida (len=%d).", user_id, len(transcription or ""))
        intent_result = await intent_processor.process_text(transcription)
        logger.info(
            "[Usuario %s] Intent: %s | Entidades: %d",
            user_id,
            intent_result["intent"],
            len(intent_result["entities"]),
        )

        return {
            "transcription": transcription,
            "intent": intent_result["intent"],
            "entities": intent_result["entities"],
        }

    except Exception as e:
        logger.error("Error procesando audio para usuario %s (%s).", user_id, type(e).__name__)
        return None


async def process_audio_array(
    audio_array: np.ndarray,
    user_id: int,
    *,
    language: str = "es",
    is_cancelled_cb: Callable[[], bool] | None = None,
    telemetry_ctx: UtteranceTelemetryContext | None = None,
) -> dict | None:
    """
    Pipeline en RAM (sin archivos temporales cuando STT local está activo):
    float32 mono 16 kHz -> STTQueueManager -> intent + entities.
    """
    tmp_path: str | None = None
    stt_status_label = "api"
    stt_qwait_ms: float | None = None
    stt_load_ms: float | None = None
    stt_inf_ms: float | None = None
    stt_total_ms: float | None = None
    stt_avg_logprob: float | None = None
    stt_no_speech_prob: float | None = None
    stt_compression_ratio: float | None = None
    try:
        if is_cancelled_cb is not None and is_cancelled_cb():
            return None

        duration_s = float(len(audio_array)) / 16_000.0 if hasattr(audio_array, "__len__") else None
        if config.WHISPER_USE_API:
            tmp_file = tempfile.NamedTemporaryFile(prefix=f"user_{user_id}_", suffix=".wav", delete=False)
            tmp_path = tmp_file.name
            tmp_file.close()
            if not save_audio_to_file(audio_array, sample_rate=16_000, file_path=tmp_path):
                return None
            transcription = await transcribe_audio(
                tmp_path,
                language=language,
                is_cancelled_cb=is_cancelled_cb,
                audio_duration_s=duration_s,
            )
            stt_status_label = "ok" if transcription else "empty_or_error"
        else:
            result = await stt_queue_manager.transcribe(
                audio_array,
                language=language,
                task="transcribe",
                initial_prompt=_VOICE_COMMANDS_PROMPT,
                hallucination_set=_INVALID_TRANSCRIPTIONS,
                min_chars=3,
                audio_duration_s=duration_s,
                is_cancelled_cb=is_cancelled_cb,
                guard_profile="voice",
            )
            stt_status_label = result.status.value
            stt_qwait_ms = max(0.0, float(result.queue_wait_s) * 1000.0)
            stt_load_ms = max(0.0, float(result.model_load_s) * 1000.0)
            stt_inf_ms = max(0.0, float(result.inference_s) * 1000.0)
            stt_total_ms = max(0.0, float(result.total_s) * 1000.0)
            stt_avg_logprob = result.avg_logprob
            stt_no_speech_prob = result.no_speech_prob
            stt_compression_ratio = result.compression_ratio
            if result.status == STTStatus.OK:
                transcription = result.text
            else:
                if result.status == STTStatus.DROPPED_ANOMALOUS:
                    logger.warning(
                        "Transcripción en RAM descartada por política de anomalías "
                        "(code=stt_anomalous_transcript_dropped, reason=%s).",
                        result.anomaly_reason or "unknown",
                    )
                elif result.status in (
                    STTStatus.DROPPED_QUEUE_FULL,
                    STTStatus.DROPPED_STALE,
                    STTStatus.DROPPED_CANCELLED,
                    STTStatus.DROPPED_OVERLOAD,
                ):
                    logger.info(
                        "Transcripción descartada por cola STT (%s): %s",
                        result.status.value,
                        result.error or "",
                    )
                elif result.status == STTStatus.ERROR:
                    logger.error("Error STT local: %s", result.error)
                transcription = None

        if is_cancelled_cb is not None and is_cancelled_cb():
            logger.info("Comando descartado para usuario %s: sesión cancelada.", user_id)
            return None

        if not _is_valid_transcription(transcription, duration_s=duration_s):
            logger.info("Transcripción inválida o vacía para usuario %s.", user_id)
            if telemetry_ctx is not None:
                emit_utterance_telemetry(
                    telemetry_ctx,
                    stt_status=stt_status_label,
                    stt_queue_wait_ms=stt_qwait_ms,
                    stt_model_load_ms=stt_load_ms,
                    stt_inference_ms=stt_inf_ms,
                    stt_total_ms=stt_total_ms,
                    intent="none",
                )
            if is_help_diagnostics_enabled():
                emit_help_diagnostic(
                    text=None,
                    intent="none",
                    parser_stage=(
                        f"stt_{stt_status_label}"
                        if stt_status_label not in ("ok", "api")
                        else "invalid_transcription"
                    ),
                    prompt_text=_VOICE_COMMANDS_PROMPT,
                    avg_logprob=stt_avg_logprob,
                    no_speech_prob=stt_no_speech_prob,
                    compression_ratio=stt_compression_ratio,
                    stt_status=stt_status_label,
                    session_token=telemetry_ctx.session_token if telemetry_ctx else None,
                    participant_slot=telemetry_ctx.participant_slot if telemetry_ctx else None,
                    utterance_idx=telemetry_ctx.utterance_idx if telemetry_ctx else None,
                )
            return None

        logger.info("[Usuario %s] Transcripción recibida (len=%d).", user_id, len(transcription or ""))
        intent_result, parser_stage = intent_processor.classify_with_diagnostics(transcription)
        logger.info(
            "[Usuario %s] Intent: %s | Entidades: %d",
            user_id,
            intent_result["intent"],
            len(intent_result["entities"]),
        )
        if telemetry_ctx is not None:
            emit_utterance_telemetry(
                telemetry_ctx,
                stt_status=stt_status_label,
                stt_queue_wait_ms=stt_qwait_ms,
                stt_model_load_ms=stt_load_ms,
                stt_inference_ms=stt_inf_ms,
                stt_total_ms=stt_total_ms,
                intent=intent_result["intent"],
            )
        if is_help_diagnostics_enabled():
            emit_help_diagnostic(
                text=transcription,
                intent=intent_result["intent"],
                parser_stage=parser_stage,
                prompt_text=_VOICE_COMMANDS_PROMPT,
                avg_logprob=stt_avg_logprob,
                no_speech_prob=stt_no_speech_prob,
                compression_ratio=stt_compression_ratio,
                stt_status=stt_status_label,
                session_token=telemetry_ctx.session_token if telemetry_ctx else None,
                participant_slot=telemetry_ctx.participant_slot if telemetry_ctx else None,
                utterance_idx=telemetry_ctx.utterance_idx if telemetry_ctx else None,
            )
        return {
            "transcription": transcription,
            "intent": intent_result["intent"],
            "entities": intent_result["entities"],
        }
    except Exception as e:
        logger.error("Error procesando audio en RAM para usuario %s (%s).", user_id, type(e).__name__)
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        zero_numpy_array(audio_array)


async def capture_and_process_voice(
    user_id: int,
    guild_id: int,
    voice_receiver,
    is_cancelled_cb: Callable[[], bool] | None = None,
) -> tuple | None:
    """Captura voz real usando el VoiceReceiver y la procesa con la cola STT única."""
    try:
        capture_arr_fn = getattr(voice_receiver, "capture_utterance_audio", None)
        if callable(capture_arr_fn):
            audio_array = await capture_arr_fn(user_id, is_cancelled_cb=is_cancelled_cb)
            if audio_array is None:
                return None
            pop_tel_fn = getattr(voice_receiver, "pop_last_utterance_telemetry", None)
            telemetry_ctx = pop_tel_fn(user_id) if callable(pop_tel_fn) else None
            result = await process_audio_array(
                audio_array,
                user_id,
                is_cancelled_cb=is_cancelled_cb,
                telemetry_ctx=telemetry_ctx,
            )
            if not result:
                return None
            return result["transcription"], result["intent"], result["entities"]

        audio_path = await voice_receiver.smart_record_audio(user_id)
        if not audio_path:
            return None

        result = await process_audio_file(audio_path, user_id, is_cancelled_cb=is_cancelled_cb)
        if not result:
            return None

        return result["transcription"], result["intent"], result["entities"]

    except Exception as e:
        logger.error("Error capturando/procesando voz para usuario %s (%s).", user_id, type(e).__name__)
        return None
