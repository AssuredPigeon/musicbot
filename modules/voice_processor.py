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
from typing import Callable

import numpy as np

import config
from utils.audio_utils import save_audio_to_file, zero_numpy_array
from utils.stt_queue import STTStatus, stt_queue_manager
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


async def _transcribe_with_local(
    audio_path: str,
    language: str = "es",
    is_cancelled_cb: Callable[[], bool] | None = None,
) -> str | None:
    """
    Transcribe usando el administrador centralizado STTQueueManager (instancia única lazy).
    """
    result = await stt_queue_manager.transcribe(
        audio_path,
        language=language,
        task="transcribe",
        initial_prompt=_VOICE_COMMANDS_PROMPT,
        hallucination_set=_INVALID_TRANSCRIPTIONS,
        min_chars=3,
        is_cancelled_cb=is_cancelled_cb,
    )

    if result.status == STTStatus.OK:
        return result.text

    if result.status in (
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
) -> str | None:
    """
    Selecciona el motor de transcripción según configuración explícita:
      - WHISPER_USE_API=false -> STTQueueManager local (NUNCA hace fallback a API externa)
      - WHISPER_USE_API=true  -> OpenAI API explícita (fallback API -> local si falla)
    """
    if not os.path.exists(audio_path):
        logger.warning(f"Archivo de audio no encontrado: {audio_path}")
        return None

    if config.WHISPER_USE_API:
        logger.debug("Usando OpenAI API para transcripción.")
        text = await _transcribe_with_api(audio_path, language)
        if text:
            return text
        logger.warning("API falló, intentando con cola STT local como fallback...")
        return await _transcribe_with_local(audio_path, language=language, is_cancelled_cb=is_cancelled_cb)

    logger.debug("Usando STTQueueManager local para transcripción.")
    return await _transcribe_with_local(audio_path, language=language, is_cancelled_cb=is_cancelled_cb)


def _is_valid_transcription(text: str | None) -> bool:
    """Filtra transcripciones vacías o alucinaciones comunes de Whisper."""
    if not text:
        return False
    cleaned = text.lower().strip(" .,!?")
    if cleaned in _INVALID_TRANSCRIPTIONS:
        logger.debug("Transcripción filtrada por filtro de alucinación (len=%d)", len(text))
        return False
    if len(cleaned) < 3:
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
        try:
            transcription = await transcribe_audio(audio_path, is_cancelled_cb=is_cancelled_cb)
        finally:
            try:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
            except Exception:
                pass

        if is_cancelled_cb is not None and is_cancelled_cb():
            logger.info("Comando descartado para usuario %s: sesión cancelada.", user_id)
            return None

        if not _is_valid_transcription(transcription):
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
) -> dict | None:
    """
    Pipeline en RAM (sin archivos temporales cuando STT local está activo):
    float32 mono 16 kHz -> STTQueueManager -> intent + entities.
    """
    tmp_path: str | None = None
    try:
        if is_cancelled_cb is not None and is_cancelled_cb():
            return None

        if config.WHISPER_USE_API:
            tmp_file = tempfile.NamedTemporaryFile(prefix=f"user_{user_id}_", suffix=".wav", delete=False)
            tmp_path = tmp_file.name
            tmp_file.close()
            if not save_audio_to_file(audio_array, sample_rate=16_000, file_path=tmp_path):
                return None
            transcription = await transcribe_audio(
                tmp_path, language=language, is_cancelled_cb=is_cancelled_cb
            )
        else:
            duration_s = float(len(audio_array)) / 16_000.0 if hasattr(audio_array, "__len__") else None
            result = await stt_queue_manager.transcribe(
                audio_array,
                language=language,
                task="transcribe",
                initial_prompt=_VOICE_COMMANDS_PROMPT,
                hallucination_set=_INVALID_TRANSCRIPTIONS,
                min_chars=3,
                audio_duration_s=duration_s,
                is_cancelled_cb=is_cancelled_cb,
            )
            if result.status == STTStatus.OK:
                transcription = result.text
            else:
                if result.status in (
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

        if not _is_valid_transcription(transcription):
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
            result = await process_audio_array(
                audio_array, user_id, is_cancelled_cb=is_cancelled_cb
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
