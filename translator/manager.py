# translator/manager.py
#
# Orquestador principal del modulo de traduccion (Bloque 0A v3.3.13).

from __future__ import annotations

import asyncio
import collections
from dataclasses import dataclass
import logging
import os
import threading
import time
from typing import Any

import discord

from translator import stt, translate as tr, tts
from translator.audio_sink import TranslatorAudioSink
from translator.database import (
    get_user_settings,
    init_db,
    save_translation,
)
from translator.profile import build_whisper_prompt, get_voice_for_lang
from utils.audio_utils import zero_bytearray, zero_numpy_array
from utils.voice_session_manager import (
    SinkAcquisitionCancelledError,
    VoiceSessionManager,
    voice_session_manager,
)

logger = logging.getLogger("musicbot.translator.manager")

TTS_MAX_HOLD_S = 60.0
MAX_DEFERRED_TTS = 5
MAX_PENDING_SPEECH_PER_USER = 4
DTX_POLL_INTERVAL_S = 0.10


class TranslatorSession:
    """
    Sesion de traduccion para un guild.
    Comparte el VoiceRecvClient autoritativo del guild a traves de VoiceSessionManager.
    """

    def __init__(
        self,
        guild_id: int,
        bot: discord.Client,
        *,
        session_manager: VoiceSessionManager | None = None,
    ):
        self.guild_id = guild_id
        self.bot = bot
        self._vsm: VoiceSessionManager = session_manager or voice_session_manager
        self.voice_client: discord.VoiceClient | None = None
        self.sink: TranslatorAudioSink | None = None
        self._session_token: int | None = None
        self._listening_active: bool = False
        self._revoked: bool = False
        self._start_gen: int = 0
        self._stop_epoch: int = 0
        self._start_op_counter: int = 0
        self._active_op_id: int | None = None
        self._start_lock: asyncio.Lock = asyncio.Lock()
        self._active_users: set[int] = set()
        self._processing: set[int] = set()
        self._pending_speech: dict[int, collections.deque[bytearray]] = {}
        self.dropped_pending_utterances: int = 0
        self._speech_tasks: set[asyncio.Task[Any]] = set()
        self._tts_queue: asyncio.Queue[tuple[str, int, float, int]] = asyncio.Queue(
            maxsize=MAX_DEFERRED_TTS
        )
        self._tts_task: asyncio.Task[Any] | None = None
        self._dtx_poll_task: asyncio.Task[Any] | None = None
        self._text_channel_id: int | None = None

        # Métricas fail-closed thread-safe en cierre de loop
        self._closed_loop_metrics_lock = threading.Lock()
        self.dropped_after_callbacks_on_closed_loop: int = 0
        self._incomplete_close_reconciliations: list[
            tuple[int, int | None, int | None, str, float]
        ] = []

    def _record_dropped_after_on_closed_loop(
        self, guild_id: int, song_token: int | None, pb_token: int | None, *, reason: str
    ) -> None:
        entry = (guild_id, song_token, pb_token, reason, time.monotonic())
        with self._closed_loop_metrics_lock:
            self.dropped_after_callbacks_on_closed_loop += 1
            self._incomplete_close_reconciliations.append(entry)
        self._vsm.record_dropped_after_on_closed_loop(
            guild_id, song_token, pb_token, reason=reason
        )

    def get_incomplete_close_reconciliations(
        self,
    ) -> list[tuple[int, int | None, int | None, str, float]]:
        with self._closed_loop_metrics_lock:
            return list(self._incomplete_close_reconciliations)

    def _get_music_player(self):
        return getattr(self.bot, "_music_player", None)

    def _can_play_tts(self) -> bool:
        if self._revoked or not self._listening_active:
            return False
        current_vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        if not current_vc or not current_vc.is_connected():
            return False
        music_player = self._get_music_player()
        if music_player is not None:
            return bool(music_player.can_play_auxiliary_audio(self.guild_id))
        return not current_vc.is_playing() and not current_vc.is_paused()

    @staticmethod
    def _unlink_silent(path: str | None) -> None:
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except Exception:
                pass

    def _enqueue_tts(self, audio_path: str, user_id: int, job_token: int) -> None:
        item = (audio_path, user_id, time.monotonic(), job_token)
        if self._tts_queue.full():
            try:
                old_path, _, _, _ = self._tts_queue.get_nowait()
                self._tts_queue.task_done()
                self._unlink_silent(old_path)
            except Exception:
                pass
        try:
            self._tts_queue.put_nowait(item)
        except asyncio.QueueFull:
            self._unlink_silent(audio_path)

    def _clear_tts_queue(self) -> None:
        while not self._tts_queue.empty():
            try:
                old_path, _, _, _ = self._tts_queue.get_nowait()
                self._tts_queue.task_done()
                self._unlink_silent(old_path)
            except Exception:
                break

    # ── Inicio y fin de sesion ────────────────────────────────

    def _can_reuse_active_sink(self, voice_channel: Any) -> bool:
        if not self.is_active:
            return False
        vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        if vc is None or not bool(vc.is_connected()):
            return False
        vc_ch = getattr(vc, "channel", None)
        ch_id = getattr(voice_channel, "id", None)
        if vc_ch is not None and ch_id is not None and getattr(vc_ch, "id", None) != ch_id:
            return False
        return (
            self._vsm.get_active_owner(self.guild_id) == "translator"
            and self._vsm.get_active_token(self.guild_id) == self._session_token
        )

    async def start(
        self,
        voice_channel: discord.VoiceChannel,
        text_channel_id: int,
        *,
        join_ticket: TranslateJoinTicket | None = None,
        user_id: int | None = None,
    ):
        """Une o reutiliza el VoiceRecvClient del guild e instala el TranslatorAudioSink.

        Protege publicación y rollback por (op_id, _stop_epoch, join_ticket) para
        que una solicitud cancelada/fallida jamás borre el estado de otra más nueva (P1.5).
        """
        if join_ticket is not None and not is_translate_join_valid(join_ticket):
            raise SinkAcquisitionCancelledError(
                "Solicitud de traducción cancelada antes de iniciar."
            )

        music_player = self._get_music_player()
        base_stop_epoch = self._stop_epoch
        self._start_op_counter += 1
        op_id = self._start_op_counter

        def _is_req_valid() -> bool:
            if self._stop_epoch != base_stop_epoch:
                return False
            if join_ticket is not None:
                if not is_translate_join_valid(join_ticket):
                    return False
                if _sessions.get(self.guild_id) is not self:
                    return False
            return True

        # Camino rápido: reutilizar sink activo en el mismo canal sin interrumpir otros usuarios
        if self._can_reuse_active_sink(voice_channel):
            if not _is_req_valid():
                raise SinkAcquisitionCancelledError(
                    "Sesión de traducción cancelada antes de activarse."
                )
            if user_id is not None:
                self.add_user(user_id)
            release_pending_translate_join(join_ticket)
            return

        candidate_vc = await self._vsm.ensure_voice_client(
            voice_channel,
            require_receive=True,
            is_music_active_cb=music_player.is_music_active if music_player else None,
        )
        if not _is_req_valid():
            raise SinkAcquisitionCancelledError(
                "Sesión de traducción cancelada antes de activarse."
            )

        async with self._start_lock:
            if not _is_req_valid():
                raise SinkAcquisitionCancelledError(
                    "Sesión de traducción cancelada antes de activarse."
                )

            # Re-check bajo lock: si otra solicitud concurrente ya activó el sink, reutilizarlo
            if self._can_reuse_active_sink(voice_channel):
                if user_id is not None:
                    self.add_user(user_id)
                release_pending_translate_join(join_ticket)
                return

            loop = asyncio.get_running_loop()
            candidate_sink = TranslatorAudioSink(
                on_speech=self._on_speech,
                active_users=set(self._active_users),
                loop=loop,
            )
            acquired_token: int | None = None
            try:
                acquired_token = await self._vsm.acquire_sink(
                    guild_id=self.guild_id,
                    voice_client=candidate_vc,
                    owner_mode="translator",
                    sink=candidate_sink,
                    on_revoked=self._handle_sink_revoked,
                    is_request_valid=_is_req_valid,
                )
            except BaseException:
                # Limpiar exclusivamente los recursos locales de esta solicitud (P1.5)
                if acquired_token is not None and acquired_token != self._session_token:
                    try:
                        self._vsm.release_sink(self.guild_id, acquired_token, candidate_vc)
                    except Exception:
                        pass
                candidate_sink.cleanup()
                if self._active_op_id == op_id:
                    self._listening_active = False
                    self._session_token = None
                    self.sink = None
                    self._active_op_id = None
                raise

            if not _is_req_valid():
                if acquired_token != self._session_token:
                    try:
                        self._vsm.release_sink(self.guild_id, acquired_token, candidate_vc)
                    except Exception:
                        pass
                candidate_sink.cleanup()
                raise SinkAcquisitionCancelledError(
                    "Sesión de traducción cancelada antes de activarse."
                )

            # Compromiso atómico (sin awaits intermedios)
            prev_token = self._session_token
            if prev_token is not None and prev_token != acquired_token:
                self._vsm.release_sink(self.guild_id, prev_token, self.voice_client)

            self._revoked = False
            self.voice_client = candidate_vc
            self._text_channel_id = text_channel_id
            self.sink = candidate_sink
            self._session_token = acquired_token
            self._active_op_id = op_id
            self._listening_active = True
            if user_id is not None:
                self.add_user(user_id)
            release_pending_translate_join(join_ticket)

            if self._tts_task is None or self._tts_task.done():
                self._tts_task = asyncio.create_task(self._tts_player_loop())
            if self._dtx_poll_task is None or self._dtx_poll_task.done():
                self._dtx_poll_task = asyncio.create_task(self._dtx_poll_loop())

        logger.info(f"[Guild {self.guild_id}] Sesion de traduccion iniciada en {voice_channel.name}")

    async def _dtx_poll_loop(self) -> None:
        """Cierra emisiones abiertas cuando DTX impide la llegada de nuevos paquetes."""
        try:
            while self._listening_active and not self._revoked:
                await asyncio.sleep(DTX_POLL_INTERVAL_S)
                if self._listening_active and not self._revoked and self.sink is not None:
                    self.sink.poll_timeouts()
        except asyncio.CancelledError:
            return

    def _wipe_pending_speech(self, user_id: int | None = None) -> None:
        if user_id is None:
            for uid in list(self._pending_speech.keys()):
                q = self._pending_speech.pop(uid, None)
                if q:
                    while q:
                        zero_bytearray(q.popleft())
            return
        q = self._pending_speech.pop(user_id, None)
        if q:
            while q:
                zero_bytearray(q.popleft())

    def _handle_sink_revoked(self):
        """Llamado por VoiceSessionManager si /listen toma el control del sink."""
        self._start_gen += 1
        self._stop_epoch += 1
        self._revoked = True
        self._listening_active = False
        self._active_op_id = None
        self._session_token = None
        if self._dtx_poll_task and not self._dtx_poll_task.done():
            self._dtx_poll_task.cancel()
        self._dtx_poll_task = None
        self._wipe_pending_speech()
        if self.sink:
            self.sink.cleanup()
            self.sink = None
        self._clear_tts_queue()
        logger.info(f"[Guild {self.guild_id}] Sink de traduccion cedido a otra sesion.")

    async def stop(self):
        """Detiene la sesion de traduccion sin interrumpir música si sigue activa."""
        had_voice_ownership = (self._session_token is not None) or (self.voice_client is not None)
        self._start_gen += 1
        self._stop_epoch += 1
        self._revoked = True
        self._listening_active = False
        self._active_op_id = None
        self._active_users.clear()
        self._wipe_pending_speech()
        if self.sink is not None:
            self.sink.set_active_users(set())

        if self._dtx_poll_task and not self._dtx_poll_task.done():
            self._dtx_poll_task.cancel()
            try:
                await self._dtx_poll_task
            except asyncio.CancelledError:
                pass
        self._dtx_poll_task = None

        for stask in list(self._speech_tasks):
            if not stask.done():
                stask.cancel()
        if self._speech_tasks:
            await asyncio.gather(*list(self._speech_tasks), return_exceptions=True)
        self._speech_tasks.clear()

        if self._tts_task and not self._tts_task.done():
            self._tts_task.cancel()
            try:
                await self._tts_task
            except asyncio.CancelledError:
                pass
        self._tts_task = None
        self._clear_tts_queue()

        if self._session_token is not None:
            token = self._session_token
            self._session_token = None
            self._vsm.release_sink(self.guild_id, token, self.voice_client)
        elif self.sink:
            self.sink.cleanup()

        self.sink = None
        self._active_users.clear()
        self._wipe_pending_speech()

        music_player = self._get_music_player()
        vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        self.voice_client = None

        can_disc = self._vsm.can_disconnect(
            self.guild_id,
            requester_mode="translator",
            is_music_active_cb=music_player.is_music_active if music_player else None,
        )
        has_replacement_translator = (
            _sessions.get(self.guild_id) is not None
            or has_pending_translate_joins(self.guild_id)
        )
        if (
            had_voice_ownership
            and can_disc
            and not has_replacement_translator
            and vc is not None
            and not self._vsm.is_closing()
        ):
            await self._vsm.request_deferred_disconnect(
                self.guild_id, vc, on_disconnected_cb=None
            )
        else:
            logger.info(
                f"[Guild {self.guild_id}] Se mantiene VoiceClient conectado (música, cierre u otro modo activo)."
            )

        logger.info(f"[Guild {self.guild_id}] Sesion de traduccion detenida.")

    def add_user(self, user_id: int):
        self._active_users.add(user_id)
        if self.sink:
            self.sink.set_active_users(self._active_users)

    def remove_user(self, user_id: int):
        self._active_users.discard(user_id)
        self._wipe_pending_speech(user_id)
        if self.sink:
            self.sink.remove_user(user_id)
            self.sink.set_active_users(self._active_users)

    @property
    def is_active(self) -> bool:
        vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        return (
            self._listening_active
            and self._session_token is not None
            and self.sink is not None
            and vc is not None
            and bool(vc.is_connected())
        )

    # ── Validación centralizada y Pipeline STT -> TR -> TTS ──

    def _is_current(self, user_id: int, job_token: int | None) -> bool:
        return (
            not self._revoked
            and self._listening_active
            and job_token is not None
            and self._session_token == job_token
            and user_id in self._active_users
        )

    def _is_job_cancelled(self, user_id: int, session_token: int | None = None) -> bool:
        token_to_check = session_token if session_token is not None else self._session_token
        return not self._is_current(user_id, token_to_check)

    def _is_user_cancelled(self, user_id: int) -> bool:
        return self._is_job_cancelled(user_id, self._session_token)

    async def _on_speech(self, user_id: int, pcm_bytes: bytes | bytearray):
        """Callback del AudioSink al finalizar una frase.

        Separa la segmentación de la inferencia STT mediante una cola acotada por usuario
        y limpia con 0x00 los buffers mutables al completar o revocar.
        """
        pcm_ba = pcm_bytes if isinstance(pcm_bytes, bytearray) else bytearray(pcm_bytes)
        job_token = self._session_token
        if job_token is None or not self._is_current(user_id, job_token):
            zero_bytearray(pcm_ba)
            return

        if user_id in self._processing:
            q = self._pending_speech.setdefault(user_id, collections.deque())
            while len(q) >= MAX_PENDING_SPEECH_PER_USER:
                old = q.popleft()
                zero_bytearray(old)
                self.dropped_pending_utterances += 1
            q.append(pcm_ba)
            return

        self._processing.add(user_id)
        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._speech_tasks.add(cur_task)

        current_pcm: bytearray | None = pcm_ba
        try:
            while True:
                if current_pcm is None:
                    q = self._pending_speech.get(user_id)
                    if q and self._is_current(user_id, job_token):
                        current_pcm = q.popleft()
                        if not q:
                            self._pending_speech.pop(user_id, None)
                    else:
                        self._wipe_pending_speech(user_id)
                        break
                if not self._is_current(user_id, job_token):
                    zero_bytearray(current_pcm)
                    current_pcm = None
                    break
                audio_array = None
                try:
                    settings = await get_user_settings(user_id)
                    if not self._is_current(user_id, job_token):
                        return
                    target_lang = settings.get("target_lang", "es")
                    save_history_enabled = bool(settings.get("save_history", 0))

                    # 1. Preprocesamiento DSP fuera del event loop + STT en cola compartida
                    audio_array = await asyncio.to_thread(stt.preprocess_audio, current_pcm)
                    zero_bytearray(current_pcm)
                    current_pcm = None
                    whisper_prompt = await build_whisper_prompt(user_id) if save_history_enabled else ""
                    if not self._is_current(user_id, job_token):
                        return

                    stt_result = await stt.transcribe(
                        audio_array,
                        initial_prompt=whisper_prompt,
                        is_cancelled_cb=lambda: not self._is_current(user_id, job_token),
                    )
                    zero_numpy_array(audio_array)
                    audio_array = None
                    if not self._is_current(user_id, job_token):
                        return

                    text = stt_result["text"]
                    detected_lang = stt_result["language"]
                    confidence = stt_result["confidence"]

                    if not text or confidence < 0.3:
                        continue

                    logger.info(
                        "[%s] STT (%s): len=%d (conf=%.2f)",
                        user_id,
                        detected_lang,
                        len(text),
                        confidence,
                    )

                    if detected_lang == target_lang:
                        continue

                    # 2. Traduccion con glosario personal
                    tr_result = await tr.translate_text(
                        text=text,
                        target_lang=target_lang,
                        source_lang=detected_lang,
                        user_id=user_id,
                    )
                    if not self._is_current(user_id, job_token):
                        return

                    translated = tr_result["translated"]
                    if not translated:
                        continue

                    logger.info(
                        "[%s] TR (%s->%s): len=%d",
                        user_id,
                        detected_lang,
                        target_lang,
                        len(translated),
                    )

                    # 3. Enviar al canal de texto y revalidar antes de sintetizar
                    deferred = not self._can_play_tts()
                    await self._send_to_text_channel(
                        user_id, text, translated, detected_lang, target_lang, deferred_tts=deferred
                    )
                    if not self._is_current(user_id, job_token):
                        return

                    # 4. TTS (verificando vigencia tras sintetizar; borrar temporal si revocada)
                    voice_name = settings.get("voice_name") or get_voice_for_lang(target_lang)
                    audio_path = await tts.synthesize(translated, voice=voice_name)

                    if not self._is_current(user_id, job_token):
                        self._unlink_silent(audio_path)
                        return

                    if audio_path:
                        self._enqueue_tts(audio_path, user_id, job_token)

                    # 5. Revalidar vigencia de sesión Y consentimiento actualizado justo antes de persistir
                    if not save_history_enabled or not self._is_current(user_id, job_token):
                        continue

                    latest_settings = await get_user_settings(user_id)
                    if not bool(latest_settings.get("save_history", 0)) or not self._is_current(user_id, job_token):
                        continue

                    await save_translation(
                        user_id=user_id,
                        guild_id=self.guild_id,
                        original=text,
                        detected_lang=detected_lang,
                        translated=translated,
                        target_lang=target_lang,
                    )
                finally:
                    zero_bytearray(current_pcm)
                    current_pcm = None
                    zero_numpy_array(audio_array)
                    audio_array = None

        except asyncio.CancelledError:
            self._wipe_pending_speech(user_id)
            raise
        except Exception as e:
            logger.error(f"Error en pipeline de traduccion para {user_id}: {e}", exc_info=True)
        finally:
            zero_bytearray(current_pcm)
            if cur_task is not None:
                self._speech_tasks.discard(cur_task)
            self._processing.discard(user_id)
            if not self._is_current(user_id, job_token):
                self._wipe_pending_speech(user_id)

    # ── Reproduccion de TTS en cola con prioridad musical ────

    async def _tts_player_loop(self):
        """
        Reproduce TTS reservando el canal en VoiceSessionManager y validando vigencia
        con _is_current(user_id, job_token).
        """
        while True:
            try:
                audio_path, user_id, enqueued_at, job_token = await self._tts_queue.get()
                pb_token: int | None = None
                vc_selected: Any = None
                try:
                    expired = False
                    while True:
                        vc_selected = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
                        if (
                            not self._is_current(user_id, job_token)
                            or vc_selected is None
                            or not vc_selected.is_connected()
                            or (time.monotonic() - enqueued_at) > TTS_MAX_HOLD_S
                        ):
                            expired = True
                            break

                        pb_token = await self._vsm.acquire_tts_playback(
                            self.guild_id,
                            expected_vc=vc_selected,
                            can_play_cb=self._can_play_tts,
                        )
                        if pb_token is not None:
                            break
                        await asyncio.sleep(0.15)

                    if (
                        expired
                        or pb_token is None
                        or not self._is_current(user_id, job_token)
                        or (time.monotonic() - enqueued_at) > TTS_MAX_HOLD_S
                    ):
                        logger.debug(f"[{user_id}] Clip TTS descartado o expirado esperando turno.")
                        continue

                    source = None
                    try:
                        source = discord.FFmpegPCMAudio(audio_path)
                        done = asyncio.Event()
                        loop = asyncio.get_running_loop()

                        def _finish_in_loop(error: Exception | None) -> None:
                            if error:
                                logger.warning(f"[{user_id}] Error en stream TTS: {error}")
                            self._vsm.release_playback(self.guild_id, playback_token=pb_token)
                            if not done.is_set():
                                done.set()

                        def _after(error: Exception | None) -> None:
                            # Ejecutado en hilo de audio de discord.py: PROHIBIDO mutar asyncio o state.
                            if loop.is_closed():
                                self._record_dropped_after_on_closed_loop(
                                    self.guild_id,
                                    job_token,
                                    pb_token,
                                    reason="tts_loop_is_closed",
                                )
                                logger.warning(
                                    "Fail-closed TTS: event loop cerrado antes de after (guild=%s, pb_token=%s).",
                                    self.guild_id,
                                    pb_token,
                                )
                                return
                            try:
                                loop.call_soon_threadsafe(_finish_in_loop, error)
                            except RuntimeError as exc:
                                self._record_dropped_after_on_closed_loop(
                                    self.guild_id,
                                    job_token,
                                    pb_token,
                                    reason=f"tts_runtime_error:{exc}",
                                )
                                logger.warning(
                                    "Fail-closed TTS: call_soon_threadsafe falló (guild=%s, pb_token=%s): %s",
                                    self.guild_id,
                                    pb_token,
                                    exc,
                                )

                        vc_selected.play(source, after=_after)
                        await done.wait()
                    finally:
                        if source is not None:
                            cleanup_fn = getattr(source, "cleanup", None)
                            if callable(cleanup_fn):
                                try:
                                    cleanup_fn()
                                except Exception as cleanup_exc:
                                    logger.warning(
                                        f"[{user_id}] Error en cleanup() de fuente TTS: {cleanup_exc}"
                                    )
                finally:
                    if pb_token is not None:
                        try:
                            self._vsm.release_playback(self.guild_id, playback_token=pb_token)
                        except Exception:
                            pass
                    self._unlink_silent(audio_path)
                    self._tts_queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error en TTS player loop: {e}")

    async def _send_to_text_channel(
        self,
        user_id: int,
        original: str,
        translated: str,
        src_lang: str,
        tgt_lang: str,
        deferred_tts: bool = False,
    ):
        """Muestra la traduccion en el canal de texto."""
        if not self._text_channel_id:
            return
        guild = self.bot.get_guild(self.guild_id)
        if not guild:
            return
        channel = guild.get_channel(self._text_channel_id)
        if not channel:
            return

        try:
            embed = discord.Embed(color=discord.Color.blurple())
            embed.set_author(
                name=f"Translation ({src_lang.upper()} -> {tgt_lang.upper()})",
            )
            embed.add_field(name=f"Original ({src_lang})", value=f"*{original}*", inline=False)
            embed.add_field(name=f"Translated ({tgt_lang})", value=f"**{translated}**", inline=False)
            footer = f"Speaker: <@{user_id}>"
            if deferred_tts:
                footer += " | Audio TTS en cola (música activa)"
            embed.set_footer(text=footer)
            await channel.send(embed=embed)
        except Exception as e:
            logger.warning(f"No se pudo enviar embed de traduccion: {e}")


# ──────────────────────────────────────────────────────────────
# Registry global de sesiones (una por guild)
# ──────────────────────────────────────────────────────────────

@dataclass
class TranslateJoinTicket:
    guild_id: int
    user_id: int
    req_id: int
    channel_id: int
    base_gen: int
    cancelled: bool = False


_sessions: dict[int, TranslatorSession] = {}
_translate_req_counter: int = 0
_translate_user_gen: dict[tuple[int, int], int] = {}
_pending_translate_joins: dict[tuple[int, int], TranslateJoinTicket] = {}
_manager_closing_epoch: int = 0
_closing_all_depth: int = 0
_guild_destroy_epoch: dict[int, int] = {}


def begin_translate_join_request(
    guild_id: int, user_id: int, channel_id: int
) -> TranslateJoinTicket:
    """Registra síncronamente un ticket /translate join antes de defer() (P0.7)."""
    global _translate_req_counter
    key = (guild_id, user_id)
    prev = _pending_translate_joins.get(key)
    if prev is not None:
        prev.cancelled = True
    _translate_req_counter += 1
    ticket = TranslateJoinTicket(
        guild_id=guild_id,
        user_id=user_id,
        req_id=_translate_req_counter,
        channel_id=channel_id,
        base_gen=_translate_user_gen.get(key, 0),
    )
    _pending_translate_joins[key] = ticket
    return ticket


def is_translate_join_valid(ticket: TranslateJoinTicket | None) -> bool:
    if ticket is None or ticket.cancelled:
        return False
    key = (ticket.guild_id, ticket.user_id)
    return (
        _pending_translate_joins.get(key) is ticket
        and _translate_user_gen.get(key, 0) == ticket.base_gen
    )


def release_pending_translate_join(ticket: TranslateJoinTicket | None) -> None:
    if ticket is None:
        return
    key = (ticket.guild_id, ticket.user_id)
    if _pending_translate_joins.get(key) is ticket:
        _pending_translate_joins.pop(key, None)


def has_pending_translate_joins(guild_id: int) -> bool:
    return any(
        (not t.cancelled) and gid == guild_id
        for (gid, _uid), t in _pending_translate_joins.items()
    )


def _cancel_guild_pending_joins(guild_id: int) -> None:
    for key in [k for k in _pending_translate_joins.keys() if k[0] == guild_id]:
        t = _pending_translate_joins.pop(key, None)
        if t is not None:
            t.cancelled = True


def mark_translate_leave_request(guild_id: int, user_id: int) -> tuple[bool, int]:
    """Invalida síncronamente tickets pendientes y revoca usuario en el sink antes de defer()."""
    key = (guild_id, user_id)
    prev = _pending_translate_joins.pop(key, None)
    was_pending = prev is not None
    if prev is not None:
        prev.cancelled = True
    stop_gen = _translate_user_gen.get(key, 0) + 1
    _translate_user_gen[key] = stop_gen

    was_active_user = False
    session = _sessions.get(guild_id)
    if session is not None:
        was_active_user = user_id in session._active_users
        session.remove_user(user_id)
    return (was_pending or was_active_user), stop_gen


async def reconcile_empty_session(
    guild_id: int,
    *,
    expected_session: TranslatorSession | None = None,
) -> bool:
    """Despublica y detiene de forma segura una sesión vacía sin joins pendientes (P1.6).

    Verifica identidad, ausencia de usuarios/joins pendientes, token, op_id y stop_epoch
    síncronamente antes de despublicar de _sessions, evitando destruir una sesión nueva
    que llegue durante await session.stop().
    """
    session = _sessions.get(guild_id)
    if session is None:
        return False
    if expected_session is not None and session is not expected_session:
        return False
    if session._active_users or has_pending_translate_joins(guild_id):
        return False

    expected_token = session._session_token
    expected_op_id = session._active_op_id
    expected_stop_epoch = session._stop_epoch
    if (
        _sessions.get(guild_id) is not session
        or session._active_users
        or has_pending_translate_joins(guild_id)
        or session._session_token != expected_token
        or session._active_op_id != expected_op_id
        or session._stop_epoch != expected_stop_epoch
    ):
        return False

    _guild_destroy_epoch[guild_id] = _guild_destroy_epoch.get(guild_id, 0) + 1
    _sessions.pop(guild_id, None)
    await session.stop()
    return True


async def finalize_translate_leave(guild_id: int, user_id: int, *, stop_gen: int) -> bool:
    """Destruye la sesión solo si no quedan usuarios ni joins pendientes y nadie re-ingresó."""
    key = (guild_id, user_id)
    if _translate_user_gen.get(key, 0) > stop_gen:
        return False
    return await reconcile_empty_session(guild_id)


async def get_or_create_session(
    guild_id: int,
    bot: discord.Client,
    *,
    join_ticket: TranslateJoinTicket | None = None,
    session_manager: VoiceSessionManager | None = None,
) -> TranslatorSession:
    """Obtiene o crea de forma atómica la única TranslatorSession autoritativa del guild (P0.8).

    Ejecuta await init_db() fuera de lock para permitir solapamiento real de llamadas
    concurrentes y revalida épocas de cierre/destrucción, ticket y _sessions sin awaits
    intermedios antes de publicar.
    """
    if _closing_all_depth > 0:
        raise SinkAcquisitionCancelledError(
            "Creación de sesión de traducción cancelada por cierre global."
        )
    if join_ticket is not None and not is_translate_join_valid(join_ticket):
        raise SinkAcquisitionCancelledError(
            "Solicitud de traducción cancelada antes de crear la sesión."
        )

    existing = _sessions.get(guild_id)
    if existing is not None:
        return existing

    base_close_epoch = _manager_closing_epoch
    base_destroy_epoch = _guild_destroy_epoch.get(guild_id, 0)
    await init_db()

    # Sección crítica síncrona (cero awaits): atómica en el event loop asyncio
    if (
        _closing_all_depth > 0
        or _manager_closing_epoch != base_close_epoch
        or _guild_destroy_epoch.get(guild_id, 0) != base_destroy_epoch
    ):
        raise SinkAcquisitionCancelledError(
            "Creación de sesión de traducción cancelada por cierre concurrente."
        )
    if join_ticket is not None and not is_translate_join_valid(join_ticket):
        raise SinkAcquisitionCancelledError(
            "Solicitud de traducción cancelada antes de crear la sesión."
        )

    existing = _sessions.get(guild_id)
    if existing is not None:
        return existing

    session = TranslatorSession(guild_id, bot, session_manager=session_manager)
    _sessions[guild_id] = session
    return session


async def get_session(guild_id: int) -> TranslatorSession | None:
    return _sessions.get(guild_id)


async def destroy_session(guild_id: int):
    _guild_destroy_epoch[guild_id] = _guild_destroy_epoch.get(guild_id, 0) + 1
    _cancel_guild_pending_joins(guild_id)
    session = _sessions.pop(guild_id, None)
    if session:
        await session.stop()


async def close_all_sessions() -> None:
    """Detiene y limpia todas las sesiones activas de traducción antes de cerrar el bot."""
    global _manager_closing_epoch, _closing_all_depth
    _closing_all_depth += 1
    _manager_closing_epoch += 1
    try:
        affected_gids = set(_sessions.keys()) | {
            gid for (gid, _uid) in _pending_translate_joins.keys()
        }
        for gid in affected_gids:
            _guild_destroy_epoch[gid] = _guild_destroy_epoch.get(gid, 0) + 1
        for key in list(_pending_translate_joins.keys()):
            t = _pending_translate_joins.pop(key, None)
            if t is not None:
                t.cancelled = True
        gids = list(_sessions.keys())
        for gid in gids:
            session = _sessions.pop(gid, None)
            if session is not None:
                try:
                    await session.stop()
                except Exception as exc:
                    logger.warning("[Guild %s] Error cerrando sesión de traducción: %s", gid, exc)
    finally:
        _closing_all_depth -= 1
