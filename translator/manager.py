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
from utils.audio_segmentation import TRANSLATOR_ENDPOINTING_CONFIG
from utils.audio_utils import (
    run_dsp_with_buffer_ownership,
    zero_bytearray,
    zero_numpy_array,
)
from utils.voice_session_manager import (
    SinkAcquisitionCancelledError,
    VoiceSessionManager,
    voice_session_manager,
)
from utils.voice_transport_gate import BarrierState, DEFAULT_BARRIER_TIMEOUT_S

logger = logging.getLogger("musicbot.translator.manager")

TTS_MAX_HOLD_S = 60.0
MAX_DEFERRED_TTS = 5
MAX_PENDING_SPEECH_PER_USER = 4
DTX_POLL_INTERVAL_S = 0.10


@dataclass
class _ActiveTTSPlayback:
    user_id: int
    job_token: int
    consent_gen: int | None
    playback_token: int
    voice_client: Any
    done_event: asyncio.Event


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
        max_pending_speech_per_user: int = MAX_PENDING_SPEECH_PER_USER,
        max_pending_speech_bytes_per_user: int = TRANSLATOR_ENDPOINTING_CONFIG.max_user_buffer_bytes,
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
        self._user_consent_gen: dict[int, int] = {}
        self._processing: set[int] = set()
        self._active_workers: dict[tuple[int, int], asyncio.Task[Any]] = {}
        self._pending_speech: dict[tuple[int, int], collections.deque[bytearray]] = {}
        self._pending_speech_bytes: dict[tuple[int, int], int] = {}
        self._inflight_speech_bytes: dict[tuple[int, int], int] = {}
        self._dsp_inflight_lock = threading.Lock()
        self._dsp_inflight_seq: int = 0
        self._dsp_inflight_ops: dict[int, tuple[tuple[int, int], int]] = {}
        self.max_pending_speech_per_user: int = max(1, int(max_pending_speech_per_user))
        self.max_pending_speech_bytes_per_user: int = max(1, int(max_pending_speech_bytes_per_user))
        self.dropped_pending_utterances: int = 0
        self.dropped_pending_bytes: int = 0
        self._speech_tasks: set[asyncio.Task[Any]] = set()
        self._tts_queue: asyncio.Queue[tuple[Any, ...]] = asyncio.Queue(
            maxsize=MAX_DEFERRED_TTS
        )
        self._tts_task: asyncio.Task[Any] | None = None
        self._dtx_poll_task: asyncio.Task[Any] | None = None
        self._text_channel_id: int | None = None
        self._authorized_voice_channel_id: int | None = None
        self._user_text_channels: dict[tuple[int, int], int] = {}
        self._user_transport_epochs: dict[tuple[int, int], int] = {}
        self._active_tts: _ActiveTTSPlayback | None = None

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

    def _enqueue_tts(
        self,
        audio_path: str,
        user_id: int,
        job_token: int,
        consent_gen: int | None = None,
        transport_epoch: int | None = None,
    ) -> None:
        item = (audio_path, user_id, time.monotonic(), job_token, consent_gen, transport_epoch)
        if self._tts_queue.full():
            try:
                old_item = self._tts_queue.get_nowait()
                self._tts_queue.task_done()
                self._unlink_silent(old_item[0])
            except Exception:
                pass
        try:
            self._tts_queue.put_nowait(item)
        except asyncio.QueueFull:
            self._unlink_silent(audio_path)

    def _clear_tts_queue(self) -> None:
        while not self._tts_queue.empty():
            try:
                old_item = self._tts_queue.get_nowait()
                self._tts_queue.task_done()
                self._unlink_silent(old_item[0])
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
                authorized = await self.add_user_async(user_id, text_channel_id=text_channel_id)
                if not authorized or not _is_req_valid():
                    self.remove_user(user_id)
                    raise SinkAcquisitionCancelledError(
                        "No se pudo activar la autorización de transporte para traducción."
                    )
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
                    authorized = await self.add_user_async(
                        user_id, text_channel_id=text_channel_id
                    )
                    if not authorized or not _is_req_valid():
                        self.remove_user(user_id)
                        raise SinkAcquisitionCancelledError(
                            "No se pudo activar la autorización de transporte para traducción."
                        )
                release_pending_translate_join(join_ticket)
                return

            loop = asyncio.get_running_loop()
            candidate_sink = TranslatorAudioSink(
                on_speech=self._on_speech,
                active_users=set(self._active_users),
                loop=loop,
                pass_generation=True,
                owner_tracks_inflight=True,
            )
            for uid, gen in self._user_consent_gen.items():
                candidate_sink.sync_user_generation(uid, gen)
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
            self._authorized_voice_channel_id = getattr(voice_channel, "id", None)
            self.sink = candidate_sink
            self._session_token = acquired_token
            self._active_op_id = op_id
            self._listening_active = True
            if user_id is not None:
                authorized = await self.add_user_async(user_id, text_channel_id=text_channel_id)
                if not authorized or not _is_req_valid():
                    self.remove_user(user_id)
                    if self._session_token == acquired_token:
                        self._session_token = None
                        self._listening_active = False
                        self.sink = None
                    self._vsm.release_sink(self.guild_id, acquired_token, candidate_vc)
                    raise SinkAcquisitionCancelledError(
                        "No se pudo activar la autorización de transporte para traducción."
                    )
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

    def _wipe_pending_speech(
        self,
        user_id: int | None = None,
        *,
        exact_key: tuple[int, int] | None = None,
        max_gen_exclusive: int | None = None,
    ) -> None:
        if exact_key is not None:
            q = self._pending_speech.pop(exact_key, None)
            self._pending_speech_bytes.pop(exact_key, None)
            if q:
                while q:
                    zero_bytearray(q.popleft())
            return

        for key in list(self._pending_speech.keys()):
            k_uid, k_gen = key
            if user_id is not None and k_uid != user_id:
                continue
            if max_gen_exclusive is not None and k_gen >= max_gen_exclusive:
                continue
            q = self._pending_speech.pop(key, None)
            self._pending_speech_bytes.pop(key, None)
            if q:
                while q:
                    zero_bytearray(q.popleft())

    def _cancel_user_workers(
        self,
        user_id: int,
        *,
        max_gen_exclusive: int | None = None,
    ) -> None:
        try:
            cur_task = asyncio.current_task()
        except RuntimeError:
            cur_task = None
        for (k_uid, k_gen), task in list(self._active_workers.items()):
            if k_uid != user_id:
                continue
            if max_gen_exclusive is not None and k_gen >= max_gen_exclusive:
                continue
            if not task.done() and task is not cur_task:
                task.cancel()

    def _bump_all_consent_generations(self) -> None:
        tracked = (
            set(self._active_users)
            | set(self._user_consent_gen.keys())
            | {uid for (uid, _g) in self._pending_speech.keys()}
            | {uid for (uid, _g) in self._active_workers.keys()}
        )
        for uid in tracked:
            self._user_consent_gen[uid] = self._user_consent_gen.get(uid, 0) + 1

    def _stop_active_tts_if_matches(
        self,
        *,
        user_id: int | None = None,
        max_gen_exclusive: int | None = None,
    ) -> bool:
        """Detiene exclusivamente el clip TTS activo que coincida con usuario/generación y token (P0.14)."""
        active = self._active_tts
        if active is None:
            return False
        if user_id is not None and active.user_id != user_id:
            return False
        if (
            max_gen_exclusive is not None
            and active.consent_gen is not None
            and active.consent_gen >= max_gen_exclusive
        ):
            return False
        if (
            self._vsm.get_playback_owner(self.guild_id) != "tts"
            or self._vsm.get_playback_token(self.guild_id) != active.playback_token
        ):
            return False

        self._active_tts = None
        self._vsm.release_playback(
            self.guild_id,
            playback_token=active.playback_token,
            owner="tts",
        )
        stop_fn = getattr(active.voice_client, "stop", None)
        if callable(stop_fn):
            try:
                stop_fn()
            except Exception as exc:
                logger.warning(
                    "Error deteniendo clip TTS revocado (code=tts_stop_error, guild=%s, user=%s, exc=%s).",
                    self.guild_id,
                    active.user_id,
                    type(exc).__name__,
                )
        if not active.done_event.is_set():
            active.done_event.set()
        return True

    def _handle_sink_revoked(self):
        """Llamado por VoiceSessionManager si /listen toma el control del sink."""
        self._start_gen += 1
        self._stop_epoch += 1
        self._revoked = True
        self._listening_active = False
        self._active_op_id = None
        self._session_token = None
        self._bump_all_consent_generations()
        self._user_text_channels.clear()
        self._user_transport_epochs.clear()
        self._text_channel_id = None
        self._authorized_voice_channel_id = None
        self._stop_active_tts_if_matches()
        if self._dtx_poll_task and not self._dtx_poll_task.done():
            self._dtx_poll_task.cancel()
        self._dtx_poll_task = None
        self._wipe_pending_speech()
        try:
            cur_task = asyncio.current_task()
        except RuntimeError:
            cur_task = None
        for task in list(self._active_workers.values()):
            if not task.done() and task is not cur_task:
                task.cancel()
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
        self._bump_all_consent_generations()
        self._active_users.clear()
        self._user_text_channels.clear()
        self._user_transport_epochs.clear()
        self._text_channel_id = None
        self._authorized_voice_channel_id = None
        self._stop_active_tts_if_matches()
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

    async def add_user_async(
        self,
        user_id: int,
        *,
        text_channel_id: int | None = None,
        timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
    ) -> bool:
        """Autoriza o cambia destino de usuario con barrera P0.17 preservando idempotencia P0.13."""
        is_new_authorization = user_id not in self._active_users
        cur_gen = self._user_consent_gen.get(user_id, 0)
        cur_ch = self._user_text_channels.get((user_id, cur_gen))
        destination_changed = (
            (not is_new_authorization)
            and (text_channel_id is not None)
            and (cur_ch != text_channel_id)
        )
        vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        cur_epoch = (
            self._vsm.get_voice_transport_epoch(self.guild_id, voice_client=vc)
            if vc is not None
            else None
        )
        bound_epoch = self._user_transport_epochs.get((user_id, cur_gen))
        transport_desynced = (vc is not None) and (
            (not self._vsm.is_voice_user_authorized(self.guild_id, user_id, voice_client=vc))
            or (cur_epoch is not None and bound_epoch is not None and cur_epoch != bound_epoch)
        )
        if not is_new_authorization and not destination_changed and not transport_desynced:
            return True

        committed_epoch = cur_epoch
        if vc is not None:
            state = await self._vsm.authorize_voice_user(
                self.guild_id,
                user_id,
                text_channel_id=text_channel_id,
                voice_client=vc,
                timeout=timeout,
            )
            if state is not BarrierState.COMMITTED:
                return False
            committed_epoch = self._vsm.get_voice_transport_epoch(self.guild_id, voice_client=vc)

        self.add_user(
            user_id,
            text_channel_id=text_channel_id,
            force_gen_bump=transport_desynced,
            transport_epoch=committed_epoch,
        )
        return True

    def add_user(
        self,
        user_id: int,
        *,
        text_channel_id: int | None = None,
        force_gen_bump: bool = False,
        transport_epoch: int | None = None,
    ):
        is_new_authorization = user_id not in self._active_users
        cur_gen = self._user_consent_gen.get(user_id, 0)
        cur_ch = self._user_text_channels.get((user_id, cur_gen))
        destination_changed = (
            (not is_new_authorization)
            and (text_channel_id is not None)
            and (cur_ch != text_channel_id)
        )
        if is_new_authorization or destination_changed or force_gen_bump:
            new_gen = cur_gen + 1
            if self.sink is not None:
                new_gen = max(new_gen, self.sink.get_user_generation(user_id) + 1)
            self._user_consent_gen[user_id] = new_gen
            if destination_changed or force_gen_bump:
                for k in [
                    k for k in self._user_text_channels.keys() if k[0] == user_id and k[1] < new_gen
                ]:
                    self._user_text_channels.pop(k, None)
                for k in [
                    k for k in self._user_transport_epochs.keys() if k[0] == user_id and k[1] < new_gen
                ]:
                    self._user_transport_epochs.pop(k, None)
                self._stop_active_tts_if_matches(user_id=user_id, max_gen_exclusive=new_gen)
                self._wipe_pending_speech(user_id, max_gen_exclusive=new_gen)
                self._cancel_user_workers(user_id, max_gen_exclusive=new_gen)
            if text_channel_id is not None:
                bound_ch = text_channel_id
            elif force_gen_bump and not is_new_authorization:
                bound_ch = cur_ch
            elif is_new_authorization:
                bound_ch = self._text_channel_id
            else:
                bound_ch = None
            if bound_ch is not None:
                self._user_text_channels[(user_id, new_gen)] = bound_ch
            eff_epoch = transport_epoch
            if eff_epoch is None:
                vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
                if vc is not None:
                    eff_epoch = self._vsm.get_voice_transport_epoch(self.guild_id, voice_client=vc)
            if eff_epoch is not None:
                self._user_transport_epochs[(user_id, new_gen)] = eff_epoch
        else:
            new_gen = cur_gen
            if transport_epoch is not None and (user_id, new_gen) not in self._user_transport_epochs:
                self._user_transport_epochs[(user_id, new_gen)] = transport_epoch
        self._active_users.add(user_id)
        if self.sink:
            self.sink.sync_user_generation(user_id, new_gen)
            self.sink.set_active_users(self._active_users)

    def remove_user(self, user_id: int):
        vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        if vc is not None:
            self._vsm.revoke_voice_user_sync(self.guild_id, user_id, voice_client=vc)
        new_gen = self._user_consent_gen.get(user_id, 0) + 1
        if self.sink is not None:
            new_gen = max(new_gen, self.sink.get_user_generation(user_id) + 1)
        self._user_consent_gen[user_id] = new_gen
        self._active_users.discard(user_id)
        for k in [k for k in self._user_text_channels.keys() if k[0] == user_id]:
            self._user_text_channels.pop(k, None)
        for k in [k for k in self._user_transport_epochs.keys() if k[0] == user_id]:
            self._user_transport_epochs.pop(k, None)
        self._stop_active_tts_if_matches(user_id=user_id, max_gen_exclusive=new_gen)
        self._wipe_pending_speech(user_id, max_gen_exclusive=new_gen)
        self._cancel_user_workers(user_id, max_gen_exclusive=new_gen)
        if self.sink:
            self.sink.remove_user(user_id)
            self.sink.sync_user_generation(user_id, new_gen)
            self.sink.set_active_users(self._active_users)

    def get_user_consent_generation(self, user_id: int) -> int:
        return self._user_consent_gen.get(user_id, 0)

    @staticmethod
    def _array_nbytes(arr: Any) -> int:
        nbytes = getattr(arr, "nbytes", None)
        if isinstance(nbytes, int) and nbytes >= 0:
            return nbytes
        return 0

    def get_memory_stats(self, user_id: int | None = None) -> dict[str, int]:
        """Contabilidad de buffers de audio gestionados por el traductor.

        Incluye segmentador (activo + pendiente), cola de despacho/handoff del sink,
        cola interna _pending_speech y payload en vuelo (PCM bytearray o ndarray.nbytes).
        No representa el RSS total del proceso CPython.
        """
        sink_active = 0
        sink_pending = 0
        cb_pending = 0
        if self.sink is not None:
            if user_id is not None:
                bd = self.sink.get_user_buffer_breakdown(user_id)
                sink_active = bd["active_buffered_bytes"]
                sink_pending = bd["pending_utterance_bytes"]
                cb_pending = bd["pending_callback_bytes"]
            else:
                st = self.sink.get_stats()
                sink_active = st.get("active_buffered_bytes", 0)
                sink_pending = st.get("pending_utterance_bytes", 0)
                cb_pending = st.get("pending_callback_bytes", 0)

        if user_id is not None:
            q_bytes = sum(
                b for (uid, _g), b in self._pending_speech_bytes.items() if uid == user_id
            )
            inflight_b = sum(
                b for (uid, _g), b in self._inflight_speech_bytes.items() if uid == user_id
            )
            with self._dsp_inflight_lock:
                inflight_b += sum(
                    b for (uid, _g), b in self._dsp_inflight_ops.values() if uid == user_id
                )
        else:
            q_bytes = sum(self._pending_speech_bytes.values())
            inflight_b = sum(self._inflight_speech_bytes.values())
            with self._dsp_inflight_lock:
                inflight_b += sum(b for _k, b in self._dsp_inflight_ops.values())

        return {
            "sink_active_bytes": sink_active,
            "sink_pending_bytes": sink_pending,
            "pending_callback_bytes": cb_pending,
            "pending_queue_bytes": q_bytes,
            "inflight_bytes": inflight_b,
            "total_bytes": sink_active + sink_pending + cb_pending + q_bytes + inflight_b,
        }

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

    def _is_user_in_authorized_voice_channel(self, user_id: int) -> bool:
        """Verifica pertenencia física actual al canal de voz autorizado cuando hay canal fijado (P1.17)."""
        auth_ch_id = self._authorized_voice_channel_id
        if auth_ch_id is None:
            return True
        vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        if vc is None or not bool(vc.is_connected()):
            return False
        vc_ch = getattr(vc, "channel", None)
        vc_ch_id = getattr(vc_ch, "id", None) if vc_ch is not None else None
        if vc_ch_id is None or vc_ch_id != auth_ch_id:
            return False
        if callable(getattr(self.bot, "get_guild", None)):
            guild = self.bot.get_guild(self.guild_id)
            if guild is None:
                return False
            if callable(getattr(guild, "get_member", None)):
                member = guild.get_member(user_id)
                if member is None:
                    return False
                m_voice = getattr(member, "voice", None)
                m_ch = getattr(m_voice, "channel", None) if m_voice is not None else None
                m_ch_id = getattr(m_ch, "id", None) if m_ch is not None else None
                if m_ch_id is None or m_ch_id != auth_ch_id:
                    return False
        return True

    def _is_current(
        self,
        user_id: int,
        job_token: int | None,
        consent_gen: int | None = None,
        transport_epoch: int | None = None,
    ) -> bool:
        if (
            self._revoked
            or not self._listening_active
            or job_token is None
            or self._session_token != job_token
            or user_id not in self._active_users
        ):
            return False
        if consent_gen is not None and self._user_consent_gen.get(user_id, 0) != consent_gen:
            return False
        if not self._is_user_in_authorized_voice_channel(user_id):
            return False
        vc = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
        if vc is not None:
            if not self._vsm.is_voice_user_authorized(self.guild_id, user_id, voice_client=vc):
                return False
            cur_epoch = self._vsm.get_voice_transport_epoch(self.guild_id, voice_client=vc)
            if cur_epoch is not None:
                eff_gen = (
                    consent_gen
                    if consent_gen is not None
                    else self._user_consent_gen.get(user_id, 0)
                )
                expected_epoch = (
                    transport_epoch
                    if transport_epoch is not None
                    else self._user_transport_epochs.get((user_id, eff_gen))
                )
                if expected_epoch is not None and cur_epoch != expected_epoch:
                    return False
        return True

    def _is_job_cancelled(
        self,
        user_id: int,
        session_token: int | None = None,
        consent_gen: int | None = None,
        transport_epoch: int | None = None,
    ) -> bool:
        token_to_check = session_token if session_token is not None else self._session_token
        return not self._is_current(user_id, token_to_check, consent_gen, transport_epoch)

    def _is_user_cancelled(self, user_id: int) -> bool:
        return self._is_job_cancelled(user_id, self._session_token)

    def _enqueue_pending_speech(self, wkey: tuple[int, int], pcm_ba: bytearray) -> None:
        pcm_len = len(pcm_ba)
        if pcm_len > self.max_pending_speech_bytes_per_user:
            zero_bytearray(pcm_ba)
            self.dropped_pending_utterances += 1
            self.dropped_pending_bytes += pcm_len
            return

        q = self._pending_speech.setdefault(wkey, collections.deque())
        cur_bytes = self._pending_speech_bytes.get(wkey, 0)
        while q and (
            len(q) >= self.max_pending_speech_per_user
            or (cur_bytes + pcm_len) > self.max_pending_speech_bytes_per_user
        ):
            old = q.popleft()
            old_len = len(old)
            zero_bytearray(old)
            cur_bytes = max(0, cur_bytes - old_len)
            self.dropped_pending_utterances += 1
            self.dropped_pending_bytes += old_len

        q.append(pcm_ba)
        self._pending_speech_bytes[wkey] = cur_bytes + pcm_len

    async def _on_speech(
        self,
        user_id: int,
        pcm_bytes: bytes | bytearray,
        *,
        consent_gen: int | None = None,
    ):
        """Callback del AudioSink al finalizar una frase.

        Aísla cada autorización por (user_id, consent_gen) (P0.9), preserva FIFO
        ante errores recuperables por emisión (P1.7) y acota cola por cantidad y bytes (P1.8).
        """
        pcm_ba = pcm_bytes if isinstance(pcm_bytes, bytearray) else bytearray(pcm_bytes)
        job_token = self._session_token
        effective_gen = (
            self._user_consent_gen.get(user_id, 0) if consent_gen is None else int(consent_gen)
        )
        job_transport_epoch = self._user_transport_epochs.get((user_id, effective_gen))
        if job_transport_epoch is None:
            vc_cur = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
            if vc_cur is not None:
                job_transport_epoch = self._vsm.get_voice_transport_epoch(
                    self.guild_id, voice_client=vc_cur
                )
        if job_token is None or not self._is_current(
            user_id, job_token, effective_gen, job_transport_epoch
        ):
            zero_bytearray(pcm_ba)
            return

        wkey = (user_id, effective_gen)
        existing_worker = self._active_workers.get(wkey)
        if existing_worker is not None and not existing_worker.done():
            self._enqueue_pending_speech(wkey, pcm_ba)
            return

        cur_task = asyncio.current_task()
        if cur_task is not None:
            self._active_workers[wkey] = cur_task
            self._speech_tasks.add(cur_task)
        self._processing.add(user_id)

        current_pcm: bytearray | None = pcm_ba
        try:
            while True:
                if current_pcm is None:
                    q = self._pending_speech.get(wkey)
                    if q and self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                        current_pcm = q.popleft()
                        rem = max(0, self._pending_speech_bytes.get(wkey, 0) - len(current_pcm))
                        if rem > 0 and q:
                            self._pending_speech_bytes[wkey] = rem
                        else:
                            self._pending_speech_bytes.pop(wkey, None)
                        if not q:
                            self._pending_speech.pop(wkey, None)
                    else:
                        self._wipe_pending_speech(exact_key=wkey)
                        break

                if not self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                    zero_bytearray(current_pcm)
                    current_pcm = None
                    self._wipe_pending_speech(exact_key=wkey)
                    break

                self._inflight_speech_bytes[wkey] = len(current_pcm)
                audio_array = None
                try:
                    settings = await get_user_settings(user_id)
                    if not self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                        self._wipe_pending_speech(exact_key=wkey)
                        return
                    target_lang = settings.get("target_lang", "es")
                    save_history_enabled = bool(settings.get("save_history", 0))

                    # 1. Preprocesamiento DSP con propiedad exclusiva de buffer y contabilidad thread-safe (P1.18)
                    pcm_owned = current_pcm
                    current_pcm = None
                    pcm_len = len(pcm_owned)
                    with self._dsp_inflight_lock:
                        self._dsp_inflight_seq += 1
                        dsp_op_id = self._dsp_inflight_seq
                        self._dsp_inflight_ops[dsp_op_id] = (wkey, pcm_len)
                    self._inflight_speech_bytes.pop(wkey, None)

                    def _release_dsp_op(op_id: int = dsp_op_id) -> None:
                        with self._dsp_inflight_lock:
                            self._dsp_inflight_ops.pop(op_id, None)

                    audio_array = await run_dsp_with_buffer_ownership(
                        pcm_owned,
                        stt.preprocess_audio,
                        on_release=_release_dsp_op,
                    )
                    arr_bytes = self._array_nbytes(audio_array)
                    if arr_bytes > 0:
                        self._inflight_speech_bytes[wkey] = arr_bytes
                    else:
                        self._inflight_speech_bytes.pop(wkey, None)
                    _release_dsp_op()
                    whisper_prompt = await build_whisper_prompt(user_id) if save_history_enabled else ""
                    if not self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                        self._wipe_pending_speech(exact_key=wkey)
                        return

                    stt_result = await stt.transcribe(
                        audio_array,
                        initial_prompt=whisper_prompt,
                        is_cancelled_cb=lambda: not self._is_current(
                            user_id, job_token, effective_gen, job_transport_epoch
                        ),
                    )
                    zero_numpy_array(audio_array)
                    audio_array = None
                    self._inflight_speech_bytes.pop(wkey, None)
                    if not self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                        self._wipe_pending_speech(exact_key=wkey)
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
                    if not self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                        self._wipe_pending_speech(exact_key=wkey)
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

                    # 3. Enviar al canal de texto del usuario/generación y revalidar antes de sintetizar (P0.13)
                    deferred = not self._can_play_tts()
                    await self._send_to_text_channel(
                        user_id,
                        text,
                        translated,
                        detected_lang,
                        target_lang,
                        deferred_tts=deferred,
                        job_token=job_token,
                        consent_gen=effective_gen,
                        transport_epoch=job_transport_epoch,
                    )
                    if not self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                        self._wipe_pending_speech(exact_key=wkey)
                        return

                    # 4. TTS (verificando vigencia tras sintetizar; borrar temporal si revocada)
                    voice_name = settings.get("voice_name") or get_voice_for_lang(target_lang)
                    audio_path = await tts.synthesize(translated, voice=voice_name)

                    if not self._is_current(user_id, job_token, effective_gen, job_transport_epoch):
                        self._unlink_silent(audio_path)
                        self._wipe_pending_speech(exact_key=wkey)
                        return

                    if audio_path:
                        self._enqueue_tts(
                            audio_path, user_id, job_token, effective_gen, job_transport_epoch
                        )

                    # 5. Revalidar vigencia de sesión, generación Y consentimiento antes de persistir
                    if not save_history_enabled or not self._is_current(
                        user_id, job_token, effective_gen, job_transport_epoch
                    ):
                        continue

                    latest_settings = await get_user_settings(user_id)
                    if not bool(latest_settings.get("save_history", 0)) or not self._is_current(
                        user_id, job_token, effective_gen, job_transport_epoch
                    ):
                        continue

                    await save_translation(
                        user_id=user_id,
                        guild_id=self.guild_id,
                        original=text,
                        detected_lang=detected_lang,
                        translated=translated,
                        target_lang=target_lang,
                    )
                except asyncio.CancelledError:
                    self._wipe_pending_speech(exact_key=wkey)
                    raise
                except Exception as e:
                    # Error recuperable aislado a esta emisión: preserva FIFO para las pendientes (P1.7)
                    # Sanitizado (P0.12): no registrar str(e) ni traceback que puedan contener transcripciones.
                    logger.error(
                        "Error en pipeline de traduccion para %s (gen=%s): %s",
                        user_id,
                        effective_gen,
                        type(e).__name__,
                    )
                finally:
                    zero_bytearray(current_pcm)
                    current_pcm = None
                    self._inflight_speech_bytes.pop(wkey, None)
                    zero_numpy_array(audio_array)
                    audio_array = None

        finally:
            zero_bytearray(current_pcm)
            self._inflight_speech_bytes.pop(wkey, None)
            self._wipe_pending_speech(exact_key=wkey)
            if cur_task is not None:
                self._speech_tasks.discard(cur_task)
                if self._active_workers.get(wkey) is cur_task:
                    self._active_workers.pop(wkey, None)
            else:
                self._active_workers.pop(wkey, None)
            if not any(
                uid == user_id and not task.done()
                for (uid, _g), task in self._active_workers.items()
            ):
                self._processing.discard(user_id)

    # ── Reproduccion de TTS en cola con prioridad musical ────

    def _make_tts_after_callback(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        playback: _ActiveTTSPlayback,
    ):
        """Fábrica aislada por reproducción para evitar captura tardía de variables del bucle (P0.14)."""
        callback_lock = threading.Lock()
        callback_state = {"called": False}

        def _finish_in_loop(error: Exception | None) -> None:
            if error:
                logger.warning(
                    "Error en stream TTS (code=tts_stream_error, guild=%s, user=%s, exc=%s).",
                    self.guild_id,
                    playback.user_id,
                    type(error).__name__,
                )
            self._vsm.release_playback(
                self.guild_id,
                playback_token=playback.playback_token,
                owner="tts",
            )
            if self._active_tts is playback:
                self._active_tts = None
            if not playback.done_event.is_set():
                playback.done_event.set()

        def _after(error: Exception | None) -> None:
            # Ejecutado en hilo de audio de discord.py: PROHIBIDO mutar asyncio o state.
            with callback_lock:
                if callback_state["called"]:
                    return
                callback_state["called"] = True
            if loop.is_closed():
                self._record_dropped_after_on_closed_loop(
                    self.guild_id,
                    playback.job_token,
                    playback.playback_token,
                    reason="tts_loop_is_closed",
                )
                logger.warning(
                    "Fail-closed TTS: event loop cerrado antes de after (guild=%s, pb_token=%s).",
                    self.guild_id,
                    playback.playback_token,
                )
                return
            try:
                loop.call_soon_threadsafe(_finish_in_loop, error)
            except RuntimeError as exc:
                self._record_dropped_after_on_closed_loop(
                    self.guild_id,
                    playback.job_token,
                    playback.playback_token,
                    reason=f"tts_runtime_error:{type(exc).__name__}",
                )
                logger.warning(
                    "Fail-closed TTS: call_soon_threadsafe falló (code=tts_loop_callback_error, guild=%s, pb_token=%s, exc=%s).",
                    self.guild_id,
                    playback.playback_token,
                    type(exc).__name__,
                )

        return _after

    async def _tts_player_loop(self):
        """
        Reproduce TTS reservando el canal en VoiceSessionManager y validando vigencia
        con _is_current(user_id, job_token, consent_gen).
        """
        while True:
            try:
                item = await self._tts_queue.get()
                if len(item) == 6:
                    audio_path, user_id, enqueued_at, job_token, consent_gen, transport_epoch = item
                else:
                    audio_path, user_id, enqueued_at, job_token, consent_gen = item
                    transport_epoch = None
                pb_token: int | None = None
                vc_selected: Any = None
                try:
                    expired = False
                    while True:
                        vc_selected = self._vsm.voice_clients.get(self.guild_id) or self.voice_client
                        if (
                            not self._is_current(user_id, job_token, consent_gen, transport_epoch)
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
                        or not self._is_current(user_id, job_token, consent_gen, transport_epoch)
                        or (time.monotonic() - enqueued_at) > TTS_MAX_HOLD_S
                    ):
                        logger.debug(f"[{user_id}] Clip TTS descartado o expirado esperando turno.")
                        continue

                    source = None
                    active_tts: _ActiveTTSPlayback | None = None
                    try:
                        if not self._is_current(user_id, job_token, consent_gen, transport_epoch):
                            logger.debug("[%s] Clip TTS revocado justo antes de play().", user_id)
                            continue
                        source = discord.FFmpegPCMAudio(audio_path)
                        done = asyncio.Event()
                        loop = asyncio.get_running_loop()

                        active_tts = _ActiveTTSPlayback(
                            user_id=user_id,
                            job_token=job_token,
                            consent_gen=consent_gen,
                            playback_token=pb_token,
                            voice_client=vc_selected,
                            done_event=done,
                        )
                        after_cb = self._make_tts_after_callback(
                            loop=loop,
                            playback=active_tts,
                        )
                        self._active_tts = active_tts
                        vc_selected.play(source, after=after_cb)
                        await done.wait()
                    finally:
                        if active_tts is not None and self._active_tts is active_tts:
                            self._active_tts = None
                        if source is not None:
                            cleanup_fn = getattr(source, "cleanup", None)
                            if callable(cleanup_fn):
                                try:
                                    cleanup_fn()
                                except Exception as cleanup_exc:
                                    logger.warning(
                                        "Error en cleanup() de fuente TTS (code=tts_cleanup_error, guild=%s, user=%s, exc=%s).",
                                        self.guild_id,
                                        user_id,
                                        type(cleanup_exc).__name__,
                                    )
                finally:
                    if pb_token is not None:
                        try:
                            self._vsm.release_playback(
                                self.guild_id,
                                playback_token=pb_token,
                                owner="tts",
                            )
                        except Exception:
                            pass
                    self._unlink_silent(audio_path)
                    self._tts_queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    "Error en TTS player loop (code=tts_loop_error, guild=%s, exc=%s).",
                    self.guild_id,
                    type(e).__name__,
                )

    async def _send_to_text_channel(
        self,
        user_id: int,
        original: str,
        translated: str,
        src_lang: str,
        tgt_lang: str,
        deferred_tts: bool = False,
        *,
        job_token: int | None = None,
        consent_gen: int | None = None,
        transport_epoch: int | None = None,
    ):
        """Muestra la traduccion exclusivamente en el canal de texto vinculado a (user_id, consent_gen) (P0.13)."""
        effective_gen = (
            self._user_consent_gen.get(user_id, 0) if consent_gen is None else int(consent_gen)
        )
        if job_token is not None and not self._is_current(
            user_id, job_token, effective_gen, transport_epoch
        ):
            return
        target_channel_id = self._user_text_channels.get((user_id, effective_gen))
        if not target_channel_id:
            return
        guild = self.bot.get_guild(self.guild_id)
        if not guild:
            return
        channel = guild.get_channel(target_channel_id)
        if not channel:
            return
        ch_guild = getattr(channel, "guild", None)
        if ch_guild is not None and getattr(ch_guild, "id", None) != self.guild_id:
            return
        if callable(getattr(guild, "get_member", None)) and callable(
            getattr(channel, "permissions_for", None)
        ):
            member = guild.get_member(user_id)
            if member is not None:
                perms = channel.permissions_for(member)
                if (
                    getattr(perms, "view_channel", None) is False
                    or getattr(perms, "read_messages", None) is False
                ):
                    return

        if job_token is not None and not self._is_current(
            user_id, job_token, effective_gen, transport_epoch
        ):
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
            logger.warning(
                "No se pudo enviar embed de traduccion (code=translation_delivery_error, guild=%s, user=%s, exc=%s).",
                self.guild_id,
                user_id,
                type(e).__name__,
            )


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


async def handle_voice_state_update(member: Any, before: Any, after: Any) -> bool:
    """Revoca al usuario en traducción si abandona o cambia de canal de voz (P1.17)."""
    guild_id = getattr(getattr(member, "guild", None), "id", None)
    user_id = getattr(member, "id", None)
    if guild_id is None or user_id is None:
        return False
    before_ch_id = getattr(getattr(before, "channel", None), "id", None)
    after_ch_id = getattr(getattr(after, "channel", None), "id", None)
    if before_ch_id == after_ch_id:
        return False

    session = _sessions.get(guild_id)
    ticket = _pending_translate_joins.get((guild_id, user_id))
    if session is not None:
        bot_user = getattr(session.bot, "user", None)
        if bot_user is not None and user_id == getattr(bot_user, "id", None):
            return False
    is_active = session is not None and user_id in session._active_users
    if not is_active and ticket is None:
        return False

    expected_ch_id = (
        session._authorized_voice_channel_id
        if session is not None and session._authorized_voice_channel_id is not None
        else (getattr(ticket, "channel_id", None) if ticket is not None else None)
    )
    if after_ch_id is None or (expected_ch_id is not None and after_ch_id != expected_ch_id):
        had, stop_gen = mark_translate_leave_request(guild_id, user_id)
        if had:
            await finalize_translate_leave(guild_id, user_id, stop_gen=stop_gen)
        return True
    return False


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
