# translator/audio_sink.py
#
# AudioSink de Discord para el modulo de traduccion.
# Reutiliza AudioSegmenter (endpointing, onset multi-frame, pre-roll, DTX y borrado 0x00)
# con el perfil conversacional TRANSLATOR_ENDPOINTING_CONFIG.

from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
from typing import Any

import discord

from utils.audio_segmentation import (
    AudioSegmenter,
    EndpointingConfig,
    SegmentedUtterance,
    TRANSLATOR_ENDPOINTING_CONFIG,
)
from utils.audio_utils import zero_bytearray
from utils.voice_session_manager import AudioSinkBase, VoiceDataType, voice_session_manager

logger = logging.getLogger("musicbot.translator.sink")

# Parametros publicos de referencia (Bloque B: alineados con TRANSLATOR_ENDPOINTING_CONFIG)
DISCORD_SAMPLE_RATE = 48000   # Hz
DISCORD_CHANNELS = 2          # Stereo
BYTES_PER_SAMPLE = 2          # int16
SILENCE_THRESHOLD = TRANSLATOR_ENDPOINTING_CONFIG.vad_threshold
MIN_SPEECH_SECONDS = TRANSLATOR_ENDPOINTING_CONFIG.min_speech_ms / 1000.0
MAX_SPEECH_SECONDS = TRANSLATOR_ENDPOINTING_CONFIG.max_utterance_s
SILENCE_SECONDS = TRANSLATOR_ENDPOINTING_CONFIG.trailing_silence_ms / 1000.0
DEFAULT_MAX_BUFFER_BYTES = TRANSLATOR_ENDPOINTING_CONFIG.max_user_buffer_bytes


class TranslatorAudioSink(AudioSinkBase):
    """
    Captura audio de multiples usuarios en el canal de voz usando AudioSegmenter.
    Cuando detecta el fin de una frase (silencio o DTX), despacha la emision al event loop.
    """

    def __init__(
        self,
        on_speech,
        active_users: set[int] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
        endpointing_config: EndpointingConfig | None = None,
        *,
        pass_generation: bool = False,
    ):
        super().__init__()
        self.on_speech = on_speech
        self._pass_generation: bool = bool(pass_generation)
        self.active_users: set[int] | None = set(active_users) if active_users is not None else None
        self.max_buffer_bytes: int = max(4, int(max_buffer_bytes))
        base_cfg = endpointing_config or TRANSLATOR_ENDPOINTING_CONFIG
        if base_cfg.max_user_buffer_bytes != self.max_buffer_bytes:
            cfg = dataclasses.replace(base_cfg, max_user_buffer_bytes=self.max_buffer_bytes)
        else:
            cfg = base_cfg
        self._endpointing_config: EndpointingConfig = cfg
        self._segmenter = AudioSegmenter(cfg)
        self.dropped_bytes: int = 0
        self._pending_callback_bytes: dict[int, int] = {}
        if loop is not None:
            self._loop: asyncio.AbstractEventLoop | None = loop
        else:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None

        # Espejos de observabilidad/compatibilidad sincronizados con _segmenter
        self._buffers: dict[int, list[bytes]] = {}
        self._buffer_bytes: dict[int, int] = {}
        self._silence_frames: dict[int, int] = {}
        self._lock = threading.Lock()
        self._cleaned_up = False
        self._frames_per_second = 50
        self._silence_frame_threshold = cfg.trailing_silence_frames
        self._max_frames = int(cfg.max_utterance_s * self._frames_per_second)

    def _sync_user_mirror_locked(self, uid: int) -> None:
        buf_bytes = self._segmenter.buffered_bytes(uid)
        if buf_bytes > 0:
            self._buffer_bytes[uid] = buf_bytes
            self._buffers.setdefault(uid, [])
        else:
            self._buffer_bytes.pop(uid, None)
            self._buffers.pop(uid, None)
            self._silence_frames.pop(uid, None)

    def set_active_users(self, users: set[int]) -> None:
        """Actualiza usuarios autorizados; un conjunto vacío desactiva la captura para todos."""
        new_users = set(users)
        with self._lock:
            self.active_users = new_users
            tracked = (
                set(self._buffers.keys())
                | set(self._buffer_bytes.keys())
                | self._segmenter.active_user_ids()
            )
            for uid in tracked:
                if uid not in new_users:
                    self._segmenter.revoke_user(uid)
                    self._buffers.pop(uid, None)
                    self._buffer_bytes.pop(uid, None)
                    self._silence_frames.pop(uid, None)

    def get_user_generation(self, user_id: int) -> int:
        with self._lock:
            return self._segmenter.get_user_generation(user_id)

    def sync_user_generation(self, user_id: int, consent_gen: int) -> int:
        with self._lock:
            return self._segmenter.sync_user_generation(user_id, consent_gen)

    def get_pending_callback_bytes(self, user_id: int | None = None) -> int:
        with self._lock:
            if user_id is None:
                return sum(self._pending_callback_bytes.values())
            return self._pending_callback_bytes.get(user_id, 0)

    def get_user_buffer_breakdown(self, user_id: int) -> dict[str, int]:
        with self._lock:
            active_b = self._segmenter.active_buffered_bytes(user_id)
            pending_b = self._segmenter.pending_utterance_bytes(user_id)
            cb_b = self._pending_callback_bytes.get(user_id, 0)
            return {
                "active_buffered_bytes": active_b,
                "pending_utterance_bytes": pending_b,
                "pending_callback_bytes": cb_b,
                "total_bytes": active_b + pending_b + cb_b,
            }

    def remove_user(self, user_id: int) -> None:
        with self._lock:
            if isinstance(self.active_users, set):
                self.active_users.discard(user_id)
            self._segmenter.revoke_user(user_id)
            self._buffers.pop(user_id, None)
            self._buffer_bytes.pop(user_id, None)
            self._silence_frames.pop(user_id, None)

    # ── voice_recv.AudioSink interface ───────────────────────

    def wants_opus(self) -> bool:
        return False

    def write(
        self,
        user: discord.User | None,
        data: VoiceDataType,
        *,
        now_ts: float | None = None,
    ):
        if user is None or self._cleaned_up:
            return
        uid = user.id

        with self._lock:
            if self._cleaned_up:
                return
            if self.active_users is not None and uid not in self.active_users:
                return

            pcm = getattr(data, "pcm", None)
            if pcm is None:
                pcm = getattr(data, "data", None)
            if not pcm:
                return

            emitted = self._segmenter.push_pcm(uid, pcm, now_ts=now_ts)
            self.dropped_bytes = self._segmenter.dropped_bytes
            drained: list[SegmentedUtterance] = []
            if emitted:
                while True:
                    utt = self._segmenter.pop_utterance(uid)
                    if utt is None:
                        break
                    drained.append(utt)
            self._sync_user_mirror_locked(uid)

        for utt in drained:
            self._dispatch_utterance(utt)

    def poll_timeouts(self, *, now_ts: float | None = None) -> int:
        """Cierra emisiones pendientes por DTX cuando dejaron de llegar paquetes."""
        drained: list[SegmentedUtterance] = []
        with self._lock:
            if self._cleaned_up:
                return 0
            emitted = self._segmenter.poll_timeouts(now_ts=now_ts)
            for utt_hint in emitted:
                uid = utt_hint.user_id
                while True:
                    utt = self._segmenter.pop_utterance(uid)
                    if utt is None:
                        break
                    drained.append(utt)
                self._sync_user_mirror_locked(uid)

        for utt in drained:
            self._dispatch_utterance(utt)
        return len(drained)

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            stats = self._segmenter.get_stats()
            stats["pending_callback_bytes"] = sum(self._pending_callback_bytes.values())
            stats["total_tracked_bytes"] = stats["buffered_bytes"] + stats["pending_callback_bytes"]
            return stats

    def cleanup(self):
        with self._lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            if isinstance(self.active_users, set):
                self.active_users = set()
            self._segmenter.clear_all()
            self._buffers.clear()
            self._buffer_bytes.clear()
            self._silence_frames.clear()

    # ── Privado ──────────────────────────────────────────────

    def _emit(self, user_id: int):
        """Fuerza el cierre y despacho del audio acumulado de un usuario."""
        with self._lock:
            utt = self._segmenter.flush_user(user_id, reason="manual_flush")
            if utt is not None:
                utt = self._segmenter.pop_utterance(user_id)
            self._sync_user_mirror_locked(user_id)
        if utt is not None:
            self._dispatch_utterance(utt)

    def _dispatch_utterance(self, utt: SegmentedUtterance) -> None:
        """Despacha la emision al event loop de forma thread-safe con borrado 0x00 ante fallo."""
        if self._cleaned_up or not utt.pcm_data:
            utt.wipe()
            return

        user_id = utt.user_id
        expected_gen = utt.generation
        pcm_payload = utt.pcm_data
        payload_len = len(pcm_payload)

        loop = self._loop
        if loop is None:
            utt.wipe()
            logger.error(
                "TranslatorAudioSink: no hay event loop asociado para despachar audio del usuario %s.",
                user_id,
            )
            return

        if loop.is_closed():
            utt.wipe()
            voice_session_manager.record_dropped_after_on_closed_loop(
                0, user_id, None, reason="sink_loop_is_closed"
            )
            logger.error(
                "TranslatorAudioSink: event loop cerrado; no se puede despachar audio del usuario %s.",
                user_id,
            )
            return

        cb_released = False

        def _release_cb_bytes_locked() -> None:
            nonlocal cb_released
            if cb_released:
                return
            cb_released = True
            rem = self._pending_callback_bytes.get(user_id, 0) - payload_len
            if rem > 0:
                self._pending_callback_bytes[user_id] = rem
            else:
                self._pending_callback_bytes.pop(user_id, None)

        def _schedule_task():
            with self._lock:
                _release_cb_bytes_locked()
                is_valid = (
                    not self._cleaned_up
                    and (self.active_users is None or user_id in self.active_users)
                    and self._segmenter.get_user_generation(user_id) == expected_gen
                )
            if not is_valid:
                zero_bytearray(pcm_payload)
                pcm_payload.clear()
                return
            try:
                if self._pass_generation:
                    coro = self.on_speech(user_id, pcm_payload, consent_gen=expected_gen)
                else:
                    coro = self.on_speech(user_id, pcm_payload)
                loop.create_task(coro)
            except Exception as exc:
                zero_bytearray(pcm_payload)
                pcm_payload.clear()
                logger.error(
                    "TranslatorAudioSink: error creando tarea on_speech para %s: %s",
                    user_id,
                    exc,
                )

        with self._lock:
            if (
                self._cleaned_up
                or (self.active_users is not None and user_id not in self.active_users)
                or self._segmenter.get_user_generation(user_id) != expected_gen
            ):
                utt.wipe()
                return
            self._pending_callback_bytes[user_id] = (
                self._pending_callback_bytes.get(user_id, 0) + payload_len
            )

        try:
            loop.call_soon_threadsafe(_schedule_task)
        except RuntimeError as exc:
            with self._lock:
                _release_cb_bytes_locked()
            utt.wipe()
            voice_session_manager.record_dropped_after_on_closed_loop(
                0, user_id, None, reason=f"sink_runtime_error:{exc}"
            )
            logger.error(
                "TranslatorAudioSink: fallo en call_soon_threadsafe para %s: %s",
                user_id,
                exc,
            )
