# translator/audio_sink.py
#
# AudioSink de Discord para el modulo de traduccion.
# Reutiliza AudioSegmenter (endpointing, onset multi-frame, pre-roll, DTX y borrado 0x00)
# con el perfil conversacional TRANSLATOR_ENDPOINTING_CONFIG.
#
# Control de despacho (Bloque B Ronda 3 — P1.9):
#   - Cola acotada thread-safe por (user_id, consent_gen) con límites explícitos
#     por cantidad (max_dispatch_utterances) y por bytes (max_dispatch_bytes).
#   - Como máximo una notificación coalescida call_soon_threadsafe() (sin PCM en clausura)
#     y una única tarea drenadora por (user_id, consent_gen).
#   - Los bytes permanecen contabilizados hasta que la corrutina consumidora asume
#     propiedad efectiva (sin hueco entre callback y ejecución de la tarea).
#   - Las métricas contabilizan buffers de audio controlados por la aplicación,
#     NO el RSS total del proceso CPython.

from __future__ import annotations

import asyncio
import collections
import dataclasses
import inspect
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
    Despacha emisiones mediante una cola acotada por (user_id, consent_gen) y
    una notificación coalescida única hacia el event loop.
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
        max_dispatch_utterances: int | None = None,
        max_dispatch_bytes: int | None = None,
        owner_tracks_inflight: bool = False,
    ):
        super().__init__()
        self.on_speech = on_speech
        self._pass_generation: bool = bool(pass_generation)
        self._owner_tracks_inflight: bool = bool(owner_tracks_inflight)
        self.active_users: set[int] | None = set(active_users) if active_users is not None else None
        self.max_buffer_bytes: int = max(4, int(max_buffer_bytes))
        base_cfg = endpointing_config or TRANSLATOR_ENDPOINTING_CONFIG
        if base_cfg.max_user_buffer_bytes != self.max_buffer_bytes:
            cfg = dataclasses.replace(base_cfg, max_user_buffer_bytes=self.max_buffer_bytes)
        else:
            cfg = base_cfg
        self._endpointing_config: EndpointingConfig = cfg
        self._segmenter = AudioSegmenter(cfg)
        self.max_dispatch_utterances: int = max(
            1,
            int(cfg.max_pending_utterances if max_dispatch_utterances is None else max_dispatch_utterances),
        )
        self.max_dispatch_bytes: int = max(
            4,
            int(self.max_buffer_bytes if max_dispatch_bytes is None else max_dispatch_bytes),
        )
        self.dropped_bytes: int = 0
        self.dropped_dispatch_utterances: int = 0
        self.dropped_dispatch_bytes: int = 0
        self.drain_notifications_scheduled: int = 0

        # Cola acotada de despacho y seguimiento de handoff por (user_id, consent_gen)
        self._dispatch_queues: dict[tuple[int, int], collections.deque[SegmentedUtterance]] = {}
        self._dispatch_bytes: dict[tuple[int, int], int] = {}
        self._handoff_bytes: dict[tuple[int, int], int] = {}
        self._drain_scheduled: set[tuple[int, int]] = set()
        self._drain_tasks: dict[tuple[int, int], asyncio.Task[Any]] = {}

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

    def _wipe_dispatch_locked(
        self,
        user_id: int | None = None,
        *,
        exact_key: tuple[int, int] | None = None,
        cancel_tasks: bool = True,
    ) -> None:
        if exact_key is not None:
            keys = [exact_key]
        else:
            all_keys = (
                set(self._dispatch_queues.keys())
                | set(self._dispatch_bytes.keys())
                | set(self._handoff_bytes.keys())
                | set(self._drain_scheduled)
                | set(self._drain_tasks.keys())
            )
            keys = [k for k in all_keys if user_id is None or k[0] == user_id]

        cur_task: asyncio.Task[Any] | None = None
        if cancel_tasks:
            try:
                cur_task = asyncio.current_task()
            except RuntimeError:
                cur_task = None

        for key in keys:
            q = self._dispatch_queues.pop(key, None)
            self._dispatch_bytes.pop(key, None)
            self._drain_scheduled.discard(key)
            if q:
                while q:
                    q.popleft().wipe()
            if cancel_tasks:
                task = self._drain_tasks.pop(key, None)
                if task is not None and not task.done() and task is not cur_task:
                    task.cancel()
                if task is not None:
                    self._handoff_bytes.pop(key, None)
            elif key not in self._drain_tasks:
                self._handoff_bytes.pop(key, None)

    def set_active_users(self, users: set[int]) -> None:
        """Actualiza usuarios autorizados; un conjunto vacío desactiva la captura para todos."""
        new_users = set(users)
        with self._lock:
            self.active_users = new_users
            tracked = (
                set(self._buffers.keys())
                | set(self._buffer_bytes.keys())
                | self._segmenter.active_user_ids()
                | {uid for (uid, _g) in self._dispatch_queues.keys()}
                | {uid for (uid, _g) in self._handoff_bytes.keys()}
                | {uid for (uid, _g) in self._drain_tasks.keys()}
            )
            for uid in tracked:
                if uid not in new_users:
                    self._segmenter.revoke_user(uid)
                    self._wipe_dispatch_locked(user_id=uid, cancel_tasks=True)
                    self._buffers.pop(uid, None)
                    self._buffer_bytes.pop(uid, None)
                    self._silence_frames.pop(uid, None)

    def get_user_generation(self, user_id: int) -> int:
        with self._lock:
            return self._segmenter.get_user_generation(user_id)

    def sync_user_generation(self, user_id: int, consent_gen: int) -> int:
        with self._lock:
            prev_gen = self._segmenter.get_user_generation(user_id)
            new_gen = self._segmenter.sync_user_generation(user_id, consent_gen)
            if new_gen > prev_gen:
                # Limpiar cualquier cola de despacho perteneciente a generaciones anteriores
                old_keys = [
                    k
                    for k in (
                        set(self._dispatch_queues.keys())
                        | set(self._drain_tasks.keys())
                        | set(self._drain_scheduled)
                    )
                    if k[0] == user_id and k[1] < new_gen
                ]
                for ok in old_keys:
                    self._wipe_dispatch_locked(exact_key=ok, cancel_tasks=True)
            return new_gen

    def _pending_callback_bytes_locked(self, user_id: int | None = None) -> int:
        if user_id is None:
            return sum(self._dispatch_bytes.values()) + sum(self._handoff_bytes.values())
        return (
            sum(b for (uid, _g), b in self._dispatch_bytes.items() if uid == user_id)
            + sum(b for (uid, _g), b in self._handoff_bytes.items() if uid == user_id)
        )

    def get_pending_callback_bytes(self, user_id: int | None = None) -> int:
        with self._lock:
            return self._pending_callback_bytes_locked(user_id)

    def get_user_buffer_breakdown(self, user_id: int) -> dict[str, int]:
        with self._lock:
            active_b = self._segmenter.active_buffered_bytes(user_id)
            pending_b = self._segmenter.pending_utterance_bytes(user_id)
            cb_b = self._pending_callback_bytes_locked(user_id)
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
            self._wipe_dispatch_locked(user_id=user_id, cancel_tasks=True)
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
            self.dropped_bytes = self._segmenter.dropped_bytes + self.dropped_dispatch_bytes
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
            cb_bytes = self._pending_callback_bytes_locked()
            pending_disp = sum(len(q) for q in self._dispatch_queues.values())
            active_tasks = sum(1 for t in self._drain_tasks.values() if not t.done())
            stats["pending_callback_bytes"] = cb_bytes
            stats["pending_dispatch_utterances"] = pending_disp
            stats["max_dispatch_utterances"] = self.max_dispatch_utterances
            stats["max_dispatch_bytes"] = self.max_dispatch_bytes
            stats["dropped_dispatch_utterances"] = self.dropped_dispatch_utterances
            stats["dropped_dispatch_bytes"] = self.dropped_dispatch_bytes
            stats["active_drain_tasks"] = active_tasks
            stats["drain_notifications_scheduled"] = self.drain_notifications_scheduled
            stats["total_tracked_bytes"] = stats["buffered_bytes"] + cb_bytes
            return stats

    def cleanup(self):
        with self._lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            if isinstance(self.active_users, set):
                self.active_users = set()
            self._segmenter.clear_all()
            self._wipe_dispatch_locked(user_id=None, cancel_tasks=True)
            self._buffers.clear()
            self._buffer_bytes.clear()
            self._silence_frames.clear()

    # ── Despacho acotado y drenaje coalescido ────────────────

    def _emit(self, user_id: int):
        """Fuerza el cierre y despacho del audio acumulado de un usuario."""
        with self._lock:
            utt = self._segmenter.flush_user(user_id, reason="manual_flush")
            if utt is not None:
                utt = self._segmenter.pop_utterance(user_id)
            self._sync_user_mirror_locked(user_id)
        if utt is not None:
            self._dispatch_utterance(utt)

    def _is_key_valid_locked(self, dkey: tuple[int, int]) -> bool:
        user_id, expected_gen = dkey
        return (
            not self._cleaned_up
            and (self.active_users is None or user_id in self.active_users)
            and self._segmenter.get_user_generation(user_id) == expected_gen
        )

    def _admit_dispatch_locked(self, dkey: tuple[int, int], utt: SegmentedUtterance) -> bool:
        payload_len = len(utt.pcm_data)
        if payload_len > self.max_dispatch_bytes:
            utt.wipe()
            self.dropped_dispatch_utterances += 1
            self.dropped_dispatch_bytes += payload_len
            self.dropped_bytes = self._segmenter.dropped_bytes + self.dropped_dispatch_bytes
            return False

        q = self._dispatch_queues.setdefault(dkey, collections.deque())
        cur_bytes = self._dispatch_bytes.get(dkey, 0)
        policy = self._endpointing_config.overload_policy

        if policy == "drop_oldest":
            while q and (
                len(q) >= self.max_dispatch_utterances
                or (cur_bytes + payload_len) > self.max_dispatch_bytes
            ):
                old = q.popleft()
                old_len = len(old.pcm_data)
                old.wipe()
                cur_bytes = max(0, cur_bytes - old_len)
                self.dropped_dispatch_utterances += 1
                self.dropped_dispatch_bytes += old_len
            q.append(utt)
            self._dispatch_bytes[dkey] = cur_bytes + payload_len
            self.dropped_bytes = self._segmenter.dropped_bytes + self.dropped_dispatch_bytes
            return True

        # drop_newest
        if (
            len(q) >= self.max_dispatch_utterances
            or (cur_bytes + payload_len) > self.max_dispatch_bytes
        ):
            utt.wipe()
            self.dropped_dispatch_utterances += 1
            self.dropped_dispatch_bytes += payload_len
            self.dropped_bytes = self._segmenter.dropped_bytes + self.dropped_dispatch_bytes
            return False

        q.append(utt)
        self._dispatch_bytes[dkey] = cur_bytes + payload_len
        return True

    def _schedule_drain_notify_locked(self, dkey: tuple[int, int], loop: asyncio.AbstractEventLoop) -> bool:
        if dkey in self._drain_scheduled:
            return True
        existing = self._drain_tasks.get(dkey)
        if existing is not None and not existing.done():
            return True
        if not self._dispatch_queues.get(dkey):
            return True

        self._drain_scheduled.add(dkey)
        self.drain_notifications_scheduled += 1
        try:
            loop.call_soon_threadsafe(self._on_drain_notify, dkey)
            return True
        except RuntimeError as exc:
            self._drain_scheduled.discard(dkey)
            self._wipe_dispatch_locked(exact_key=dkey, cancel_tasks=False)
            voice_session_manager.record_dropped_after_on_closed_loop(
                0, dkey[0], None, reason=f"sink_runtime_error:{exc}"
            )
            logger.error(
                "TranslatorAudioSink: fallo en call_soon_threadsafe para %s: %s",
                dkey[0],
                exc,
            )
            return False

    def _dispatch_utterance(self, utt: SegmentedUtterance) -> None:
        """Encola la emisión en la cola acotada y programa una notificación coalescida."""
        if self._cleaned_up or not utt.pcm_data:
            utt.wipe()
            return

        user_id = utt.user_id
        dkey = (user_id, utt.generation)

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

        with self._lock:
            if not self._is_key_valid_locked(dkey):
                utt.wipe()
                return
            if not self._admit_dispatch_locked(dkey, utt):
                return
            self._schedule_drain_notify_locked(dkey, loop)

    def _on_drain_notify(self, dkey: tuple[int, int]) -> None:
        """Crea como máximo una tarea drenadora manteniendo los payloads en cola hasta su inicio."""
        loop = self._loop
        with self._lock:
            self._drain_scheduled.discard(dkey)
            if loop is None or loop.is_closed() or not self._is_key_valid_locked(dkey):
                self._wipe_dispatch_locked(exact_key=dkey, cancel_tasks=False)
                return
            q = self._dispatch_queues.get(dkey)
            if not q:
                self._dispatch_queues.pop(dkey, None)
                self._dispatch_bytes.pop(dkey, None)
                return
            existing = self._drain_tasks.get(dkey)
            if existing is not None and not existing.done():
                return
            try:
                task = loop.create_task(self._drain_queue_task(dkey))
            except Exception as exc:
                self._wipe_dispatch_locked(exact_key=dkey, cancel_tasks=False)
                logger.error(
                    "TranslatorAudioSink: error creando tarea de drenaje para %s: %s",
                    dkey[0],
                    exc,
                )
                return
            self._drain_tasks[dkey] = task

        def _on_done(t: asyncio.Task[Any]) -> None:
            with self._lock:
                if self._drain_tasks.get(dkey) is t:
                    self._drain_tasks.pop(dkey, None)
                if t.cancelled() or not self._is_key_valid_locked(dkey):
                    self._wipe_dispatch_locked(exact_key=dkey, cancel_tasks=False)
                    self._handoff_bytes.pop(dkey, None)
                    return
                if self._dispatch_queues.get(dkey) and self._loop is not None and not self._loop.is_closed():
                    self._schedule_drain_notify_locked(dkey, self._loop)

        task.add_done_callback(_on_done)

    async def _drain_queue_task(self, dkey: tuple[int, int]) -> None:
        """Drena en orden FIFO las emisiones admitidas transfiriendo propiedad síncronamente."""
        user_id, expected_gen = dkey
        try:
            while True:
                with self._lock:
                    if not self._is_key_valid_locked(dkey):
                        self._wipe_dispatch_locked(exact_key=dkey, cancel_tasks=False)
                        return
                    q = self._dispatch_queues.get(dkey)
                    if not q:
                        self._dispatch_queues.pop(dkey, None)
                        self._dispatch_bytes.pop(dkey, None)
                        return
                    utt = q.popleft()
                    utt_len = len(utt.pcm_data)
                    rem = max(0, self._dispatch_bytes.get(dkey, 0) - utt_len)
                    if rem > 0 and q:
                        self._dispatch_bytes[dkey] = rem
                    else:
                        self._dispatch_bytes.pop(dkey, None)
                    if not q:
                        self._dispatch_queues.pop(dkey, None)
                    if not self._owner_tracks_inflight:
                        self._handoff_bytes[dkey] = self._handoff_bytes.get(dkey, 0) + utt_len

                try:
                    if self._pass_generation:
                        result = self.on_speech(user_id, utt.pcm_data, consent_gen=expected_gen)
                    else:
                        result = self.on_speech(user_id, utt.pcm_data)
                    if inspect.isawaitable(result):
                        await result
                except asyncio.CancelledError:
                    if not self._owner_tracks_inflight:
                        utt.wipe()
                    raise
                except Exception as exc:
                    if not self._owner_tracks_inflight:
                        utt.wipe()
                    logger.error(
                        "TranslatorAudioSink: error en on_speech para %s (gen=%s): %s",
                        user_id,
                        expected_gen,
                        exc,
                    )
                finally:
                    if not self._owner_tracks_inflight:
                        with self._lock:
                            h_rem = max(0, self._handoff_bytes.get(dkey, 0) - utt_len)
                            if h_rem > 0:
                                self._handoff_bytes[dkey] = h_rem
                            else:
                                self._handoff_bytes.pop(dkey, None)
                        utt.wipe()
        except asyncio.CancelledError:
            with self._lock:
                self._wipe_dispatch_locked(exact_key=dkey, cancel_tasks=False)
            raise
