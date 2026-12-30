# modules/voice_receiver.py
#
# Captura de audio real desde Discord usando AudioSink de discord-ext-voice-recv.
#
# Flujo (Bloque B):
#   1. Bot se une al canal de voz
#   2. Se instala un DiscordAudioSink en el VoiceClient vía VoiceSessionManager
#   3. Discord entrega paquetes PCM 48 kHz estéreo int16 por usuario
#   4. AudioSegmenter detecta inicio/fin de emisión con VAD, onset multi-frame, pre-roll y DTX
#   5. Remuestreo antialiasing (scipy.signal.resample_poly) a float32 mono 16 kHz fuera del hilo receptor

from __future__ import annotations

import asyncio
import itertools
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import discord
import numpy as np

from utils.audio_segmentation import (
    AudioSegmenter,
    EndpointingConfig,
    SegmentedUtterance,
    VOICE_COMMANDS_ENDPOINTING_CONFIG,
)
from utils.audio_utils import (
    detect_voice_activity,
    pcm_48k_stereo_to_16k_mono_float32,
    resample_audio_float32,
    run_array_op_with_buffer_ownership,
    run_dsp_with_buffer_ownership,
    save_audio_to_file,
    zero_bytearray,
    zero_numpy_array,
)
from utils.voice_session_manager import (
    AudioSinkBase,
    HAS_VOICE_RECV,
    SinkAcquisitionCancelledError,
    VoiceClientUnavailableError,
    VoiceDataType,
    VoiceReceiveUnavailableError,
    VoiceSessionManager,
    voice_session_manager,
)
from utils.voice_transport_gate import BarrierState, DEFAULT_BARRIER_TIMEOUT_S
from utils.voice_telemetry import (
    SinkMetricsSnapshot,
    TransportMetricsSnapshot,
    UtteranceTelemetryContext,
    compute_sink_delta,
    compute_transport_delta,
    is_voice_telemetry_enabled,
    schedule_session_telemetry,
)

logger = logging.getLogger("musicbot.voice_receiver")

_SINK_INSTANCE_SEQ = itertools.count(1)

# PCM 48 kHz * 2 canales * 2 bytes (int16) = 192,000 bytes/s -> máx ~16s por usuario (~3 MB)
DEFAULT_MAX_BUFFER_BYTES = 48_000 * 2 * 2 * 16


# ──────────────────────────────────────────────────────────────
# AudioSink: recibe los paquetes PCM de Discord por usuario
# ──────────────────────────────────────────────────────────────

class _UserSinkDiag:
    __slots__ = ("auth_mono_s", "first_pcm_mono_s", "pcm_callbacks", "pcm_bytes")

    def __init__(self, auth_mono_s: float) -> None:
        self.auth_mono_s = float(auth_mono_s)
        self.first_pcm_mono_s: float | None = None
        self.pcm_callbacks: int = 0
        self.pcm_bytes: int = 0


@dataclass(slots=True)
class _UserTelemetrySession:
    session_token: int
    participant_slot: int
    consent_gen: int
    utterance_idx: int = 0
    transport_start: TransportMetricsSnapshot | None = None
    transport_prev: TransportMetricsSnapshot | None = None
    sink_start: SinkMetricsSnapshot | None = None
    sink_prev: SinkMetricsSnapshot | None = None


class DiscordAudioSink(AudioSinkBase):
    """
    Sink que captura paquetes PCM 48 kHz / stereo / int16 por user_id
    exclusivamente para usuarios autorizados y con tope acotado en bytes.

    - Cuando `endpointing_config=None` opera en modo raw (compatible con pruebas
      de buffer acotado), aplicando igualmente sobrescritura 0x00 al revocar/truncar/limpiar.
    - Cuando `endpointing_config` se proporciona (por defecto en VoiceReceiver),
      delega la segmentación por actividad/silencio, pre-roll y DTX en AudioSegmenter.
    """

    def __init__(
        self,
        allowed_users: set[int] | None = None,
        max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
        *,
        endpointing_config: EndpointingConfig | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        diagnostics_enabled: bool | None = None,
    ):
        super().__init__()
        self._buffers: dict[int, bytearray] = {}  # solo usado en modo raw
        self._allowed_users: set[int] = set(allowed_users) if allowed_users is not None else set()
        self.max_buffer_bytes: int = max(4, int(max_buffer_bytes))
        self.dropped_bytes: int = 0
        self._lock = threading.Lock()
        self._cleaned_up = False
        self._raw_generations: dict[int, int] = {}

        self._sink_instance_id: int = next(_SINK_INSTANCE_SEQ)
        self._diagnostics_enabled: bool = (
            is_voice_telemetry_enabled()
            if diagnostics_enabled is None
            else bool(diagnostics_enabled)
        )
        self._user_sink_diag: dict[int, _UserSinkDiag] = {}
        if self._diagnostics_enabled and self._allowed_users:
            init_now_s = time.monotonic()
            for uid in self._allowed_users:
                self._user_sink_diag[uid] = _UserSinkDiag(init_now_s)
        self._dropped_no_user: int = 0
        self._dropped_cleaned_up: int = 0
        self._dropped_empty_pcm: int = 0
        self._dropped_unauthorized: int = 0

        self._endpointing_config = endpointing_config
        self._segmenter: AudioSegmenter | None = (
            AudioSegmenter(endpointing_config, diagnostics_enabled=self._diagnostics_enabled)
            if endpointing_config is not None
            else None
        )
        if loop is not None:
            self._loop: asyncio.AbstractEventLoop | None = loop
        else:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None
        self._wait_events: dict[int, asyncio.Event] = {}

    def _signal_user_locked(self, user_id: int) -> None:
        ev = self._wait_events.get(user_id)
        loop = self._loop
        if ev is None or loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(ev.set)
        except RuntimeError:
            pass

    def _signal_all_locked(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        for ev in list(self._wait_events.values()):
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def bind_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        with self._lock:
            self._loop = loop

    def authorize_user(self, user_id: int) -> None:
        with self._lock:
            if not self._cleaned_up:
                self._allowed_users.add(user_id)
                if self._diagnostics_enabled and user_id not in self._user_sink_diag:
                    self._user_sink_diag[user_id] = _UserSinkDiag(time.monotonic())

    def revoke_user(
        self,
        user_id: int,
        *,
        snapshot_out: list[SinkMetricsSnapshot] | None = None,
        user_seg_stats_out: list[dict[str, int]] | None = None,
    ) -> None:
        with self._lock:
            self._allowed_users.discard(user_id)
            popped_usd = self._user_sink_diag.pop(user_id, None)
            prev_gen = (
                self._segmenter.get_user_generation(user_id)
                if self._segmenter is not None
                else self._raw_generations.get(user_id, 0)
            )
            if self._segmenter is not None:
                self._segmenter.revoke_user(
                    user_id,
                    stats_out=user_seg_stats_out if (user_seg_stats_out is not None and self._diagnostics_enabled) else None,
                )
            else:
                self._raw_generations[user_id] = self._raw_generations.get(user_id, 0) + 1
            buf = self._buffers.pop(user_id, None)
            zero_bytearray(buf)
            self._signal_user_locked(user_id)
            if snapshot_out is not None and self._diagnostics_enabled:
                try:
                    snapshot_out.append(
                        self._build_snapshot_locked(time.monotonic(), popped_usd, user_generation=prev_gen)
                    )
                except Exception:
                    pass

    def set_allowed_users(self, user_ids: set[int]) -> None:
        new_allowed = set(user_ids)
        with self._lock:
            self._allowed_users = new_allowed
            for uid in list(self._user_sink_diag.keys()):
                if uid not in new_allowed:
                    self._user_sink_diag.pop(uid, None)
            if self._diagnostics_enabled and not self._cleaned_up:
                now_s = time.monotonic()
                for uid in new_allowed:
                    if uid not in self._user_sink_diag:
                        self._user_sink_diag[uid] = _UserSinkDiag(now_s)
            if self._segmenter is not None:
                tracked = set(self._segmenter.active_user_ids()) | set(self._wait_events.keys())
                for uid in tracked:
                    if uid not in new_allowed:
                        self._segmenter.revoke_user(uid)
                        self._signal_user_locked(uid)
            for uid in list(self._buffers.keys()):
                if uid not in new_allowed:
                    buf = self._buffers.pop(uid, None)
                    zero_bytearray(buf)
                    self._raw_generations[uid] = self._raw_generations.get(uid, 0) + 1
                    self._signal_user_locked(uid)

    def get_allowed_users(self) -> set[int]:
        with self._lock:
            return set(self._allowed_users)

    def get_buffer_size(self, user_id: int) -> int:
        with self._lock:
            if self._segmenter is not None:
                return self._segmenter.buffered_bytes(user_id)
            buf = self._buffers.get(user_id)
            return len(buf) if buf is not None else 0

    def get_user_generation(self, user_id: int) -> int:
        with self._lock:
            if self._segmenter is not None:
                return self._segmenter.get_user_generation(user_id)
            return self._raw_generations.get(user_id, 0)

    def get_segmenter_stats(self) -> dict[str, Any] | None:
        with self._lock:
            if self._segmenter is None:
                return None
            return self._segmenter.get_stats()

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._diagnostics_enabled = bool(enabled)
            if not self._diagnostics_enabled:
                self._user_sink_diag.clear()
            if self._segmenter is not None:
                self._segmenter.set_diagnostics_enabled(self._diagnostics_enabled)

    def _build_snapshot_locked(
        self,
        now_s: float,
        usd: _UserSinkDiag | None,
        *,
        user_generation: int = 0,
    ) -> SinkMetricsSnapshot:
        return SinkMetricsSnapshot(
            captured_mono_s=now_s,
            sink_instance_id=self._sink_instance_id,
            dropped_no_user=self._dropped_no_user,
            dropped_cleaned_up=self._dropped_cleaned_up,
            dropped_empty_pcm=self._dropped_empty_pcm,
            dropped_unauthorized=self._dropped_unauthorized,
            user_present=usd is not None,
            user_generation=int(user_generation),
            user_auth_mono_s=usd.auth_mono_s if usd is not None else None,
            user_first_pcm_mono_s=usd.first_pcm_mono_s if usd is not None else None,
            user_pcm_callbacks=usd.pcm_callbacks if usd is not None else 0,
            user_pcm_bytes=usd.pcm_bytes if usd is not None else 0,
        )

    def snapshot_diagnostics(self, user_id: int | None = None) -> SinkMetricsSnapshot:
        """Instantánea inmutable y no destructiva de entrega PCM y descartes defensivos."""
        now_s = time.monotonic()
        with self._lock:
            usd = self._user_sink_diag.get(user_id) if user_id is not None else None
            ugen = 0
            if user_id is not None:
                ugen = (
                    self._segmenter.get_user_generation(user_id)
                    if self._segmenter is not None
                    else self._raw_generations.get(user_id, 0)
                )
            return self._build_snapshot_locked(now_s, usd, user_generation=ugen)

    def write(
        self,
        user: discord.User | None,
        data: VoiceDataType,
        *,
        now_ts: float | None = None,
    ) -> None:
        if user is None:
            if self._diagnostics_enabled:
                with self._lock:
                    self._dropped_no_user += 1
            return
        if self._cleaned_up:
            if self._diagnostics_enabled:
                with self._lock:
                    self._dropped_cleaned_up += 1
            return
        pcm = getattr(data, "pcm", None)
        if pcm is None:
            pcm = getattr(data, "data", None)
        if not pcm:
            if self._diagnostics_enabled:
                with self._lock:
                    self._dropped_empty_pcm += 1
            return
        uid = user.id
        with self._lock:
            if self._cleaned_up:
                if self._diagnostics_enabled:
                    self._dropped_cleaned_up += 1
                return
            if uid not in self._allowed_users:
                if self._diagnostics_enabled:
                    self._dropped_unauthorized += 1
                return
            if self._diagnostics_enabled:
                usd = self._user_sink_diag.get(uid)
                if usd is None:
                    usd = _UserSinkDiag(float(now_ts) if now_ts is not None else time.monotonic())
                    self._user_sink_diag[uid] = usd
                if usd.first_pcm_mono_s is None:
                    usd.first_pcm_mono_s = float(now_ts) if now_ts is not None else time.monotonic()
                usd.pcm_callbacks += 1
                usd.pcm_bytes += len(pcm)
            if self._segmenter is not None:
                emitted = self._segmenter.push_pcm(uid, pcm, now_ts=now_ts)
                self.dropped_bytes = self._segmenter.dropped_bytes
                if emitted:
                    self._signal_user_locked(uid)
                return

            # Modo raw legacy con sobrescritura 0x00 al truncar
            buf = self._buffers.get(uid)
            if buf is None:
                buf = bytearray()
                self._buffers[uid] = buf
            buf.extend(pcm)
            if len(buf) > self.max_buffer_bytes:
                keep = self.max_buffer_bytes - (self.max_buffer_bytes % 4)
                if keep <= 0:
                    keep = self.max_buffer_bytes
                overflow = len(buf) - keep
                if overflow > 0:
                    # Sobrescribir el prefijo descartado antes de eliminarlo
                    dropped_view = memoryview(buf)[:overflow]
                    dropped_view[:] = b"\x00" * overflow
                    dropped_view.release()
                    del buf[:overflow]
                    self.dropped_bytes += overflow

    def poll_timeouts(self, *, now_ts: float | None = None) -> list[SegmentedUtterance]:
        with self._lock:
            if self._cleaned_up or self._segmenter is None:
                return []
            emitted = self._segmenter.poll_timeouts(now_ts=now_ts)
            for utt in emitted:
                self._signal_user_locked(utt.user_id)
            return emitted

    def pop_utterance(self, user_id: int) -> SegmentedUtterance | None:
        with self._lock:
            if self._segmenter is None:
                return None
            return self._segmenter.pop_utterance(user_id)

    def flush_user(
        self,
        user_id: int,
        *,
        reason: str = "flush",
        require_min_speech: bool = True,
        now_ts: float | None = None,
    ) -> SegmentedUtterance | None:
        with self._lock:
            if self._segmenter is not None:
                return self._segmenter.flush_user(
                    user_id,
                    reason=reason,
                    require_min_speech=require_min_speech,
                    now_ts=now_ts,
                )
            buf = self._buffers.pop(user_id, None)
            if not buf:
                return None
            pcm = bytearray(buf)
            zero_bytearray(buf)
            return SegmentedUtterance(
                user_id=user_id,
                generation=self._raw_generations.get(user_id, 0),
                pcm_data=pcm,
                close_reason=reason,
                voiced_bytes=len(pcm),
                duration_s=len(pcm) / float(48_000 * 2 * 2),
                created_at=now_ts if now_ts is not None else 0.0,
            )

    async def wait_utterance(
        self,
        user_id: int,
        *,
        timeout: float = 0.5,
        poll_interval: float = 0.05,
        is_cancelled_cb: Callable[[], bool] | None = None,
    ) -> SegmentedUtterance | None:
        """Espera una emisión cerrada respetando DTX (poll_timeouts) y cancelación."""
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._loop is None or self._loop.is_closed():
                self._loop = loop
            ev = self._wait_events.get(user_id)
            if ev is None:
                ev = asyncio.Event()
                self._wait_events[user_id] = ev

        deadline = loop.time() + max(0.0, timeout)
        while True:
            if is_cancelled_cb is not None and is_cancelled_cb():
                return None
            with self._lock:
                if self._cleaned_up or user_id not in self._allowed_users:
                    return None
                if self._segmenter is None:
                    return None
                ev.clear()
                utt = self._segmenter.pop_utterance(user_id)
                if utt is not None:
                    return utt
                emitted = self._segmenter.poll_timeouts()
                if emitted:
                    utt = self._segmenter.pop_utterance(user_id)
                    if utt is not None:
                        return utt
                    for other in emitted:
                        if other.user_id != user_id:
                            self._signal_user_locked(other.user_id)

            remaining = deadline - loop.time()
            if remaining <= 0.0:
                return None
            step = min(remaining, max(0.01, poll_interval))
            try:
                await asyncio.wait_for(ev.wait(), timeout=step)
            except asyncio.TimeoutError:
                continue

    def wants_opus(self) -> bool:
        return False

    def cleanup(
        self,
        *,
        snapshots_out: dict[int, SinkMetricsSnapshot] | None = None,
        user_seg_stats_out: dict[int, dict[str, int]] | None = None,
    ) -> None:
        with self._lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            self._allowed_users.clear()
            popped_diag = dict(self._user_sink_diag)
            self._user_sink_diag.clear()
            prev_gens: dict[int, int] = {}
            if snapshots_out is not None and self._diagnostics_enabled and popped_diag:
                try:
                    for uid in popped_diag:
                        prev_gens[uid] = (
                            self._segmenter.get_user_generation(uid)
                            if self._segmenter is not None
                            else self._raw_generations.get(uid, 0)
                        )
                except Exception:
                    pass
            if self._segmenter is not None:
                self._segmenter.clear_all(
                    user_stats_out=(
                        user_seg_stats_out
                        if (user_seg_stats_out is not None and self._diagnostics_enabled)
                        else None
                    )
                )
            for uid in list(self._buffers.keys()):
                buf = self._buffers.pop(uid, None)
                zero_bytearray(buf)
                self._raw_generations[uid] = self._raw_generations.get(uid, 0) + 1
            self._signal_all_locked()
            if snapshots_out is not None and self._diagnostics_enabled and popped_diag:
                now_s = time.monotonic()
                for uid, usd in popped_diag.items():
                    try:
                        snapshots_out[uid] = self._build_snapshot_locked(
                            now_s, usd, user_generation=prev_gens.get(uid, 0)
                        )
                    except Exception:
                        pass

    async def get_audio(self, user_id: int) -> bytes | None:
        """Retorna y limpia (0x00) el buffer acumulado de un usuario (modo raw)."""
        with self._lock:
            data = self._buffers.pop(user_id, None)
            if not data:
                return None
            out = bytes(data)
            zero_bytearray(data)
            return out


# ──────────────────────────────────────────────────────────────
# VoiceReceiver: interfaz principal para el MusicPlayer
# ──────────────────────────────────────────────────────────────

class VoiceReceiver:
    """
    Gestiona la captura de voz de Discord para uno o varios usuarios.
    Usa AudioSegmenter (endpointing por actividad/silencio, pre-roll y DTX)
    y scipy.signal.resample_poly fuera del hilo receptor.
    """

    DISCORD_SAMPLE_RATE = 48_000
    DISCORD_CHANNELS = 2
    BYTES_PER_SAMPLE = 2  # int16

    def __init__(
        self,
        voice_client: discord.VoiceClient | None = None,
        sample_rate: int = 48_000,
        guild_id: int | None = None,
        on_revoked=None,
        allowed_users: set[int] | None = None,
        max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
        session_manager: VoiceSessionManager | None = None,
        endpointing_config: EndpointingConfig | None = None,
        diagnostics_enabled: bool | None = None,
    ):
        self.voice_client = voice_client
        self.guild_id = guild_id or getattr(getattr(voice_client, "guild", None), "id", None)
        self.sample_rate = sample_rate
        self.whisper_sample_rate = 16_000
        self.temp_dir = tempfile.gettempdir()
        self._sink: DiscordAudioSink | None = None
        self._session_token: int | None = None
        self._state: Literal["IDLE", "INITIALIZING", "ACTIVE", "CANCELLED", "FAILED"] = "IDLE"
        self._on_revoked = on_revoked
        self._allowed_users: set[int] = set(allowed_users) if allowed_users is not None else set()
        self._user_transport_epochs: dict[int, int] = {}
        self._user_text_channels: dict[int, int] = {}
        self._max_buffer_bytes: int = max(4, int(max_buffer_bytes))
        self._vsm: VoiceSessionManager = session_manager or voice_session_manager
        self._endpointing_config: EndpointingConfig = (
            endpointing_config or VOICE_COMMANDS_ENDPOINTING_CONFIG
        )
        self._sink_instance_id: int = next(_SINK_INSTANCE_SEQ)
        self._diagnostics_enabled: bool = (
            is_voice_telemetry_enabled()
            if diagnostics_enabled is None
            else bool(diagnostics_enabled)
        )
        self._user_telemetry_sessions: dict[int, _UserTelemetrySession] = {}
        self._last_utterance_telemetry: dict[int, UtteranceTelemetryContext] = {}
        self._next_participant_slot: int = 0

    def pop_last_utterance_telemetry(self, user_id: int) -> UtteranceTelemetryContext | None:
        """Extrae y elimina el contexto de telemetría efímero de la última emisión del usuario."""
        return self._last_utterance_telemetry.pop(user_id, None)

    def _snapshot_transport_safe(self, user_id: int | None = None) -> TransportMetricsSnapshot | None:
        if not self._diagnostics_enabled:
            return None
        try:
            guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
            if guild_id is None or self.voice_client is None:
                return None
            snap_fn = getattr(self._vsm, "snapshot_voice_transport_metrics", None)
            if callable(snap_fn):
                return snap_fn(guild_id, user_id=user_id, voice_client=self.voice_client)
        except Exception:
            pass
        return None

    def _snapshot_sink_safe(self, user_id: int | None = None) -> SinkMetricsSnapshot | None:
        if not self._diagnostics_enabled or self._sink is None:
            return None
        try:
            return self._sink.snapshot_diagnostics(user_id)
        except Exception:
            return None

    def _start_user_telemetry_session(self, user_id: int) -> None:
        if not self._diagnostics_enabled:
            return
        try:
            t_snap = self._snapshot_transport_safe(user_id)
            s_snap = self._snapshot_sink_safe(user_id)
            self._next_participant_slot += 1
            consent_gen = (
                t_snap.user_consent_gen
                if t_snap is not None and t_snap.user_consent_gen > 0
                else (self._sink.get_user_generation(user_id) if self._sink is not None else 0)
            )
            self._user_telemetry_sessions[user_id] = _UserTelemetrySession(
                session_token=int(self._session_token or 0),
                participant_slot=self._next_participant_slot,
                consent_gen=int(consent_gen),
                utterance_idx=0,
                transport_start=t_snap,
                transport_prev=t_snap,
                sink_start=s_snap,
                sink_prev=s_snap,
            )
            self._last_utterance_telemetry.pop(user_id, None)
        except Exception:
            pass

    def _dispatch_session_summary(
        self,
        sess: _UserTelemetrySession | None,
        close_reason: str,
        *,
        t_end: TransportMetricsSnapshot | None,
        s_end: SinkMetricsSnapshot | None,
        user_seg_stats: dict[str, int] | None = None,
    ) -> None:
        if not self._diagnostics_enabled or sess is None:
            return
        try:
            schedule_session_telemetry(
                session_token=sess.session_token,
                participant_slot=sess.participant_slot,
                consent_gen=sess.consent_gen,
                utterance_count=sess.utterance_idx,
                close_reason=close_reason,
                transport_start=sess.transport_start,
                transport_end=t_end,
                sink_start=sess.sink_start,
                sink_end=s_end,
                user_segmenter_totals=user_seg_stats,
            )
        except Exception:
            pass

    def _pop_all_telemetry_sessions(self) -> dict[int, _UserTelemetrySession]:
        sessions = dict(self._user_telemetry_sessions)
        self._user_telemetry_sessions.clear()
        self._last_utterance_telemetry.clear()
        self._next_participant_slot = 0
        return sessions

    @property
    def is_ready(self) -> bool:
        """True únicamente cuando el sink está instalado y activo."""
        return (
            self._state == "ACTIVE"
            and self._sink is not None
            and self._session_token is not None
        )

    # ── Ciclo de vida ──────────────────────────────────────────

    def get_user_transport_epoch(self, user_id: int) -> int | None:
        return self._user_transport_epochs.get(user_id)

    def authorize_user(self, user_id: int) -> None:
        self._allowed_users.add(user_id)
        if self.is_ready and self._sink is not None:
            self._sink.authorize_user(user_id)

    async def authorize_user_async(
        self,
        user_id: int,
        *,
        text_channel_id: int | None = None,
        timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
    ) -> bool:
        guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
        has_vc = guild_id is not None and self.voice_client is not None
        cur_ep = (
            self._vsm.get_voice_transport_epoch(guild_id, voice_client=self.voice_client)
            if has_vc
            else None
        )
        prev_ep = self._user_transport_epochs.get(user_id)
        gate_auth = (
            self._vsm.is_voice_user_authorized(guild_id, user_id, voice_client=self.voice_client)
            if has_vc
            else True
        )
        sink_allowed = (
            self._sink is not None and user_id in self._sink.get_allowed_users()
        )
        is_new = (user_id not in self._allowed_users) or (self.is_ready and not sink_allowed)
        transport_desynced = has_vc and (
            (not gate_auth)
            or (cur_ep is not None and prev_ep is not None and cur_ep != prev_ep)
            or (cur_ep is not None and prev_ep is None and user_id in self._allowed_users)
        )
        dest_changed = (
            text_channel_id is not None
            and self._user_text_channels.get(user_id) != text_channel_id
        )

        # Idempotencia estricta (sin cambio de transporte ni destino): no borra buffers ni emite barreras.
        if not is_new and not transport_desynced and not dest_changed:
            return True

        # Invalidar y sobrescribir con 0x00 todo PCM previo/parcial/pre-roll del usuario afectado
        # ANTES de reabrir autorización en la barrera de transporte (P0.17-I residual).
        # Revocación/neutralización SIEMPRE prioritaria antes de despachar telemetría (P1.26).
        prev_sess = self._user_telemetry_sessions.pop(user_id, None)
        self._last_utterance_telemetry.pop(user_id, None)
        self._allowed_users.discard(user_id)
        self._user_transport_epochs.pop(user_id, None)
        sink_before = self._sink
        token_before = self._session_token
        t_end_reauth: TransportMetricsSnapshot | None = None
        s_out_reauth: list[SinkMetricsSnapshot] = []
        seg_out_reauth: list[dict[str, int]] = []
        if prev_sess is not None and self._diagnostics_enabled:
            t_end_reauth = self._snapshot_transport_safe(user_id)
        if sink_before is not None:
            sink_before.revoke_user(
                user_id,
                snapshot_out=s_out_reauth if (prev_sess is not None and self._diagnostics_enabled) else None,
                user_seg_stats_out=seg_out_reauth if (prev_sess is not None and self._diagnostics_enabled) else None,
            )
        if prev_sess is not None and self._diagnostics_enabled:
            self._dispatch_session_summary(
                prev_sess,
                "reauthorized",
                t_end=t_end_reauth,
                s_end=s_out_reauth[0] if s_out_reauth else None,
                user_seg_stats=seg_out_reauth[0] if seg_out_reauth else None,
            )

        if has_vc:
            state = await self._vsm.authorize_voice_user(
                guild_id,
                user_id,
                text_channel_id=text_channel_id,
                voice_client=self.voice_client,
                timeout=timeout,
            )
            if state is not BarrierState.COMMITTED:
                return False
            # Revalidación fail-closed entre COMMITTED y actualización lógica.
            if self._sink is not sink_before or self._session_token != token_before:
                self._vsm.revoke_voice_user_sync(
                    guild_id, user_id, voice_client=self.voice_client
                )
                return False
            if not self._vsm.is_voice_user_authorized(
                guild_id, user_id, voice_client=self.voice_client
            ):
                return False
            ep = self._vsm.get_voice_transport_epoch(guild_id, voice_client=self.voice_client)
            if ep is not None:
                self._user_transport_epochs[user_id] = ep

        if text_channel_id is not None:
            self._user_text_channels[user_id] = text_channel_id
        self.authorize_user(user_id)
        if self._diagnostics_enabled:
            self._start_user_telemetry_session(user_id)
        return True

    def revoke_user(self, user_id: int) -> None:
        # P1.26: neutralización lógica, de transporte y del sink SIEMPRE antes de emitir telemetría.
        sess = self._user_telemetry_sessions.pop(user_id, None)
        self._last_utterance_telemetry.pop(user_id, None)
        self._allowed_users.discard(user_id)
        self._user_transport_epochs.pop(user_id, None)
        self._user_text_channels.pop(user_id, None)
        want_snap = self._diagnostics_enabled and sess is not None
        t_out: list[TransportMetricsSnapshot] = []
        s_out: list[SinkMetricsSnapshot] = []
        seg_out: list[dict[str, int]] = []
        guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
        if guild_id is not None and self.voice_client is not None:
            self._vsm.revoke_voice_user_sync(
                guild_id,
                user_id,
                voice_client=self.voice_client,
                snapshot_out=t_out if want_snap else None,
            )
        if self._sink is not None:
            self._sink.revoke_user(
                user_id,
                snapshot_out=s_out if want_snap else None,
                user_seg_stats_out=seg_out if want_snap else None,
            )
        if want_snap:
            self._dispatch_session_summary(
                sess,
                "revoked",
                t_end=t_out[0] if t_out else None,
                s_end=s_out[0] if s_out else None,
                user_seg_stats=seg_out[0] if seg_out else None,
            )

    async def setup_receiver(
        self,
        *,
        is_request_valid: Callable[[], bool] | None = None,
    ):
        """Instala el AudioSink en el VoiceRecvClient activo via VoiceSessionManager."""
        if self.is_ready:
            return
        if not HAS_VOICE_RECV:
            self._state = "FAILED"
            raise VoiceReceiveUnavailableError(
                "discord-ext-voice-recv no está disponible; recepción de audio deshabilitada."
            )
        if self.voice_client is None:
            logger.warning("setup_receiver: no hay VoiceClient disponible todavía.")
            return

        guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
        if guild_id is None:
            self._state = "FAILED"
            raise VoiceClientUnavailableError(
                "No se puede instalar AudioSink sin un guild_id válido."
            )

        self._state = "INITIALIZING"
        if is_request_valid is not None and not bool(is_request_valid()):
            self._state = "CANCELLED"
            raise SinkAcquisitionCancelledError(
                "Solicitud de VoiceReceiver invalidada antes de adquirir AudioSink."
            )

        def _valid() -> bool:
            return self._state == "INITIALIZING" and (
                is_request_valid is None or bool(is_request_valid())
            )

        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        candidate_sink = DiscordAudioSink(
            allowed_users=set(self._allowed_users),
            max_buffer_bytes=self._max_buffer_bytes,
            endpointing_config=self._endpointing_config,
            loop=running_loop,
            diagnostics_enabled=self._diagnostics_enabled,
        )
        if self._diagnostics_enabled:
            set_diag_fn = getattr(self._vsm, "set_voice_transport_diagnostics_enabled", None)
            if callable(set_diag_fn):
                try:
                    set_diag_fn(guild_id, True, voice_client=self.voice_client)
                except Exception:
                    pass
        try:
            token = await self._vsm.acquire_sink(
                guild_id=guild_id,
                voice_client=self.voice_client,
                owner_mode="voice_commands",
                sink=candidate_sink,
                on_revoked=self._handle_revoked,
                is_request_valid=_valid,
            )
        except SinkAcquisitionCancelledError:
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            self._state = "CANCELLED"
            raise
        except asyncio.CancelledError:
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            self._state = "CANCELLED"
            raise
        except Exception as e:
            logger.error("No se pudo instalar el AudioSink: %s", e)
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            self._state = "FAILED"
            raise

        if self._state != "INITIALIZING":
            try:
                self._vsm.release_sink(guild_id, token, self.voice_client)
            except Exception:
                pass
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            raise asyncio.CancelledError("VoiceReceiver cancelado durante la inicialización.")

        candidate_sink.set_allowed_users(self._allowed_users)
        self._sink = candidate_sink
        self._session_token = token
        self._state = "ACTIVE"
        logger.info("AudioSink instalado correctamente en el VoiceClient.")

    def _handle_revoked(self):
        """Llamado por VoiceSessionManager si otra sesión (ej. /translate) toma el sink."""
        sessions = self._pop_all_telemetry_sessions()
        want_snap = self._diagnostics_enabled and bool(sessions)
        s_map: dict[int, SinkMetricsSnapshot] = {}
        seg_map: dict[int, dict[str, int]] = {}
        self._state = "CANCELLED"
        self._session_token = None
        self._user_transport_epochs.clear()
        self._user_text_channels.clear()
        if self._sink:
            self._sink.cleanup(
                snapshots_out=s_map if want_snap else None,
                user_seg_stats_out=seg_map if want_snap else None,
            )
            self._sink = None
        if callable(self._on_revoked):
            self._on_revoked()
        if want_snap:
            for uid, sess in sessions.items():
                self._dispatch_session_summary(
                    sess,
                    "sink_revoked",
                    t_end=None,
                    s_end=s_map.get(uid),
                    user_seg_stats=seg_map.get(uid),
                )

    async def cleanup(self):
        """Detiene la captura y libera recursos de forma aislada e idempotente."""
        sessions = self._pop_all_telemetry_sessions()
        want_snap = self._diagnostics_enabled and bool(sessions)
        t_map: dict[int, TransportMetricsSnapshot] = {}
        s_map: dict[int, SinkMetricsSnapshot] = {}
        seg_map: dict[int, dict[str, int]] = {}
        self._state = "CANCELLED"
        self._allowed_users.clear()
        self._user_transport_epochs.clear()
        self._user_text_channels.clear()
        guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
        if guild_id is not None and self._session_token is not None:
            token = self._session_token
            self._session_token = None
            self._vsm.release_sink(
                guild_id,
                token,
                self.voice_client,
                transport_snapshots_out=t_map if want_snap else None,
                sink_snapshots_out=s_map if want_snap else None,
                user_seg_stats_out=seg_map if want_snap else None,
            )
        elif self._sink:
            if self.voice_client and getattr(self.voice_client, "is_listening", lambda: False)():
                self.voice_client.stop_listening()
            self._sink.cleanup(
                snapshots_out=s_map if want_snap else None,
                user_seg_stats_out=seg_map if want_snap else None,
            )
        self._sink = None
        if want_snap:
            for uid, sess in sessions.items():
                self._dispatch_session_summary(
                    sess,
                    "cleanup",
                    t_end=t_map.get(uid),
                    s_end=s_map.get(uid),
                    user_seg_stats=seg_map.get(uid),
                )

    async def start_recording(self, user_id: int) -> bool:
        """Autoriza captura PCM para el usuario en el sink activo (con barrera P0.17)."""
        return await self.authorize_user_async(user_id)

    async def stop_recording(self, user_id: int):
        """Revoca captura PCM y borra cualquier buffer residual del usuario."""
        self.revoke_user(user_id)

    # ── Captura en RAM (recomendada para STT local) ────────────

    async def capture_utterance_audio(
        self,
        user_id: int,
        *,
        max_wait_s: float = 10.0,
        poll_interval_s: float = 0.05,
        is_cancelled_cb: Callable[[], bool] | None = None,
    ) -> np.ndarray | None:
        """
        Espera una emisión segmentada por endpointing/DTX y la convierte a mono
        float32 16 kHz en un hilo secundario (sin archivos temporales ni bloqueo del loop).
        """
        sink = self._sink
        if sink is None or not self.is_ready:
            return None
        if user_id not in self._allowed_users:
            return None

        guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
        base_transport_epoch = self._user_transport_epochs.get(user_id)
        if base_transport_epoch is None and guild_id is not None and self.voice_client is not None:
            base_transport_epoch = self._vsm.get_voice_transport_epoch(
                guild_id, voice_client=self.voice_client
            )

        def _transport_still_valid() -> bool:
            if guild_id is None or self.voice_client is None:
                return True
            if not self._vsm.is_voice_user_authorized(
                guild_id, user_id, voice_client=self.voice_client
            ):
                return False
            if base_transport_epoch is not None:
                cur_ep = self._vsm.get_voice_transport_epoch(
                    guild_id, voice_client=self.voice_client
                )
                if cur_ep is not None and cur_ep != base_transport_epoch:
                    return False
            return True

        def _wipe_stale_sink_if_not_reauthorized() -> None:
            if self._sink is not sink or guild_id is None or self.voice_client is None:
                return
            still_auth = self._vsm.is_voice_user_authorized(
                guild_id, user_id, voice_client=self.voice_client
            )
            cur_bound_ep = self._user_transport_epochs.get(user_id)
            if (not still_auth) or (cur_bound_ep is None) or (cur_bound_ep == base_transport_epoch):
                sink.revoke_user(user_id)

        if not _transport_still_valid():
            _wipe_stale_sink_if_not_reauthorized()
            return None

        base_gen = sink.get_user_generation(user_id)
        utt = await sink.wait_utterance(
            user_id,
            timeout=max_wait_s,
            poll_interval=poll_interval_s,
            is_cancelled_cb=is_cancelled_cb,
        )
        if utt is None:
            return None

        audio_16k: np.ndarray | None = None
        try:
            transport_ok = _transport_still_valid()
            if (
                (is_cancelled_cb is not None and is_cancelled_cb())
                or self._sink is not sink
                or user_id not in self._allowed_users
                or not transport_ok
                or utt.generation != base_gen
                or sink.get_user_generation(user_id) != base_gen
            ):
                if not transport_ok:
                    _wipe_stale_sink_if_not_reauthorized()
                return None

            # P2.12: capturar instantáneas de transporte/PCM ANTES del await de DSP,
            # lo más cerca posible del cierre/extracción de la emisión.
            t_curr_pre: TransportMetricsSnapshot | None = None
            s_curr_pre: SinkMetricsSnapshot | None = None
            extraction_lag_ms: float | None = None
            if self._diagnostics_enabled:
                extracted_mono_s = time.monotonic()
                t_curr_pre = self._snapshot_transport_safe(user_id)
                s_curr_pre = self._snapshot_sink_safe(user_id)
                if utt.diagnostics is not None and utt.diagnostics.utterance_close_mono_s > 0.0:
                    extraction_lag_ms = max(
                        0.0, (extracted_mono_s - utt.diagnostics.utterance_close_mono_s) * 1000.0
                    )

            # Transferir propiedad exclusiva del bytearray al hilo DSP (P1.18):
            # utt.wipe() en finally jamás sobrescribirá un buffer aún leído en to_thread.
            pcm_owned = utt.pcm_data
            utt.pcm_data = bytearray()
            t_dsp_start = time.monotonic() if self._diagnostics_enabled else 0.0
            audio_16k = await run_dsp_with_buffer_ownership(
                pcm_owned,
                lambda buf: pcm_48k_stereo_to_16k_mono_float32(
                    buf,
                    orig_sr=self.sample_rate,
                    target_sr=self.whisper_sample_rate,
                    channels=self.DISCORD_CHANNELS,
                ),
            )
            preprocess_ms = (
                max(0.0, (time.monotonic() - t_dsp_start) * 1000.0)
                if self._diagnostics_enabled
                else 0.0
            )
            transport_ok = _transport_still_valid()
            if (
                (is_cancelled_cb is not None and is_cancelled_cb())
                or self._sink is not sink
                or user_id not in self._allowed_users
                or not transport_ok
                or sink.get_user_generation(user_id) != base_gen
            ):
                if not transport_ok:
                    _wipe_stale_sink_if_not_reauthorized()
                self._last_utterance_telemetry.pop(user_id, None)
                zero_numpy_array(audio_16k)
                return None
            if audio_16k.size <= 0:
                self._last_utterance_telemetry.pop(user_id, None)
                return None
            if self._diagnostics_enabled:
                try:
                    sess = self._user_telemetry_sessions.get(user_id)
                    if sess is None:
                        self._start_user_telemetry_session(user_id)
                        sess = self._user_telemetry_sessions.get(user_id)
                    if sess is not None:
                        t_delta = compute_transport_delta(sess.transport_prev, t_curr_pre)
                        t_valid = bool(t_delta.get("baseline_valid"))
                        t_user_valid = bool(t_delta.get("user_attribution_valid"))
                        s_delta = compute_sink_delta(
                            sess.sink_prev,
                            s_curr_pre,
                            gate_user_fwd_pkts=(
                                t_delta.get("gate_user_fwd_pkts")
                                if (t_valid and t_user_valid)
                                else None
                            ),
                            transport_baseline_valid=t_valid,
                            transport_user_attribution_valid=t_user_valid,
                        )
                        # P1.27: siempre avanzar la referencia (incluso si es None) para no
                        # arrastrar acumulados históricos entre ventanas tras un fallo intermedio.
                        sess.transport_prev = t_curr_pre
                        sess.sink_prev = s_curr_pre
                        sess.utterance_idx += 1
                        sample_count = int(audio_16k.size)
                        self._last_utterance_telemetry[user_id] = UtteranceTelemetryContext(
                            session_token=sess.session_token,
                            participant_slot=sess.participant_slot,
                            consent_gen=sess.consent_gen,
                            utterance_idx=sess.utterance_idx,
                            transport_delta=t_delta,
                            sink_delta=s_delta,
                            segmentation=utt.diagnostics,
                            preprocess_ms=preprocess_ms,
                            stt_input_samples=sample_count,
                            stt_input_duration_ms=(sample_count / float(self.whisper_sample_rate)) * 1000.0,
                            measurement_window={
                                "snapshot_point": "pre_dsp_post_extract",
                                "extraction_lag_ms": (
                                    round(extraction_lag_ms, 3)
                                    if extraction_lag_ms is not None
                                    else None
                                ),
                                "exact_rtp_pcm_alignment": False,
                            },
                        )
                except Exception:
                    self._last_utterance_telemetry.pop(user_id, None)
            return audio_16k
        finally:
            utt.wipe()

    # ── Captura hacia archivo WAV temporal (compatibilidad) ────

    async def smart_record_audio(
        self,
        user_id: int,
        max_record_time: float = 15.0,
        silence_threshold: float = 0.0005,
        min_speech_duration: float = 0.24,
        chunk_seconds: float = 0.05,
    ) -> str | None:
        """
        Captura una emisión del usuario mediante AudioSegmenter/DTX, remuestrea
        a mono float32 16 kHz con resample_poly y la guarda como WAV temporal único.
        """
        sink = self._sink
        if sink is None:
            logger.warning(
                "smart_record_audio: sink no disponible para usuario %s. ¿Se llamó setup_receiver()?",
                user_id,
            )
            return None

        utt: SegmentedUtterance | None = None
        if sink._segmenter is not None:
            utt = await sink.wait_utterance(
                user_id,
                timeout=max_record_time,
                poll_interval=max(0.01, min(chunk_seconds, 0.05)),
            )
            if utt is None:
                candidate = sink.flush_user(
                    user_id,
                    reason="max_record_time_flush",
                    require_min_speech=False,
                )
                if candidate is not None and candidate.pcm_data:
                    probe_buf = bytearray(candidate.pcm_data)
                    try:
                        mono_probe = await run_dsp_with_buffer_ownership(
                            probe_buf,
                            lambda buf: pcm_48k_stereo_to_16k_mono_float32(
                                buf,
                                orig_sr=self.sample_rate,
                                target_sr=self.sample_rate,
                                channels=self.DISCORD_CHANNELS,
                            ),
                        )
                        has_voice = bool(
                            await run_array_op_with_buffer_ownership(
                                mono_probe,
                                lambda arr: detect_voice_activity(
                                    arr,
                                    threshold=silence_threshold,
                                    min_speech_duration=min_speech_duration,
                                ),
                            )
                        )
                    except BaseException:
                        candidate.wipe()
                        raise
                    if has_voice:
                        utt = candidate
                    else:
                        candidate.wipe()
        else:
            raw = await sink.get_audio(user_id)
            if raw:
                utt = SegmentedUtterance(
                    user_id=user_id,
                    generation=sink.get_user_generation(user_id),
                    pcm_data=bytearray(raw),
                    close_reason="raw_mode",
                    voiced_bytes=len(raw),
                    duration_s=len(raw) / float(self.sample_rate * self.DISCORD_CHANNELS * self.BYTES_PER_SAMPLE),
                    created_at=0.0,
                )

        if utt is None or not utt.pcm_data:
            return None

        audio_16k: np.ndarray | None = None
        audio_path: str | None = None
        try:
            # Transferir propiedad exclusiva del bytearray al hilo DSP (P1.18):
            # utt.wipe() en finally jamás sobrescribirá un buffer aún leído en to_thread.
            pcm_owned = utt.pcm_data
            utt.pcm_data = bytearray()
            audio_16k = await run_dsp_with_buffer_ownership(
                pcm_owned,
                lambda buf: pcm_48k_stereo_to_16k_mono_float32(
                    buf,
                    orig_sr=self.sample_rate,
                    target_sr=self.whisper_sample_rate,
                    channels=self.DISCORD_CHANNELS,
                ),
            )
            if audio_16k.size == 0:
                return None

            tmp_file = tempfile.NamedTemporaryFile(
                prefix=f"user_{user_id}_",
                suffix=".wav",
                dir=self.temp_dir,
                delete=False,
            )
            audio_path = tmp_file.name
            tmp_file.close()

            save_audio_to_file(
                audio_16k,
                sample_rate=self.whisper_sample_rate,
                file_path=audio_path,
            )
            logger.info(
                "Audio temporal guardado (%s muestras, %.1fs, 16kHz mono)",
                len(audio_16k),
                len(audio_16k) / self.whisper_sample_rate,
            )
            return audio_path
        except BaseException:
            if audio_path and os.path.exists(audio_path):
                try:
                    os.unlink(audio_path)
                except OSError:
                    pass
            raise
        finally:
            utt.wipe()
            zero_numpy_array(audio_16k)

    # ── Utilidades internas ────────────────────────────────────

    @staticmethod
    def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Remuestreo polifásico antialiasing compartido (float32, sin doble normalización)."""
        return resample_audio_float32(audio, orig_sr=orig_sr, target_sr=target_sr)
