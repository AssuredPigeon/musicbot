# utils/audio_segmentation.py
#
# Segmentador reutilizable de audio basado en actividad de voz (VAD), onset multi-frame,
# pre-roll acotado por tiempo, silencio final y manejo explícito de DTX (discontinuous transmission).
#
# Diseñado para ejecutarse en el hilo receptor sin bloquear ni hacer DSP pesado:
# únicamente calcula energía O(N) por frame de ~20 ms bajo Lock y encola emisiones cerradas.

from __future__ import annotations

import collections
import dataclasses
import math
import threading
import time
from typing import Any, Literal

from utils.audio_utils import (
    BYTES_PER_INT16_SAMPLE,
    DISCORD_CHANNELS,
    DISCORD_SAMPLE_RATE,
    compute_frame_energy,
    zero_bytearray,
)
from utils.voice_telemetry import (
    UtteranceSegmentationDiagnostics,
    is_voice_telemetry_enabled,
)


@dataclasses.dataclass(frozen=True)
class EndpointingConfig:
    """Configuración validada e inmutable para segmentación por actividad/silencio y DTX."""

    vad_threshold: float = 0.0005
    frame_ms: int = 20
    onset_min_frames: int = 3
    pre_roll_ms: int = 300
    trailing_silence_ms: int = 700
    min_speech_ms: int = 240
    max_utterance_s: float = 10.0
    dtx_gap_ms: int = 60
    sample_rate: int = DISCORD_SAMPLE_RATE
    channels: int = DISCORD_CHANNELS
    max_user_buffer_bytes: int = DISCORD_SAMPLE_RATE * DISCORD_CHANNELS * BYTES_PER_INT16_SAMPLE * 12
    max_pending_utterances: int = 4
    overload_policy: Literal["drop_oldest", "drop_newest"] = "drop_oldest"

    def __post_init__(self) -> None:
        if not isinstance(self.vad_threshold, (int, float)) or math.isnan(self.vad_threshold) or math.isinf(self.vad_threshold):
            raise ValueError(f"vad_threshold inválido: {self.vad_threshold!r}")
        if self.vad_threshold < 0.0:
            raise ValueError(f"vad_threshold debe ser >= 0.0, recibido: {self.vad_threshold}")
        if self.frame_ms <= 0:
            raise ValueError(f"frame_ms debe ser > 0, recibido: {self.frame_ms}")
        if self.onset_min_frames < 1:
            raise ValueError(f"onset_min_frames debe ser >= 1, recibido: {self.onset_min_frames}")
        if self.pre_roll_ms < 0:
            raise ValueError(f"pre_roll_ms debe ser >= 0, recibido: {self.pre_roll_ms}")
        if self.trailing_silence_ms <= 0:
            raise ValueError(f"trailing_silence_ms debe ser > 0, recibido: {self.trailing_silence_ms}")
        if self.min_speech_ms < 0:
            raise ValueError(f"min_speech_ms debe ser >= 0, recibido: {self.min_speech_ms}")
        if not isinstance(self.max_utterance_s, (int, float)) or math.isnan(self.max_utterance_s) or math.isinf(self.max_utterance_s):
            raise ValueError(f"max_utterance_s inválido: {self.max_utterance_s!r}")
        if self.max_utterance_s <= 0.0:
            raise ValueError(f"max_utterance_s debe ser > 0.0, recibido: {self.max_utterance_s}")
        if self.max_utterance_s < (self.min_speech_ms / 1000.0):
            raise ValueError(
                f"max_utterance_s ({self.max_utterance_s}) no puede ser menor que min_speech_ms/1000 ({self.min_speech_ms / 1000.0})"
            )
        if self.dtx_gap_ms <= 0:
            raise ValueError(f"dtx_gap_ms debe ser > 0, recibido: {self.dtx_gap_ms}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate debe ser > 0, recibido: {self.sample_rate}")
        if self.channels < 1:
            raise ValueError(f"channels debe ser >= 1, recibido: {self.channels}")
        min_frame_bytes = BYTES_PER_INT16_SAMPLE * self.channels
        if self.max_user_buffer_bytes < min_frame_bytes:
            raise ValueError(
                f"max_user_buffer_bytes ({self.max_user_buffer_bytes}) debe ser >= {min_frame_bytes}"
            )
        if self.max_pending_utterances < 1:
            raise ValueError(f"max_pending_utterances debe ser >= 1, recibido: {self.max_pending_utterances}")
        if self.overload_policy not in ("drop_oldest", "drop_newest"):
            raise ValueError(f"overload_policy inválida: {self.overload_policy!r}")

    @property
    def frame_bytes(self) -> int:
        return BYTES_PER_INT16_SAMPLE * self.channels

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * BYTES_PER_INT16_SAMPLE

    @property
    def pre_roll_frames(self) -> int:
        if self.pre_roll_ms <= 0:
            return 0
        return max(1, int(math.ceil(self.pre_roll_ms / self.frame_ms)))

    @property
    def pre_roll_s(self) -> float:
        return self.pre_roll_ms / 1000.0

    @property
    def trailing_silence_frames(self) -> int:
        return max(1, int(math.ceil(self.trailing_silence_ms / self.frame_ms)))

    @property
    def trailing_silence_s(self) -> float:
        return self.trailing_silence_ms / 1000.0

    @property
    def dtx_gap_s(self) -> float:
        return self.dtx_gap_ms / 1000.0

    @property
    def min_speech_bytes(self) -> int:
        return int(round((self.min_speech_ms / 1000.0) * self.bytes_per_second))

    @property
    def max_utterance_bytes(self) -> int:
        return int(round(self.max_utterance_s * self.bytes_per_second))


# Preset para comandos cortos de voz (/listen): respuesta ágil (700 ms silencio final).
VOICE_COMMANDS_ENDPOINTING_CONFIG = EndpointingConfig(
    vad_threshold=0.0005,
    frame_ms=20,
    onset_min_frames=3,
    pre_roll_ms=300,
    trailing_silence_ms=700,
    min_speech_ms=240,
    max_utterance_s=10.0,
    dtx_gap_ms=60,
    sample_rate=DISCORD_SAMPLE_RATE,
    channels=DISCORD_CHANNELS,
    max_user_buffer_bytes=DISCORD_SAMPLE_RATE * DISCORD_CHANNELS * BYTES_PER_INT16_SAMPLE * 12,
    max_pending_utterances=4,
    overload_policy="drop_oldest",
)

# Preset para traductor conversacional (/translate): tolera pausas intra-oración algo más largas (800 ms)
# y descarta emisiones breves (< 500 ms) para reducir traducciones espurias.
TRANSLATOR_ENDPOINTING_CONFIG = EndpointingConfig(
    vad_threshold=0.0005,
    frame_ms=20,
    onset_min_frames=3,
    pre_roll_ms=300,
    trailing_silence_ms=800,
    min_speech_ms=500,
    max_utterance_s=8.0,
    dtx_gap_ms=60,
    sample_rate=DISCORD_SAMPLE_RATE,
    channels=DISCORD_CHANNELS,
    max_user_buffer_bytes=DISCORD_SAMPLE_RATE * DISCORD_CHANNELS * BYTES_PER_INT16_SAMPLE * 10,
    max_pending_utterances=4,
    overload_policy="drop_oldest",
)


@dataclasses.dataclass
class SegmentedUtterance:
    """Emisión cerrada de un usuario lista para remuestreo/STT fuera del hilo receptor."""

    user_id: int
    generation: int
    pcm_data: bytearray
    close_reason: str
    voiced_bytes: int
    duration_s: float
    created_at: float
    diagnostics: UtteranceSegmentationDiagnostics | None = None

    def wipe(self) -> None:
        """Sobrescribe best-effort el buffer mutable de la emisión con 0x00 y lo vacía."""
        zero_bytearray(self.pcm_data)
        self.pcm_data.clear()


class _UserSegmentState:
    __slots__ = (
        "generation",
        "pre_roll",
        "onset_buf",
        "active_packets",
        "trailing_silence",
        "pending_utterances",
        "active_bytes",
        "voiced_bytes",
        "in_speech",
        "last_voice_ts",
        "last_pkt_ts",
        "silence_frames_count",
        "diag_utt_start_mono_s",
        "diag_voiced_frames",
        "diag_silent_frames",
        "diag_temporal_gaps",
        "diag_max_temporal_gap_ms",
        "diag_dtx_inferred_gaps",
        "diag_onset_confirmed_frames",
        "diag_onset_discarded_dtx_frames",
        "diag_onset_moved_preroll_frames",
        "diag_preroll_frames_used",
        "diag_preroll_bytes_used",
        "diag_noise_spikes_rejected",
        "diag_false_triggers_dropped",
        "user_voiced_packets",
        "user_silent_packets",
        "user_dtx_gap_count",
        "user_noise_spikes_rejected",
        "user_false_triggers_dropped",
        "user_emitted_utterances",
        "user_dropped_bytes",
        "user_dropped_utterances_overload",
    )

    def __init__(self, pre_roll_maxlen: int) -> None:
        self.generation: int = 0
        self.pre_roll: collections.deque[tuple[float, bytearray]] = collections.deque(
            maxlen=pre_roll_maxlen if pre_roll_maxlen > 0 else 0
        )
        self.onset_buf: list[tuple[float, bytearray]] = []
        self.active_packets: list[tuple[float, bytearray, bool]] = []
        self.trailing_silence: list[tuple[float, bytearray]] = []
        self.pending_utterances: collections.deque[SegmentedUtterance] = collections.deque()
        self.active_bytes: int = 0
        self.voiced_bytes: int = 0
        self.in_speech: bool = False
        self.last_voice_ts: float = 0.0
        self.last_pkt_ts: float = 0.0
        self.silence_frames_count: int = 0
        self.diag_utt_start_mono_s: float = 0.0
        self.diag_voiced_frames: int = 0
        self.diag_silent_frames: int = 0
        self.diag_temporal_gaps: int = 0
        self.diag_max_temporal_gap_ms: float = 0.0
        self.diag_dtx_inferred_gaps: int = 0
        self.diag_onset_confirmed_frames: int = 0
        self.diag_onset_discarded_dtx_frames: int = 0
        self.diag_onset_moved_preroll_frames: int = 0
        self.diag_preroll_frames_used: int = 0
        self.diag_preroll_bytes_used: int = 0
        self.diag_noise_spikes_rejected: int = 0
        self.diag_false_triggers_dropped: int = 0
        self.user_voiced_packets: int = 0
        self.user_silent_packets: int = 0
        self.user_dtx_gap_count: int = 0
        self.user_noise_spikes_rejected: int = 0
        self.user_false_triggers_dropped: int = 0
        self.user_emitted_utterances: int = 0
        self.user_dropped_bytes: int = 0
        self.user_dropped_utterances_overload: int = 0

    def reset_diag_counters(self, *, clear_user_deltas: bool = False) -> None:
        self.diag_utt_start_mono_s = 0.0
        self.diag_voiced_frames = 0
        self.diag_silent_frames = 0
        self.diag_temporal_gaps = 0
        self.diag_max_temporal_gap_ms = 0.0
        self.diag_dtx_inferred_gaps = 0
        self.diag_onset_confirmed_frames = 0
        self.diag_onset_discarded_dtx_frames = 0
        self.diag_onset_moved_preroll_frames = 0
        self.diag_preroll_frames_used = 0
        self.diag_preroll_bytes_used = 0
        if clear_user_deltas:
            self.diag_noise_spikes_rejected = 0
            self.diag_false_triggers_dropped = 0


def _zero_and_clear_items(items: Any) -> int:
    freed = 0
    for item in items:
        ba = item[1]
        freed += len(ba)
        zero_bytearray(ba)
    items.clear()
    return freed


class AudioSegmenter:
    """
    Segmentador thread-safe multiusuario con:
      - Pre-roll acotado por frames y podado por timestamp (300 ms por defecto).
      - Confirmación de onset multi-frame (3 frames consecutivos > vad_threshold).
      - Silencio final dual: contador de frames silenciosos O transcurso temporal (DTX).
      - Cierre DTX sin llegada de paquetes (poll_timeouts) y pre-anexado (dtx_gap_before_next_speech).
      - Límites explícitos por duración, bytes por usuario y cola de emisiones pendientes.
      - Sobrescritura best-effort con 0x00 al descartar, emitir, revocar o limpiar.
    """

    def __init__(
        self,
        config: EndpointingConfig | None = None,
        *,
        diagnostics_enabled: bool | None = None,
    ) -> None:
        self.config: EndpointingConfig = config or VOICE_COMMANDS_ENDPOINTING_CONFIG
        self._lock = threading.Lock()
        self._users: dict[int, _UserSegmentState] = {}
        self._generations: dict[int, int] = {}
        self._diagnostics_enabled: bool = (
            is_voice_telemetry_enabled()
            if diagnostics_enabled is None
            else bool(diagnostics_enabled)
        )

        # Contadores observacionales sin contenido de audio ni transcripciones
        self.voiced_packets: int = 0
        self.silent_packets: int = 0
        self.dtx_gap_count: int = 0
        self.noise_spikes_rejected: int = 0
        self.false_triggers_dropped: int = 0
        self.dropped_bytes: int = 0
        self.dropped_utterances_overload: int = 0
        self.emitted_utterances: int = 0
        self.energy_max: float = 0.0

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._diagnostics_enabled = bool(enabled)
            if not self._diagnostics_enabled:
                for st in self._users.values():
                    st.reset_diag_counters(clear_user_deltas=True)

    def _get_or_create_user_locked(self, user_id: int) -> _UserSegmentState:
        st = self._users.get(user_id)
        if st is None:
            st = _UserSegmentState(self.config.pre_roll_frames)
            st.generation = self._generations.get(user_id, 0)
            self._users[user_id] = st
        return st

    def _prune_pre_roll_locked(self, st: _UserSegmentState, now: float) -> None:
        if not st.pre_roll:
            return
        if self.config.pre_roll_frames <= 0:
            _zero_and_clear_items(st.pre_roll)
            return
        cutoff = now - self.config.pre_roll_s - 1e-6
        while st.pre_roll and st.pre_roll[0][0] < cutoff:
            _ts, old_ba = st.pre_roll.popleft()
            zero_bytearray(old_ba)

    def _append_pre_roll_locked(self, st: _UserSegmentState, ts: float, ba: bytearray) -> None:
        if self.config.pre_roll_frames <= 0:
            zero_bytearray(ba)
            return
        self._prune_pre_roll_locked(st, ts)
        if st.pre_roll.maxlen and len(st.pre_roll) >= st.pre_roll.maxlen:
            _old_ts, old_ba = st.pre_roll.popleft()
            zero_bytearray(old_ba)
        st.pre_roll.append((ts, ba))

    def _active_buffered_bytes_locked(self, st: _UserSegmentState) -> int:
        return (
            sum(len(b) for _, b in st.pre_roll)
            + sum(len(b) for _, b in st.onset_buf)
            + st.active_bytes
        )

    def _pending_utterance_bytes_locked(self, st: _UserSegmentState) -> int:
        return sum(len(u.pcm_data) for u in st.pending_utterances)

    def _buffered_bytes_for_state_locked(self, st: _UserSegmentState) -> int:
        return self._active_buffered_bytes_locked(st) + self._pending_utterance_bytes_locked(st)

    def _enforce_user_byte_cap_locked(self, st: _UserSegmentState) -> None:
        cap = self.config.max_user_buffer_bytes
        total = self._buffered_bytes_for_state_locked(st)
        if total <= cap:
            return

        # 0. Con drop_oldest, desalojar emisiones pendientes antiguas antes de recortar captura activa
        if self.config.overload_policy == "drop_oldest":
            while total > cap and st.pending_utterances:
                old = st.pending_utterances.popleft()
                n = len(old.pcm_data)
                old.wipe()
                total -= n
                self.dropped_bytes += n
                self.dropped_utterances_overload += 1
                if self._diagnostics_enabled:
                    st.user_dropped_bytes += n
                    st.user_dropped_utterances_overload += 1

        # 1. Descartar primero pre-roll más antiguo
        while total > cap and st.pre_roll:
            _ts, old_ba = st.pre_roll.popleft()
            n = len(old_ba)
            zero_bytearray(old_ba)
            total -= n
            self.dropped_bytes += n
            if self._diagnostics_enabled:
                st.user_dropped_bytes += n

        # 2. Luego descartar paquetes activos más antiguos manteniendo voiced_bytes consistente
        while total > cap and st.active_packets:
            _ts, old_ba, was_voiced = st.active_packets.pop(0)
            n = len(old_ba)
            zero_bytearray(old_ba)
            st.active_bytes = max(0, st.active_bytes - n)
            if was_voiced:
                st.voiced_bytes = max(0, st.voiced_bytes - n)
            total -= n
            self.dropped_bytes += n
            if self._diagnostics_enabled:
                st.user_dropped_bytes += n

        # 3. Luego descartar onset más antiguo si aún excede
        while total > cap and st.onset_buf:
            _ts, old_ba = st.onset_buf.pop(0)
            n = len(old_ba)
            zero_bytearray(old_ba)
            total -= n
            self.dropped_bytes += n
            if self._diagnostics_enabled:
                st.user_dropped_bytes += n

        # 4. Finalmente silencio final en cola si aún excede
        while total > cap and st.trailing_silence:
            _ts, old_ba = st.trailing_silence.pop(0)
            n = len(old_ba)
            zero_bytearray(old_ba)
            st.active_bytes = max(0, st.active_bytes - n)
            total -= n
            self.dropped_bytes += n
            if self._diagnostics_enabled:
                st.user_dropped_bytes += n

        # Invariante explícita: voiced_bytes nunca supera active_bytes ni es negativo
        if st.voiced_bytes > st.active_bytes:
            st.voiced_bytes = st.active_bytes

    def _enqueue_utterance_locked(self, st: _UserSegmentState, utt: SegmentedUtterance) -> SegmentedUtterance | None:
        cap = self.config.max_user_buffer_bytes
        utt_len = len(utt.pcm_data)

        if self.config.overload_policy == "drop_oldest":
            while (
                len(st.pending_utterances) >= self.config.max_pending_utterances
                or (self._buffered_bytes_for_state_locked(st) + utt_len) > cap
            ) and st.pending_utterances:
                old = st.pending_utterances.popleft()
                old_len = len(old.pcm_data)
                old.wipe()
                self.dropped_bytes += old_len
                self.dropped_utterances_overload += 1
                if self._diagnostics_enabled:
                    st.user_dropped_bytes += old_len
                    st.user_dropped_utterances_overload += 1

            while (self._buffered_bytes_for_state_locked(st) + utt_len) > cap and st.pre_roll:
                _ts, old_ba = st.pre_roll.popleft()
                n = len(old_ba)
                zero_bytearray(old_ba)
                self.dropped_bytes += n
                if self._diagnostics_enabled:
                    st.user_dropped_bytes += n

            if (self._buffered_bytes_for_state_locked(st) + utt_len) > cap:
                utt.wipe()
                self.dropped_bytes += utt_len
                self.dropped_utterances_overload += 1
                if self._diagnostics_enabled:
                    st.user_dropped_bytes += utt_len
                    st.user_dropped_utterances_overload += 1
                return None
        else:
            if (
                len(st.pending_utterances) >= self.config.max_pending_utterances
                or (self._buffered_bytes_for_state_locked(st) + utt_len) > cap
            ):
                utt.wipe()
                self.dropped_bytes += utt_len
                self.dropped_utterances_overload += 1
                if self._diagnostics_enabled:
                    st.user_dropped_bytes += utt_len
                    st.user_dropped_utterances_overload += 1
                return None

        st.pending_utterances.append(utt)
        self.emitted_utterances += 1
        if self._diagnostics_enabled:
            st.user_emitted_utterances += 1
        return utt

    def _finalize_locked(
        self,
        user_id: int,
        st: _UserSegmentState,
        reason: str,
        now: float,
    ) -> SegmentedUtterance | None:
        trailing_discarded = len(st.trailing_silence)
        # Al cerrar emisión por silencio/DTX/duración, descartar la cola de silencio final con 0x00
        if st.trailing_silence:
            freed = _zero_and_clear_items(st.trailing_silence)
            st.active_bytes = max(0, st.active_bytes - freed)

        voiced_bytes = st.voiced_bytes
        if not st.active_packets or voiced_bytes < self.config.min_speech_bytes:
            self.false_triggers_dropped += 1
            _zero_and_clear_items(st.active_packets)
            _zero_and_clear_items(st.onset_buf)
            st.active_bytes = 0
            st.voiced_bytes = 0
            st.in_speech = False
            st.last_voice_ts = 0.0
            st.silence_frames_count = 0
            if self._diagnostics_enabled:
                st.diag_false_triggers_dropped += 1
                st.user_false_triggers_dropped += 1
                st.reset_diag_counters(clear_user_deltas=False)
            return None

        pcm = bytearray()
        for _ts, ba, _is_v in st.active_packets:
            pcm.extend(ba)
            zero_bytearray(ba)
        st.active_packets.clear()
        _zero_and_clear_items(st.onset_buf)
        st.active_bytes = 0
        st.voiced_bytes = 0
        st.in_speech = False
        st.last_voice_ts = 0.0
        st.silence_frames_count = 0

        safe_voiced = min(voiced_bytes, len(pcm))
        bps = float(self.config.bytes_per_second)
        dur_s = len(pcm) / bps
        diag: UtteranceSegmentationDiagnostics | None = None
        if self._diagnostics_enabled:
            noise_delta = st.diag_noise_spikes_rejected
            false_delta = st.diag_false_triggers_dropped
            pre_roll_ms_used = (st.diag_preroll_bytes_used / bps) * 1000.0 if bps > 0 else 0.0
            diag = UtteranceSegmentationDiagnostics(
                voiced_frames=st.diag_voiced_frames,
                silent_frames=st.diag_silent_frames,
                trailing_silence_discarded_frames=trailing_discarded,
                temporal_gap_count=st.diag_temporal_gaps,
                max_temporal_gap_ms=st.diag_max_temporal_gap_ms,
                dtx_inferred_gap_count=st.diag_dtx_inferred_gaps,
                dtx_observed_available=False,
                onset_confirmed_frames=st.diag_onset_confirmed_frames,
                onset_discarded_dtx_frames=st.diag_onset_discarded_dtx_frames,
                onset_moved_to_preroll_frames=st.diag_onset_moved_preroll_frames,
                pre_roll_frames_used=st.diag_preroll_frames_used,
                pre_roll_bytes_used=st.diag_preroll_bytes_used,
                pre_roll_ms_used=pre_roll_ms_used,
                noise_spikes_rejected_delta=noise_delta,
                false_triggers_dropped_delta=false_delta,
                close_reason=reason,
                duration_s=dur_s,
                voiced_s=safe_voiced / bps if bps > 0 else 0.0,
                voiced_bytes=safe_voiced,
                total_bytes=len(pcm),
                utterance_start_mono_s=st.diag_utt_start_mono_s,
                utterance_close_mono_s=now,
            )
            st.reset_diag_counters(clear_user_deltas=True)

        utt = SegmentedUtterance(
            user_id=user_id,
            generation=st.generation,
            pcm_data=pcm,
            close_reason=reason,
            voiced_bytes=safe_voiced,
            duration_s=dur_s,
            created_at=now,
            diagnostics=diag,
        )
        return self._enqueue_utterance_locked(st, utt)

    def push_pcm(
        self,
        user_id: int,
        raw_pcm: bytes | bytearray | memoryview,
        *,
        now_ts: float | None = None,
    ) -> list[SegmentedUtterance]:
        """
        Procesa un paquete PCM 48 kHz estéreo int16 de un usuario autorizado.

        Retorna la lista de emisiones recién cerradas (0, 1 o más si un hueco DTX
        obligó a cerrar la emisión previa antes de procesar este paquete).
        """
        if not raw_pcm:
            return []

        frame_bytes = self.config.frame_bytes
        usable_bytes = (len(raw_pcm) // frame_bytes) * frame_bytes
        if usable_bytes == 0:
            return []

        now = float(now_ts) if now_ts is not None else time.monotonic()
        pcm_slice = raw_pcm[:usable_bytes]
        energy = compute_frame_energy(pcm_slice, channels=self.config.channels)
        is_voiced = energy > self.config.vad_threshold

        emitted: list[SegmentedUtterance] = []
        with self._lock:
            st = self._get_or_create_user_locked(user_id)

            # Detección de hueco DTX entre paquetes consecutivos
            is_dtx_gap = st.last_pkt_ts > 0.0 and (now - st.last_pkt_ts) > self.config.dtx_gap_s

            # Paso 1: si hubo un hueco DTX real suficiente estando en habla, cerrar primero la emisión anterior
            if (
                is_dtx_gap
                and st.in_speech
                and st.last_voice_ts > 0.0
                and (now - st.last_voice_ts) >= self.config.trailing_silence_s
            ):
                utt = self._finalize_locked(user_id, st, "dtx_gap_before_next_speech", now)
                if utt is not None:
                    emitted.append(utt)

            if is_dtx_gap:
                self.dtx_gap_count += 1
                if self._diagnostics_enabled:
                    st.user_dtx_gap_count += 1
                    gap_ms = max(0.0, (now - st.last_pkt_ts) * 1000.0)
                    st.diag_temporal_gaps += 1
                    st.diag_dtx_inferred_gaps += 1
                    if gap_ms > st.diag_max_temporal_gap_ms:
                        st.diag_max_temporal_gap_ms = gap_ms
                self._prune_pre_roll_locked(st, now)
                # Un onset incompleto antes del hueco DTX no debe mezclarse con voz nueva
                if not st.in_speech and st.onset_buf:
                    if self._diagnostics_enabled:
                        st.diag_onset_discarded_dtx_frames += len(st.onset_buf)
                        st.diag_noise_spikes_rejected += 1
                        st.user_noise_spikes_rejected += 1
                    self.noise_spikes_rejected += 1
                    _zero_and_clear_items(st.onset_buf)
            st.last_pkt_ts = now

            if energy > self.energy_max:
                self.energy_max = energy
            if is_voiced:
                self.voiced_packets += 1
                if self._diagnostics_enabled:
                    st.user_voiced_packets += 1
            else:
                self.silent_packets += 1
                if self._diagnostics_enabled:
                    st.user_silent_packets += 1

            # Truncar paquete individual si por sí solo excede el límite de buffer por usuario
            chunk = bytearray(pcm_slice)
            max_single = min(self.config.max_user_buffer_bytes, self.config.max_utterance_bytes)
            if len(chunk) > max_single:
                keep = (max_single // frame_bytes) * frame_bytes
                excess = len(chunk) - keep
                if keep > 0:
                    tail = bytearray(chunk[excess:])
                    zero_bytearray(chunk)
                    chunk = tail
                else:
                    zero_bytearray(chunk)
                    self.dropped_bytes += excess
                    if self._diagnostics_enabled:
                        st.user_dropped_bytes += excess
                    return emitted
                self.dropped_bytes += excess
                if self._diagnostics_enabled:
                    st.user_dropped_bytes += excess

            if not st.in_speech:
                if is_voiced:
                    st.onset_buf.append((now, chunk))
                    if len(st.onset_buf) >= self.config.onset_min_frames:
                        st.in_speech = True
                        st.silence_frames_count = 0
                        self._prune_pre_roll_locked(st, now)
                        if self._diagnostics_enabled:
                            pre_n = len(st.pre_roll)
                            pre_bytes = sum(len(pba) for _, pba in st.pre_roll)
                            onset_n = len(st.onset_buf)
                            st.diag_utt_start_mono_s = (
                                st.pre_roll[0][0] if pre_n > 0 else st.onset_buf[0][0]
                            )
                            st.diag_preroll_frames_used = pre_n
                            st.diag_preroll_bytes_used = pre_bytes
                            st.diag_onset_confirmed_frames = onset_n
                            st.diag_silent_frames += pre_n
                            st.diag_voiced_frames += onset_n
                        for pts, pba in st.pre_roll:
                            st.active_packets.append((pts, pba, False))
                            st.active_bytes += len(pba)
                        st.pre_roll.clear()
                        for ots, oba in st.onset_buf:
                            st.active_packets.append((ots, oba, True))
                            st.active_bytes += len(oba)
                            st.voiced_bytes += len(oba)
                        st.onset_buf.clear()
                        st.last_voice_ts = now
                else:
                    if st.onset_buf:
                        if self._diagnostics_enabled:
                            st.diag_onset_moved_preroll_frames += len(st.onset_buf)
                            st.diag_noise_spikes_rejected += 1
                            st.user_noise_spikes_rejected += 1
                        self.noise_spikes_rejected += 1
                        for ots, oba in st.onset_buf:
                            self._append_pre_roll_locked(st, ots, oba)
                        st.onset_buf.clear()
                    self._append_pre_roll_locked(st, now, chunk)
            else:
                if is_voiced:
                    # Si veníamos de pausa breve intra-frase, reincorporar esos frames silenciosos
                    pending_bytes = st.active_bytes + len(chunk)
                    if pending_bytes > self.config.max_utterance_bytes:
                        utt = self._finalize_locked(user_id, st, "max_duration", now)
                        if utt is not None:
                            emitted.append(utt)
                        # El nuevo paquete inicia limpiamente la siguiente evaluación
                        if self.config.onset_min_frames == 1:
                            st.in_speech = True
                            if self._diagnostics_enabled:
                                st.diag_utt_start_mono_s = now
                                st.diag_onset_confirmed_frames = 1
                                st.diag_voiced_frames = 1
                            st.active_packets.append((now, chunk, True))
                            st.active_bytes += len(chunk)
                            st.voiced_bytes += len(chunk)
                            st.last_voice_ts = now
                        else:
                            st.onset_buf.append((now, chunk))
                    else:
                        if st.trailing_silence:
                            if self._diagnostics_enabled:
                                st.diag_silent_frames += len(st.trailing_silence)
                            for sts, sba in st.trailing_silence:
                                st.active_packets.append((sts, sba, False))
                            st.trailing_silence.clear()
                        if self._diagnostics_enabled:
                            st.diag_voiced_frames += 1
                        st.active_packets.append((now, chunk, True))
                        st.active_bytes += len(chunk)
                        st.voiced_bytes += len(chunk)
                        st.silence_frames_count = 0
                        st.last_voice_ts = now
                else:
                    # Silencio estando en habla: cerrar por contador de frames O por reloj (DTX)
                    st.silence_frames_count += 1
                    st.trailing_silence.append((now, chunk))
                    st.active_bytes += len(chunk)
                    elapsed_silence = (now - st.last_voice_ts) if st.last_voice_ts > 0.0 else 0.0
                    if (
                        st.silence_frames_count >= self.config.trailing_silence_frames
                        or elapsed_silence >= self.config.trailing_silence_s
                    ):
                        utt = self._finalize_locked(user_id, st, "trailing_silence", now)
                        if utt is not None:
                            emitted.append(utt)
                    elif st.active_bytes > self.config.max_utterance_bytes:
                        utt = self._finalize_locked(user_id, st, "max_duration", now)
                        if utt is not None:
                            emitted.append(utt)

            self._enforce_user_byte_cap_locked(st)
            return emitted

    def poll_timeouts(self, *, now_ts: float | None = None) -> list[SegmentedUtterance]:
        """Cierra emisiones en curso cuando DTX impide que lleguen nuevos paquetes."""
        now = float(now_ts) if now_ts is not None else time.monotonic()
        emitted: list[SegmentedUtterance] = []
        with self._lock:
            for user_id, st in list(self._users.items()):
                if (
                    st.in_speech
                    and st.last_voice_ts > 0.0
                    and (now - st.last_voice_ts) >= self.config.trailing_silence_s
                ):
                    utt = self._finalize_locked(user_id, st, "dtx_silence_timeout", now)
                    if utt is not None:
                        emitted.append(utt)
        return emitted

    def flush_user(
        self,
        user_id: int,
        *,
        reason: str = "flush",
        require_min_speech: bool = True,
        now_ts: float | None = None,
    ) -> SegmentedUtterance | None:
        """Fuerza el cierre y extracción del audio acumulado de un usuario."""
        now = float(now_ts) if now_ts is not None else time.monotonic()
        with self._lock:
            st = self._users.get(user_id)
            if st is None:
                return None
            if require_min_speech:
                if not st.active_packets and not st.onset_buf:
                    return None
                if st.onset_buf and not st.active_packets:
                    return None
                return self._finalize_locked(user_id, st, reason, now)

            # Flush best-effort (ej. límite corto en smart_record_audio legacy)
            pcm = bytearray()
            for _ts, ba in st.pre_roll:
                pcm.extend(ba)
                zero_bytearray(ba)
            st.pre_roll.clear()
            for _ts, ba, _is_v in st.active_packets:
                pcm.extend(ba)
                zero_bytearray(ba)
            st.active_packets.clear()
            for _ts, ba in st.onset_buf:
                pcm.extend(ba)
                zero_bytearray(ba)
            st.onset_buf.clear()
            _zero_and_clear_items(st.trailing_silence)
            voiced_bytes = st.voiced_bytes
            st.active_bytes = 0
            st.voiced_bytes = 0
            st.in_speech = False
            st.last_voice_ts = 0.0
            st.silence_frames_count = 0
            if not pcm:
                if self._diagnostics_enabled:
                    st.reset_diag_counters(clear_user_deltas=True)
                return None
            bps = float(self.config.bytes_per_second)
            diag: UtteranceSegmentationDiagnostics | None = None
            if self._diagnostics_enabled:
                noise_delta = st.diag_noise_spikes_rejected
                false_delta = st.diag_false_triggers_dropped
                pre_roll_ms_used = (st.diag_preroll_bytes_used / bps) * 1000.0 if bps > 0 else 0.0
                safe_v = voiced_bytes or len(pcm)
                diag = UtteranceSegmentationDiagnostics(
                    voiced_frames=st.diag_voiced_frames,
                    silent_frames=st.diag_silent_frames,
                    trailing_silence_discarded_frames=0,
                    temporal_gap_count=st.diag_temporal_gaps,
                    max_temporal_gap_ms=st.diag_max_temporal_gap_ms,
                    dtx_inferred_gap_count=st.diag_dtx_inferred_gaps,
                    dtx_observed_available=False,
                    onset_confirmed_frames=st.diag_onset_confirmed_frames,
                    onset_discarded_dtx_frames=st.diag_onset_discarded_dtx_frames,
                    onset_moved_to_preroll_frames=st.diag_onset_moved_preroll_frames,
                    pre_roll_frames_used=st.diag_preroll_frames_used,
                    pre_roll_bytes_used=st.diag_preroll_bytes_used,
                    pre_roll_ms_used=pre_roll_ms_used,
                    noise_spikes_rejected_delta=noise_delta,
                    false_triggers_dropped_delta=false_delta,
                    close_reason=reason,
                    duration_s=len(pcm) / bps,
                    voiced_s=safe_v / bps if bps > 0 else 0.0,
                    voiced_bytes=safe_v,
                    total_bytes=len(pcm),
                    utterance_start_mono_s=st.diag_utt_start_mono_s,
                    utterance_close_mono_s=now,
                )
                st.reset_diag_counters(clear_user_deltas=True)
            return SegmentedUtterance(
                user_id=user_id,
                generation=st.generation,
                pcm_data=pcm,
                close_reason=reason,
                voiced_bytes=voiced_bytes or len(pcm),
                duration_s=len(pcm) / bps,
                created_at=now,
                diagnostics=diag,
            )

    def pop_utterance(self, user_id: int) -> SegmentedUtterance | None:
        """Extrae la emisión pendiente más antigua de un usuario (FIFO)."""
        with self._lock:
            st = self._users.get(user_id)
            if st is None or not st.pending_utterances:
                return None
            return st.pending_utterances.popleft()

    def has_pending_utterances(self, user_id: int) -> bool:
        with self._lock:
            st = self._users.get(user_id)
            return bool(st is not None and st.pending_utterances)

    def get_user_generation(self, user_id: int) -> int:
        with self._lock:
            return self._generations.get(user_id, 0)

    def sync_user_generation(self, user_id: int, generation: int) -> int:
        """Sincroniza monotónicamente la generación de consentimiento (nunca retrocede)."""
        with self._lock:
            target = max(self._generations.get(user_id, 0), int(generation))
            self._generations[user_id] = target
            st = self._users.get(user_id)
            if st is not None:
                st.generation = target
            return target

    def active_buffered_bytes(self, user_id: int) -> int:
        with self._lock:
            st = self._users.get(user_id)
            if st is None:
                return 0
            return self._active_buffered_bytes_locked(st)

    def pending_utterance_bytes(self, user_id: int) -> int:
        with self._lock:
            st = self._users.get(user_id)
            if st is None:
                return 0
            return self._pending_utterance_bytes_locked(st)

    def buffered_bytes(self, user_id: int) -> int:
        with self._lock:
            st = self._users.get(user_id)
            if st is None:
                return 0
            return self._buffered_bytes_for_state_locked(st)

    def active_user_ids(self) -> set[int]:
        with self._lock:
            return {
                uid
                for uid, st in self._users.items()
                if self._buffered_bytes_for_state_locked(st) > 0 or bool(st.pending_utterances)
            }

    @staticmethod
    def _build_user_stats_locked(st: _UserSegmentState) -> dict[str, int]:
        return {
            "voiced_packets": st.user_voiced_packets,
            "silent_packets": st.user_silent_packets,
            "dtx_gap_count": st.user_dtx_gap_count,
            "noise_spikes_rejected": st.user_noise_spikes_rejected,
            "false_triggers_dropped": st.user_false_triggers_dropped,
            "emitted_utterances": st.user_emitted_utterances,
            "dropped_bytes": st.user_dropped_bytes,
            "dropped_utterances_overload": st.user_dropped_utterances_overload,
        }

    def get_user_stats(self, user_id: int) -> dict[str, int] | None:
        """Devuelve totales acumulados estrictamente del usuario indicado (sin contaminación cruzada)."""
        with self._lock:
            st = self._users.get(user_id)
            if st is None or not self._diagnostics_enabled:
                return None
            return self._build_user_stats_locked(st)

    def revoke_user(
        self,
        user_id: int,
        *,
        stats_out: list[dict[str, int]] | None = None,
    ) -> int:
        """Incrementa la generación del usuario y pone en 0x00 todo su audio pendiente y activo."""
        with self._lock:
            new_gen = self._generations.get(user_id, 0) + 1
            self._generations[user_id] = new_gen
            st = self._users.pop(user_id, None)
            if st is not None:
                _zero_and_clear_items(st.pre_roll)
                _zero_and_clear_items(st.onset_buf)
                _zero_and_clear_items(st.active_packets)
                _zero_and_clear_items(st.trailing_silence)
                while st.pending_utterances:
                    utt = st.pending_utterances.popleft()
                    utt.wipe()
                st.active_bytes = 0
                st.voiced_bytes = 0
                st.in_speech = False
                st.last_voice_ts = 0.0
                st.silence_frames_count = 0
                if stats_out is not None and self._diagnostics_enabled:
                    try:
                        stats_out.append(self._build_user_stats_locked(st))
                    except Exception:
                        pass
            return new_gen

    def clear_all(
        self,
        *,
        user_stats_out: dict[int, dict[str, int]] | None = None,
    ) -> None:
        """Incrementa generaciones y borra con 0x00 todos los buffers de todos los usuarios."""
        with self._lock:
            for uid in list(self._users.keys()):
                self._generations[uid] = self._generations.get(uid, 0) + 1
                st = self._users.pop(uid)
                _zero_and_clear_items(st.pre_roll)
                _zero_and_clear_items(st.onset_buf)
                _zero_and_clear_items(st.active_packets)
                _zero_and_clear_items(st.trailing_silence)
                while st.pending_utterances:
                    utt = st.pending_utterances.popleft()
                    utt.wipe()
                if user_stats_out is not None and self._diagnostics_enabled:
                    try:
                        user_stats_out[uid] = self._build_user_stats_locked(st)
                    except Exception:
                        pass

    def get_stats(self) -> dict[str, Any]:
        """Devuelve métricas agregadas sin ningún contenido de audio ni texto."""
        with self._lock:
            pending_total = sum(len(st.pending_utterances) for st in self._users.values())
            active_bytes_total = sum(
                self._active_buffered_bytes_locked(st) for st in self._users.values()
            )
            pending_bytes_total = sum(
                self._pending_utterance_bytes_locked(st) for st in self._users.values()
            )
            return {
                "vad_threshold": self.config.vad_threshold,
                "onset_min_frames": self.config.onset_min_frames,
                "pre_roll_ms": self.config.pre_roll_ms,
                "trailing_silence_ms": self.config.trailing_silence_ms,
                "min_speech_ms": self.config.min_speech_ms,
                "max_utterance_s": self.config.max_utterance_s,
                "max_user_buffer_bytes": self.config.max_user_buffer_bytes,
                "max_pending_utterances": self.config.max_pending_utterances,
                "overload_policy": self.config.overload_policy,
                "voiced_packets": self.voiced_packets,
                "silent_packets": self.silent_packets,
                "dtx_gap_count": self.dtx_gap_count,
                "noise_spikes_rejected": self.noise_spikes_rejected,
                "false_triggers_dropped": self.false_triggers_dropped,
                "dropped_bytes": self.dropped_bytes,
                "dropped_utterances_overload": self.dropped_utterances_overload,
                "emitted_utterances": self.emitted_utterances,
                "pending_utterances": pending_total,
                "active_buffered_bytes": active_bytes_total,
                "pending_utterance_bytes": pending_bytes_total,
                "buffered_bytes": active_bytes_total + pending_bytes_total,
                "energy_max": round(self.energy_max, 6),
            }
