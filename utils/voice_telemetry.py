# utils/voice_telemetry.py
#
# Telemetría diagnóstica opcional y libre de PII para el pipeline de voz.
#
# Principios:
#   1. Desactivada por defecto (VOICE_TELEMETRY_ENABLED=false).
#   2. Agnóstica de Discord, STT, HTTP y bases de datos.
#   3. Instantáneas y deltas NO destructivos sobre contadores compartidos.
#   4. Cero texto literal, fragmentos, consultas, URLs, audio, hashes de texto,
#      identificadores de usuario (user_id), SSRC ni payloads de paquetes.
#   5. Fail-safe: un fallo al construir o emitir telemetría jamás altera el flujo funcional.

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import queue
import threading
from typing import Any, Callable

telemetry_logger = logging.getLogger("musicbot.voice_telemetry")

# PCM 48 kHz * 2 canales * 2 bytes int16 = 192,000 bytes/s -> 192.0 bytes/ms
DEFAULT_PCM_BYTES_PER_MS = 192.0
_TELEMETRY_QUEUE_MAXSIZE = 256


class _TelemetryDispatcher:
    """Despachador daemon acotado y lazy para emitir telemetría sin bloquear revocaciones."""

    def __init__(self, maxsize: int = _TELEMETRY_QUEUE_MAXSIZE) -> None:
        self._maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._queue: queue.Queue[Callable[[], Any]] | None = None
        self._thread: threading.Thread | None = None
        self._enqueued: int = 0
        self._emitted: int = 0
        self._dropped_full: int = 0
        self._errors: int = 0

    def _ensure_started_locked(self) -> queue.Queue[Callable[[], Any]]:
        if self._queue is None:
            self._queue = queue.Queue(maxsize=self._maxsize)
        if self._thread is None or not self._thread.is_alive():
            t = threading.Thread(
                target=self._run,
                args=(self._queue,),
                name="sewy-voice-telemetry",
                daemon=True,
            )
            self._thread = t
            t.start()
        return self._queue

    def _run(self, q: queue.Queue[Callable[[], Any]]) -> None:
        while True:
            task = q.get()
            try:
                task()
                with self._lock:
                    self._emitted += 1
            except Exception as exc:
                with self._lock:
                    self._errors += 1
                try:
                    telemetry_logger.debug(
                        "Fallo en worker de telemetría (%s).",
                        type(exc).__name__,
                    )
                except Exception:
                    pass
            finally:
                q.task_done()

    def enqueue(self, fn: Callable[[], Any]) -> bool:
        with self._lock:
            q = self._ensure_started_locked()
            try:
                q.put_nowait(fn)
                self._enqueued += 1
                return True
            except queue.Full:
                self._dropped_full += 1
                return False

    def flush(self, timeout: float = 1.0) -> bool:
        with self._lock:
            q = self._queue
        if q is None:
            return True
        import time

        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with q.all_tasks_done:
                if q.unfinished_tasks == 0:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                q.all_tasks_done.wait(timeout=min(remaining, 0.05))

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "started": 1 if (self._thread is not None and self._thread.is_alive()) else 0,
                "enqueued": self._enqueued,
                "emitted": self._emitted,
                "dropped_full": self._dropped_full,
                "errors": self._errors,
            }


_DISPATCHER = _TelemetryDispatcher()


def flush_voice_telemetry(timeout: float = 1.0) -> bool:
    """Espera de forma acotada a que se emitan los eventos pendientes (no-op si nunca inició)."""
    return _DISPATCHER.flush(timeout=timeout)


def get_telemetry_dispatcher_stats() -> dict[str, int]:
    """Estadísticas numéricas del despachador daemon de telemetría."""
    return _DISPATCHER.stats()


def is_voice_telemetry_enabled() -> bool:
    """Lee VOICE_TELEMETRY_ENABLED de config de forma fail-safe (default False)."""
    try:
        import config  # local import avoids import-cycle issues

        return bool(getattr(config, "VOICE_TELEMETRY_ENABLED", False))
    except Exception:
        return False


def _round_opt(val: float | None, ndigits: int = 3) -> float | None:
    if val is None:
        return None
    try:
        return round(float(val), ndigits)
    except Exception:
        return None


def compute_dict_delta(prev: dict[str, int] | None, curr: dict[str, int] | None) -> dict[str, int]:
    """Calcula delta no destructivo entre dos mapas de contadores (omite ceros)."""
    if not curr:
        return {}
    p = prev or {}
    out: dict[str, int] = {}
    for k, v in curr.items():
        d = int(v) - int(p.get(k, 0))
        if d > 0:
            out[str(k)] = d
    return out


@dataclass(frozen=True, slots=True)
class TransportMetricsSnapshot:
    """Instantánea inmutable y no destructiva de ConsentTransportGate (sin PII ni SSRC)."""

    captured_mono_s: float
    # Contadores globales acumulativos (no atribuibles a un único usuario sin contexto)
    forwarded_packets: int = 0
    dropped_unknown_ssrc: int = 0
    dropped_unauthorized: int = 0
    dropped_policy_counts: dict[str, int] = field(default_factory=dict)
    dropped_post_reset_revalidation: int = 0
    dropped_ssrc_cap_saturated: int = 0
    reset_attempts: int = 0
    reset_completed: int = 0
    reset_skipped_stale: int = 0
    ssrc_reassignments: int = 0
    # Contadores atribuidos al usuario autorizado en su consent_gen vigente
    user_consent_gen: int = 0
    user_auth_mono_s: float | None = None
    user_first_authorized_pkt_mono_s: float | None = None
    user_forwarded_packets: int = 0
    user_forwarded_bytes: int = 0
    user_dropped_policy_counts: dict[str, int] = field(default_factory=dict)
    user_dropped_post_reset: int = 0


@dataclass(frozen=True, slots=True)
class SinkMetricsSnapshot:
    """Instantánea inmutable y no destructiva de DiscordAudioSink (sin PII)."""

    captured_mono_s: float
    dropped_no_user: int = 0
    dropped_cleaned_up: int = 0
    dropped_empty_pcm: int = 0
    dropped_unauthorized: int = 0
    user_auth_mono_s: float | None = None
    user_first_pcm_mono_s: float | None = None
    user_pcm_callbacks: int = 0
    user_pcm_bytes: int = 0


@dataclass(frozen=True, slots=True)
class UtteranceSegmentationDiagnostics:
    """Métricas estructurales agregadas por emisión generadas por AudioSegmenter."""

    voiced_frames: int = 0
    silent_frames: int = 0
    trailing_silence_discarded_frames: int = 0
    temporal_gap_count: int = 0
    max_temporal_gap_ms: float = 0.0
    dtx_inferred_gap_count: int = 0
    dtx_observed_available: bool = False
    onset_confirmed_frames: int = 0
    onset_discarded_dtx_frames: int = 0
    onset_moved_to_preroll_frames: int = 0
    pre_roll_frames_used: int = 0
    pre_roll_bytes_used: int = 0
    pre_roll_ms_used: float = 0.0
    noise_spikes_rejected_delta: int = 0
    false_triggers_dropped_delta: int = 0
    close_reason: str = ""
    duration_s: float = 0.0
    voiced_s: float = 0.0
    voiced_bytes: int = 0
    total_bytes: int = 0
    utterance_start_mono_s: float = 0.0
    utterance_close_mono_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "voiced_frames": self.voiced_frames,
            "silent_frames": self.silent_frames,
            "trailing_silence_discarded_frames": self.trailing_silence_discarded_frames,
            "temporal_gap_count": self.temporal_gap_count,
            "max_temporal_gap_ms": round(self.max_temporal_gap_ms, 3),
            "dtx_inferred_gap_count": self.dtx_inferred_gap_count,
            "dtx_observed_available": self.dtx_observed_available,
            "onset_confirmed_frames": self.onset_confirmed_frames,
            "onset_discarded_dtx_frames": self.onset_discarded_dtx_frames,
            "onset_moved_to_preroll_frames": self.onset_moved_to_preroll_frames,
            "pre_roll_frames_used": self.pre_roll_frames_used,
            "pre_roll_bytes_used": self.pre_roll_bytes_used,
            "pre_roll_ms_used": round(self.pre_roll_ms_used, 3),
            "noise_spikes_rejected_delta": self.noise_spikes_rejected_delta,
            "false_triggers_dropped_delta": self.false_triggers_dropped_delta,
            "close_reason": self.close_reason,
            "duration_s": round(self.duration_s, 4),
            "voiced_s": round(self.voiced_s, 4),
            "voiced_bytes": self.voiced_bytes,
            "total_bytes": self.total_bytes,
        }


def compute_transport_delta(
    prev: TransportMetricsSnapshot | None,
    curr: TransportMetricsSnapshot | None,
) -> dict[str, Any]:
    """Calcula deltas no destructivos separando tráfico atribuido, ajeno y no atribuible."""
    if curr is None:
        return {}
    p = prev
    same_gen = p is not None and p.user_consent_gen == curr.user_consent_gen

    global_fwd = max(0, curr.forwarded_packets - (p.forwarded_packets if p else 0))
    user_fwd = max(0, curr.user_forwarded_packets - (p.user_forwarded_packets if same_gen else 0))
    user_fwd_bytes = max(0, curr.user_forwarded_bytes - (p.user_forwarded_bytes if same_gen else 0))
    other_auth_fwd = max(0, global_fwd - user_fwd)

    first_auth_rel_ms: float | None = None
    if curr.user_auth_mono_s is not None and curr.user_first_authorized_pkt_mono_s is not None:
        first_auth_rel_ms = round(
            max(0.0, (curr.user_first_authorized_pkt_mono_s - curr.user_auth_mono_s) * 1000.0),
            3,
        )

    return {
        "gate_user_fwd_pkts": user_fwd,
        "gate_user_fwd_bytes": user_fwd_bytes,
        "gate_other_auth_fwd_pkts": other_auth_fwd,
        "gate_unattr_unknown_ssrc_drops": max(
            0, curr.dropped_unknown_ssrc - (p.dropped_unknown_ssrc if p else 0)
        ),
        "gate_global_unauth_drops": max(
            0, curr.dropped_unauthorized - (p.dropped_unauthorized if p else 0)
        ),
        "gate_user_policy_drops": compute_dict_delta(
            p.user_dropped_policy_counts if same_gen else None,
            curr.user_dropped_policy_counts,
        ),
        "gate_global_policy_drops": compute_dict_delta(
            p.dropped_policy_counts if p else None,
            curr.dropped_policy_counts,
        ),
        "gate_user_post_reset_drops": max(
            0, curr.user_dropped_post_reset - (p.user_dropped_post_reset if same_gen else 0)
        ),
        "gate_global_post_reset_drops": max(
            0,
            curr.dropped_post_reset_revalidation
            - (p.dropped_post_reset_revalidation if p else 0),
        ),
        "gate_ssrc_cap_saturated_drops": max(
            0, curr.dropped_ssrc_cap_saturated - (p.dropped_ssrc_cap_saturated if p else 0)
        ),
        "gate_reset_attempts": max(0, curr.reset_attempts - (p.reset_attempts if p else 0)),
        "gate_reset_completed": max(0, curr.reset_completed - (p.reset_completed if p else 0)),
        "gate_reset_skipped_stale": max(
            0, curr.reset_skipped_stale - (p.reset_skipped_stale if p else 0)
        ),
        "gate_ssrc_reassignments": max(
            0, curr.ssrc_reassignments - (p.ssrc_reassignments if p else 0)
        ),
        "first_auth_pkt_rel_ms": first_auth_rel_ms,
    }


def compute_sink_delta(
    prev: SinkMetricsSnapshot | None,
    curr: SinkMetricsSnapshot | None,
    *,
    gate_user_fwd_pkts: int | None = None,
    bytes_per_ms: float = DEFAULT_PCM_BYTES_PER_MS,
) -> dict[str, Any]:
    """Calcula deltas no destructivos de entrega PCM en el sink y descartes defensivos."""
    if curr is None:
        return {}
    p = prev
    pcm_cb = max(0, curr.user_pcm_callbacks - (p.user_pcm_callbacks if p else 0))
    pcm_bytes = max(0, curr.user_pcm_bytes - (p.user_pcm_bytes if p else 0))
    pcm_dur_ms = round(pcm_bytes / bytes_per_ms, 3) if bytes_per_ms > 0 else 0.0

    first_pcm_rel_ms: float | None = None
    if curr.user_auth_mono_s is not None and curr.user_first_pcm_mono_s is not None:
        first_pcm_rel_ms = round(
            max(0.0, (curr.user_first_pcm_mono_s - curr.user_auth_mono_s) * 1000.0),
            3,
        )

    def_drops = {
        "no_user": max(0, curr.dropped_no_user - (p.dropped_no_user if p else 0)),
        "cleaned_up": max(0, curr.dropped_cleaned_up - (p.dropped_cleaned_up if p else 0)),
        "empty_pcm": max(0, curr.dropped_empty_pcm - (p.dropped_empty_pcm if p else 0)),
        "unauthorized": max(0, curr.dropped_unauthorized - (p.dropped_unauthorized if p else 0)),
    }
    rtp_to_pcm_cb_diff = (gate_user_fwd_pkts - pcm_cb) if gate_user_fwd_pkts is not None else None

    return {
        "sink_pcm_callbacks": pcm_cb,
        "sink_pcm_bytes": pcm_bytes,
        "sink_pcm_duration_ms": pcm_dur_ms,
        "rtp_to_pcm_cb_diff": rtp_to_pcm_cb_diff,
        "first_pcm_rel_ms": first_pcm_rel_ms,
        "sink_defensive_drops": def_drops,
    }


@dataclass(frozen=True, slots=True)
class UtteranceTelemetryContext:
    """Contexto anónimo efímero por emisión (jamás contiene user_id, ssrc, texto ni audio)."""

    session_token: int
    participant_slot: int
    consent_gen: int
    utterance_idx: int
    transport_delta: dict[str, Any] = field(default_factory=dict)
    sink_delta: dict[str, Any] = field(default_factory=dict)
    segmentation: UtteranceSegmentationDiagnostics | None = None
    preprocess_ms: float = 0.0
    stt_input_samples: int = 0
    stt_input_duration_ms: float = 0.0


def build_utterance_telemetry_record(
    ctx: UtteranceTelemetryContext,
    *,
    stt_status: str,
    stt_queue_wait_ms: float | None = None,
    stt_model_load_ms: float | None = None,
    stt_inference_ms: float | None = None,
    stt_total_ms: float | None = None,
    intent: str = "none",
) -> dict[str, Any]:
    """Construye un registro estructurado de emisión estrictamente libre de PII/texto/audio."""
    return {
        "event": "voice_utterance_telemetry",
        "session_token": int(ctx.session_token),
        "participant_slot": int(ctx.participant_slot),
        "consent_gen": int(ctx.consent_gen),
        "utterance_idx": int(ctx.utterance_idx),
        "is_first_utterance": ctx.utterance_idx == 1,
        "transport": dict(ctx.transport_delta),
        "sink": dict(ctx.sink_delta),
        "segmentation": ctx.segmentation.to_dict() if ctx.segmentation is not None else None,
        "preprocess_ms": _round_opt(ctx.preprocess_ms),
        "stt_input_samples": int(ctx.stt_input_samples),
        "stt_input_duration_ms": _round_opt(ctx.stt_input_duration_ms),
        "stt_status": str(stt_status),
        "stt_queue_wait_ms": _round_opt(stt_queue_wait_ms),
        "stt_model_load_ms": _round_opt(stt_model_load_ms),
        "stt_inference_ms": _round_opt(stt_inference_ms),
        "stt_total_ms": _round_opt(stt_total_ms),
        "intent": str(intent),
    }


def emit_utterance_telemetry(
    ctx: UtteranceTelemetryContext,
    *,
    stt_status: str,
    stt_queue_wait_ms: float | None = None,
    stt_model_load_ms: float | None = None,
    stt_inference_ms: float | None = None,
    stt_total_ms: float | None = None,
    intent: str = "none",
) -> dict[str, Any] | None:
    """Emite una línea JSON estructurada por emisión (fail-safe; jamás altera el flujo funcional)."""
    try:
        record = build_utterance_telemetry_record(
            ctx,
            stt_status=stt_status,
            stt_queue_wait_ms=stt_queue_wait_ms,
            stt_model_load_ms=stt_model_load_ms,
            stt_inference_ms=stt_inference_ms,
            stt_total_ms=stt_total_ms,
            intent=intent,
        )
        telemetry_logger.info(
            "event=voice_utterance_telemetry %s",
            json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True),
        )
        return record
    except Exception as exc:
        try:
            telemetry_logger.debug(
                "Fallo emitiendo telemetría de emisión (%s).",
                type(exc).__name__,
            )
        except Exception:
            pass
        return None


def emit_session_telemetry(
    *,
    session_token: int,
    participant_slot: int,
    consent_gen: int,
    utterance_count: int,
    close_reason: str,
    transport_start: TransportMetricsSnapshot | None = None,
    transport_end: TransportMetricsSnapshot | None = None,
    sink_start: SinkMetricsSnapshot | None = None,
    sink_end: SinkMetricsSnapshot | None = None,
    segmenter_stats: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Emite un resumen estructurado al finalizar/revocar una sesión de usuario (fail-safe)."""
    try:
        t_delta = compute_transport_delta(transport_start, transport_end)
        s_delta = compute_sink_delta(
            sink_start,
            sink_end,
            gate_user_fwd_pkts=t_delta.get("gate_user_fwd_pkts") if t_delta else None,
        )
        seg_summary: dict[str, Any] | None = None
        if isinstance(segmenter_stats, dict):
            seg_summary = {
                "voiced_packets": int(segmenter_stats.get("voiced_packets", 0)),
                "silent_packets": int(segmenter_stats.get("silent_packets", 0)),
                "dtx_gap_count": int(segmenter_stats.get("dtx_gap_count", 0)),
                "noise_spikes_rejected": int(segmenter_stats.get("noise_spikes_rejected", 0)),
                "false_triggers_dropped": int(segmenter_stats.get("false_triggers_dropped", 0)),
                "emitted_utterances": int(segmenter_stats.get("emitted_utterances", 0)),
                "dropped_bytes": int(segmenter_stats.get("dropped_bytes", 0)),
                "dropped_utterances_overload": int(
                    segmenter_stats.get("dropped_utterances_overload", 0)
                ),
            }
        record = {
            "event": "voice_session_telemetry",
            "session_token": int(session_token),
            "participant_slot": int(participant_slot),
            "consent_gen": int(consent_gen),
            "utterance_count": int(utterance_count),
            "close_reason": str(close_reason),
            "transport": t_delta,
            "sink": s_delta,
            "segmenter_totals": seg_summary,
        }
        telemetry_logger.info(
            "event=voice_session_telemetry %s",
            json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True),
        )
        return record
    except Exception as exc:
        try:
            telemetry_logger.debug(
                "Fallo emitiendo telemetría de sesión (%s).",
                type(exc).__name__,
            )
        except Exception:
            pass
        return None


def schedule_session_telemetry(
    *,
    session_token: int,
    participant_slot: int,
    consent_gen: int,
    utterance_count: int,
    close_reason: str,
    transport_start: TransportMetricsSnapshot | None = None,
    transport_end: TransportMetricsSnapshot | None = None,
    sink_start: SinkMetricsSnapshot | None = None,
    sink_end: SinkMetricsSnapshot | None = None,
    segmenter_stats: dict[str, Any] | None = None,
) -> bool:
    """Encola de forma no bloqueante la emisión de telemetría de sesión (sin referencias vivas ni PII)."""
    try:
        tok = int(session_token)
        slot = int(participant_slot)
        cgen = int(consent_gen)
        ucnt = int(utterance_count)
        reason = str(close_reason)
        seg_copy = dict(segmenter_stats) if isinstance(segmenter_stats, dict) else None
        return _DISPATCHER.enqueue(
            lambda: emit_session_telemetry(
                session_token=tok,
                participant_slot=slot,
                consent_gen=cgen,
                utterance_count=ucnt,
                close_reason=reason,
                transport_start=transport_start,
                transport_end=transport_end,
                sink_start=sink_start,
                sink_end=sink_end,
                segmenter_stats=seg_copy,
            )
        )
    except Exception:
        return False
