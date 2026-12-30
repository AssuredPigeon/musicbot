# utils/voice_transport_gate.py
#
# Aislamiento de transporte y consentimiento por generación (P0.17):
#   - RTPSequenceTracker (RFC 3550 Appendix A.1, 64-bit, partición estricta sin falsos reinicios)
#   - RTPAdmissionPolicy (separada del seguimiento RTP; fail-closed ante discontinuidades)
#   - BarrierState / BarrierRequest / BarrierSocketReader (socketpair + t_cut EAGAIN + resolve-once)
#   - reset_ssrc_decoder_safe (limpia JitterBuffer/Opus/DAVE + actualiza _cached_id sin _dropped_ssrcs)
#   - ConsentTransportGate (camino RTP único, filtrado pre-DAVE/pre-Opus, compensación vinculada y
#     revalidación post-reset)
#   - SewyVoiceConnectionState / build_sewy_voice_recv_client_cls (ciclo de vida sin doble SocketReader)

from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from dataclasses import dataclass, field
import errno
from enum import Enum
import logging
import select
import socket
import struct
import sys
import threading
import time
from typing import Any, Callable, Sequence

import discord.voice_state as vs

from utils.voice_telemetry import TransportMetricsSnapshot, is_voice_telemetry_enabled

logger = logging.getLogger("musicbot.voice_transport_gate")

RTP_SEQ_MOD = 1 << 16
MAX_DROPOUT = 3000
REPLAY_WINDOW = 128
MAX_MISORDER = REPLAY_WINDOW
MAX_LATE_BACK = RTP_SEQ_MOD // 2  # 32768
DISCONTINUITY_CONFIRM_PACKETS = 4

MAX_BARRIER_DRAIN_PACKETS = 4096
MAX_PENDING_BARRIERS = 256
MAX_TRACKED_SSRCS = 512
MAX_TRACKED_USERS = 1024
DEFAULT_BARRIER_TIMEOUT_S = 1.0
ORIG_READER_STOP_TIMEOUT_S = 0.5


def _callbacks_match(a: Any, b: Any) -> bool:
    """Compara callbacks y métodos enlazados sin depender de `is` ni `__eq__` arbitrarios (P1.23)."""
    if a is b:
        return True
    a_self = getattr(a, "__self__", None)
    b_self = getattr(b, "__self__", None)
    if a_self is not None and b_self is not None:
        return a_self is b_self and getattr(a, "__func__", None) is getattr(b, "__func__", None)
    return False


def is_ip_discovery_packet(data: bytes) -> bool:
    """Detecta respuestas IP discovery de Discord (discord/gateway.py:323)."""
    return len(data) == 74 and data[0:2] == b"\x00\x02"


def parse_rtp_header(data: bytes) -> tuple[int, int, int, int] | None:
    """Extrae (pt, seq16, timestamp, ssrc) de la cabecera RTP RFC 3550 en claro (12 B).

    Devuelve None para paquetes truncados, versión != 2 o RTCP (PT 200..204).
    """
    if len(data) < 12:
        return None
    b0, b1, seq16, ts, ssrc = struct.unpack_from("!BBHII", data, 0)
    if ((b0 >> 6) & 0x03) != 2:
        return None
    pt = b1 & 0x7F
    if 200 <= b1 <= 204 or 200 <= pt <= 204:
        return None
    return pt, seq16, ts, ssrc


# ──────────────────────────────────────────────────────────────
# P0.17-B: Seguimiento RTP 64-bit y política de admisión separada
# ──────────────────────────────────────────────────────────────


class RTPSequenceTracker:
    """Seguimiento extendido de 64 bits RFC 3550 Appendix A.1 con ventana de duplicados.

    Partición exacta de los 65,536 posibles ``seq16`` respecto a ``max_seq``:
      - ``udelta == 0``                    -> ``duplicate`` (1 caso)
      - ``1 <= udelta < MAX_DROPOUT``      -> ``in_order`` / ``wrap`` (2,999 casos)
      - ``MAX_DROPOUT <= udelta < 32768``  -> ``discontinuity_probation`` / ``discontinuity_detected`` (29,768 casos)
      - ``udelta >= 32768``                -> ``pre_initial_cycle`` / ``too_old_out_of_window`` /
                                              ``duplicate`` / ``misordered_fresh`` (32,768 casos)

    Dos (o más) paquetes antiguos consecutivos jamás se interpretan como reinicio de fuente.
    Mantenido estrictamente separado de ``user_consent_gen`` y ``user_control_gen``.
    """

    def __init__(
        self,
        max_dropout: int = MAX_DROPOUT,
        replay_window: int = REPLAY_WINDOW,
        discontinuity_confirm_packets: int = DISCONTINUITY_CONFIRM_PACKETS,
    ) -> None:
        if not (1 <= max_dropout < MAX_LATE_BACK):
            raise ValueError(f"max_dropout fuera de rango seguro: {max_dropout}")
        if not (1 <= replay_window <= MAX_LATE_BACK):
            raise ValueError(f"replay_window fuera de rango seguro: {replay_window}")
        self.max_dropout = int(max_dropout)
        self.replay_window = int(replay_window)
        self.discontinuity_confirm_packets = max(2, int(discontinuity_confirm_packets))
        self._window_mask = (1 << self.replay_window) - 1

        self.initialized: bool = False
        self.base_seq: int = 0
        self.max_seq: int = 0
        self.cycles: int = 0
        self.max_ext_seq: int = -1
        # Bit 0 == max_ext_seq, bit age == max_ext_seq - age.
        self.seen_mask: int = 0
        self.discontinuity_next: int | None = None
        self.discontinuity_run: int = 0

    @property
    def current_ext_seq(self) -> int:
        return self.max_ext_seq if self.initialized else -1

    def reset_for_new_source(self) -> None:
        """Reinicio explícito de estado (ej. reasignación de SSRC o reconexión)."""
        self.initialized = False
        self.base_seq = 0
        self.max_seq = 0
        self.cycles = 0
        self.max_ext_seq = -1
        self.seen_mask = 0
        self.discontinuity_next = None
        self.discontinuity_run = 0

    def update(self, seq16: int) -> tuple[int, str]:
        seq16 &= 0xFFFF
        if not self.initialized:
            self.initialized = True
            self.base_seq = seq16
            self.max_seq = seq16
            self.cycles = 0
            self.max_ext_seq = seq16
            self.seen_mask = 1
            self.discontinuity_next = None
            self.discontinuity_run = 0
            return seq16, "initial"

        udelta = (seq16 - self.max_seq) & 0xFFFF
        if udelta == 0:
            return self.cycles | seq16, "duplicate"

        if udelta < self.max_dropout:
            wrapped = seq16 < self.max_seq
            if wrapped:
                self.cycles += RTP_SEQ_MOD
            ext_seq = self.cycles | seq16
            shift = ext_seq - self.max_ext_seq
            if shift >= self.replay_window:
                self.seen_mask = 1
            else:
                self.seen_mask = ((self.seen_mask << shift) | 1) & self._window_mask
            self.max_seq = seq16
            self.max_ext_seq = ext_seq
            self.discontinuity_next = None
            self.discontinuity_run = 0
            return ext_seq, ("wrap" if wrapped else "in_order")

        if udelta < MAX_LATE_BACK:
            # Salto grande hacia adelante: solo trazabilidad de discontinuidad;
            # no avanza ciclos, max_seq ni seen_mask automáticamente.
            if self.discontinuity_next is not None and seq16 == self.discontinuity_next:
                self.discontinuity_run += 1
                self.discontinuity_next = (seq16 + 1) & 0xFFFF
                if self.discontinuity_run >= self.discontinuity_confirm_packets:
                    return self.max_ext_seq, "discontinuity_detected"
                return self.max_ext_seq, "discontinuity_probation"
            self.discontinuity_next = (seq16 + 1) & 0xFFFF
            self.discontinuity_run = 1
            return self.max_ext_seq, "discontinuity_probation"

        # Mitad trasera (udelta >= 32768): estrictamente en el pasado respecto a max_seq.
        if seq16 > self.max_seq:
            if self.cycles == 0:
                return seq16 - RTP_SEQ_MOD, "pre_initial_cycle"
            eff_cycles = self.cycles - RTP_SEQ_MOD
        else:
            eff_cycles = self.cycles

        ext_seq = eff_cycles | seq16
        age = self.max_ext_seq - ext_seq
        if age >= self.replay_window:
            return ext_seq, "too_old_out_of_window"
        if (self.seen_mask >> age) & 1:
            return ext_seq, "duplicate"

        self.seen_mask |= 1 << age
        return ext_seq, "misordered_fresh"


class RTPAdmissionPolicy:
    """Política explícita de admisión RTP desacoplada del tracker."""

    BASE_ADMISSIBLE_CLASSES = frozenset(
        {"initial", "in_order", "wrap", "misordered_fresh"}
    )

    @classmethod
    def should_admit(
        cls,
        ext_seq: int,
        seq_cls: str,
        min_accepted_ext_seq: int,
        *,
        allow_unverified_discontinuity: bool = False,
    ) -> tuple[bool, str]:
        if seq_cls not in cls.BASE_ADMISSIBLE_CLASSES:
            if not (allow_unverified_discontinuity and seq_cls == "discontinuity_detected"):
                return False, f"reject_{seq_cls}"
        if ext_seq <= min_accepted_ext_seq:
            return False, "reject_stale_watermark"
        return True, "admit"


# ──────────────────────────────────────────────────────────────
# P0.17-A & P0.17-D: Máquina de estados de barrera y lector UDP
# ──────────────────────────────────────────────────────────────


class BarrierState(Enum):
    PENDING = "PENDING"
    COMMITTING = "COMMITTING"
    COMMITTED = "COMMITTED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    REVOKED = "REVOKED"


TERMINAL_BARRIER_STATES = frozenset(
    {
        BarrierState.COMMITTED,
        BarrierState.CANCELLED,
        BarrierState.FAILED,
        BarrierState.REVOKED,
    }
)


@dataclass
class BarrierRequest:
    req_id: int
    kind: str  # "authorize" | "change_dest" | "revoke" | "drain_noop"
    user_id: int | None
    expected_control_gen: int
    expected_transport_id: int
    expected_session_token: int
    apply_fn: Callable[[BarrierRequest, int], BarrierState]
    expected_reader_gen: int = 0
    state: BarrierState = BarrierState.PENDING
    error_type: str | None = None
    timed_out: bool = False
    done_event: threading.Event = field(default_factory=threading.Event)
    t_cut_ns: int = 0
    t_commit_ns: int = 0
    resolve_count: int = 0
    _loop: asyncio.AbstractEventLoop | None = None
    _future: asyncio.Future[BarrierState] | None = None
    _state_lock: threading.Lock = field(default_factory=threading.Lock)

    def _notify_resolved_locked(self) -> None:
        self.done_event.set()
        fut = self._future
        loop = self._loop
        state = self.state
        if fut is not None and loop is not None and not loop.is_closed():
            def _set_fut() -> None:
                if not fut.done():
                    fut.set_result(state)

            try:
                loop.call_soon_threadsafe(_set_fut)
            except RuntimeError:
                pass

    def try_begin_committing(self) -> bool:
        with self._state_lock:
            if self.state is not BarrierState.PENDING or self.timed_out:
                return False
            self.state = BarrierState.COMMITTING
            return True

    def try_resolve_from_pending(
        self,
        target: BarrierState,
        error_type: str | None = None,
        *,
        mark_timed_out: bool = False,
    ) -> bool:
        if target not in {
            BarrierState.CANCELLED,
            BarrierState.FAILED,
            BarrierState.REVOKED,
        }:
            raise ValueError(f"Transición inválida desde PENDING: {target}")
        with self._state_lock:
            if mark_timed_out:
                self.timed_out = True
            if self.state is not BarrierState.PENDING:
                return False
            self.state = target
            self.error_type = error_type
            self.resolve_count += 1
            self._notify_resolved_locked()
            return True

    def finish_from_committing(
        self,
        target: BarrierState,
        error_type: str | None = None,
    ) -> BarrierState:
        if target not in {
            BarrierState.COMMITTED,
            BarrierState.CANCELLED,
            BarrierState.FAILED,
            BarrierState.REVOKED,
        }:
            raise ValueError(f"Transición inválida desde COMMITTING: {target}")
        with self._state_lock:
            if self.state is not BarrierState.COMMITTING:
                return self.state
            self.state = target
            self.error_type = error_type
            self.t_commit_ns = time.monotonic_ns()
            self.resolve_count += 1
            self._notify_resolved_locked()
            return self.state

    def mark_timed_out_and_get_state(self, *, cancel_committing: bool = False) -> BarrierState:
        with self._state_lock:
            self.timed_out = True
            if self.state is BarrierState.PENDING or (
                cancel_committing and self.state is BarrierState.COMMITTING
            ):
                self.state = BarrierState.CANCELLED
                self.error_type = "timeout"
                self.resolve_count += 1
                self._notify_resolved_locked()
            return self.state

    def is_timed_out(self) -> bool:
        with self._state_lock:
            return self.timed_out

    def get_state(self) -> BarrierState:
        with self._state_lock:
            return self.state


def _is_udp_socket_connected(sock: Any) -> bool:
    """Verifica de forma portátil (Linux ARM64 y Windows) si un socket UDP está conectado."""
    if sock is None:
        return False
    getpeer = getattr(sock, "getpeername", None)
    if not callable(getpeer):
        return False
    try:
        peer = getpeer()
    except OSError:
        return False
    return bool(peer)


class BarrierSocketReader(vs.SocketReader):
    """Subclase de SocketReader con socketpair(), t_cut (EAGAIN) y barreras fail-closed."""

    def __init__(
        self,
        state: Any,
        *,
        start_paused: bool = True,
        max_barrier_drain_packets: int = MAX_BARRIER_DRAIN_PACKETS,
        max_pending_barriers: int = MAX_PENDING_BARRIERS,
    ) -> None:
        super().__init__(state, start_paused=start_paused)
        # Orden global acíclico: gate._reset_lock -> router._lock -> gate._lock ->
        # reader._lifecycle_lock -> reader._barrier_lock (nunca mantener locks en
        # callbacks, operaciones de socket/select, join(), apply_fn ni resolución de barreras).
        self._lifecycle_lock = threading.Lock()
        # No reutilizar self._started (reservado internamente por threading.Thread).
        self._reader_started = False
        self._reader_exited = False
        self._stop_requested = False
        self._explicitly_paused = bool(start_paused)
        self._reader_gen = 0
        self._end.clear()
        if self._explicitly_paused:
            self._idle_paused = False
            self._running.clear()
        else:
            self._idle_paused = True
            self._running.clear()

        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        # Lock hoja: solo protege las colas de solicitudes; nunca ejecuta callbacks ni apply_fn.
        self._barrier_lock = threading.Lock()
        self._pending_barriers: deque[BarrierRequest] = deque()
        self._inflight_barriers: list[BarrierRequest] = []
        self._max_barrier_drain_packets = max(1, int(max_barrier_drain_packets))
        self._max_pending_barriers = max(1, int(max_pending_barriers))
        self._wake_closed = False
        self._next_req_id = 0
        # Hooks opcionales únicamente para pruebas deterministas
        self._after_eagain_hook: Callable[[], None] | None = None
        self._before_apply_hook: Callable[[BarrierRequest], None] | None = None

    def _signal_wakeup(self) -> None:
        with self._lifecycle_lock:
            if self._wake_closed:
                return
            wake_w = self._wake_w
        try:
            wake_w.send(b"\x01")
        except (BlockingIOError, OSError):
            pass

    def _drain_wakeup(self) -> None:
        while True:
            try:
                if not self._wake_r.recv(256):
                    break
            except (BlockingIOError, OSError):
                break

    def _steal_barriers_locked(
        self, *, max_reader_gen: int | None = None
    ) -> list[BarrierRequest]:
        """Extrae barreras afectadas bajo _barrier_lock (selectivas si max_reader_gen no es None)."""
        if max_reader_gen is None:
            pending = list(self._pending_barriers)
            self._pending_barriers.clear()
            inflight = list(self._inflight_barriers)
            return pending + inflight
        kept: deque[BarrierRequest] = deque()
        stolen_pending: list[BarrierRequest] = []
        for req in self._pending_barriers:
            if req.expected_reader_gen <= max_reader_gen:
                stolen_pending.append(req)
            else:
                kept.append(req)
        self._pending_barriers = kept
        stolen_inflight = [
            req for req in self._inflight_barriers if req.expected_reader_gen <= max_reader_gen
        ]
        return stolen_pending + stolen_inflight

    def _resolve_stolen_pending(
        self,
        reqs: Sequence[BarrierRequest],
        reason: BarrierState,
        error_type: str | None = None,
    ) -> int:
        """Resuelve barreras robadas fuera de todos los locks del lector."""
        count = 0
        for req in reqs:
            if req.try_resolve_from_pending(reason, error_type=error_type):
                count += 1
        return count

    def fail_all_pending(
        self,
        reason: BarrierState = BarrierState.FAILED,
        error_type: str | None = None,
    ) -> int:
        with self._barrier_lock:
            stolen = self._steal_barriers_locked(max_reader_gen=None)
        return self._resolve_stolen_pending(stolen, reason, error_type=error_type)

    def register(self, callback: Any) -> None:
        wake = False
        with self._lifecycle_lock:
            if self._stop_requested or self._reader_exited:
                return
            self._callbacks.append(callback)
            if not self._explicitly_paused and self._idle_paused:
                self._idle_paused = False
                self._running.set()
                wake = True
        if wake:
            self._signal_wakeup()

    def unregister(self, callback: Any) -> None:
        became_idle = False
        stolen: list[BarrierRequest] = []
        with self._lifecycle_lock:
            try:
                self._callbacks.remove(callback)
            except ValueError:
                return
            if (
                not self._callbacks
                and not self._stop_requested
                and not self._reader_exited
                and self._running.is_set()
            ):
                invalidated_gen = self._reader_gen
                self._idle_paused = True
                self._running.clear()
                self._reader_gen += 1
                with self._barrier_lock:
                    stolen = self._steal_barriers_locked(max_reader_gen=invalidated_gen)
                became_idle = True
        if became_idle:
            self._resolve_stolen_pending(stolen, BarrierState.FAILED, error_type="reader_paused")
            self._signal_wakeup()

    def resume(self, *, force: bool = False) -> None:
        wake = False
        with self._lifecycle_lock:
            if self._stop_requested or self._reader_exited:
                return
            self._explicitly_paused = False
            if not force and not self._callbacks:
                self._idle_paused = True
                self._running.clear()
                return
            self._idle_paused = False
            self._running.set()
            wake = True
        if wake:
            self._signal_wakeup()

    def pause(self) -> None:
        with self._lifecycle_lock:
            if not self._stop_requested and not self._reader_exited:
                invalidated_gen = self._reader_gen
                self._explicitly_paused = True
                self._idle_paused = False
                self._running.clear()
                self._reader_gen += 1
                with self._barrier_lock:
                    stolen = self._steal_barriers_locked(max_reader_gen=invalidated_gen)
            else:
                with self._barrier_lock:
                    stolen = self._steal_barriers_locked(max_reader_gen=None)
        self._resolve_stolen_pending(stolen, BarrierState.FAILED, error_type="reader_paused")
        self._signal_wakeup()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_requested = True
            self._explicitly_paused = False
            self._idle_paused = False
            self._end.set()
            self._reader_gen += 1
            if self._reader_exited:
                self._running.clear()
            else:
                self._running.set()
            with self._barrier_lock:
                stolen = self._steal_barriers_locked(max_reader_gen=None)
        self._resolve_stolen_pending(stolen, BarrierState.FAILED, error_type="reader_stopped")
        self._signal_wakeup()

    @contextlib.contextmanager
    def acquire_for_commit(self, expected_reader_gen: int):
        """Sección crítica O(1) bajo _lifecycle_lock que unifica validación y mutación en memoria.

        Punto formal irreversible de confirmación frente a pause()/stop()/unregister():
        nunca ejecutar callbacks, notificaciones (done_event/Future), E/S, join() ni
        adquirir locks superiores dentro del bloque `with`.
        """
        self._lifecycle_lock.acquire()
        try:
            yield self._check_barrier_gen_locked(expected_reader_gen)
        finally:
            self._lifecycle_lock.release()

    def _check_barrier_gen_locked(self, expected_reader_gen: int) -> tuple[bool, str | None]:
        if self._stop_requested or self._reader_exited or self._end.is_set():
            return False, "reader_stopped"
        if self._wake_closed:
            return False, "reader_exited"
        if self._explicitly_paused or self._idle_paused or not self._running.is_set():
            return False, "reader_paused"
        if expected_reader_gen != self._reader_gen:
            return False, "reader_generation_changed"
        return True, None

    def is_barrier_generation_valid(self, expected_reader_gen: int) -> tuple[bool, str | None]:
        with self._lifecycle_lock:
            return self._check_barrier_gen_locked(expected_reader_gen)

    def _can_accept_barrier_locked(self) -> tuple[bool, str | None]:
        if self._stop_requested or self._reader_exited or self._end.is_set():
            return False, "reader_stopped"
        if self._wake_closed:
            return False, "reader_exited"
        if self._explicitly_paused or self._idle_paused or not self._running.is_set():
            return False, "reader_paused"
        return True, None

    def _can_accept_barrier(self) -> tuple[bool, str | None]:
        with self._lifecycle_lock:
            ok, err = self._can_accept_barrier_locked()
        if not ok:
            return False, err
        sock = getattr(self.state, "socket", None)
        if sock is None or sock is vs.MISSING:
            return False, "no_socket"
        if not _is_udp_socket_connected(sock):
            return False, "socket_not_connected"
        return True, None

    def enqueue_barrier(
        self,
        *,
        kind: str,
        user_id: int | None,
        expected_control_gen: int,
        expected_transport_id: int,
        expected_session_token: int,
        apply_fn: Callable[[BarrierRequest, int], BarrierState],
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> BarrierRequest | None:
        ok, _err = self._can_accept_barrier()
        if not ok:
            return None
        fut = loop.create_future() if loop is not None else None
        with self._lifecycle_lock:
            ok_locked, _err_locked = self._can_accept_barrier_locked()
            if not ok_locked:
                return None
            with self._barrier_lock:
                if len(self._pending_barriers) >= self._max_pending_barriers:
                    return None
                self._next_req_id += 1
                req = BarrierRequest(
                    req_id=self._next_req_id,
                    kind=kind,
                    user_id=user_id,
                    expected_control_gen=expected_control_gen,
                    expected_transport_id=expected_transport_id,
                    expected_session_token=expected_session_token,
                    apply_fn=apply_fn,
                    expected_reader_gen=self._reader_gen,
                    _loop=loop,
                    _future=fut,
                )
                self._pending_barriers.append(req)
        self._signal_wakeup()
        return req

    def _remove_pending(self, req: BarrierRequest) -> None:
        with self._barrier_lock:
            try:
                self._pending_barriers.remove(req)
            except ValueError:
                pass

    def submit_barrier(
        self,
        *,
        kind: str,
        user_id: int | None,
        expected_control_gen: int,
        expected_transport_id: int,
        expected_session_token: int,
        apply_fn: Callable[[BarrierRequest, int], BarrierState],
        timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
        on_timeout_compensate: Callable[[BarrierRequest], None] | None = None,
    ) -> tuple[BarrierState, BarrierRequest | None]:
        req = self.enqueue_barrier(
            kind=kind,
            user_id=user_id,
            expected_control_gen=expected_control_gen,
            expected_transport_id=expected_transport_id,
            expected_session_token=expected_session_token,
            apply_fn=apply_fn,
        )
        if req is None:
            return BarrierState.FAILED, None

        if not req.done_event.wait(timeout=max(0.0, float(timeout))):
            self._remove_pending(req)
            if on_timeout_compensate is not None:
                comp_state = on_timeout_compensate(req)
                if isinstance(comp_state, BarrierState):
                    return comp_state, req
            else:
                st = req.mark_timed_out_and_get_state(cancel_committing=True)
                if st is BarrierState.COMMITTED:
                    return BarrierState.CANCELLED, req
                return st, req
            st = req.get_state()
            return (BarrierState.CANCELLED if st in (BarrierState.COMMITTING, BarrierState.COMMITTED) else st), req

        return req.get_state(), req

    async def submit_barrier_async(
        self,
        *,
        kind: str,
        user_id: int | None,
        expected_control_gen: int,
        expected_transport_id: int,
        expected_session_token: int,
        apply_fn: Callable[[BarrierRequest, int], BarrierState],
        timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
        on_timeout_compensate: Callable[[BarrierRequest], None] | None = None,
    ) -> tuple[BarrierState, BarrierRequest | None]:
        loop = asyncio.get_running_loop()
        req = self.enqueue_barrier(
            kind=kind,
            user_id=user_id,
            expected_control_gen=expected_control_gen,
            expected_transport_id=expected_transport_id,
            expected_session_token=expected_session_token,
            apply_fn=apply_fn,
            loop=loop,
        )
        if req is None or req._future is None:
            return BarrierState.FAILED, None

        try:
            state = await asyncio.wait_for(req._future, timeout=max(0.0, float(timeout)))
            return state, req
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            self._remove_pending(req)
            if on_timeout_compensate is not None:
                comp_state = on_timeout_compensate(req)
            else:
                comp_state = req.mark_timed_out_and_get_state(cancel_committing=True)
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(comp_state, BarrierState):
                return comp_state, req
            st = req.get_state()
            return (BarrierState.CANCELLED if st in (BarrierState.COMMITTING, BarrierState.COMMITTED) else st), req

    def _dispatch_datagram(self, data: bytes) -> None:
        with self._lifecycle_lock:
            if self._stop_requested or self._reader_exited:
                return
            callbacks = list(self._callbacks)
        for cb in callbacks:
            try:
                cb(data)
            except Exception:
                logger.exception("Error llamando callback %s en BarrierSocketReader", cb)

    def _drain_udp_and_commit_barriers(self, sock: Any) -> None:
        self._drain_wakeup()
        with self._barrier_lock:
            if not self._pending_barriers:
                return
            batch = list(self._pending_barriers)
            self._pending_barriers.clear()
            self._inflight_barriers.extend(batch)
        batch_ids = {r.req_id for r in batch}
        try:
            if not _is_udp_socket_connected(sock):
                for req in batch:
                    req.try_resolve_from_pending(BarrierState.FAILED, error_type="socket_not_connected")
                return

            drained = 0
            drain_ok = True
            drain_err: str | None = None
            while True:
                if self._end.is_set():
                    drain_ok = False
                    drain_err = "reader_stopped"
                    break
                if not self._running.is_set():
                    drain_ok = False
                    drain_err = "reader_paused"
                    break
                if drained >= self._max_barrier_drain_packets:
                    drain_ok = False
                    drain_err = "drain_cap_exceeded"
                    break
                try:
                    data = sock.recv(2048)
                except BlockingIOError:
                    break
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        break
                    drain_ok = False
                    drain_err = type(exc).__name__
                    break
                drained += 1
                self._dispatch_datagram(data)

            # Punto formal de linealización t_cut: último recv() que devolvió EAGAIN/BlockingIOError.
            t_cut_ns = time.monotonic_ns()
            hook = self._after_eagain_hook
            if hook is not None:
                hook()

            if not drain_ok:
                for req in batch:
                    req.try_resolve_from_pending(BarrierState.FAILED, error_type=drain_err)
                return

            for req in batch:
                req.t_cut_ns = t_cut_ns
                ok_gen, err_gen = self.is_barrier_generation_valid(req.expected_reader_gen)
                if not ok_gen:
                    req.try_resolve_from_pending(BarrierState.FAILED, error_type=err_gen)
                    continue
                if not req.try_begin_committing():
                    continue
                pre_hook = self._before_apply_hook
                if pre_hook is not None:
                    pre_hook(req)
                ok_gen2, err_gen2 = self.is_barrier_generation_valid(req.expected_reader_gen)
                if not ok_gen2:
                    req.finish_from_committing(BarrierState.FAILED, error_type=err_gen2)
                    continue
                try:
                    target_state = req.apply_fn(req, t_cut_ns)
                except Exception as exc:
                    req.finish_from_committing(BarrierState.FAILED, error_type=type(exc).__name__)
                else:
                    req.finish_from_committing(target_state)
        finally:
            with self._barrier_lock:
                self._inflight_barriers = [
                    r for r in self._inflight_barriers if r.req_id not in batch_ids
                ]

    def _do_run(self) -> None:
        while not self._end.is_set():
            if not self._running.is_set():
                self._running.wait()
                continue
            if self._end.is_set():
                break

            sock = getattr(self.state, "socket", None)
            if sock is None or sock is vs.MISSING:
                self.fail_all_pending(BarrierState.FAILED, error_type="no_socket")
                self._drain_wakeup()
                time.sleep(0.005)
                continue

            if self._end.is_set():
                break
            if not self._running.is_set():
                continue

            with self._barrier_lock:
                has_pending = bool(self._pending_barriers)
            if has_pending:
                self._drain_udp_and_commit_barriers(sock)
                continue

            try:
                readable, _, _ = select.select([sock, self._wake_r], [], [], 30)
            except (ValueError, TypeError, OSError):
                self.fail_all_pending(BarrierState.FAILED, error_type="select_error")
                continue

            if self._end.is_set():
                break
            if not self._running.is_set():
                self._drain_wakeup()
                continue

            if not readable:
                continue

            if sock in readable:
                try:
                    data = sock.recv(2048)
                except (BlockingIOError, OSError):
                    data = None
                if data is not None:
                    self._dispatch_datagram(data)

            if self._wake_r in readable:
                if self._end.is_set():
                    break
                if not self._running.is_set():
                    self._drain_wakeup()
                    continue
                self._drain_udp_and_commit_barriers(sock)

    def run(self) -> None:
        with self._lifecycle_lock:
            self._reader_started = True
            already_stopped = self._stop_requested or self._end.is_set()
        try:
            if not already_stopped:
                self._do_run()
        except Exception:
            logger.exception("Error en %s", self)
        finally:
            with self._lifecycle_lock:
                self._stop_requested = True
                self._reader_exited = True
                self._explicitly_paused = False
                self._idle_paused = False
                self._end.set()
                self._reader_gen += 1
                self._running.clear()
                self._callbacks.clear()
                self._wake_closed = True
                wake_socks = (self._wake_r, self._wake_w)
                with self._barrier_lock:
                    stolen = self._steal_barriers_locked(max_reader_gen=None)
            self._resolve_stolen_pending(stolen, BarrierState.FAILED, error_type="reader_exited")
            for s in wake_socks:
                try:
                    s.close()
                except OSError:
                    pass


# ──────────────────────────────────────────────────────────────
# P0.17-C: Reset seguro de PacketDecoder sin _dropped_ssrcs
# ──────────────────────────────────────────────────────────────


def _reset_decoder_under_router_lock(
    router: Any,
    ssrc: int,
    expected_user_id: int | None,
) -> None:
    """Ejecuta reset e identidad con router._lock ya adquirido."""
    dropped = getattr(router, "_dropped_ssrcs", None)
    if dropped is not None and ssrc in dropped:
        dropped.remove(ssrc)
    decoders = getattr(router, "decoders", None)
    decoder = decoders.get(ssrc) if isinstance(decoders, dict) else None
    if decoder is not None:
        decoder.reset()
        set_uid = getattr(decoder, "set_user_id", None)
        if callable(set_uid):
            set_uid(expected_user_id)
        else:
            decoder._cached_id = expected_user_id


def reset_ssrc_decoder_safe(
    router: Any | None,
    ssrc: int,
    expected_user_id: int | None,
) -> bool:
    """Resetea PacketDecoder, actualiza _cached_id y evita blackholing en _dropped_ssrcs."""
    if router is None:
        return False
    lock = getattr(router, "_lock", None)
    if lock is None:
        return False
    try:
        with lock:
            _reset_decoder_under_router_lock(router, ssrc, expected_user_id)
    except Exception:
        logger.exception("Error reseteando PacketDecoder para ssrc=%s", ssrc)
        return False
    return True


# ──────────────────────────────────────────────────────────────
# ConsentTransportGate (camino RTP único + filtrado temprano)
# ──────────────────────────────────────────────────────────────


class _UserTransportDiag:
    __slots__ = (
        "consent_gen",
        "auth_mono_s",
        "first_authorized_pkt_mono_s",
        "forwarded_packets",
        "forwarded_bytes",
        "dropped_policy_counts",
        "dropped_post_reset",
    )

    def __init__(self, consent_gen: int, auth_mono_s: float) -> None:
        self.consent_gen = int(consent_gen)
        self.auth_mono_s = float(auth_mono_s)
        self.first_authorized_pkt_mono_s: float | None = None
        self.forwarded_packets: int = 0
        self.forwarded_bytes: int = 0
        self.dropped_policy_counts: dict[str, int] = {}
        self.dropped_post_reset: int = 0


class ConsentTransportGate:
    """Único listener permanente de BarrierSocketReader.

    Separa paquetes de control (discover_ip) de audio RTP y descarta paquetes de
    usuarios no autorizados o fuera de política antes de AudioReader.callback().
    """

    def __init__(
        self,
        reader: BarrierSocketReader,
        ssrc_to_id: dict[int, int] | None = None,
        router_getter: Callable[[], Any | None] | None = None,
        *,
        id_to_ssrc: dict[int, int] | None = None,
        max_tracked_ssrcs: int = MAX_TRACKED_SSRCS,
        max_tracked_users: int = MAX_TRACKED_USERS,
        session_token: int = 0,
        diagnostics_enabled: bool | None = None,
    ) -> None:
        self._reader = reader
        self._ssrc_to_id: dict[int, int] = ssrc_to_id if ssrc_to_id is not None else {}
        self._id_to_ssrc: dict[int, int] | None = id_to_ssrc
        self._router_getter = router_getter
        self._max_tracked_ssrcs = max(16, int(max_tracked_ssrcs))
        self._max_tracked_users = max(16, int(max_tracked_users))
        # Orden global acíclico: _reset_lock -> PacketRouter._lock -> _lock -> req._state_lock.
        self._reset_lock = threading.Lock()
        # Lock hoja respecto a callbacks externos: nunca invocar downstream_cb ni stop() bajo este lock.
        self._lock = threading.Lock()

        self._downstream_cb: Callable[[bytes], None] | None = None
        self._control_listeners: list[Callable[[bytes], None]] = []

        self._transport_id: int = 1
        self._session_token: int = int(session_token)
        self._capture_active: bool = False
        self._allowed_users: set[int] = set()
        self._user_consent_gen: dict[int, int] = {}
        self._user_control_gen: dict[int, int] = {}
        self._control_gen_seq: int = 0
        self._pruned_control_gen_watermark: int = 0
        self._pending_auth_users: dict[int, int] = {}
        self._user_active_auth_cgen: dict[int, int] = {}
        self._user_text_channel: dict[int, int] = {}
        self._user_active_auth_req_id: dict[int, int] = {}
        self._min_ext_seq_by_user_ssrc: dict[tuple[int, int], int] = {}
        self._trackers: dict[int, RTPSequenceTracker] = {}
        self._ssrc_last_seen_seq: dict[int, int] = {}
        self._ssrc_seen_counter: int = 0
        self._last_mapped_user_by_ssrc: dict[int, int] = {}
        self._dirty_decoder_ssrcs: dict[int, tuple[int | None, int]] = {}
        self._dirty_seq: int = 0

        # Métricas (sin texto ni audio)
        self.dropped_unknown_ssrc: int = 0
        self.dropped_unauthorized: int = 0
        self.dropped_policy_counts: dict[str, int] = {}
        self.dropped_post_reset_revalidation: int = 0
        self.dropped_ssrc_cap_saturated: int = 0
        self.forwarded_packets: int = 0
        self.control_packets: int = 0
        self.fences_submitted: int = 0
        self.reset_attempts: int = 0
        self.reset_completed: int = 0
        self.reset_skipped_stale: int = 0
        self.evicted_ssrcs: int = 0
        self.evicted_users: int = 0
        self.ssrc_reassignments: int = 0

        self._diagnostics_enabled: bool = (
            is_voice_telemetry_enabled()
            if diagnostics_enabled is None
            else bool(diagnostics_enabled)
        )
        self._user_diag: dict[int, _UserTransportDiag] = {}

        self._reader.register(self._on_socket_datagram)

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        """Habilita o deshabilita el seguimiento diagnóstico por usuario (limpia al desactivar)."""
        with self._lock:
            self._diagnostics_enabled = bool(enabled)
            if not self._diagnostics_enabled:
                self._user_diag.clear()

    def _build_snapshot_locked(
        self,
        now_s: float,
        user_id: int | None,
        ud: _UserTransportDiag | None,
        *,
        override_cgen: int | None = None,
        override_session_token: int | None = None,
    ) -> TransportMetricsSnapshot:
        if override_cgen is not None:
            cgen = int(override_cgen)
        elif ud is not None:
            cgen = ud.consent_gen
        elif user_id is not None:
            cgen = self._user_consent_gen.get(user_id, 0)
        else:
            cgen = 0
        stok = self._session_token if override_session_token is None else int(override_session_token)
        return TransportMetricsSnapshot(
            captured_mono_s=now_s,
            transport_id=self._transport_id,
            session_token=stok,
            forwarded_packets=self.forwarded_packets,
            dropped_unknown_ssrc=self.dropped_unknown_ssrc,
            dropped_unauthorized=self.dropped_unauthorized,
            dropped_policy_counts=dict(self.dropped_policy_counts),
            dropped_post_reset_revalidation=self.dropped_post_reset_revalidation,
            dropped_ssrc_cap_saturated=self.dropped_ssrc_cap_saturated,
            reset_attempts=self.reset_attempts,
            reset_completed=self.reset_completed,
            reset_skipped_stale=self.reset_skipped_stale,
            ssrc_reassignments=self.ssrc_reassignments,
            user_present=ud is not None,
            user_consent_gen=cgen,
            user_auth_mono_s=ud.auth_mono_s if ud is not None else None,
            user_first_authorized_pkt_mono_s=ud.first_authorized_pkt_mono_s if ud is not None else None,
            user_forwarded_packets=ud.forwarded_packets if ud is not None else 0,
            user_forwarded_bytes=ud.forwarded_bytes if ud is not None else 0,
            user_dropped_policy_counts=dict(ud.dropped_policy_counts) if ud is not None else {},
            user_dropped_post_reset=ud.dropped_post_reset if ud is not None else 0,
        )

    def snapshot_metrics(self, user_id: int | None = None) -> TransportMetricsSnapshot:
        """Devuelve una instantánea inmutable y no destructiva de contadores (sin PII ni SSRC)."""
        now_s = time.monotonic()
        with self._lock:
            ud = self._user_diag.get(user_id) if user_id is not None else None
            return self._build_snapshot_locked(now_s, user_id, ud)

    def bind_ssrc_map(self, ssrc_to_id: dict[int, int]) -> None:
        """Vincula el diccionario vivo _ssrc_to_id de VoiceRecvClient (P0.17-E)."""
        with self._lock:
            self._ssrc_to_id = ssrc_to_id

    def bind_ssrc_maps(
        self,
        ssrc_to_id: dict[int, int],
        id_to_ssrc: dict[int, int] | None = None,
    ) -> None:
        """Vincula ambos diccionarios vivos (_ssrc_to_id y _id_to_ssrc) de VoiceRecvClient (P1.24)."""
        with self._lock:
            self._ssrc_to_id = ssrc_to_id
            if id_to_ssrc is not None:
                self._id_to_ssrc = id_to_ssrc

    def _pop_ssrc_bidir_locked(self, ssrc: int, *, expected_uid: int | None = None) -> None:
        """Elimina simétricamente un SSRC de _ssrc_to_id y _id_to_ssrc sin afectar reasignaciones."""
        if expected_uid is not None:
            if self._ssrc_to_id.get(ssrc) != expected_uid:
                return
            uid = self._ssrc_to_id.pop(ssrc, None)
        else:
            uid = self._ssrc_to_id.pop(ssrc, None)
        if uid is not None and self._id_to_ssrc is not None and self._id_to_ssrc.get(uid) == ssrc:
            self._id_to_ssrc.pop(uid, None)

    def get_transport_id(self) -> int:
        """Devuelve la época de transporte vigente (_transport_id) (P0.17-I)."""
        with self._lock:
            return self._transport_id

    def _bump_user_control_gen_locked(self, user_id: int) -> int:
        """Asigna una generación de control monotónica global (sin ABA tras poda, P0.17-H)."""
        self._control_gen_seq += 1
        seq = self._control_gen_seq
        self._user_control_gen[user_id] = seq
        return seq

    def _ensure_user_control_gen_locked(self, user_id: int) -> int:
        """Obtiene o inicializa la generación de control de user_id (> watermark de poda, nunca 0)."""
        cur = self._user_control_gen.get(user_id)
        if cur is None:
            return self._bump_user_control_gen_locked(user_id)
        return cur

    def is_user_authorized_on_current_transport(self, user_id: int) -> bool:
        """Indica si user_id sigue autorizado en el transporte vigente (P1.25)."""
        with self._lock:
            return self._capture_active and (user_id in self._allowed_users)

    def add_socket_listener(self, cb: Callable[[bytes], None], *, is_control: bool = False) -> None:
        with self._lock:
            if is_control:
                if not any(_callbacks_match(existing, cb) for existing in self._control_listeners):
                    self._control_listeners.append(cb)
            else:
                self._downstream_cb = cb

    def remove_socket_listener(self, cb: Callable[[bytes], None]) -> None:
        with self._lock:
            if self._downstream_cb is not None and _callbacks_match(self._downstream_cb, cb):
                self._downstream_cb = None
            self._control_listeners = [
                existing for existing in self._control_listeners if not _callbacks_match(existing, cb)
            ]

    def begin_session_sync(self, session_token: int) -> None:
        """Inicia una nueva sesión de AudioSink limpiando autorizaciones previas."""
        with self._lock:
            self._session_token = int(session_token)
            self._capture_active = False
            prev_users = list(self._allowed_users)
            self._allowed_users.clear()
            self._user_text_channel.clear()
            self._user_active_auth_req_id.clear()
            self._user_active_auth_cgen.clear()
            self._user_diag.clear()
            for uid in prev_users:
                self._bump_user_control_gen_locked(uid)
                self._user_consent_gen[uid] = self._user_consent_gen.get(uid, 0) + 1
        self._reader.fail_all_pending(BarrierState.REVOKED, error_type="session_replaced")

    def deactivate_session_sync(
        self,
        *,
        snapshots_out: dict[int, TransportMetricsSnapshot] | None = None,
    ) -> None:
        """Desactiva síncronamente la ruta RTP saliente (quiescencia inmediata)."""
        pending_resets: list[tuple[int, int | None, int]] = []
        with self._lock:
            prev_session_token = self._session_token
            self._capture_active = False
            self._session_token += 1
            prev_users = list(self._allowed_users)
            self._allowed_users.clear()
            self._user_text_channel.clear()
            self._user_active_auth_req_id.clear()
            self._user_active_auth_cgen.clear()
            popped_diag = dict(self._user_diag)
            self._user_diag.clear()
            for uid in prev_users:
                self._bump_user_control_gen_locked(uid)
                self._user_consent_gen[uid] = self._user_consent_gen.get(uid, 0) + 1
                for ssrc in self._snapshot_user_ssrcs_locked(uid):
                    tracker = self._trackers.get(ssrc)
                    self._min_ext_seq_by_user_ssrc[(uid, ssrc)] = (
                        tracker.current_ext_seq if tracker is not None else -1
                    )
                    dseq = self._mark_dirty_locked(ssrc, None)
                    pending_resets.append((ssrc, None, dseq))
            if snapshots_out is not None and self._diagnostics_enabled and popped_diag:
                now_s = time.monotonic()
                for uid, ud in popped_diag.items():
                    try:
                        snapshots_out[uid] = self._build_snapshot_locked(
                            now_s,
                            uid,
                            ud,
                            override_cgen=ud.consent_gen,
                            override_session_token=prev_session_token,
                        )
                    except Exception:
                        pass
        self._reader.fail_all_pending(BarrierState.REVOKED, error_type="session_deactivated")
        for ssrc, exp_uid, dseq in pending_resets:
            self._flush_dirty_reset(ssrc, exp_uid, dseq)

    def bump_transport_epoch(self, reason: str = "reconnect") -> int:
        with self._lock:
            self._transport_id += 1
            new_tid = self._transport_id
            self._capture_active = False
            prev_users = list(self._allowed_users)
            self._allowed_users.clear()
            self._user_text_channel.clear()
            self._user_active_auth_req_id.clear()
            self._user_active_auth_cgen.clear()
            self._user_diag.clear()
            for uid in prev_users:
                self._bump_user_control_gen_locked(uid)
                self._user_consent_gen[uid] = self._user_consent_gen.get(uid, 0) + 1
            self._trackers.clear()
            self._ssrc_last_seen_seq.clear()
            self._min_ext_seq_by_user_ssrc.clear()
            self._last_mapped_user_by_ssrc.clear()
            self._dirty_decoder_ssrcs.clear()
        self._reader.fail_all_pending(BarrierState.FAILED, error_type=reason)
        return new_tid

    def _snapshot_user_ssrcs_locked(self, user_id: int) -> list[int]:
        return [ssrc for ssrc, uid in list(self._ssrc_to_id.items()) if uid == user_id]

    def _touch_ssrc_locked(self, ssrc: int) -> None:
        self._ssrc_seen_counter += 1
        self._ssrc_last_seen_seq[ssrc] = self._ssrc_seen_counter

    def _aux_tracked_ssrcs_locked(self) -> set[int]:
        """Unión exclusiva de mapas auxiliares administrados por Sewy (sin estado upstream)."""
        return (
            set(self._trackers.keys())
            | set(self._ssrc_last_seen_seq.keys())
            | set(self._last_mapped_user_by_ssrc.keys())
            | set(self._dirty_decoder_ssrcs.keys())
            | {s for (_u, s) in self._min_ext_seq_by_user_ssrc.keys()}
        )

    def _all_tracked_ssrcs_locked(self) -> set[int]:
        """Unión de mapas auxiliares de Sewy y directorio upstream _ssrc_to_id."""
        return self._aux_tracked_ssrcs_locked() | set(self._ssrc_to_id.keys())

    def _active_ssrcs_locked(self) -> set[int]:
        """Protege a lo sumo el SSRC más reciente por cada usuario autorizado vigente (P1.24)."""
        latest_by_user: dict[int, tuple[int, int]] = {}
        for ssrc, uid in self._ssrc_to_id.items():
            if uid not in self._allowed_users:
                continue
            seen_seq = self._ssrc_last_seen_seq.get(ssrc, 0)
            prev = latest_by_user.get(uid)
            if prev is None or seen_seq >= prev[0]:
                latest_by_user[uid] = (seen_seq, ssrc)
        return {ssrc for (_seq, ssrc) in latest_by_user.values()}

    def _evict_ssrc_locked(self, ssrc: int, *, pop_ssrc_map: bool = True) -> None:
        self._trackers.pop(ssrc, None)
        self._ssrc_last_seen_seq.pop(ssrc, None)
        self._last_mapped_user_by_ssrc.pop(ssrc, None)
        self._dirty_decoder_ssrcs.pop(ssrc, None)
        for key in [k for k in self._min_ext_seq_by_user_ssrc.keys() if k[1] == ssrc]:
            self._min_ext_seq_by_user_ssrc.pop(key, None)
        if pop_ssrc_map:
            self._pop_ssrc_bidir_locked(ssrc)
        self.evicted_ssrcs += 1

    def _retire_superseded_user_ssrcs_locked(self, user_id: int, current_ssrc: int) -> list[int]:
        """Retira SSRCs previos obsoletos del mismo usuario para evitar churn sin cota (P1.24)."""
        stale_ssrcs = [
            s
            for s, uid in list(self._ssrc_to_id.items())
            if uid == user_id and s != current_ssrc
        ]
        stale_set = set(stale_ssrcs)
        for s, uid in list(self._last_mapped_user_by_ssrc.items()):
            if uid == user_id and s != current_ssrc and s not in stale_set:
                stale_ssrcs.append(s)
                stale_set.add(s)
        for old_ssrc in stale_ssrcs:
            self._pop_ssrc_bidir_locked(old_ssrc, expected_uid=user_id)
            self._evict_ssrc_locked(old_ssrc, pop_ssrc_map=False)
        return stale_ssrcs

    def _flush_superseded_resets(self, stale_ssrcs: list[int]) -> None:
        if not stale_ssrcs or self._router_getter is None:
            return
        with self._reset_lock:
            router = self._router_getter()
            if router is None:
                return
            lock = getattr(router, "_lock", None)
            if lock is None:
                return
            for old_ssrc in stale_ssrcs:
                try:
                    with lock:
                        _reset_decoder_under_router_lock(router, old_ssrc, None)
                except Exception:
                    logger.exception("Error reseteando decoder para ssrc obsoleto=%s", old_ssrc)

    def _can_track_ssrc_locked(self, ssrc: int, user_id: int | None) -> bool:
        """Garantiza cota efectiva estricta <= max_tracked_ssrcs en mapas auxiliares y upstream (P1.24)."""
        aux_ssrcs = self._aux_tracked_ssrcs_locked()
        if ssrc in aux_ssrcs or len(aux_ssrcs) < self._max_tracked_ssrcs:
            return True
        self._enforce_ssrc_cap_locked(reserve=1, exclude_ssrc=ssrc)
        remaining = self._aux_tracked_ssrcs_locked()
        if len(remaining) < self._max_tracked_ssrcs:
            return True
        self.dropped_ssrc_cap_saturated += 1
        return False

    def _enforce_user_cap_locked(self, *, exclude_uid: int | None = None) -> None:
        """Poda acotada de usuarios inactivos preservando usuarios con auth en vuelo y watermark monotónico (P0.17-H)."""
        tracked_users = set(self._user_control_gen.keys()) | set(self._user_consent_gen.keys())
        if len(tracked_users) <= self._max_tracked_users:
            return
        inactive_users = sorted(
            (
                uid
                for uid in tracked_users
                if uid not in self._allowed_users
                and uid not in self._user_active_auth_req_id
                and uid not in self._pending_auth_users
                and uid != exclude_uid
            ),
            key=lambda uid: self._user_control_gen.get(uid, 0),
        )
        overflow_u = len(tracked_users) - self._max_tracked_users
        for uid in inactive_users[:overflow_u]:
            popped_cgen = self._user_control_gen.pop(uid, 0)
            if popped_cgen > self._pruned_control_gen_watermark:
                self._pruned_control_gen_watermark = popped_cgen
            self._user_consent_gen.pop(uid, None)
            self._user_text_channel.pop(uid, None)
            self._user_active_auth_cgen.pop(uid, None)
            self.evicted_users += 1

    def _enforce_ssrc_cap_locked(
        self, *, reserve: int = 0, exclude_ssrc: int | None = None
    ) -> None:
        """Acota mapas auxiliares de Sewy y directorio upstream sin expulsar usuarios autorizados (P1.24)."""
        target_cap = max(0, self._max_tracked_ssrcs - max(0, reserve))
        active_ssrcs = self._active_ssrcs_locked()

        # Fase 1: acotar mapas auxiliares de Sewy (incl. limpieza bidireccional de entradas inactivas).
        aux_ssrcs = self._aux_tracked_ssrcs_locked()
        if len(aux_ssrcs) > target_cap:
            overflow = len(aux_ssrcs) - target_cap
            candidates = sorted(
                (self._ssrc_last_seen_seq.get(ssrc, 0), ssrc)
                for ssrc in aux_ssrcs
                if ssrc not in active_ssrcs and ssrc != exclude_ssrc
            )
            for _seen, ssrc in candidates[:overflow]:
                self._evict_ssrc_locked(ssrc, pop_ssrc_map=True)

        # Fase 2: acotar directorio bidireccional upstream (_ssrc_to_id / _id_to_ssrc) solo para NO autorizados.
        if len(self._ssrc_to_id) > target_cap:
            overflow_map = len(self._ssrc_to_id) - target_cap
            map_candidates = sorted(
                (self._ssrc_last_seen_seq.get(ssrc, 0), ssrc)
                for ssrc in list(self._ssrc_to_id.keys())
                if ssrc not in active_ssrcs and ssrc != exclude_ssrc
            )
            for _seen, ssrc in map_candidates[:overflow_map]:
                self._evict_ssrc_locked(ssrc, pop_ssrc_map=True)

        # Fase 3: poda acotada de metadatos de usuarios inactivos.
        self._enforce_user_cap_locked()

    def _mark_dirty_locked(self, ssrc: int, expected_user_id: int | None) -> int:
        self._dirty_seq += 1
        seq = self._dirty_seq
        self._dirty_decoder_ssrcs[ssrc] = (expected_user_id, seq)
        return seq

    def _flush_dirty_reset(
        self,
        ssrc: int,
        expected_user_id: int | None,
        dirty_seq: int,
    ) -> bool:
        """Serializa resets por SSRC y revalida dirty_seq ANTES de mutar el decoder (P0.17-G)."""
        self.reset_attempts += 1
        with self._reset_lock:
            with self._lock:
                cur = self._dirty_decoder_ssrcs.get(ssrc)
                if cur is None or cur[1] != dirty_seq:
                    self.reset_skipped_stale += 1
                    return cur is None
                if self._router_getter is None:
                    self._dirty_decoder_ssrcs.pop(ssrc, None)
                    self.reset_completed += 1
                    return True
                router = self._router_getter()
            if router is None:
                return False
            lock = getattr(router, "_lock", None)
            if lock is None:
                return False
            try:
                with lock:
                    with self._lock:
                        cur2 = self._dirty_decoder_ssrcs.get(ssrc)
                        if cur2 is None or cur2[1] != dirty_seq:
                            self.reset_skipped_stale += 1
                            return cur2 is None
                        target_uid = cur2[0]
                    _reset_decoder_under_router_lock(router, ssrc, target_uid)
            except Exception:
                logger.exception("Error reseteando PacketDecoder para ssrc=%s", ssrc)
                return False
            with self._lock:
                cur3 = self._dirty_decoder_ssrcs.get(ssrc)
                if cur3 is not None and cur3[1] == dirty_seq:
                    self._dirty_decoder_ssrcs.pop(ssrc, None)
            self.reset_completed += 1
            return True

    def notify_ssrc_mapping(self, user_id: int, ssrc: int) -> None:
        """Llamado desde VoiceRecvClient._add_ssrc para mantener mapeo/reset consistentes."""
        dirty_to_flush: tuple[int | None, int] | None = None
        stale_ssrcs: list[int] = []
        with self._lock:
            stale_ssrcs = self._retire_superseded_user_ssrcs_locked(user_id, ssrc)
            if not self._can_track_ssrc_locked(ssrc, user_id):
                self._pop_ssrc_bidir_locked(ssrc, expected_uid=user_id)
                return
            self._ssrc_to_id[ssrc] = user_id
            if self._id_to_ssrc is not None:
                self._id_to_ssrc[user_id] = ssrc
            last_user = self._last_mapped_user_by_ssrc.get(ssrc)
            if last_user is not None and last_user != user_id:
                self._last_mapped_user_by_ssrc[ssrc] = user_id
                self._trackers.pop(ssrc, None)
                self._min_ext_seq_by_user_ssrc.pop((last_user, ssrc), None)
                self._min_ext_seq_by_user_ssrc.pop((user_id, ssrc), None)
                self.ssrc_reassignments += 1
                dseq = self._mark_dirty_locked(ssrc, user_id)
                dirty_to_flush = (user_id, dseq)
            else:
                self._last_mapped_user_by_ssrc[ssrc] = user_id
            self._touch_ssrc_locked(ssrc)
            self._enforce_ssrc_cap_locked(exclude_ssrc=ssrc)
        if stale_ssrcs:
            self._flush_superseded_resets(stale_ssrcs)
        if dirty_to_flush is not None:
            self._flush_dirty_reset(ssrc, dirty_to_flush[0], dirty_to_flush[1])

    def notify_ssrc_removed(self, ssrc: int) -> None:
        """Retira un SSRC de forma simétrica y omite resets pendientes si no hay PacketRouter vivo (P1.24)."""
        has_live_router = False
        if self._router_getter is not None:
            try:
                has_live_router = self._router_getter() is not None
            except Exception:
                has_live_router = False
        dirty_to_flush: tuple[int | None, int] | None = None
        with self._lock:
            self._pop_ssrc_bidir_locked(ssrc)
            self._last_mapped_user_by_ssrc.pop(ssrc, None)
            self._trackers.pop(ssrc, None)
            self._ssrc_last_seen_seq.pop(ssrc, None)
            for key in [k for k in self._min_ext_seq_by_user_ssrc.keys() if k[1] == ssrc]:
                self._min_ext_seq_by_user_ssrc.pop(key, None)
            if has_live_router:
                dseq = self._mark_dirty_locked(ssrc, None)
                dirty_to_flush = (None, dseq)
                self._enforce_ssrc_cap_locked()
            else:
                self._dirty_decoder_ssrcs.pop(ssrc, None)
        if dirty_to_flush is not None:
            self._flush_dirty_reset(ssrc, dirty_to_flush[0], dirty_to_flush[1])

    def prepare_authorize(
        self, user_id: int, text_channel_id: int | None
    ) -> tuple[str, int, int, int]:
        with self._lock:
            is_new = user_id not in self._allowed_users
            prev_ch = self._user_text_channel.get(user_id)
            dest_changed = (
                not is_new
                and text_channel_id is not None
                and prev_ch != text_channel_id
            )
            cgen = self._ensure_user_control_gen_locked(user_id)
            if not is_new and not dest_changed:
                return (
                    "noop",
                    cgen,
                    self._transport_id,
                    self._session_token,
                )
            kind = "authorize" if is_new else "change_dest"
            return (
                kind,
                cgen,
                self._transport_id,
                self._session_token,
            )

    def _revoke_user_locked(
        self,
        user_id: int,
        *,
        snapshot_out: list[TransportMetricsSnapshot] | None = None,
    ) -> list[tuple[int, int | None, int]]:
        self._bump_user_control_gen_locked(user_id)
        self._allowed_users.discard(user_id)
        if not self._allowed_users:
            self._capture_active = False
        self._user_text_channel.pop(user_id, None)
        self._user_active_auth_req_id.pop(user_id, None)
        self._user_active_auth_cgen.pop(user_id, None)
        popped_ud = self._user_diag.pop(user_id, None)
        self._user_consent_gen[user_id] = self._user_consent_gen.get(user_id, 0) + 1
        pending_resets: list[tuple[int, int | None, int]] = []
        for ssrc in self._snapshot_user_ssrcs_locked(user_id):
            tracker = self._trackers.get(ssrc)
            self._min_ext_seq_by_user_ssrc[(user_id, ssrc)] = (
                tracker.current_ext_seq if tracker is not None else -1
            )
            dseq = self._mark_dirty_locked(ssrc, None)
            pending_resets.append((ssrc, None, dseq))
        self._enforce_user_cap_locked(exclude_uid=user_id)
        if snapshot_out is not None and self._diagnostics_enabled:
            try:
                snapshot_out.append(
                    self._build_snapshot_locked(
                        time.monotonic(),
                        user_id,
                        popped_ud,
                        override_cgen=popped_ud.consent_gen if popped_ud is not None else None,
                    )
                )
            except Exception:
                pass
        return pending_resets

    def make_authorize_apply_fn(
        self,
        user_id: int,
        text_channel_id: int | None,
        expected_control_gen: int,
        expected_transport_id: int,
        expected_session_token: int,
        *,
        resets_out: list[tuple[int, int | None, int]] | None = None,
        inject_exc: bool = False,
    ) -> Callable[[BarrierRequest, int], BarrierState]:
        def _apply(req: BarrierRequest, _t_cut_ns: int) -> BarrierState:
            if inject_exc:
                raise RuntimeError("injected_apply_failure")
            with self._lock:
                if req.is_timed_out():
                    return req.finish_from_committing(BarrierState.CANCELLED, error_type="timeout")
                cur_cgen = self._user_control_gen.get(user_id)
                if (
                    self._transport_id != expected_transport_id
                    or self._session_token != expected_session_token
                    or cur_cgen is None
                    or cur_cgen != expected_control_gen
                    or expected_control_gen <= 0
                ):
                    return req.finish_from_committing(BarrierState.REVOKED, error_type="stale_generation")

                # Sección crítica atómica: validación de generación del lector y mutación O(1)
                # en memoria excluyen mutuamente pause()/stop()/unregister() (orden acíclico:
                # gate._lock -> reader._lifecycle_lock). La notificación de barrera (req._state_lock,
                # done_event/Future) ocurre SIEMPRE tras liberar reader._lifecycle_lock.
                committed = False
                reader_err: str | None = None
                with self._reader.acquire_for_commit(req.expected_reader_gen) as (
                    ok_reader,
                    err_reader,
                ):
                    if not ok_reader:
                        reader_err = err_reader
                    else:
                        new_cgen = self._bump_user_control_gen_locked(user_id)
                        self._user_active_auth_req_id[user_id] = req.req_id
                        self._user_active_auth_cgen[user_id] = new_cgen
                        self._capture_active = True
                        self._allowed_users.add(user_id)
                        if text_channel_id is not None:
                            self._user_text_channel[user_id] = text_channel_id
                        self._user_consent_gen[user_id] = (
                            self._user_consent_gen.get(user_id, 0) + 1
                        )
                        if self._diagnostics_enabled:
                            self._user_diag[user_id] = _UserTransportDiag(
                                self._user_consent_gen[user_id],
                                time.monotonic(),
                            )

                        for ssrc in self._snapshot_user_ssrcs_locked(user_id):
                            last_user = self._last_mapped_user_by_ssrc.get(ssrc)
                            if last_user is not None and last_user != user_id:
                                self._last_mapped_user_by_ssrc[ssrc] = user_id
                                self._trackers.pop(ssrc, None)
                                self._min_ext_seq_by_user_ssrc.pop((last_user, ssrc), None)
                                self._min_ext_seq_by_user_ssrc[(user_id, ssrc)] = -1
                                self.ssrc_reassignments += 1
                            else:
                                tracker = self._trackers.get(ssrc)
                                self._min_ext_seq_by_user_ssrc[(user_id, ssrc)] = (
                                    tracker.current_ext_seq if tracker is not None else -1
                                )
                            dseq = self._mark_dirty_locked(ssrc, user_id)
                            if resets_out is not None:
                                resets_out.append((ssrc, user_id, dseq))
                        committed = True

                if not committed:
                    return req.finish_from_committing(BarrierState.FAILED, error_type=reader_err)
                return req.finish_from_committing(BarrierState.COMMITTED)

        return _apply

    def _compensate_timeout(self, req: BarrierRequest) -> BarrierState:
        """Compensación fail-closed atómica vinculada a (req_id, control_gen, transport_id, session_token) (P0.17-F/H)."""
        user_id = req.user_id
        pending_resets: list[tuple[int, int | None, int]] = []
        return_state = BarrierState.CANCELLED
        with self._lock:
            cur_state = req.mark_timed_out_and_get_state(cancel_committing=True)
            if cur_state is BarrierState.FAILED:
                return_state = BarrierState.FAILED
            elif cur_state is BarrierState.REVOKED:
                return_state = BarrierState.REVOKED
            if user_id is not None:
                if cur_state is BarrierState.CANCELLED:
                    cur_cgen = self._user_control_gen.get(user_id)
                    if (
                        self._transport_id == req.expected_transport_id
                        and self._session_token == req.expected_session_token
                        and cur_cgen is not None
                        and cur_cgen == req.expected_control_gen
                    ):
                        self._bump_user_control_gen_locked(user_id)
                elif cur_state is BarrierState.COMMITTED:
                    # Solo revoca si ESTA solicitud exacta sigue siendo la autorización vigente.
                    active_cgen = self._user_active_auth_cgen.get(user_id)
                    if (
                        self._transport_id == req.expected_transport_id
                        and self._session_token == req.expected_session_token
                        and self._user_active_auth_req_id.get(user_id) == req.req_id
                        and active_cgen is not None
                        and self._user_control_gen.get(user_id) == active_cgen
                    ):
                        pending_resets = self._revoke_user_locked(user_id)
                    return_state = BarrierState.CANCELLED

        for ssrc, exp_uid, dseq in pending_resets:
            self._flush_dirty_reset(ssrc, exp_uid, dseq)
        return return_state

    def _flush_resets(self, resets: list[tuple[int, int | None, int]]) -> None:
        for ssrc, exp_uid, dseq in resets:
            self._flush_dirty_reset(ssrc, exp_uid, dseq)

    def _enter_pending_auth(self, user_id: int) -> None:
        with self._lock:
            self._pending_auth_users[user_id] = self._pending_auth_users.get(user_id, 0) + 1

    def _leave_pending_auth(self, user_id: int) -> None:
        with self._lock:
            rem = self._pending_auth_users.get(user_id, 0) - 1
            if rem <= 0:
                self._pending_auth_users.pop(user_id, None)
            else:
                self._pending_auth_users[user_id] = rem

    def authorize_user(
        self,
        user_id: int,
        text_channel_id: int | None = None,
        *,
        timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
        inject_exc: bool = False,
    ) -> tuple[BarrierState, int, bool]:
        self._enter_pending_auth(user_id)
        try:
            kind, exp_cgen, exp_tid, exp_stok = self.prepare_authorize(user_id, text_channel_id)
            if kind == "noop":
                with self._lock:
                    return BarrierState.COMMITTED, self._user_consent_gen.get(user_id, 0), False

            resets_to_run: list[tuple[int, int | None, int]] = []
            apply_fn = self.make_authorize_apply_fn(
                user_id,
                text_channel_id,
                exp_cgen,
                exp_tid,
                exp_stok,
                resets_out=resets_to_run,
                inject_exc=inject_exc,
            )
            self.fences_submitted += 1
            state, _req = self._reader.submit_barrier(
                kind=kind,
                user_id=user_id,
                expected_control_gen=exp_cgen,
                expected_transport_id=exp_tid,
                expected_session_token=exp_stok,
                apply_fn=apply_fn,
                timeout=timeout,
                on_timeout_compensate=self._compensate_timeout,
            )
            self._flush_resets(resets_to_run)
            with self._lock:
                return state, self._user_consent_gen.get(user_id, 0), True
        finally:
            self._leave_pending_auth(user_id)

    async def authorize_user_async(
        self,
        user_id: int,
        text_channel_id: int | None = None,
        *,
        timeout: float = DEFAULT_BARRIER_TIMEOUT_S,
        inject_exc: bool = False,
    ) -> tuple[BarrierState, int, bool]:
        self._enter_pending_auth(user_id)
        try:
            kind, exp_cgen, exp_tid, exp_stok = self.prepare_authorize(user_id, text_channel_id)
            if kind == "noop":
                with self._lock:
                    return BarrierState.COMMITTED, self._user_consent_gen.get(user_id, 0), False

            resets_to_run: list[tuple[int, int | None, int]] = []
            apply_fn = self.make_authorize_apply_fn(
                user_id,
                text_channel_id,
                exp_cgen,
                exp_tid,
                exp_stok,
                resets_out=resets_to_run,
                inject_exc=inject_exc,
            )
            self.fences_submitted += 1
            state, _req = await self._reader.submit_barrier_async(
                kind=kind,
                user_id=user_id,
                expected_control_gen=exp_cgen,
                expected_transport_id=exp_tid,
                expected_session_token=exp_stok,
                apply_fn=apply_fn,
                timeout=timeout,
                on_timeout_compensate=self._compensate_timeout,
            )
            self._flush_resets(resets_to_run)
            with self._lock:
                return state, self._user_consent_gen.get(user_id, 0), True
        finally:
            self._leave_pending_auth(user_id)

    def revoke_user_sync(
        self,
        user_id: int,
        *,
        snapshot_out: list[TransportMetricsSnapshot] | None = None,
    ) -> tuple[int, int, int]:
        """Revocación síncrona inmediata e independiente de Discord (preserva P0.6)."""
        with self._lock:
            pending_resets = self._revoke_user_locked(user_id, snapshot_out=snapshot_out)
            exp_cgen = self._user_control_gen[user_id]
            exp_tid = self._transport_id
            exp_stok = self._session_token
        self._flush_resets(pending_resets)
        return exp_cgen, exp_tid, exp_stok

    def revoke_user(
        self, user_id: int, *, timeout: float = DEFAULT_BARRIER_TIMEOUT_S
    ) -> BarrierState:
        exp_cgen, exp_tid, exp_stok = self.revoke_user_sync(user_id)
        self.fences_submitted += 1
        state, _req = self._reader.submit_barrier(
            kind="revoke",
            user_id=user_id,
            expected_control_gen=exp_cgen,
            expected_transport_id=exp_tid,
            expected_session_token=exp_stok,
            apply_fn=lambda _r, _t: BarrierState.COMMITTED,
            timeout=timeout,
        )
        return state

    async def revoke_user_async(
        self, user_id: int, *, timeout: float = DEFAULT_BARRIER_TIMEOUT_S
    ) -> BarrierState:
        exp_cgen, exp_tid, exp_stok = self.revoke_user_sync(user_id)
        self.fences_submitted += 1
        state, _req = await self._reader.submit_barrier_async(
            kind="revoke",
            user_id=user_id,
            expected_control_gen=exp_cgen,
            expected_transport_id=exp_tid,
            expected_session_token=exp_stok,
            apply_fn=lambda _r, _t: BarrierState.COMMITTED,
            timeout=timeout,
        )
        return state

    def _on_socket_datagram(self, data: bytes) -> None:
        # 1) Control path: Discord IP discovery (gateway.py:323).
        if is_ip_discovery_packet(data):
            with self._lock:
                listeners = list(self._control_listeners)
                self.control_packets += 1
            for cb in listeners:
                try:
                    cb(data)
                except Exception:
                    logger.exception("Error en listener de control IP discovery")
            return

        # 2) RTP cleartext header parsing.
        parsed = parse_rtp_header(data)
        if parsed is None:
            return
        _pt, seq16, _ts, ssrc = parsed

        dirty_to_flush: tuple[int | None, int] | None = None
        should_forward = False
        downstream_cb: Callable[[bytes], None] | None = None
        snap_uid: int | None = None
        snap_cgen = 0
        snap_ctrl_gen = 0
        snap_tid = 0
        snap_stok = 0

        with self._lock:
            user_id = self._ssrc_to_id.get(ssrc)
            if user_id is None:
                self.dropped_unknown_ssrc += 1
                if ssrc in self._last_mapped_user_by_ssrc:
                    self._last_mapped_user_by_ssrc.pop(ssrc, None)
                    self._trackers.pop(ssrc, None)
                    dseq = self._mark_dirty_locked(ssrc, None)
                    dirty_to_flush = (None, dseq)
                elif ssrc in self._dirty_decoder_ssrcs:
                    dirty_to_flush = self._dirty_decoder_ssrcs[ssrc]
            else:
                if not self._can_track_ssrc_locked(ssrc, user_id):
                    self.dropped_unauthorized += 1
                    return
                last_user = self._last_mapped_user_by_ssrc.get(ssrc)
                if last_user is not None and last_user != user_id:
                    self._last_mapped_user_by_ssrc[ssrc] = user_id
                    self._trackers.pop(ssrc, None)
                    self._min_ext_seq_by_user_ssrc.pop((last_user, ssrc), None)
                    self._min_ext_seq_by_user_ssrc.pop((user_id, ssrc), None)
                    self.ssrc_reassignments += 1
                    dseq = self._mark_dirty_locked(ssrc, user_id)
                    dirty_to_flush = (user_id, dseq)
                elif last_user is None:
                    self._last_mapped_user_by_ssrc[ssrc] = user_id
                    if ssrc in self._dirty_decoder_ssrcs:
                        dirty_to_flush = self._dirty_decoder_ssrcs[ssrc]
                elif ssrc in self._dirty_decoder_ssrcs:
                    dirty_to_flush = self._dirty_decoder_ssrcs[ssrc]

                tracker = self._trackers.get(ssrc)
                if tracker is None:
                    tracker = RTPSequenceTracker()
                    self._trackers[ssrc] = tracker
                self._touch_ssrc_locked(ssrc)
                self._enforce_ssrc_cap_locked()

                ext_seq, seq_cls = tracker.update(seq16)
                if not self._capture_active or user_id not in self._allowed_users:
                    self.dropped_unauthorized += 1
                else:
                    min_ext = self._min_ext_seq_by_user_ssrc.get((user_id, ssrc), -1)
                    admit, reason = RTPAdmissionPolicy.should_admit(ext_seq, seq_cls, min_ext)
                    if not admit:
                        self.dropped_policy_counts[reason] = (
                            self.dropped_policy_counts.get(reason, 0) + 1
                        )
                        if self._diagnostics_enabled:
                            ud = self._user_diag.get(user_id)
                            if ud is not None:
                                ud.dropped_policy_counts[reason] = (
                                    ud.dropped_policy_counts.get(reason, 0) + 1
                                )
                    else:
                        should_forward = True
                        downstream_cb = self._downstream_cb
                        snap_uid = user_id
                        snap_cgen = self._user_consent_gen.get(user_id, 0)
                        snap_ctrl_gen = self._user_control_gen.get(user_id, 0)
                        snap_tid = self._transport_id
                        snap_stok = self._session_token

        # 3) Reset pendiente SIEMPRE ejecutado fuera de self._lock (aún en retorno anticipado).
        reset_ok = True
        if dirty_to_flush is not None:
            reset_ok = self._flush_dirty_reset(ssrc, dirty_to_flush[0], dirty_to_flush[1])

        if not should_forward:
            return

        # 4) Revalidación obligatoria tras ejecutar reset fuera de lock.
        if dirty_to_flush is not None:
            if not reset_ok:
                with self._lock:
                    self.dropped_post_reset_revalidation += 1
                    if self._diagnostics_enabled and snap_uid is not None:
                        ud = self._user_diag.get(snap_uid)
                        if ud is not None and ud.consent_gen == snap_cgen:
                            ud.dropped_post_reset += 1
                return
            with self._lock:
                still_valid = (
                    self._transport_id == snap_tid
                    and self._session_token == snap_stok
                    and self._capture_active
                    and self._ssrc_to_id.get(ssrc) == snap_uid
                    and self._last_mapped_user_by_ssrc.get(ssrc) == snap_uid
                    and snap_uid in self._allowed_users
                    and self._user_consent_gen.get(snap_uid, 0) == snap_cgen
                    and self._user_control_gen.get(snap_uid, 0) == snap_ctrl_gen
                    and ssrc not in self._dirty_decoder_ssrcs
                )
                if not still_valid:
                    self.dropped_post_reset_revalidation += 1
                    if self._diagnostics_enabled and snap_uid is not None:
                        ud = self._user_diag.get(snap_uid)
                        if ud is not None and ud.consent_gen == snap_cgen:
                            ud.dropped_post_reset += 1
                    return
                downstream_cb = self._downstream_cb

        if downstream_cb is not None:
            with self._lock:
                self.forwarded_packets += 1
                if self._diagnostics_enabled and snap_uid is not None:
                    ud = self._user_diag.get(snap_uid)
                    if ud is not None and ud.consent_gen == snap_cgen:
                        ud.forwarded_packets += 1
                        ud.forwarded_bytes += len(data)
                        if ud.first_authorized_pkt_mono_s is None:
                            ud.first_authorized_pkt_mono_s = time.monotonic()
            downstream_cb(data)


# ──────────────────────────────────────────────────────────────
# Ciclo de vida upstream (discord.py 2.7.1 + voice_recv)
# ──────────────────────────────────────────────────────────────


def stop_original_socket_reader(
    orig_reader: vs.SocketReader,
    timeout: float = ORIG_READER_STOP_TIMEOUT_S,
) -> bool:
    """Detiene y espera el SocketReader creado por VoiceConnectionState.__init__.

    Repite stop() en bucle corto para eliminar la carrera con self._end.clear() en run().
    """
    deadline = time.monotonic() + max(0.01, float(timeout))
    while orig_reader.is_alive() and time.monotonic() < deadline:
        orig_reader.stop()
        orig_reader.join(timeout=0.005)
    return not orig_reader.is_alive()


def _is_audio_reader_callback(cb: Any) -> bool:
    owner = getattr(cb, "__self__", None)
    return owner is not None and hasattr(owner, "packet_router") and getattr(cb, "__name__", "") == "callback"


class SewyVoiceConnectionState(vs.VoiceConnectionState):
    """Subclase de VoiceConnectionState con BarrierSocketReader único y ConsentTransportGate."""

    def __init__(self, voice_client: Any, *, hook: Any = None) -> None:
        super().__init__(voice_client, hook=hook)
        orig_reader = self._socket_reader
        if not stop_original_socket_reader(orig_reader):
            raise RuntimeError(
                "No se pudo detener el SocketReader original de VoiceConnectionState."
            )
        self._orig_reader = orig_reader
        self._socket_reader = BarrierSocketReader(self, start_paused=True)
        ssrc_map = getattr(voice_client, "_ssrc_to_id", None)
        if not isinstance(ssrc_map, dict):
            ssrc_map = {}

        def _get_router() -> Any | None:
            reader = getattr(voice_client, "_reader", None)
            if reader is None or reader is vs.MISSING:
                return None
            return getattr(reader, "packet_router", None)

        self._transport_gate = ConsentTransportGate(
            self._socket_reader,
            ssrc_to_id=ssrc_map,
            router_getter=_get_router,
        )
        self._socket_reader.start()

    def _create_socket(self) -> None:
        self._transport_gate.bump_transport_epoch("create_socket")
        super()._create_socket()

    def add_socket_listener(self, callback: Any) -> None:
        self._transport_gate.add_socket_listener(
            callback, is_control=not _is_audio_reader_callback(callback)
        )

    def remove_socket_listener(self, callback: Any) -> None:
        self._transport_gate.remove_socket_listener(callback)

    async def soft_disconnect(self, *, with_state: Any = vs.ConnectionFlowState.got_both_voice_updates) -> None:
        self._transport_gate.bump_transport_epoch("soft_disconnect")
        await super().soft_disconnect(with_state=with_state)

    async def disconnect(self, *, force: bool = True, cleanup: bool = True, wait: bool = False) -> None:
        self._transport_gate.bump_transport_epoch("disconnect")
        try:
            await super().disconnect(force=force, cleanup=cleanup, wait=wait)
        except asyncio.TimeoutError:
            # Python 3.10: discord.py 2.7.1 catches builtin TimeoutError instead of asyncio.TimeoutError
            logger.debug("Timeout esperando confirmación de desconexión de voz (Py3.10 compat).")
            if cleanup:
                try:
                    self.voice_client.cleanup()
                except Exception:
                    pass
        if wait and self._socket_reader.is_alive():
            self._socket_reader.join(timeout=ORIG_READER_STOP_TIMEOUT_S)


def build_sewy_voice_recv_client_cls(base_cls: type[Any]) -> type[Any]:
    """Envuelve VoiceRecvClient preservando hook WebSocket y enlace vivo de _ssrc_to_id (P0.17-E)."""
    base_mod = sys.modules.get(getattr(base_cls, "__module__", ""))
    upstream_hook = getattr(base_mod, "hook", None) if base_mod is not None else None

    class SewyVoiceRecvClient(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, client: Any, channel: Any) -> None:
            super().__init__(client, channel)
            conn = getattr(self, "_connection", None)
            gate = getattr(conn, "_transport_gate", None)
            ssrc_map = getattr(self, "_ssrc_to_id", None)
            id_map = getattr(self, "_id_to_ssrc", None)
            if gate is not None and isinstance(ssrc_map, dict):
                gate.bind_ssrc_maps(ssrc_map, id_map if isinstance(id_map, dict) else None)

        def create_connection_state(self) -> vs.VoiceConnectionState:
            hook_to_use = upstream_hook
            if not callable(hook_to_use):
                base_state = super().create_connection_state()
                hook_to_use = getattr(base_state, "hook", None)
                orig_r = getattr(base_state, "_socket_reader", None)
                if orig_r is not None:
                    stop_original_socket_reader(orig_r)
            return SewyVoiceConnectionState(self, hook=hook_to_use)

        def _add_ssrc(self, user_id: int, ssrc: int) -> None:
            ssrc_to_id = getattr(self, "_ssrc_to_id", None)
            id_to_ssrc = getattr(self, "_id_to_ssrc", None)
            reader = getattr(self, "_reader", None)
            has_reader = (
                reader is not None
                and reader is not vs.MISSING
                and bool(reader)
                and hasattr(reader, "speaking_timer")
            )
            conn = getattr(self, "_connection", None)
            gate = getattr(conn, "_transport_gate", None)

            # Si el SSRC pertenecía a otro usuario, desligar su _id_to_ssrc obsoleto
            # para que un CLIENT_DISCONNECT tardío del anterior no afecte al nuevo (P1.26).
            if isinstance(ssrc_to_id, dict) and isinstance(id_to_ssrc, dict):
                prev_uid = ssrc_to_id.get(ssrc)
                if prev_uid is not None and prev_uid != user_id and id_to_ssrc.get(prev_uid) == ssrc:
                    id_to_ssrc.pop(prev_uid, None)

            # Retirar SSRCs obsoletos previos del mismo usuario (P1.26 / P1.24).
            stale_ssrcs: list[int] = []
            if isinstance(id_to_ssrc, dict):
                old_primary = id_to_ssrc.get(user_id)
                if old_primary is not None and old_primary != ssrc:
                    if not isinstance(ssrc_to_id, dict) or ssrc_to_id.get(old_primary, user_id) == user_id:
                        stale_ssrcs.append(old_primary)
            if isinstance(ssrc_to_id, dict):
                for s, uid in list(ssrc_to_id.items()):
                    if uid == user_id and s != ssrc and s not in stale_ssrcs:
                        stale_ssrcs.append(s)

            for stale_s in stale_ssrcs:
                if isinstance(ssrc_to_id, dict) and ssrc_to_id.get(stale_s) == user_id:
                    ssrc_to_id.pop(stale_s, None)
                if has_reader:
                    try:
                        reader.speaking_timer.drop_ssrc(stale_s)
                    except Exception:
                        pass
                if gate is not None:
                    gate.notify_ssrc_removed(stale_s)

            super()._add_ssrc(user_id, ssrc)
            if gate is not None:
                gate.notify_ssrc_mapping(user_id, ssrc)

        def _remove_ssrc(self, *, user_id: int) -> None:
            ssrc_to_id = getattr(self, "_ssrc_to_id", None)
            id_to_ssrc = getattr(self, "_id_to_ssrc", None)
            reader = getattr(self, "_reader", None)
            has_reader = (
                reader is not None
                and reader is not vs.MISSING
                and bool(reader)
                and hasattr(reader, "speaking_timer")
            )
            conn = getattr(self, "_connection", None)
            gate = getattr(conn, "_transport_gate", None)

            removed_ssrcs: list[int] = []
            primary = id_to_ssrc.get(user_id) if isinstance(id_to_ssrc, dict) else None
            if primary is not None:
                if not isinstance(ssrc_to_id, dict) or ssrc_to_id.get(primary, user_id) == user_id:
                    removed_ssrcs.append(primary)
            if isinstance(ssrc_to_id, dict):
                for s, uid in list(ssrc_to_id.items()):
                    if uid == user_id and s not in removed_ssrcs:
                        removed_ssrcs.append(s)

            if has_reader and (primary is None or primary in removed_ssrcs):
                super()._remove_ssrc(user_id=user_id)

            # Limpieza simétrica garantizada sin AudioReader y ante entradas residuales (P1.26).
            if isinstance(id_to_ssrc, dict):
                id_to_ssrc.pop(user_id, None)
            for s in removed_ssrcs:
                if isinstance(ssrc_to_id, dict) and ssrc_to_id.get(s) == user_id:
                    ssrc_to_id.pop(s, None)
                if has_reader and s != primary:
                    try:
                        reader.speaking_timer.drop_ssrc(s)
                    except Exception:
                        pass
                if gate is not None:
                    gate.notify_ssrc_removed(s)

    SewyVoiceRecvClient.__name__ = "SewyVoiceRecvClient"
    SewyVoiceRecvClient.__qualname__ = "SewyVoiceRecvClient"
    return SewyVoiceRecvClient
