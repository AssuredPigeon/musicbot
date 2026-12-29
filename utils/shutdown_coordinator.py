# utils/shutdown_coordinator.py
#
# Coordinador de apagado ordenado agnóstico de Discord (P1.21).
# Reutilizable en MusicBot/Sewy, VoiceFlow Core y proyectos derivados.
#
# Características clave:
#   - Cero dependencias de discord.py / Flask / Tortoise.
#   - Presupuesto cooperativo con deadline monotónico absoluto y reserva para DB.
#   - Observación acotada con asyncio.create_task() + asyncio.wait() (no confía
#     exclusivamente en asyncio.wait_for() para evitar bloqueos por cancelación lenta).
#   - Handlers instalados mediante signal.signal() 100% libres de threading.Lock
#     (evita deadlocks por reentrancia; delegan vía loop.call_soon_threadsafe() o deque lock-free).
#   - Cierre acotado del event loop compatible con Python 3.10+.
#   - Telemetría estructurada y sanitizada (sin mensajes crudos de excepción ni secretos).

from __future__ import annotations

import asyncio
import collections
from dataclasses import dataclass, field
import logging
import signal
import threading
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("musicbot.shutdown")


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    """Evita warnings 'Task exception was never retrieved' en tareas abandonadas."""
    try:
        if not task.cancelled():
            _ = task.exception()
    except (asyncio.CancelledError, Exception):
        pass


@dataclass(frozen=True)
class ShutdownBudget:
    """Presupuesto cooperativo de apagado ordenado (valores en segundos)."""

    global_timeout_s: float = 15.0
    db_reserve_s: float = 1.0
    cancel_drain_grace_s: float = 0.25
    loop_close_timeout_s: float = 0.5


@dataclass(frozen=True)
class ShutdownPhase:
    """Definición de una fase ordenada de apagado."""

    name: str
    cap_s: float
    handler: Callable[[float], Awaitable[Any]]
    is_db_phase: bool = False


@dataclass
class PhaseResult:
    """Resultado sanitizado de ejecución de una fase."""

    name: str
    status: str
    cap_s: float
    elapsed_ms: float
    still_pending: bool = False
    error_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "cap_s": round(self.cap_s, 3),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "still_pending": self.still_pending,
            "error_type": self.error_type,
        }


@dataclass
class ShutdownReport:
    """Resumen estructurado y sanitizado del ciclo de apagado."""

    first_signal: Optional[str] = None
    signal_count: int = 0
    signal_history: List[str] = field(default_factory=list)
    handler_backend: str = "none"
    installed_signals: List[str] = field(default_factory=list)
    exit_code: int = 0
    fatal_error: Optional[str] = None
    phases: List[PhaseResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    pending_tasks: List[str] = field(default_factory=list)
    coordinator_elapsed_ms: float = 0.0
    loop_close_elapsed_ms: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "first_signal": self.first_signal,
            "signal_count": self.signal_count,
            "signal_history": list(self.signal_history),
            "handler_backend": self.handler_backend,
            "installed_signals": list(self.installed_signals),
            "exit_code": self.exit_code,
            "fatal_error": self.fatal_error,
            "phases": [p.to_dict() for p in self.phases],
            "errors": list(self.errors),
            "pending_tasks": list(self.pending_tasks),
            "coordinator_elapsed_ms": round(self.coordinator_elapsed_ms, 2),
            "loop_close_elapsed_ms": round(self.loop_close_elapsed_ms, 2),
            "details": dict(self.details),
        }


class ShutdownCoordinator:
    """
    Coordinador thread-safe e idempotente de señales y fases de apagado.

    Nota de seguridad en señales (POSIX/Windows):
      Los manejadores instalados vía ``signal.signal()`` NUNCA adquieren ``self._lock``
      ni realizan logging/I/O. Solo encolan la señal mediante ``loop.call_soon_threadsafe()``
      o en ``self._early_signals`` (``deque.append``, libre de lock en CPython).
    """

    def __init__(self, budget: Optional[ShutdownBudget] = None) -> None:
        self._budget = budget or ShutdownBudget()
        self._lock = threading.Lock()
        self._early_signals: collections.deque[str] = collections.deque()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._event: Optional[asyncio.Event] = None
        self._requested: bool = False
        self._fatal_error: Optional[str] = None
        self._exit_code: int = 0
        self._report = ShutdownReport()
        self._executed: bool = False
        self._previous_handlers: Dict[int, Any] = {}
        self._loop_registered_signals: List[int] = []

    @property
    def budget(self) -> ShutdownBudget:
        return self._budget

    @property
    def report(self) -> ShutdownReport:
        return self._report

    @property
    def shutdown_requested(self) -> bool:
        with self._lock:
            return self._requested

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Asocia el event loop activo y drena cualquier señal temprana."""
        with self._lock:
            self._loop = loop
            self._event = asyncio.Event()
            already_requested = self._requested
        if already_requested:
            self._event.set()
        while True:
            try:
                sig_name = self._early_signals.popleft()
            except IndexError:
                break
            self.request_shutdown(sig_name, reason="early_signal", exit_code=0)

    def _raw_signal_handler(self, _signum: int, _frame: Any, sig_name: str) -> None:
        """
        Handler crudo para ``signal.signal()``.
        PROHIBIDO adquirir ``self._lock`` aquí (evita deadlock por reentrancia).
        """
        loop_ref = self._loop
        if loop_ref is not None and not loop_ref.is_closed():
            try:
                loop_ref.call_soon_threadsafe(self._record_signal_from_loop, sig_name)
                return
            except RuntimeError:
                pass
        self._early_signals.append(sig_name)

    def _record_signal_from_loop(self, sig_name: str) -> None:
        """Se ejecuta en el hilo del event loop (seguro para adquirir ``self._lock``)."""
        self.request_shutdown(sig_name, reason="os_signal", exit_code=0)

    def install_signal_handlers(self, *, force_signal_fallback: bool = False) -> None:
        """
        Instala manejadores para SIGINT, SIGTERM y SIGBREAK (cuando exista en el SO).
        Usa ``loop.add_signal_handler`` en POSIX; en Windows o si no está soportado,
        cae a ``signal.signal()`` con handler lock-free.
        """
        loop = self._loop
        if loop is None:
            raise RuntimeError("bind_loop() must be called before install_signal_handlers().")

        candidates: List[str] = ["SIGINT", "SIGTERM"]
        if hasattr(signal, "SIGBREAK"):
            candidates.append("SIGBREAK")

        used_loop_api = False
        used_fallback_api = False
        installed: List[str] = []

        for name in candidates:
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            if not force_signal_fallback:
                try:
                    loop.add_signal_handler(sig, self._record_signal_from_loop, name)
                    self._loop_registered_signals.append(int(sig))
                    installed.append(name)
                    used_loop_api = True
                    continue
                except (NotImplementedError, RuntimeError):
                    pass

            def _handler(signum: int, frame: Any, _name: str = name) -> None:
                self._raw_signal_handler(signum, frame, _name)

            try:
                prev = signal.getsignal(sig)
                signal.signal(sig, _handler)
                self._previous_handlers[int(sig)] = prev
                installed.append(name)
                used_fallback_api = True
            except (ValueError, OSError):
                # Ejemplo: ejecutando fuera del hilo principal.
                pass

        with self._lock:
            self._report.installed_signals = installed
            if used_loop_api and used_fallback_api:
                self._report.handler_backend = "mixed"
            elif used_loop_api:
                self._report.handler_backend = "loop.add_signal_handler"
            elif used_fallback_api:
                self._report.handler_backend = "signal.signal"
            else:
                self._report.handler_backend = "none"

    def restore_signal_handlers(self) -> None:
        """Elimina handlers del loop y restaura los handlers ``signal.signal`` previos."""
        loop = self._loop
        if loop is not None and not loop.is_closed():
            for sig in list(self._loop_registered_signals):
                try:
                    loop.remove_signal_handler(sig)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass
        self._loop_registered_signals.clear()

        for sig, prev in list(self._previous_handlers.items()):
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._previous_handlers.clear()

    def request_shutdown(
        self,
        source: str,
        *,
        reason: str = "",
        exit_code: Optional[int] = None,
    ) -> bool:
        """
        Registra de forma idempotente y thread-safe una solicitud de apagado.
        Retorna ``True`` únicamente para la primera solicitud registrada.
        """
        del reason  # reservado para metadatos futuros sin arriesgar texto sensible
        with self._lock:
            is_first = self._report.first_signal is None
            if is_first:
                self._report.first_signal = source
            self._report.signal_count += 1
            self._report.signal_history.append(source)
            self._requested = True
            if exit_code is not None and self._fatal_error is None:
                self._exit_code = int(exit_code)
            loop_ref = self._loop
            event_ref = self._event

        if loop_ref is not None and event_ref is not None and not loop_ref.is_closed():
            try:
                loop_ref.call_soon_threadsafe(event_ref.set)
            except RuntimeError:
                pass
        return is_first

    def mark_fatal_error(self, exc_type_name: str, *, source: str = "fatal_error") -> None:
        """
        Registra un error fatal (solo nombre de clase) garantizando código de salida 1
        incluso si todas las fases de limpieza finalizan correctamente.
        """
        safe_name = str(exc_type_name or "Exception")[:80]
        with self._lock:
            if self._fatal_error is None:
                self._fatal_error = safe_name
            self._exit_code = 1
            self._report.fatal_error = self._fatal_error
            self._report.exit_code = 1
        self.request_shutdown(source, reason="fatal_error", exit_code=1)

    def record_detail(self, key: str, value: Any) -> None:
        """Almacena metadatos operativos sanitizados en el reporte final."""
        with self._lock:
            self._report.details[str(key)] = value

    async def wait_for_shutdown(self) -> str:
        """Espera de forma cooperativa hasta que se solicite apagado."""
        if self._event is None:
            raise RuntimeError("bind_loop() must be called before wait_for_shutdown().")
        await self._event.wait()
        with self._lock:
            return self._report.first_signal or "unknown"

    async def execute_shutdown(self, phases: Sequence[ShutdownPhase]) -> ShutdownReport:
        """
        Ejecuta secuencialmente las fases bajo deadline monotónico absoluto.
        Idempotente: llamadas posteriores devuelven el mismo ``ShutdownReport``.
        """
        with self._lock:
            if self._executed:
                return self._report
            self._executed = True
            self._requested = True

        t_start = time.monotonic()
        hard_deadline = t_start + max(0.05, float(self._budget.global_timeout_s))
        db_reserve = min(
            max(0.0, float(self._budget.db_reserve_s)),
            max(0.0, float(self._budget.global_timeout_s) * 0.5),
        )
        pre_db_deadline = hard_deadline - db_reserve

        for phase in phases:
            phase_deadline = hard_deadline if phase.is_db_phase else pre_db_deadline
            remaining = phase_deadline - time.monotonic()

            if remaining <= 0.0:
                if not phase.is_db_phase:
                    res = PhaseResult(
                        name=phase.name,
                        status="skipped_budget_exhausted",
                        cap_s=0.0,
                        elapsed_ms=0.0,
                    )
                    self._report.phases.append(res)
                    self._report.errors.append(f"{phase.name}:skipped_budget_exhausted")
                    continue
                # Reserva mínima de emergencia para intentar cerrar ORM si ya quedó inicializado.
                effective = min(max(0.05, float(phase.cap_s)), max(0.2, db_reserve * 0.5))
            else:
                effective = min(max(0.01, float(phase.cap_s)), remaining)

            t_phase = time.monotonic()
            task = asyncio.create_task(
                phase.handler(effective),
                name=f"shutdown:{phase.name}",
            )
            done, pending = await asyncio.wait({task}, timeout=effective)

            status = "ok"
            still_pending = False
            error_type: Optional[str] = None

            if task in done:
                if task.cancelled():
                    status = "cancelled"
                    error_type = "CancelledError"
                    self._report.errors.append(f"{phase.name}:cancelled")
                else:
                    exc = task.exception()
                    if exc is not None:
                        error_type = type(exc).__name__
                        status = f"error:{error_type}"
                        self._report.errors.append(f"{phase.name}:{error_type}")
                        logger.warning(
                            "Error en fase de apagado (code=shutdown_phase_error, phase=%s, exc=%s).",
                            phase.name,
                            error_type,
                        )
            else:
                task.cancel()
                rem_hard = max(0.005, hard_deadline - time.monotonic())
                drain_cap = min(
                    max(0.005, float(self._budget.cancel_drain_grace_s)),
                    max(0.005, effective * 0.25),
                    rem_hard,
                )
                done2, pending2 = await asyncio.wait({task}, timeout=drain_cap)
                if task in done2:
                    _consume_task_exception(task)
                    status = "timeout"
                    error_type = "TimeoutError"
                    self._report.errors.append(f"{phase.name}:timeout")
                elif task in pending2:
                    task.add_done_callback(_consume_task_exception)
                    still_pending = True
                    status = "timeout_still_pending"
                    error_type = "TimeoutError"
                    self._report.pending_tasks.append(task.get_name())
                    self._report.errors.append(f"{phase.name}:timeout_still_pending")
                    logger.warning(
                        "Fase de apagado excedió el plazo de drenaje "
                        "(code=shutdown_phase_task_still_pending, phase=%s, task=%s).",
                        phase.name,
                        task.get_name(),
                    )

            elapsed_ms = (time.monotonic() - t_phase) * 1000.0
            self._report.phases.append(
                PhaseResult(
                    name=phase.name,
                    status=status,
                    cap_s=effective,
                    elapsed_ms=elapsed_ms,
                    still_pending=still_pending,
                    error_type=error_type,
                )
            )

        with self._lock:
            self._report.coordinator_elapsed_ms = round((time.monotonic() - t_start) * 1000.0, 2)
            self._report.exit_code = 1 if self._fatal_error is not None else self._exit_code
            return self._report


def run_with_bounded_loop_teardown(
    coro_factory: Callable[[asyncio.AbstractEventLoop], Awaitable[Any]],
    *,
    budget: Optional[ShutdownBudget] = None,
) -> Tuple[Any, float]:
    """
    Ejecuta una corrutina raíz en un event loop dedicado evitando que el cierre
    automático de ``asyncio.run()`` espere indefinidamente por tareas que supriman
    ``CancelledError`` o por hilos bloqueados en el executor por defecto.

    Retorna ``(resultado, loop_close_elapsed_ms)``.
    """
    effective_budget = budget or ShutdownBudget()
    loop_timeout = max(0.05, float(effective_budget.loop_close_timeout_s))
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    result: Any = None
    loop_close_elapsed_ms: float = 0.0

    try:
        result = loop.run_until_complete(coro_factory(loop))
    finally:
        t_close = time.monotonic()
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                done, still_pending = loop.run_until_complete(
                    asyncio.wait(pending, timeout=loop_timeout)
                )
                for t in done:
                    _consume_task_exception(t)
                for t in still_pending:
                    t.add_done_callback(_consume_task_exception)
                if still_pending:
                    logger.warning(
                        "Tareas pendientes abandonadas al cerrar event loop "
                        "(code=shutdown_loop_tasks_abandoned, count=%d).",
                        len(still_pending),
                    )
        except Exception as exc:
            logger.warning(
                "Error cancelando tareas residuales del loop "
                "(code=shutdown_loop_cancel_error, exc=%s).",
                type(exc).__name__,
            )

        try:
            ag_task = loop.create_task(loop.shutdown_asyncgens())
            done_ag, pending_ag = loop.run_until_complete(
                asyncio.wait({ag_task}, timeout=min(0.2, loop_timeout))
            )
            for t in done_ag:
                _consume_task_exception(t)
            for t in pending_ag:
                t.cancel()
                t.add_done_callback(_consume_task_exception)
        except Exception:
            pass

        try:
            exec_task = loop.create_task(loop.shutdown_default_executor())
            done_ex, pending_ex = loop.run_until_complete(
                asyncio.wait({exec_task}, timeout=min(0.2, loop_timeout))
            )
            for t in done_ex:
                _consume_task_exception(t)
            for t in pending_ex:
                t.cancel()
                t.add_done_callback(_consume_task_exception)
        except Exception:
            pass

        try:
            loop.close()
        finally:
            asyncio.set_event_loop(None)
            loop_close_elapsed_ms = round((time.monotonic() - t_close) * 1000.0, 2)
            if isinstance(result, ShutdownReport):
                result.loop_close_elapsed_ms = loop_close_elapsed_ms

    return result, loop_close_elapsed_ms
