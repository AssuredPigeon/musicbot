# main.py — punto de entrada principal
from __future__ import annotations

import asyncio
import logging
import sys
import time
from typing import Any, Awaitable, Callable, Optional

import config
from data.database import close_orm_if_needed, init_orm, orm_lifecycle_context
from modules.bot_client import (
    auto_message_system,
    begin_client_shutdown,
    bot,
    music_player,
    register_shutdown_coordinator,
    stop_background_tasks,
    voice_command_handler,
)
from modules.transcription_server import (
    begin_transcription_shutdown,
    start_transcription_server,
    stop_transcription_server_async,
)
from translator.manager import close_all_sessions as close_all_translator_sessions
from utils.error_handler import setup_logging
from utils.shutdown_coordinator import (
    ShutdownBudget,
    ShutdownCoordinator,
    ShutdownPhase,
    ShutdownReport,
    _consume_task_exception,
    run_with_bounded_loop_teardown,
)
from utils.stt_queue import stt_queue_manager
from utils.voice_session_manager import voice_session_manager

# Configurar logging
setup_logging()
logger = logging.getLogger('musicbot')

DEFAULT_SHUTDOWN_BUDGET = ShutdownBudget(
    global_timeout_s=15.0,
    db_reserve_s=1.0,
    cancel_drain_grace_s=0.25,
    loop_close_timeout_s=0.5,
)


async def _await_bounded(coro: Awaitable[Any], timeout_s: float, *, name: str) -> tuple[bool, bool, Optional[str]]:
    """
    Observa una corrutina como tarea explícita con ``asyncio.wait()``.
    Retorna ``(completed, still_pending, error_type)``.
    """
    cap = max(0.01, float(timeout_s))
    task = asyncio.create_task(coro, name=name)
    done, _pending = await asyncio.wait({task}, timeout=cap)
    if task in done:
        if task.cancelled():
            return False, False, "CancelledError"
        exc = task.exception()
        if exc is not None:
            return False, False, type(exc).__name__
        return True, False, None

    task.cancel()
    drain_cap = min(0.15, max(0.01, cap * 0.25))
    done2, pending2 = await asyncio.wait({task}, timeout=drain_cap)
    if task in done2:
        _consume_task_exception(task)
        return False, False, "TimeoutError"
    if task in pending2:
        task.add_done_callback(_consume_task_exception)
    return False, True, "TimeoutError"


async def _disconnect_one_vc(vc: Any) -> None:
    try:
        stop_fn = getattr(vc, "stop", None)
        if callable(stop_fn):
            stop_fn()
    except Exception:
        pass
    await vc.disconnect(force=True)


async def _close_discord_client_bounded(
    bot_ref: Any,
    bot_task: Optional[asyncio.Task[Any]],
    timeout_s: float,
) -> dict[str, Any]:
    """
    Cierra clientes de voz en paralelo y el cliente Discord con presupuesto estricto.
    No asume que ``bot.is_closed()`` garantice que ``ws``/``http`` ya cerraron.
    """
    t0 = time.monotonic()
    deadline = t0 + max(0.05, float(timeout_s))
    result: dict[str, Any] = {
        "voice_clients_total": 0,
        "voice_clients_timed_out": 0,
        "voice_clients_still_pending": 0,
        "bot_close_completed": False,
        "bot_close_skipped_cancelled_task": False,
        "bot_ws_closed": None,
        "bot_http_closed": None,
        "bot_task_cancelled": False,
    }

    # Paso 4a: desconexión paralela de voice_clients (evita espera secuencial N * timeout)
    vcs = list(getattr(bot_ref, "voice_clients", []) or [])
    result["voice_clients_total"] = len(vcs)
    if vcs:
        vc_budget = min(1.0, max(0.05, (deadline - time.monotonic()) * 0.35))
        vc_tasks: dict[asyncio.Task[Any], Any] = {}
        for idx, vc in enumerate(vcs):
            t = asyncio.create_task(_disconnect_one_vc(vc), name=f"shutdown:vc:{idx}")
            vc_tasks[t] = vc
        done, pending = await asyncio.wait(set(vc_tasks.keys()), timeout=vc_budget)
        for t in done:
            _consume_task_exception(t)
        if pending:
            result["voice_clients_timed_out"] = len(pending)
            for t in pending:
                t.cancel()
            drain_cap = min(0.15, max(0.01, vc_budget * 0.25))
            done2, still_pending = await asyncio.wait(pending, timeout=drain_cap)
            for t in done2:
                _consume_task_exception(t)
            result["voice_clients_still_pending"] = len(still_pending)
            for t in still_pending:
                t.add_done_callback(_consume_task_exception)
            # Cleanup best-effort para que ConnectionState.close() no vuelva a esperarlos secuencialmente.
            for t in pending:
                vc = vc_tasks.get(t)
                cleanup_fn = getattr(vc, "cleanup", None)
                if callable(cleanup_fn):
                    try:
                        cleanup_fn()
                    except Exception:
                        pass

    # Paso 4b: bot.close() sin re-esperar un _closing_task ya cancelado/fallido
    rem = deadline - time.monotonic()
    close_budget = max(0.05, rem * 0.55) if rem > 0.05 else 0.05
    existing_closing = getattr(bot_ref, "_closing_task", None)

    if isinstance(existing_closing, asyncio.Future) and existing_closing.done():
        if existing_closing.cancelled() or existing_closing.exception() is not None:
            result["bot_close_skipped_cancelled_task"] = True
            result["bot_close_completed"] = False
        else:
            result["bot_close_completed"] = True
    elif isinstance(existing_closing, asyncio.Future):
        done, _pending = await asyncio.wait({existing_closing}, timeout=close_budget)
        if existing_closing in done:
            if not existing_closing.cancelled() and existing_closing.exception() is None:
                result["bot_close_completed"] = True
            else:
                _consume_task_exception(existing_closing)  # type: ignore[arg-type]
                result["bot_close_completed"] = False
        else:
            existing_closing.cancel()
            drain_cap = min(0.15, max(0.01, close_budget * 0.25))
            done2, pending2 = await asyncio.wait({existing_closing}, timeout=drain_cap)
            if existing_closing in done2:
                _consume_task_exception(existing_closing)  # type: ignore[arg-type]
            elif existing_closing in pending2 and isinstance(existing_closing, asyncio.Task):
                existing_closing.add_done_callback(_consume_task_exception)
            result["bot_close_completed"] = False
    else:
        ok, _still, _err = await _await_bounded(
            bot_ref.close(),
            close_budget,
            name="shutdown:bot_close",
        )
        result["bot_close_completed"] = ok

    # Paso 4c: cierre explícito defensivo de ws/http si bot.close() no completó limpio
    if not result["bot_close_completed"]:
        ws = getattr(bot_ref, "ws", None)
        if ws is not None and getattr(ws, "open", False) and callable(getattr(ws, "close", None)):
            rem_ws = max(0.05, deadline - time.monotonic())
            ws_ok, _ws_still, _ws_err = await _await_bounded(
                ws.close(code=1000),
                min(0.35, rem_ws * 0.5),
                name="shutdown:bot_ws_close",
            )
            result["bot_ws_closed"] = ws_ok

        http = getattr(bot_ref, "http", None)
        if http is not None and callable(getattr(http, "close", None)):
            rem_http = max(0.05, deadline - time.monotonic())
            http_ok, _http_still, _http_err = await _await_bounded(
                http.close(),
                min(0.45, rem_http),
                name="shutdown:bot_http_close",
            )
            result["bot_http_closed"] = http_ok

    # Paso 4d: cancelar tarea bot.start() si continúa activa
    if bot_task is not None and not bot_task.done():
        bot_task.cancel()
        result["bot_task_cancelled"] = True
        rem_task = max(0.02, deadline - time.monotonic())
        done_bt, pending_bt = await asyncio.wait({bot_task}, timeout=min(0.2, rem_task))
        if bot_task in done_bt:
            _consume_task_exception(bot_task)
        elif bot_task in pending_bt:
            bot_task.add_done_callback(_consume_task_exception)

    return result


def _snapshot_stt_state(stt_ref: Any, shutdown_res: Any = None) -> dict[str, Any]:
    """Lee de forma segura y de solo lectura el estado real de STTQueueManager (R4)."""
    snap: dict[str, Any] = {
        "state": "unknown",
        "pending_inference": False,
        "native_active": False,
        "model_loaded": False,
    }
    lock = getattr(stt_ref, "_lifecycle_lock", None)
    try:
        if lock is not None:
            with lock:
                snap["state"] = str(getattr(stt_ref, "_state", "unknown"))
                snap["native_active"] = bool(getattr(stt_ref, "_native_active", False))
        else:
            if hasattr(stt_ref, "_state"):
                snap["state"] = str(getattr(stt_ref, "_state", "unknown"))
            if hasattr(stt_ref, "_native_active"):
                snap["native_active"] = bool(getattr(stt_ref, "_native_active", False))
    except Exception:
        pass
    backend = getattr(stt_ref, "_backend", None)
    if backend is not None:
        try:
            snap["model_loaded"] = bool(getattr(backend, "is_loaded", False))
        except Exception:
            pass
    if shutdown_res is not None:
        res_state = getattr(shutdown_res, "state", None)
        if res_state is not None:
            snap["state"] = str(res_state)
        snap["pending_inference"] = bool(getattr(shutdown_res, "pending_inference", False))
    else:
        snap["pending_inference"] = bool(
            snap["native_active"] or snap["state"] == "SHUTDOWN_PENDING"
        )
    return snap


def build_shutdown_phases(
    *,
    coordinator: ShutdownCoordinator,
    bot_ref: Any = None,
    music_player_ref: Any = None,
    stt_queue_ref: Any = None,
    vsm_ref: Any = None,
    close_translator_fn: Callable[[], Awaitable[Any]] | None = None,
    stop_http_fn: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    begin_http_shutdown_fn: Callable[[], None] | None = None,
    begin_client_shutdown_fn: Callable[[], None] | None = None,
    stop_background_fn: Callable[[float], Awaitable[dict[str, Any]]] | None = None,
    close_db_fn: Callable[[], Awaitable[bool]] | None = None,
    get_bot_task: Callable[[], Optional[asyncio.Task[Any]]] | None = None,
) -> list[ShutdownPhase]:
    """
    Construye las 6 fases ordenadas (suma de topes = 15.0 s):
      - Fase 0 (1.0 s): admisión HTTP/cliente/VSM y tareas de fondo.
      - Fase 1 (2.0 s): cierre de sesiones de traducción y revocación.
      - Fase 2 (2.5 s): limpieza musical (<= 1.5 s) + cierre físico HTTP (<= 1.0 s).
      - Fase 3 (4.0 s): cierre STTQueueManager (preserva SHUTDOWN_PENDING / buffers).
      - Fase 4 (4.5 s): VoiceSessionManager.aclose (<= 1.5 s) + Discord acotado (<= 3.0 s).
      - Fase 5 (1.0 s reservado): cierre condicional ORM Tortoise.
    """
    _bot = bot_ref if bot_ref is not None else bot
    _mp = music_player_ref if music_player_ref is not None else music_player
    _stt = stt_queue_ref if stt_queue_ref is not None else stt_queue_manager
    _vsm = vsm_ref if vsm_ref is not None else voice_session_manager
    _close_tr = close_translator_fn or close_all_translator_sessions
    _stop_http = stop_http_fn or stop_transcription_server_async
    _begin_http = begin_http_shutdown_fn or begin_transcription_shutdown
    _begin_client = begin_client_shutdown_fn or begin_client_shutdown
    _stop_bg = stop_background_fn or stop_background_tasks
    _close_db = close_db_fn or close_orm_if_needed

    async def _phase0(cap: float) -> None:
        _begin_http()
        _begin_client()
        _vsm.begin_closing()
        bg_res = await _stop_bg(min(0.75, cap))
        coordinator.record_detail("background_tasks", bg_res)

    async def _phase1(_cap: float) -> None:
        await _close_tr()

    async def _phase2(cap: float) -> None:
        t2 = time.monotonic()
        music_cap = min(1.5, max(0.05, cap * 0.6))
        mp_ok, mp_pending, mp_err = await _await_bounded(
            _mp.cleanup(timeout=music_cap),
            music_cap,
            name="shutdown:music_cleanup",
        )
        coordinator.record_detail(
            "music_cleanup",
            {"ok": mp_ok, "still_pending": mp_pending, "error_type": mp_err},
        )
        rem = max(0.05, cap - (time.monotonic() - t2))
        http_res = await _stop_http(
            drain_timeout=min(0.5, rem * 0.5),
            stop_timeout=min(0.5, rem * 0.5),
        )
        coordinator.record_detail("http_server", http_res)

    async def _phase3(cap: float) -> None:
        margin = min(0.35, max(0.05, float(cap) * 0.2))
        inner_timeout = max(0.02, float(cap) - margin)
        shutdown_res = None
        try:
            shutdown_res = await _stt.shutdown(timeout=inner_timeout)
        finally:
            snap = _snapshot_stt_state(_stt, shutdown_res)
            coordinator.record_detail("stt_shutdown", snap)
            logger.info(
                "Resultado de cierre STTQueueManager "
                "(code=stt_shutdown_result, state=%s, pending_inference=%s, model_loaded=%s, inner_timeout_s=%.2f).",
                snap["state"],
                snap["pending_inference"],
                snap["model_loaded"],
                inner_timeout,
            )
            if snap["pending_inference"]:
                logger.warning(
                    "STTQueueManager permanece en %s: el buffer activo y la descarga del modelo "
                    "se liberarán de forma diferida al terminar el hilo nativo.",
                    snap["state"],
                )

    async def _phase4(cap: float) -> None:
        t4 = time.monotonic()
        vsm_cap = min(1.5, max(0.05, cap * 0.35))
        vsm_ok, vsm_pending, vsm_err = await _await_bounded(
            _vsm.aclose(timeout=vsm_cap),
            vsm_cap,
            name="shutdown:vsm_aclose",
        )
        coordinator.record_detail(
            "vsm_aclose",
            {"ok": vsm_ok, "still_pending": vsm_pending, "error_type": vsm_err},
        )
        rem = max(0.05, cap - (time.monotonic() - t4))
        bt = get_bot_task() if get_bot_task is not None else None
        discord_res = await _close_discord_client_bounded(_bot, bt, rem)
        coordinator.record_detail("discord_close", discord_res)

    async def _phase5(_cap: float) -> None:
        closed = await _close_db()
        coordinator.record_detail("db_closed", bool(closed))

    return [
        ShutdownPhase("phase0_admission_and_background", 1.0, _phase0),
        ShutdownPhase("phase1_translator_and_consent", 2.0, _phase1),
        ShutdownPhase("phase2_music_and_http_stop", 2.5, _phase2),
        ShutdownPhase("phase3_stt_shutdown", 4.0, _phase3),
        ShutdownPhase("phase4_voice_and_discord", 4.5, _phase4),
        ShutdownPhase("phase5_db_close", 1.0, _phase5, is_db_phase=True),
    ]


async def run_bot_lifecycle(
    *,
    coordinator: Optional[ShutdownCoordinator] = None,
    budget: Optional[ShutdownBudget] = None,
    init_orm_fn: Callable[[], Awaitable[Any]] | None = None,
    start_http_fn: Callable[..., Any] | None = None,
    start_bot_fn: Callable[[], Awaitable[Any]] | None = None,
    phases: Optional[list[ShutdownPhase]] = None,
    install_signals: bool = True,
    force_signal_fallback: bool = False,
) -> ShutdownReport:
    """
    Orquesta arranque, supervisión de ``bot.start()`` frente a señales y apagado
    ordenado en 6 fases (incluyendo señales recibidas antes o durante ``init_orm()``).
    """
    coord = coordinator or ShutdownCoordinator(budget=budget or DEFAULT_SHUTDOWN_BUDGET)
    loop = asyncio.get_running_loop()
    coord.bind_loop(loop)
    register_shutdown_coordinator(coord)

    if install_signals:
        coord.install_signal_handlers(force_signal_fallback=force_signal_fallback)

    _init_orm = init_orm_fn or init_orm
    _start_http = start_http_fn or (
        lambda: start_transcription_server(bot, music_player, voice_command_handler)
    )
    _start_bot = start_bot_fn or (lambda: bot.start(config.BOT_TOKEN))

    bot_task: Optional[asyncio.Task[Any]] = None
    shutdown_wait_task: Optional[asyncio.Task[Any]] = None
    shutdown_phases = phases or build_shutdown_phases(
        coordinator=coord,
        get_bot_task=lambda: bot_task,
    )

    with orm_lifecycle_context():
        try:
            logger.info("Iniciando MusicBot...")

            # Fase de arranque: supervisar init_orm() frente a señales tempranas (T-P121-20)
            if not coord.shutdown_requested:
                init_task = asyncio.create_task(_init_orm(), name="startup:init_orm")
                shutdown_wait_task = asyncio.create_task(
                    coord.wait_for_shutdown(), name="lifecycle:shutdown_wait"
                )
                done, _pending = await asyncio.wait(
                    {init_task, shutdown_wait_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if init_task not in done:
                    init_task.cancel()
                    done_init, pending_init = await asyncio.wait({init_task}, timeout=0.5)
                    if init_task in done_init:
                        _consume_task_exception(init_task)
                    elif init_task in pending_init:
                        init_task.add_done_callback(_consume_task_exception)
                    logger.info("Señal de apagado recibida durante inicialización de ORM.")
                else:
                    exc = init_task.exception() if not init_task.cancelled() else None
                    if exc is not None:
                        logger.error(
                            "Error crítico inicializando ORM (code=startup_init_orm_error, exc=%s).",
                            type(exc).__name__,
                        )
                        coord.mark_fatal_error(type(exc).__name__, source="startup_init_orm")

            # Arrancar servidor HTTP interno solo tras init_orm y si no se pidió apagado (D2)
            if not coord.shutdown_requested:
                try:
                    _start_http()
                except Exception as exc:
                    logger.error(
                        "Error iniciando servidor HTTP interno (code=startup_http_error, exc=%s).",
                        type(exc).__name__,
                    )
                    coord.mark_fatal_error(type(exc).__name__, source="startup_http_server")

            # Supervisar bot.start() frente a solicitud de apagado
            if not coord.shutdown_requested:
                bot_task = asyncio.create_task(_start_bot(), name="lifecycle:bot_start")
                if shutdown_wait_task is None or shutdown_wait_task.done():
                    shutdown_wait_task = asyncio.create_task(
                        coord.wait_for_shutdown(), name="lifecycle:shutdown_wait"
                    )
                done, _pending = await asyncio.wait(
                    {bot_task, shutdown_wait_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if bot_task in done:
                    if bot_task.cancelled():
                        coord.request_shutdown("bot_cancelled", reason="bot_start_cancelled", exit_code=0)
                    else:
                        exc = bot_task.exception()
                        if exc is not None:
                            logger.error(
                                "Error crítico en el bot (code=bot_runtime_error, exc=%s).",
                                type(exc).__name__,
                            )
                            coord.mark_fatal_error(type(exc).__name__, source="bot_runtime_error")
                        else:
                            coord.request_shutdown("bot_returned", reason="bot_start_returned", exit_code=0)
        except Exception as exc:
            logger.error(
                "Error crítico en ciclo de vida del bot (code=lifecycle_error, exc=%s).",
                type(exc).__name__,
            )
            coord.mark_fatal_error(type(exc).__name__, source="lifecycle_error")
        finally:
            if shutdown_wait_task is not None and not shutdown_wait_task.done():
                shutdown_wait_task.cancel()
                try:
                    await asyncio.wait({shutdown_wait_task}, timeout=0.05)
                except Exception:
                    pass
            report = await coord.execute_shutdown(shutdown_phases)
            coord.restore_signal_handlers()
            register_shutdown_coordinator(None)

    return report


async def main() -> ShutdownReport:
    return await run_bot_lifecycle()


def run_main(*, budget: Optional[ShutdownBudget] = None) -> int:
    effective_budget = budget or DEFAULT_SHUTDOWN_BUDGET
    report: Optional[ShutdownReport] = None
    try:
        report, loop_close_ms = run_with_bounded_loop_teardown(
            lambda _loop: main(),
            budget=effective_budget,
        )
        if isinstance(report, ShutdownReport):
            logger.info(
                "Apagado finalizado (first_signal=%s, signal_count=%d, backend=%s, "
                "coordinator_ms=%.1f, loop_close_ms=%.1f, pending=%d, exit_code=%d).",
                report.first_signal,
                report.signal_count,
                report.handler_backend,
                report.coordinator_elapsed_ms,
                loop_close_ms,
                len(report.pending_tasks),
                report.exit_code,
            )
            return report.exit_code
        return 0
    except KeyboardInterrupt:
        logger.info("Bot detenido manualmente")
        return 0
    except Exception as e:
        logger.error("Error fatal en main (code=main_fatal_error, exc=%s).", type(e).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(run_main())
