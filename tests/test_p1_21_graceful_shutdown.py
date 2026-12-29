"""Graceful shutdown regressions for P1.21 (T-P121-01..22).

Covers:
  - Real subprocess OS signals (SIGTERM, SIGINT, SIGBREAK / signal.signal fallback).
  - Double & mixed signals mid-cleanup (immutable first_signal, idempotency).
  - Lock-free signal.signal() fallback (no deadlock while coordinator._lock is held).
  - Werkzeug make_server(poll_interval=0.1) 503 gate, in-flight drain/cancel,
    non-blocking event-loop shutdown, idempotency, and port release.
  - Global absolute monotonic deadline & DB reserve with stubborn tasks.
  - Real discord.py 2.7.1 offline VoiceConnectionState.disconnect() parallel timeout
    and partial Client.close() cancellation fallback closing ws/http.
  - Partial Tortoise init() -> failing generate_schemas() cleanup.
  - CookieMonitor, AutoMessageSystem, and on_ready() shutdown suppression.
  - !apagar owner auth & coordinator delegation without subprocess.run().
  - STTQueueManager SHUTDOWN_PENDING preservation.
  - Privacy canary sanitization and independent timing telemetry.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import tests.test_block_0a_regression as base_reg

import config
from data import database as db_mod
import main as main_mod
from modules import bot_client
from modules import transcription_server as ts_mod
from modules.auto_messages import AutoMessageSystem
from utils.cookie_manager import CookieMonitor
from utils.shutdown_coordinator import (
    ShutdownBudget,
    ShutdownCoordinator,
    ShutdownPhase,
    ShutdownReport,
    run_with_bounded_loop_teardown,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _has_real_discord() -> bool:
    if "discord" not in base_reg.REAL_MODULES:
        return False
    import discord  # type: ignore

    return bool(getattr(discord, "__version__", None)) and hasattr(discord, "Client")


def _has_real_flask() -> bool:
    if "flask" not in base_reg.REAL_MODULES:
        return False
    try:
        import werkzeug.serving  # noqa: F401
        return True
    except Exception:
        return False


def _read_until_line(proc: subprocess.Popen[str], prefix: str, timeout: float = 8.0) -> str:
    deadline = time.monotonic() + timeout
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        line = line.strip()
        if line.startswith(prefix):
            return line
    stderr_txt = ""
    if proc.poll() is not None and proc.stderr is not None:
        stderr_txt = proc.stderr.read()
    raise TimeoutError(f"Did not receive {prefix!r} within {timeout}s (stderr={stderr_txt!r})")


def _run_subprocess_lifecycle(mode: str, *, send_external: bool = False) -> tuple[int, dict, float, str]:
    """Run main.run_bot_lifecycle() inside an isolated child process with real OS signals."""
    script = r"""
import asyncio, json, os, signal, sys, time
sys.path.insert(0, sys.argv[1])

import tests.test_block_0a_regression  # noqa: F401 - installs missing optional dep stubs (dotenv/tortoise/yt_dlp)
import main as main_mod
from utils.shutdown_coordinator import (
    ShutdownBudget,
    ShutdownCoordinator,
    ShutdownPhase,
    run_with_bounded_loop_teardown,
)

mode = sys.argv[2]
force_fallback = mode in ("fallback_sigterm", "sigbreak_external", "double_sigbreak")
events = []
db_closed = [False]
http_started = [False]
bot_started = [False]

budget = ShutdownBudget(global_timeout_s=4.0, db_reserve_s=0.6, cancel_drain_grace_s=0.2, loop_close_timeout_s=0.4)
coord = ShutdownCoordinator(budget=budget)

def _mk_phase(name, delay_s=0.02, is_db=False, mid_hook=None):
    async def _fn(_cap):
        events.append(name)
        if mid_hook is not None:
            mid_hook()
        if is_db:
            db_closed[0] = True
        if delay_s > 0:
            await asyncio.sleep(delay_s)
    return ShutdownPhase(name, 1.0, _fn, is_db_phase=is_db)

def _mid_double_hook():
    if mode == "double_sigterm":
        if os.name == "nt":
            signal.raise_signal(signal.SIGTERM)
        else:
            os.kill(os.getpid(), signal.SIGTERM)
    elif mode == "double_sigint":
        signal.raise_signal(signal.SIGINT)
    elif mode == "mixed_sigterm_sigint":
        signal.raise_signal(signal.SIGINT)

phases = [
    _mk_phase("phase0_admission_and_background", 0.01),
    _mk_phase("phase1_translator_and_consent", 0.01),
    _mk_phase("phase2_music_and_http_stop", 0.12 if mode in ("double_sigterm", "double_sigint", "mixed_sigterm_sigint", "double_sigbreak") else 0.01, mid_hook=_mid_double_hook),
    _mk_phase("phase3_stt_shutdown", 0.01),
    _mk_phase("phase4_voice_and_discord", 0.01),
    _mk_phase("phase5_db_close", 0.01, is_db=True),
]

async def _init_orm():
    if mode == "startup_fail":
        raise ConnectionError("simulated_orm_failure")
    if mode == "signal_during_init":
        print("INIT_READY", flush=True)
        await asyncio.sleep(10.0)
    await asyncio.sleep(0.01)

def _start_http():
    http_started[0] = True

async def _start_bot():
    bot_started[0] = True
    print("BOT_READY", flush=True)
    if mode in ("single_sigterm", "fallback_sigterm", "double_sigterm", "mixed_sigterm_sigint") and os.name == "nt":
        await asyncio.sleep(0.08)
        signal.raise_signal(signal.SIGTERM)
    elif mode in ("single_sigint", "double_sigint") and os.name == "nt":
        await asyncio.sleep(0.08)
        signal.raise_signal(signal.SIGINT)
    elif mode == "signal_timing_probe":
        await asyncio.sleep(0.08)
        signal.raise_signal(signal.SIGTERM)
    await asyncio.sleep(10.0)

def _run():
    return run_with_bounded_loop_teardown(
        lambda _loop: main_mod.run_bot_lifecycle(
            coordinator=coord,
            budget=budget,
            init_orm_fn=_init_orm,
            start_http_fn=_start_http,
            start_bot_fn=_start_bot,
            phases=phases,
            install_signals=True,
            force_signal_fallback=force_fallback,
        ),
        budget=budget,
    )

report, loop_close_ms = _run()
payload = report.to_dict()
payload["events"] = events
payload["db_closed"] = db_closed[0]
payload["http_started"] = http_started[0]
payload["bot_started"] = bot_started[0]
payload["loop_close_ms_returned"] = loop_close_ms
print("REPORT:" + json.dumps(payload), flush=True)
sys.exit(report.exit_code)
"""
    popen_kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt" and mode in ("sigbreak_external", "double_sigbreak", "signal_during_init"):
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    t0 = time.monotonic()
    proc = subprocess.Popen([sys.executable, "-c", script, str(ROOT_DIR), mode], **popen_kwargs)
    try:
        if send_external:
            ready_prefix = "INIT_READY" if mode == "signal_during_init" else "BOT_READY"
            _read_until_line(proc, ready_prefix)
            if mode == "sigbreak_external":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            elif mode == "double_sigbreak":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
                time.sleep(0.05)
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            elif mode == "signal_during_init" and os.name == "nt":
                # On Windows, Popen.send_signal(SIGTERM) maps to hard TerminateProcess;
                # CTRL_BREAK_EVENT delivers a real Python signal caught by our handler.
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            elif mode in ("single_sigterm", "fallback_sigterm", "double_sigterm", "mixed_sigterm_sigint", "signal_timing_probe", "signal_during_init"):
                proc.send_signal(signal.SIGTERM)
            elif mode in ("single_sigint", "double_sigint"):
                proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=10.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=3.0)
    process_ms = (time.monotonic() - t0) * 1000.0
    rep_lines = [ln for ln in out.splitlines() if ln.startswith("REPORT:")]
    if not rep_lines:
        raise AssertionError(f"No REPORT line for mode={mode!r}, rc={proc.returncode}, out={out!r}, err={err!r}")
    return proc.returncode, json.loads(rep_lines[-1][7:]), round(process_ms, 2), err


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class TestP121GracefulShutdown(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        ts_mod.reset_shutdown_state()
        ts_mod.reset_request_ledger()
        bot_client.reset_client_shutdown_state()
        db_mod.reset_orm_state()

    async def asyncTearDown(self) -> None:
        ts_mod.stop_transcription_server(drain_timeout=0.05, stop_timeout=0.3)
        ts_mod.reset_shutdown_state()
        ts_mod.reset_request_ledger()
        bot_client.reset_client_shutdown_state()
        db_mod.reset_orm_state()

    def test_t_p121_01_single_sigterm_subprocess(self):
        rc, rep, _ms, _err = _run_subprocess_lifecycle("single_sigterm", send_external=(os.name != "nt"))
        self.assertEqual(rc, 0)
        self.assertEqual(rep["first_signal"], "SIGTERM")
        self.assertEqual(rep["signal_count"], 1)
        self.assertEqual(len(rep["events"]), 6)
        self.assertEqual(rep["events"][0], "phase0_admission_and_background")
        self.assertEqual(rep["events"][-1], "phase5_db_close")
        self.assertTrue(rep["db_closed"])
        if os.name != "nt":
            self.assertEqual(rep["handler_backend"], "loop.add_signal_handler")
        else:
            self.assertEqual(rep["handler_backend"], "signal.signal")

    def test_t_p121_02_single_sigint_subprocess(self):
        rc, rep, _ms, _err = _run_subprocess_lifecycle("single_sigint", send_external=(os.name != "nt"))
        self.assertEqual(rc, 0)
        self.assertEqual(rep["first_signal"], "SIGINT")
        self.assertEqual(len(rep["events"]), 6)
        self.assertTrue(rep["db_closed"])

    def test_t_p121_03_sigbreak_or_signal_fallback_subprocess(self):
        if os.name == "nt":
            rc, rep, _ms, _err = _run_subprocess_lifecycle("sigbreak_external", send_external=True)
            self.assertEqual(rc, 0)
            self.assertEqual(rep["first_signal"], "SIGBREAK")
        else:
            rc, rep, _ms, _err = _run_subprocess_lifecycle("fallback_sigterm", send_external=True)
            self.assertEqual(rc, 0)
            self.assertEqual(rep["first_signal"], "SIGTERM")
        self.assertEqual(rep["handler_backend"], "signal.signal")
        self.assertEqual(len(rep["events"]), 6)
        self.assertTrue(rep["db_closed"])

    def test_t_p121_04_double_signal_mid_cleanup_idempotent(self):
        if os.name == "nt":
            rc, rep, _ms, _err = _run_subprocess_lifecycle("double_sigbreak", send_external=True)
            expected_sig = "SIGBREAK"
        else:
            rc, rep, _ms, _err = _run_subprocess_lifecycle("double_sigterm", send_external=True)
            expected_sig = "SIGTERM"
        self.assertEqual(rc, 0)
        self.assertEqual(rep["first_signal"], expected_sig)
        self.assertGreaterEqual(rep["signal_count"], 2)
        self.assertEqual(len(rep["events"]), 6)
        self.assertTrue(rep["db_closed"])

        # Also validate double SIGINT
        rc2, rep2, _ms2, _err2 = _run_subprocess_lifecycle("double_sigint", send_external=(os.name != "nt"))
        self.assertEqual(rc2, 0)
        self.assertEqual(rep2["first_signal"], "SIGINT")
        self.assertGreaterEqual(rep2["signal_count"], 2)
        self.assertEqual(len(rep2["events"]), 6)

    def test_t_p121_05_mixed_signals_sigterm_then_sigint(self):
        rc, rep, _ms, _err = _run_subprocess_lifecycle("mixed_sigterm_sigint", send_external=(os.name != "nt"))
        self.assertEqual(rc, 0)
        self.assertEqual(rep["first_signal"], "SIGTERM")
        self.assertEqual(rep["signal_history"], ["SIGTERM", "SIGINT"])
        self.assertEqual(len(rep["events"]), 6)

    async def test_t_p121_06_werkzeug_503_gate_and_fast_nonblocking_shutdown(self):
        self.assertTrue(_has_real_flask(), "Real Flask/Werkzeug required")
        fake_bot = types.SimpleNamespace(loop=asyncio.get_running_loop())
        fake_mp = types.SimpleNamespace(voice_command_handler=object())
        ts_mod.start_transcription_server(fake_bot, fake_mp, fake_mp.voice_command_handler, port=0, poll_interval=0.1)
        port = ts_mod.get_server_port()
        self.assertIsNotNone(port)

        # Before gate: endpoint responds normally (not shutting_down)
        req_before = urllib.request.Request(
            f"http://127.0.0.1:{port}/transcription",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_before:
            await asyncio.to_thread(lambda: urllib.request.urlopen(req_before, timeout=2.0))
        body_before = json.loads(ctx_before.exception.read().decode("utf-8"))
        self.assertNotEqual(body_before.get("status"), "shutting_down")

        # Close admission gate -> 503 shutting_down
        ts_mod.begin_transcription_shutdown()
        req_gate = urllib.request.Request(
            f"http://127.0.0.1:{port}/transcription",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_gate:
            await asyncio.to_thread(lambda: urllib.request.urlopen(req_gate, timeout=2.0))
        self.assertEqual(ctx_gate.exception.code, 503)
        body_gate = json.loads(ctx_gate.exception.read().decode("utf-8"))
        self.assertEqual(body_gate.get("status"), "shutting_down")

        # Verify event loop continues ticking during stop_transcription_server_async
        ticks = 0
        stop_task = asyncio.create_task(
            ts_mod.stop_transcription_server_async(drain_timeout=0.3, stop_timeout=1.0)
        )
        while not stop_task.done():
            ticks += 1
            await asyncio.sleep(0.01)
        res = await stop_task
        self.assertTrue(res["stopped"])
        self.assertFalse(res["thread_alive"])
        self.assertLessEqual(res["shutdown_ms"], 500.0)
        self.assertGreaterEqual(ticks, 1)

        # Verify port freed (rebind succeeds)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))

    def test_t_p121_07_stop_transcription_server_idempotent(self):
        r1 = ts_mod.stop_transcription_server(drain_timeout=0.05, stop_timeout=0.2)
        r2 = ts_mod.stop_transcription_server(drain_timeout=0.05, stop_timeout=0.2)
        self.assertTrue(r1["stopped"])
        self.assertTrue(r2["stopped"])
        self.assertFalse(r2["thread_alive"])

    async def test_t_p121_08_hanging_bot_close_cut_and_db_still_closes(self):
        db_closed = False
        coord = ShutdownCoordinator(
            budget=ShutdownBudget(global_timeout_s=1.0, db_reserve_s=0.25, cancel_drain_grace_s=0.08)
        )
        fake_bot = types.SimpleNamespace(
            voice_clients=[],
            _closing_task=None,
            ws=None,
            http=None,
            close=lambda: asyncio.sleep(30.0),
        )
        fake_mp = types.SimpleNamespace(cleanup=AsyncMock())
        fake_stt = types.SimpleNamespace(
            shutdown=AsyncMock(return_value=types.SimpleNamespace(state="STOPPED", pending_inference=False))
        )
        fake_vsm = types.SimpleNamespace(begin_closing=lambda: None, aclose=AsyncMock())

        async def _close_db():
            nonlocal db_closed
            db_closed = True
            return True

        phases = main_mod.build_shutdown_phases(
            coordinator=coord,
            bot_ref=fake_bot,
            music_player_ref=fake_mp,
            stt_queue_ref=fake_stt,
            vsm_ref=fake_vsm,
            close_translator_fn=AsyncMock(),
            stop_http_fn=AsyncMock(return_value={"stopped": True}),
            begin_http_shutdown_fn=lambda: None,
            begin_client_shutdown_fn=lambda: None,
            stop_background_fn=AsyncMock(return_value={"ok": True}),
            close_db_fn=_close_db,
        )
        t0 = time.monotonic()
        rep = await coord.execute_shutdown(phases)
        dt = time.monotonic() - t0
        self.assertTrue(db_closed)
        self.assertLessEqual(dt, 1.5)
        self.assertEqual(rep.phases[-1].name, "phase5_db_close")
        self.assertEqual(rep.phases[-1].status, "ok")

    def test_t_p121_09_startup_failure_returns_exit_1_and_skips_db_close(self):
        rc, rep, _ms, _err = _run_subprocess_lifecycle("startup_fail", send_external=False)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["fatal_error"], "ConnectionError")
        self.assertFalse(rep["http_started"])
        self.assertFalse(rep["bot_started"])

    async def test_t_p121_10_fatal_runtime_error_plus_phase_error_preserves_exit_1(self):
        coord = ShutdownCoordinator(budget=ShutdownBudget(global_timeout_s=2.0, db_reserve_s=0.3))
        executed: list[str] = []

        async def _init_ok():
            return None

        async def _bot_boom():
            raise RuntimeError("runtime_boom")

        async def _phase2_boom(_cap):
            executed.append("p2")
            raise ValueError("phase2_boom")

        async def _phase5_db(_cap):
            executed.append("p5")

        phases = [
            ShutdownPhase("phase0", 0.3, lambda _c: asyncio.sleep(0)),
            ShutdownPhase("phase2", 0.3, _phase2_boom),
            ShutdownPhase("phase5_db_close", 0.3, _phase5_db, is_db_phase=True),
        ]
        rep = await main_mod.run_bot_lifecycle(
            coordinator=coord,
            init_orm_fn=_init_ok,
            start_http_fn=lambda: None,
            start_bot_fn=_bot_boom,
            phases=phases,
            install_signals=False,
        )
        self.assertEqual(rep.exit_code, 1)
        self.assertEqual(rep.fatal_error, "RuntimeError")
        self.assertEqual(executed, ["p2", "p5"])
        self.assertIn("phase2:ValueError", rep.errors)

    async def test_t_p121_11_stt_shutdown_pending_preserved_without_error(self):
        coord = ShutdownCoordinator(budget=ShutdownBudget(global_timeout_s=2.0, db_reserve_s=0.3))
        fake_stt = types.SimpleNamespace(
            shutdown=AsyncMock(return_value=types.SimpleNamespace(state="SHUTDOWN_PENDING", pending_inference=True))
        )
        fake_bot = types.SimpleNamespace(voice_clients=[], _closing_task=None, ws=None, http=None, close=AsyncMock())
        fake_mp = types.SimpleNamespace(cleanup=AsyncMock())
        fake_vsm = types.SimpleNamespace(begin_closing=lambda: None, aclose=AsyncMock())
        phases = main_mod.build_shutdown_phases(
            coordinator=coord,
            bot_ref=fake_bot,
            music_player_ref=fake_mp,
            stt_queue_ref=fake_stt,
            vsm_ref=fake_vsm,
            close_translator_fn=AsyncMock(),
            stop_http_fn=AsyncMock(return_value={"stopped": True}),
            begin_http_shutdown_fn=lambda: None,
            begin_client_shutdown_fn=lambda: None,
            stop_background_fn=AsyncMock(return_value={"ok": True}),
            close_db_fn=AsyncMock(return_value=True),
        )
        rep = await coord.execute_shutdown(phases)
        self.assertEqual(rep.details["stt_shutdown"], {"state": "SHUTDOWN_PENDING", "pending_inference": True})
        self.assertEqual(rep.phases[3].status, "ok")
        self.assertEqual(rep.phases[-1].status, "ok")

    async def test_t_p121_12_background_tasks_and_on_ready_suppressed_during_shutdown(self):
        cm = CookieMonitor(types.SimpleNamespace(), check_interval_hours=24)
        cm._task = asyncio.create_task(asyncio.sleep(60))
        ams = AutoMessageSystem(types.SimpleNamespace())
        t_auto = asyncio.create_task(asyncio.sleep(60))
        ams.timed_tasks[123] = t_auto

        orig_cm = bot_client._cookie_monitor
        orig_ams = bot_client.auto_message_system
        try:
            bot_client._cookie_monitor = cm
            bot_client.auto_message_system = ams
            res = await bot_client.stop_background_tasks(timeout=0.5)
            self.assertTrue(res["cookie_monitor_stopped"])
            self.assertEqual(res["auto_messages_cancelled"], 1)
            self.assertTrue(t_auto.done())
            self.assertIsNone(cm._task)

            # Reconnect on_ready() while shutting down must NOT load auto messages or restart monitor
            with patch.object(ams, "load_auto_messages", new_callable=AsyncMock) as mock_load, patch.object(
                bot_client.bot, "change_presence", new_callable=AsyncMock
            ) as mock_pres:
                await bot_client.on_ready()
                mock_load.assert_not_awaited()
                mock_pres.assert_not_awaited()

            # Direct load_auto_messages() must also remain blocked when _shutting_down is True
            await ams.load_auto_messages()
            self.assertEqual(ams.timed_tasks, {})
        finally:
            bot_client._cookie_monitor = orig_cm
            bot_client.auto_message_system = orig_ams

    async def test_t_p121_13_apagar_delegates_to_coordinator_without_subprocess(self):
        coord = ShutdownCoordinator()
        bot_client.register_shutdown_coordinator(coord)
        owner_id = config.OWNER_ID[0] if isinstance(config.OWNER_ID, (list, tuple, set)) else next(iter(config.OWNER_ID))

        ctx_non_owner = types.SimpleNamespace(author=types.SimpleNamespace(id=owner_id + 99999), send=AsyncMock())
        ctx_owner = types.SimpleNamespace(author=types.SimpleNamespace(id=owner_id), send=AsyncMock())

        with patch("modules.bot_client.subprocess.run") as mock_subproc, patch(
            "modules.bot_client.Tortoise.close_connections", new_callable=AsyncMock
        ) as mock_tortoise:
            await bot_client.shutdown.callback(ctx_non_owner)
            self.assertFalse(coord.shutdown_requested)
            mock_subproc.assert_not_called()
            mock_tortoise.assert_not_awaited()

            await bot_client.shutdown.callback(ctx_owner)
            self.assertTrue(coord.shutdown_requested)
            self.assertEqual(coord.report.first_signal, "discord_command")
            mock_subproc.assert_not_called()
            mock_tortoise.assert_not_awaited()

    async def test_t_p121_14_privacy_canary_never_leaks_in_report_or_logs(self):
        canary = "CANARY_SECRET_P121_TOKEN_999"
        handler = _LogCapture()
        shutdown_logger = logging.getLogger("musicbot.shutdown")
        shutdown_logger.addHandler(handler)
        try:
            coord = ShutdownCoordinator(budget=ShutdownBudget(global_timeout_s=1.0, db_reserve_s=0.2))

            async def _boom(_cap):
                raise RuntimeError(canary)

            rep = await coord.execute_shutdown([ShutdownPhase("p_err", 0.3, _boom)])
            serialized = json.dumps(rep.to_dict())
            self.assertNotIn(canary, serialized)
            for msg in handler.messages:
                self.assertNotIn(canary, msg)
        finally:
            shutdown_logger.removeHandler(handler)

    def test_t_p121_15_stubborn_coroutine_and_bounded_loop_teardown(self):
        budget = ShutdownBudget(global_timeout_s=0.4, db_reserve_s=0.1, cancel_drain_grace_s=0.04, loop_close_timeout_s=0.08)
        coord = ShutdownCoordinator(budget=budget)
        db_ran = [False]

        async def _stubborn(_cap):
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                await asyncio.sleep(5.0)

        async def _db(_cap):
            db_ran[0] = True

        t0 = time.monotonic()
        rep, loop_close_ms = run_with_bounded_loop_teardown(
            lambda _loop: coord.execute_shutdown([
                ShutdownPhase("stubborn", 0.1, _stubborn),
                ShutdownPhase("phase5_db_close", 0.1, _db, is_db_phase=True),
            ]),
            budget=budget,
        )
        total_ms = (time.monotonic() - t0) * 1000.0
        self.assertTrue(db_ran[0])
        self.assertEqual(rep.phases[0].status, "timeout_still_pending")
        self.assertIn("shutdown:stubborn", rep.pending_tasks)
        self.assertLessEqual(total_ms, 800.0)
        self.assertLessEqual(loop_close_ms, 500.0)

    async def test_t_p121_16_real_discord_two_slow_voice_clients_parallel(self):
        self.assertTrue(_has_real_discord(), "Real discord.py 2.7.1 required")
        from discord.voice_state import ConnectionFlowState, VoiceConnectionState

        cleanup_calls = 0

        class _SlowVC:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.state = VoiceConnectionState.__new__(VoiceConnectionState)
                self.state.timeout = 0.45
                self.state._state = ConnectionFlowState.connected
                self.state._state_event = asyncio.Event()
                self.state._socket_reader = types.SimpleNamespace(pause=lambda: None, stop=lambda: None)
                self.state.voice_client = self
                self.state._connected = asyncio.Event()
                self.state._disconnected = asyncio.Event()
                self.state.socket = None
                self.state.ws = None
                self.state.ip = None
                self.state.port = None
                self.state._voice_disconnect = AsyncMock()
                self.state._inside_runner = lambda: False

            def stop(self) -> None:
                pass

            def cleanup(self) -> None:
                nonlocal cleanup_calls
                cleanup_calls += 1

            async def disconnect(self, *, force: bool = True) -> None:
                # Calls real discord.py 2.7.1 VoiceConnectionState.disconnect()
                await VoiceConnectionState.disconnect(self.state, force=force, cleanup=True, wait=True)

        fake_bot = types.SimpleNamespace(
            voice_clients=[_SlowVC(1), _SlowVC(2)],
            _closing_task=None,
            ws=None,
            http=None,
            close=AsyncMock(),
        )
        t0 = time.monotonic()
        res = await main_mod._close_discord_client_bounded(fake_bot, None, timeout_s=0.35)
        dt_ms = (time.monotonic() - t0) * 1000.0
        self.assertEqual(res["voice_clients_total"], 2)
        self.assertEqual(res["voice_clients_timed_out"], 2)
        self.assertGreaterEqual(cleanup_calls, 2)
        # Parallel + bounded: well below sequential 2 * 0.45 s = 900 ms
        self.assertLess(dt_ms, 550.0)

    async def test_t_p121_17_real_discord_partial_close_closes_ws_and_http(self):
        self.assertTrue(_has_real_discord(), "Real discord.py 2.7.1 required")
        import discord

        client = discord.Client(intents=discord.Intents.default())
        ws_closed = False
        http_closed = False

        async def _slow_conn_close():
            await asyncio.sleep(5.0)

        async def _ws_close(code=1000):
            nonlocal ws_closed
            ws_closed = True

        async def _http_close():
            nonlocal http_closed
            http_closed = True

        client._connection = types.SimpleNamespace(close=_slow_conn_close, voice_clients=[])
        client.ws = types.SimpleNamespace(open=True, close=_ws_close)
        client.http = types.SimpleNamespace(close=_http_close)

        # First close creates _closing_task and gets cancelled mid-flight
        first_task = asyncio.create_task(client.close())
        await asyncio.sleep(0.02)
        first_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first_task
        self.assertTrue(client.is_closed())  # discord.py reports True even though http/ws stayed open!
        self.assertFalse(http_closed)

        # Bounded close must NOT re-raise CancelledError and MUST close ws & http
        res = await main_mod._close_discord_client_bounded(client, None, timeout_s=0.5)
        self.assertTrue(res["bot_close_skipped_cancelled_task"])
        self.assertTrue(ws_closed)
        self.assertTrue(http_closed)
        self.assertTrue(res["bot_ws_closed"])
        self.assertTrue(res["bot_http_closed"])

    async def test_t_p121_18_partial_tortoise_init_cleans_up_connections(self):
        closed_calls = 0

        async def _fake_init(**_kwargs):
            return None

        async def _fake_gen_schemas():
            raise RuntimeError("schema_boom")

        async def _fake_close():
            nonlocal closed_calls
            closed_calls += 1

        with patch.object(db_mod.Tortoise, "init", side_effect=_fake_init), patch.object(
            db_mod.Tortoise, "generate_schemas", side_effect=_fake_gen_schemas
        ), patch.object(db_mod.Tortoise, "close_connections", side_effect=_fake_close):
            with self.assertRaises(RuntimeError):
                await db_mod.init_orm()

        self.assertEqual(closed_calls, 1)
        st = db_mod.get_orm_state()
        self.assertTrue(st.init_started)
        self.assertFalse(st.connections_acquired)
        self.assertFalse(st.schemas_ready)

    async def test_t_p121_19_inflight_flask_request_during_shutdown(self):
        self.assertTrue(_has_real_flask(), "Real Flask/Werkzeug required")
        started_ev = asyncio.Event()
        release_ev = asyncio.Event()

        async def _slow_handler(_uid, _gid, _intent, _ents, _txt, source="http"):
            started_ev.set()
            await release_ev.wait()
            return "ok"

        fake_bot = types.SimpleNamespace(loop=asyncio.get_running_loop())
        fake_mp = types.SimpleNamespace(voice_command_handler=types.SimpleNamespace(handle_voice_command=_slow_handler))
        with patch.object(config, "TRANSCRIPTION_API_TOKEN", "tok-p121-19"):
            ts_mod.start_transcription_server(fake_bot, fake_mp, fake_mp.voice_command_handler, port=0, poll_interval=0.1)
            port = ts_mod.get_server_port()
            self.assertIsNotNone(port)

            def _send(req_id: str):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/transcription",
                    data=json.dumps({
                        "user_id": 123,
                        "guild_id": 456,
                        "transcription": "pausa",
                        "request_id": req_id,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Transcription-Token": "tok-p121-19"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=3.0) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read().decode("utf-8"))

            inflight_task = asyncio.create_task(asyncio.to_thread(_send, "req-inflight-1"))
            await asyncio.wait_for(started_ev.wait(), timeout=2.0)
            self.assertGreaterEqual(ts_mod.get_inflight_count(), 1)

            # Begin shutdown while first request is already in flight
            ts_mod.begin_transcription_shutdown()
            code_new, body_new = await asyncio.to_thread(_send, "req-after-gate")
            self.assertEqual(code_new, 503)
            self.assertEqual(body_new.get("status"), "shutting_down")

            # Release in-flight request and stop server cleanly
            release_ev.set()
            code_in, body_in = await inflight_task
            self.assertEqual(code_in, 200)
            self.assertTrue(body_in.get("accepted"))

            res = await ts_mod.stop_transcription_server_async(drain_timeout=0.3, stop_timeout=1.0)
            self.assertTrue(res["stopped"])
            self.assertEqual(res["inflight_remaining"], 0)

    def test_t_p121_20_signal_during_init_orm_skips_bot_start(self):
        rc, rep, _ms, _err = _run_subprocess_lifecycle("signal_during_init", send_external=True)
        self.assertEqual(rc, 0)
        self.assertFalse(rep["http_started"])
        self.assertFalse(rep["bot_started"])
        self.assertEqual(len(rep["events"]), 6)

    async def test_t_p121_21_raw_signal_handler_lock_free_no_deadlock(self):
        coord = ShutdownCoordinator()
        coord.bind_loop(asyncio.get_running_loop())

        # Hold coordinator._lock explicitly to prove _raw_signal_handler never acquires it
        acquired = coord._lock.acquire(timeout=0.2)
        self.assertTrue(acquired)
        try:
            coord._raw_signal_handler(signal.SIGTERM, None, "SIGTERM")
            coord._raw_signal_handler(signal.SIGINT, None, "SIGINT")
        finally:
            coord._lock.release()

        # Drain loop callbacks queued via call_soon_threadsafe
        await asyncio.sleep(0.02)
        self.assertTrue(coord.shutdown_requested)
        self.assertEqual(coord.report.first_signal, "SIGTERM")
        self.assertEqual(coord.report.signal_count, 2)
        self.assertEqual(coord.report.signal_history, ["SIGTERM", "SIGINT"])

    def test_t_p121_22_independent_timing_telemetry(self):
        rc, rep, process_ms, _err = _run_subprocess_lifecycle("signal_timing_probe", send_external=(os.name != "nt"))
        self.assertEqual(rc, 0)
        self.assertIn("coordinator_elapsed_ms", rep)
        self.assertIn("loop_close_elapsed_ms", rep)
        self.assertGreaterEqual(rep["coordinator_elapsed_ms"], 0.0)
        self.assertGreaterEqual(rep["loop_close_elapsed_ms"], 0.0)
        self.assertGreaterEqual(process_ms, rep["coordinator_elapsed_ms"])
        self.assertLess(process_ms, 5000.0)


if __name__ == "__main__":
    unittest.main()
