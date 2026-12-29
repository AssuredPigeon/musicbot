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
        self.assertEqual(
            rep.details["stt_shutdown"],
            {
                "state": "SHUTDOWN_PENDING",
                "pending_inference": True,
                "native_active": False,
                "model_loaded": False,
            },
        )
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

    async def test_t_p121_23_unified_prefix_and_slash_apagar_no_pm2_or_tortoise(self):
        coord = ShutdownCoordinator()
        bot_client.register_shutdown_coordinator(coord)
        owner_id = (
            config.OWNER_ID[0]
            if isinstance(config.OWNER_ID, (list, tuple, set))
            else next(iter(config.OWNER_ID))
        )

        # 1) /apagar rejects non-owner
        non_owner_inter = types.SimpleNamespace(
            user=types.SimpleNamespace(id=owner_id + 88888),
            response=types.SimpleNamespace(send_message=AsyncMock()),
        )
        # 2) /apagar accepts owner and delegates to coordinator
        owner_inter = types.SimpleNamespace(
            user=types.SimpleNamespace(id=owner_id),
            response=types.SimpleNamespace(send_message=AsyncMock()),
        )
        # 3) !apagar accepts owner and delegates to coordinator
        owner_ctx = types.SimpleNamespace(
            author=types.SimpleNamespace(id=owner_id),
            send=AsyncMock(),
        )

        with patch("modules.bot_client.subprocess.run") as mock_subproc, patch(
            "modules.bot_client.Tortoise.close_connections", new_callable=AsyncMock
        ) as mock_tortoise, patch.object(
            bot_client.bot, "close", new_callable=AsyncMock
        ) as mock_bot_close:
            await bot_client.slash_shutdown.callback(non_owner_inter)
            self.assertFalse(coord.shutdown_requested)
            non_owner_inter.response.send_message.assert_awaited_once()

            await bot_client.slash_shutdown.callback(owner_inter)
            self.assertTrue(coord.shutdown_requested)
            self.assertEqual(coord.report.first_signal, "discord_slash_command")
            self.assertEqual(coord.report.signal_count, 1)

            await bot_client.shutdown.callback(owner_ctx)
            self.assertEqual(coord.report.first_signal, "discord_slash_command")
            self.assertEqual(coord.report.signal_count, 2)

            mock_subproc.assert_not_called()
            mock_tortoise.assert_not_awaited()
            mock_bot_close.assert_not_awaited()

    async def test_t_p121_24_phase0_blocks_slash_voice_and_preadmitted_play(self):
        from modules.voice_commands import VoiceCommandHandler

        fake_mp = bot_client.music_player
        orig_closing = fake_mp._closing
        orig_vsm_closing = fake_mp._vsm._closing
        try:
            bot_client.begin_client_shutdown()
            self.assertTrue(fake_mp._closing)
            self.assertTrue(bot_client.is_client_shutting_down())

            # Global slash interaction_check blocks /play but preserves /stop_listen (P0.17)
            inter_play = types.SimpleNamespace(
                command=types.SimpleNamespace(name="play"),
                user=types.SimpleNamespace(id=1, voice=types.SimpleNamespace(channel=object())),
                guild_id=12345,
                response=types.SimpleNamespace(
                    is_done=lambda: False,
                    send_message=AsyncMock(),
                    defer=AsyncMock(),
                ),
                followup=types.SimpleNamespace(send=AsyncMock()),
            )
            inter_stop_listen = types.SimpleNamespace(
                command=types.SimpleNamespace(name="stop_listen"),
                response=types.SimpleNamespace(is_done=lambda: False, send_message=AsyncMock()),
            )
            self.assertFalse(await bot_client.bot.tree.interaction_check(inter_play))
            inter_play.response.send_message.assert_awaited_once()
            self.assertTrue(await bot_client.bot.tree.interaction_check(inter_stop_listen))

            with patch("modules.music_player.search_youtube", new_callable=AsyncMock) as mock_yt, patch(
                "modules.music_player.get_spotify_token"
            ) as mock_sp_tok, patch(
                "modules.music_player.search_spotify_track"
            ) as mock_sp_search, patch(
                "modules.music_player.add_song_to_history", new_callable=AsyncMock
            ) as mock_hist, patch.object(
                fake_mp, "enqueue_song"
            ) as mock_enqueue:
                # Direct /play while shutting down
                await bot_client.slash_play.callback(inter_play, "never gonna give you up")

                # Pre-admitted /play that passes initial check and pauses in defer()
                bot_client.reset_client_shutdown_state()
                defer_entered = asyncio.Event()

                async def _defer_triggering_shutdown(thinking=True):
                    defer_entered.set()
                    bot_client.begin_client_shutdown()

                inter_preadmitted = types.SimpleNamespace(
                    command=types.SimpleNamespace(name="play"),
                    user=types.SimpleNamespace(id=1, voice=types.SimpleNamespace(channel=object())),
                    guild_id=12345,
                    response=types.SimpleNamespace(
                        is_done=lambda: False,
                        send_message=AsyncMock(),
                        defer=AsyncMock(side_effect=_defer_triggering_shutdown),
                    ),
                    followup=types.SimpleNamespace(send=AsyncMock()),
                )
                await bot_client.slash_play.callback(inter_preadmitted, "never gonna give you up")
                self.assertTrue(defer_entered.is_set())

                # Direct VoiceCommandHandler & MusicPlayer.play_song() & join_voice_channel()
                vch = VoiceCommandHandler(bot_client.bot, fake_mp)
                vch_res = await vch.handle_voice_command(
                    1, 12345, "play_song", [{"type": "song", "value": "test song"}], "pon test song"
                )
                self.assertIn("apagado", vch_res.lower())
                mp_res = await fake_mp.play_song("test song", 1, guild_id=12345, source="written")
                self.assertIn("apagado", mp_res.lower())
                self.assertFalse(await fake_mp.join_voice_channel(object()))

                mock_yt.assert_not_awaited()
                mock_sp_tok.assert_not_called()
                mock_sp_search.assert_not_called()
                mock_hist.assert_not_awaited()
                mock_enqueue.assert_not_called()

            # P0.17 revocation remains callable during shutdown
            had, _gens = fake_mp.mark_stop_listen_request(guild_id=12345, user_id=1)
            self.assertFalse(had)
        finally:
            fake_mp._closing = orig_closing
            fake_mp._vsm._closing = orig_vsm_closing

    async def test_t_p121_25_http_admission_dispatch_race_returns_503_zero_late_exec(self):
        self.assertTrue(_has_real_flask(), "Real Flask/Werkzeug required")
        handler_mock = AsyncMock(return_value="should_never_run")
        fake_bot = types.SimpleNamespace(loop=asyncio.get_running_loop())
        fake_mp = types.SimpleNamespace(
            voice_command_handler=types.SimpleNamespace(handle_voice_command=handler_mock)
        )

        paused_ev = threading.Event()
        release_ev = threading.Event()

        def _barrier_hook():
            paused_ev.set()
            release_ev.wait(timeout=3.0)

        with patch.object(config, "TRANSCRIPTION_API_TOKEN", "tok-p121-25"):
            ts_mod.start_transcription_server(
                fake_bot, fake_mp, fake_mp.voice_command_handler, port=0, poll_interval=0.1
            )
            port = ts_mod.get_server_port()
            self.assertIsNotNone(port)
            ts_mod._before_dispatch_register_hook = _barrier_hook

            def _send():
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/transcription",
                    data=json.dumps({
                        "user_id": 10,
                        "guild_id": 20,
                        "transcription": "pausa",
                        "request_id": "req-race-r3",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Transcription-Token": "tok-p121-25"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=4.0) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read().decode("utf-8"))

            req_task = asyncio.create_task(asyncio.to_thread(_send))
            reached = await asyncio.to_thread(paused_ev.wait, 2.0)
            self.assertTrue(reached, "Request never reached dispatch registration barrier")

            # Initiate shutdown while request is paused between before_request and dispatch registration
            stop_task = asyncio.create_task(
                ts_mod.stop_transcription_server_async(drain_timeout=0.15, stop_timeout=0.5)
            )
            await asyncio.sleep(0.08)
            release_ev.set()

            http_code, http_body = await req_task
            stop_res = await stop_task

            self.assertEqual(http_code, 503)
            self.assertEqual(http_body.get("status"), "shutting_down")
            self.assertEqual(handler_mock.await_count, 0)
            self.assertFalse(stop_res["thread_alive"])
            with ts_mod._ledger_lock:
                self.assertNotIn("req-race-r3", ts_mod._request_ledger)

    async def test_t_p121_26_real_stt_queue_margin_and_shutdown_pending_telemetry(self):
        import numpy as np
        from utils.stt_backends import STTBackendResponse
        from utils.stt_queue import STTQueueManager

        entered_native = threading.Event()
        release_native = threading.Event()
        captured_buf_ref: list = []

        class _BlockedBackend:
            name = "mock_blocked"

            def __init__(self):
                self._loaded = False

            @property
            def is_loaded(self) -> bool:
                return self._loaded

            def load(self) -> float:
                self._loaded = True
                return 0.001

            def transcribe(self, request):
                self._loaded = True
                captured_buf_ref.append(request.audio_input)
                entered_native.set()
                release_native.wait(timeout=4.0)
                return STTBackendResponse(
                    text="hola",
                    language="es",
                    confidence=0.95,
                    model_load_s=0.0,
                    inference_s=0.01,
                )

            def unload(self) -> None:
                self._loaded = False

        backend = _BlockedBackend()
        stt = STTQueueManager(backend=backend)
        loop = asyncio.get_running_loop()
        stt.start(loop)
        audio = np.ones(1600, dtype=np.float32) * 0.5
        tx_task = asyncio.create_task(stt.transcribe(audio))
        try:
            self.assertTrue(await asyncio.to_thread(entered_native.wait, 2.0))
            coord = ShutdownCoordinator(budget=ShutdownBudget(global_timeout_s=2.0, db_reserve_s=0.3))
            phases = main_mod.build_shutdown_phases(
                coordinator=coord,
                bot_ref=types.SimpleNamespace(voice_clients=[], _closing_task=None, ws=None, http=None, close=AsyncMock()),
                music_player_ref=types.SimpleNamespace(cleanup=AsyncMock()),
                stt_queue_ref=stt,
                vsm_ref=types.SimpleNamespace(begin_closing=lambda: None, aclose=AsyncMock()),
                close_translator_fn=AsyncMock(),
                stop_http_fn=AsyncMock(return_value={"stopped": True}),
                begin_http_shutdown_fn=lambda: None,
                begin_client_shutdown_fn=lambda: None,
                stop_background_fn=AsyncMock(return_value={"ok": True}),
                close_db_fn=AsyncMock(return_value=True),
            )
            # Shrink only Phase 3 cap to 0.60s -> inner_timeout=0.48s (margin=0.12s, safe vs 15.6ms Windows tick)
            p3_orig = phases[3]
            phases[3] = ShutdownPhase(p3_orig.name, 0.60, p3_orig.handler)

            rep = await coord.execute_shutdown(phases)
            self.assertEqual(rep.phases[3].status, "ok")
            stt_detail = rep.details["stt_shutdown"]
            self.assertEqual(stt_detail["state"], "SHUTDOWN_PENDING")
            self.assertTrue(stt_detail["pending_inference"])
            self.assertTrue(stt_detail["native_active"])
            self.assertTrue(stt_detail["model_loaded"])
            # Buffer MUST still be intact while native thread is blocked
            self.assertEqual(len(captured_buf_ref), 1)
            self.assertGreater(float(np.abs(captured_buf_ref[0]).sum()), 0.0)
        finally:
            release_native.set()

        # After releasing native work, queue finalizes cleanly to STOPPED and wipes buffer (0x00)
        await asyncio.wait({tx_task}, timeout=2.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and stt._state != "STOPPED":
            await asyncio.sleep(0.02)
        self.assertEqual(stt._state, "STOPPED")
        self.assertFalse(backend.is_loaded)
        self.assertEqual(float(np.abs(captured_buf_ref[0]).sum()), 0.0)

    async def test_t_p121_27_werkzeug_port_conflict_systemexit_and_late_startup(self):
        self.assertTrue(_has_real_flask(), "Real Flask/Werkzeug required")
        fake_bot = types.SimpleNamespace(loop=asyncio.get_running_loop())
        fake_mp = types.SimpleNamespace(voice_command_handler=object())

        # Case A: Real occupied loopback port raises RuntimeError and fails run_bot_lifecycle() with exit_code=1
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        occupied_port = sock.getsockname()[1]
        try:
            with self.assertRaises(RuntimeError):
                ts_mod.start_transcription_server(
                    fake_bot, fake_mp, fake_mp.voice_command_handler, port=occupied_port, wait_ready_timeout=1.0
                )
            self.assertIsNone(ts_mod.get_server_port())

            coord = ShutdownCoordinator(budget=ShutdownBudget(global_timeout_s=2.0, db_reserve_s=0.3))
            rep = await main_mod.run_bot_lifecycle(
                coordinator=coord,
                init_orm_fn=AsyncMock(),
                start_http_fn=lambda: ts_mod.start_transcription_server(
                    fake_bot, fake_mp, fake_mp.voice_command_handler, port=occupied_port, wait_ready_timeout=1.0
                ),
                start_bot_fn=AsyncMock(),
                phases=[ShutdownPhase("phase5_db_close", 0.2, AsyncMock(), is_db_phase=True)],
                install_signals=False,
            )
            self.assertEqual(rep.exit_code, 1)
            self.assertEqual(rep.fatal_error, "RuntimeError")
        finally:
            sock.close()

        # Case B: Werkzeug raises SystemExit -> propagated immediately as RuntimeError
        with patch.object(ts_mod, "make_server", side_effect=SystemExit(1)):
            with self.assertRaises(RuntimeError) as ctx_sys:
                ts_mod.start_transcription_server(
                    fake_bot, fake_mp, fake_mp.voice_command_handler, port=0, wait_ready_timeout=1.0
                )
            self.assertIn("SystemExit", str(ctx_sys.exception))
            self.assertIsNone(ts_mod.get_server_port())

        # Case C: Delayed startup exceeding wait_ready_timeout -> aborts and prevents late serve_forever()
        ts_mod.reset_shutdown_state()
        entered_make = threading.Event()
        release_make = threading.Event()
        serve_called = threading.Event()
        close_called = threading.Event()

        class _LateServer:
            server_port = 55555

            def serve_forever(self, poll_interval=0.1):
                serve_called.set()

            def shutdown(self):
                pass

            def server_close(self):
                close_called.set()

        def _slow_make_server(*_args, **_kwargs):
            entered_make.set()
            release_make.wait(timeout=2.0)
            return _LateServer()

        with patch.object(ts_mod, "make_server", side_effect=_slow_make_server):
            with self.assertRaises(RuntimeError) as ctx_to:
                ts_mod.start_transcription_server(
                    fake_bot, fake_mp, fake_mp.voice_command_handler, port=0, wait_ready_timeout=0.08
                )
            self.assertEqual(str(ctx_to.exception), "transcription_server_start_timeout")
            self.assertTrue(entered_make.is_set())
            release_make.set()
            self.assertTrue(await asyncio.to_thread(close_called.wait, 1.5))
            self.assertFalse(serve_called.is_set())
            self.assertIsNone(ts_mod.get_server_port())

    def test_t_p121_28_lifecycle_critical_errors_sanitize_logs_traceback_stdout_stderr(self):
        canary = "CANARY_LIFECYCLE_R6_999"
        script = r"""
import asyncio, json, logging, sys
sys.path.insert(0, sys.argv[1])
import tests.test_block_0a_regression  # noqa: F401
import main as main_mod
from utils.shutdown_coordinator import ShutdownBudget, ShutdownCoordinator, ShutdownPhase, run_with_bounded_loop_teardown

canary = sys.argv[2]
mode = sys.argv[3]

async def _init_orm():
    if mode == "init_orm":
        raise RuntimeError(canary)

def _start_http():
    if mode == "start_http":
        raise RuntimeError(canary)

async def _start_bot():
    if mode == "bot_start":
        raise RuntimeError(canary)

coord = ShutdownCoordinator(budget=ShutdownBudget(global_timeout_s=1.0, db_reserve_s=0.2))
rep, _ms = run_with_bounded_loop_teardown(
    lambda _loop: main_mod.run_bot_lifecycle(
        coordinator=coord,
        init_orm_fn=_init_orm,
        start_http_fn=_start_http,
        start_bot_fn=_start_bot,
        phases=[ShutdownPhase("phase5_db_close", 0.2, lambda _c: asyncio.sleep(0), is_db_phase=True)],
        install_signals=False,
    ),
    budget=coord.budget,
)
print("REPORT:" + json.dumps(rep.to_dict()), flush=True)
sys.exit(rep.exit_code)
"""
        for mode in ("init_orm", "start_http", "bot_start"):
            proc = subprocess.Popen(
                [sys.executable, "-c", script, str(ROOT_DIR), canary, mode],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            out, err = proc.communicate(timeout=10.0)
            self.assertEqual(proc.returncode, 1, msg=f"mode={mode} out={out!r} err={err!r}")
            self.assertNotIn(canary, out, msg=f"Canary leaked to stdout in mode={mode}")
            self.assertNotIn(canary, err, msg=f"Canary leaked to stderr in mode={mode}")
            self.assertNotIn("Traceback", err, msg=f"Traceback leaked to stderr in mode={mode}")
            rep_lines = [ln for ln in out.splitlines() if ln.startswith("REPORT:")]
            self.assertEqual(len(rep_lines), 1)
            rep = json.loads(rep_lines[0][7:])
            self.assertEqual(rep["exit_code"], 1)
            self.assertEqual(rep["fatal_error"], "RuntimeError")
            self.assertNotIn(canary, json.dumps(rep))

    async def test_t_p121_29_play_song_shutdown_during_add_song_to_history(self):
        from modules.music_player import MusicPlayer

        gid = 92101
        fake_vc = types.SimpleNamespace(
            is_connected=lambda: True,
            is_playing=lambda: False,
            is_paused=lambda: False,
            play=MagicMock(),
            stop=MagicMock(),
        )
        fake_guild = types.SimpleNamespace(id=gid, get_member=lambda _u: types.SimpleNamespace(voice=types.SimpleNamespace(channel=types.SimpleNamespace(guild=None))))
        fake_bot = types.SimpleNamespace(get_guild=lambda g: fake_guild if g == gid else None, guilds=[fake_guild])
        mp = MusicPlayer(fake_bot)
        mp.voice_clients[gid] = fake_vc

        hist_entered = asyncio.Event()
        hist_release = asyncio.Event()

        async def _paused_history(_uid, _sid, _title, _artist):
            hist_entered.set()
            await hist_release.wait()

        ydl_calls: list = []

        class _FakeYDL:
            def __init__(self, _opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def extract_info(self, url, download=False):
                ydl_calls.append((url, download))
                return {"url": "http://invalid", "ext": "mp3"}

        search_hit = {"id": "vid_r21", "title": "Track R21", "artist": "Artist", "url": "https://example.invalid/r21"}
        with patch("modules.music_player.search_youtube", new=AsyncMock(return_value=search_hit)), patch(
            "modules.music_player.add_song_to_history", side_effect=_paused_history
        ), patch("modules.music_player.yt_dlp.YoutubeDL", _FakeYDL):
            play_task = asyncio.create_task(mp.play_song("track r21", 1, guild_id=gid, source="written"))
            await asyncio.wait_for(hist_entered.wait(), timeout=2.0)

            mp.begin_closing()
            hist_release.set()
            reply = await asyncio.wait_for(play_task, timeout=2.0)
            await asyncio.sleep(0.05)

        self.assertIn("apagado", reply.lower())
        self.assertNotIn("Reproduciendo", reply)
        self.assertNotIn("Añadido a la cola", reply)
        self.assertEqual(mp.queues.get(gid, []), [])
        self.assertNotIn(gid, mp._play_next_tasks)
        self.assertEqual(ydl_calls, [])
        fake_vc.play.assert_not_called()

    async def test_t_p121_30_shutdown_between_launch_play_next_and_execution(self):
        from modules.music_player import MusicPlayer

        gid = 92102
        fake_vc = types.SimpleNamespace(
            is_connected=lambda: True,
            is_playing=lambda: False,
            is_paused=lambda: False,
            play=MagicMock(),
            stop=MagicMock(),
        )
        mp = MusicPlayer(types.SimpleNamespace(get_guild=lambda _g: None, guilds=[]))
        mp.voice_clients[gid] = fake_vc

        ydl_calls: list = []

        class _FakeYDL:
            def __init__(self, _opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def extract_info(self, url, download=False):
                ydl_calls.append((url, download))
                return {"url": "http://invalid", "ext": "mp3"}

        song = {"id": "s1", "song_id": "s1", "title": "Queued", "artist": "Art", "url": "https://example.invalid/s1"}
        with patch("modules.music_player.yt_dlp.YoutubeDL", _FakeYDL):
            started = mp.enqueue_song(gid, song)
            self.assertTrue(started)
            task = mp._play_next_tasks[gid]
            # Trigger closing BEFORE yielding to the event loop
            mp.begin_closing()
            await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(ydl_calls, [])
        fake_vc.play.assert_not_called()
        self.assertFalse(mp._transition_active.get(gid, False))
        # Song was not popped/started
        self.assertEqual(len(mp.queues.get(gid, [])), 1)

        # enqueue_song() while closing must return False without modifying queues
        self.assertFalse(mp.enqueue_song(gid, {"song_id": "s2", "title": "Blocked", "artist": "A", "url": "u"}))
        self.assertEqual(len(mp.queues.get(gid, [])), 1)

    async def test_t_p121_31_recommendations_shutdown_during_get_user_history(self):
        from modules.music_player import MusicPlayer

        mp = MusicPlayer(types.SimpleNamespace(get_guild=lambda _g: None, guilds=[]))
        hist_entered = asyncio.Event()
        hist_release = asyncio.Event()
        sample_history = [
            {"song_id": "h1", "title": "T1", "artist": "A1"},
            {"song_id": "h2", "title": "T2", "artist": "A2"},
            {"song_id": "h3", "title": "T3", "artist": "A3"},
        ]

        async def _paused_history(_uid):
            hist_entered.set()
            await hist_release.wait()
            return sample_history

        with patch("modules.music_player.get_user_history", side_effect=_paused_history), patch(
            "modules.recommendation.search_youtube", new_callable=AsyncMock
        ) as mock_search:
            rec_task = asyncio.create_task(mp.get_recommendations(42))
            await asyncio.wait_for(hist_entered.wait(), timeout=2.0)
            mp.begin_closing()
            hist_release.set()
            reply = await asyncio.wait_for(rec_task, timeout=2.0)

        self.assertIn("apagado", reply.lower())
        mock_search.assert_not_awaited()

    async def test_t_p121_32_recommendations_shutdown_during_first_search(self):
        from modules.music_player import MusicPlayer

        mp = MusicPlayer(types.SimpleNamespace(get_guild=lambda _g: None, guilds=[]))
        sample_history = [
            {"song_id": "h1", "title": "T1", "artist": "A1"},
            {"song_id": "h2", "title": "T2", "artist": "A2"},
            {"song_id": "h3", "title": "T3", "artist": "A3"},
        ]
        first_entered = asyncio.Event()
        first_release = asyncio.Event()

        async def _first_search(_q, **_kwargs):
            first_entered.set()
            await first_release.wait()
            return {"id": "new1", "title": "New 1", "artist": "A1", "url": "https://example.invalid/n1"}

        with patch("modules.music_player.get_user_history", new=AsyncMock(return_value=sample_history)), patch(
            "modules.recommendation.search_youtube", new=AsyncMock(side_effect=_first_search)
        ) as mock_search:
            rec_task = asyncio.create_task(mp.get_recommendations(42, num_recommendations=3))
            await asyncio.wait_for(first_entered.wait(), timeout=2.0)
            mp.begin_closing()
            first_release.set()
            reply = await asyncio.wait_for(rec_task, timeout=2.0)

        self.assertIn("apagado", reply.lower())
        self.assertEqual(mock_search.await_count, 1)

    async def test_t_p121_33_recommendation_fallback_bounded_none_dups_errors(self):
        from modules.recommendation import RecommendationSystem

        rec_sys = RecommendationSystem()
        history = [{"song_id": "h1", "title": "T1", "artist": "A1"}]

        # (a) Permanently returns None
        with patch("modules.recommendation.search_youtube", new=AsyncMock(return_value=None)) as m_none:
            res_none = await rec_sys.get_user_recommendations(1, history, num_recommendations=3, max_general_attempts=5)
        self.assertEqual(res_none, [])
        self.assertEqual(m_none.await_count, 1 + 5)

        # (b) Permanently returns duplicate / already-listened ID
        dup_item = {"id": "h1", "title": "Dup", "artist": "A1", "url": "https://example.invalid/dup"}
        with patch("modules.recommendation.search_youtube", new=AsyncMock(return_value=dup_item)) as m_dup:
            res_dup = await rec_sys.get_user_recommendations(1, history, num_recommendations=3, max_general_attempts=4)
        self.assertEqual(res_dup, [])
        self.assertEqual(m_dup.await_count, 1 + 4)

        # (c) 1 valid hit followed by permanent RuntimeError (old while loop looped forever here!)
        calls = {"n": 0}

        async def _one_then_error(_q, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"id": "ok1", "title": "OK 1", "artist": "A1", "url": "https://example.invalid/ok1"}
            raise RuntimeError("transient_provider_error")

        with patch("modules.recommendation.search_youtube", new=AsyncMock(side_effect=_one_then_error)):
            res_err = await rec_sys.get_user_recommendations(1, history, num_recommendations=3, max_general_attempts=4)
        self.assertEqual(len(res_err), 1)
        self.assertEqual(res_err[0]["id"], "ok1")
        self.assertEqual(calls["n"], 1 + 4)

    async def test_t_p121_34_active_bot_play_and_recommendations_normal_operation(self):
        from modules.music_player import MusicPlayer

        gid = 92104
        fake_vc = types.SimpleNamespace(
            is_connected=lambda: True,
            is_playing=lambda: False,
            is_paused=lambda: False,
            play=MagicMock(),
            stop=MagicMock(),
        )
        fake_guild = types.SimpleNamespace(
            id=gid,
            get_member=lambda _u: types.SimpleNamespace(voice=types.SimpleNamespace(channel=types.SimpleNamespace(guild=None))),
        )
        fake_bot = types.SimpleNamespace(get_guild=lambda g: fake_guild if g == gid else None, guilds=[fake_guild])
        mp = MusicPlayer(fake_bot)
        mp.voice_clients[gid] = fake_vc

        hit = {"id": "norm1", "title": "Normal Song", "artist": "Normal Artist", "url": "https://example.invalid/norm1"}
        with patch("modules.music_player.search_youtube", new=AsyncMock(return_value=hit)), patch(
            "modules.music_player.add_song_to_history", new=AsyncMock()
        ), patch.object(mp, "_launch_play_next", return_value=None) as mock_launch:
            play_reply = await mp.play_song("normal song", 1, guild_id=gid, source="written")
        self.assertIn("Reproduciendo", play_reply)
        self.assertEqual(mock_launch.call_count, 1)
        self.assertEqual(len(mp.queues[gid]), 1)

        # Normal recommendations return unique non-listened items
        sample_history = [
            {"song_id": "h1", "title": "T1", "artist": "A1"},
            {"song_id": "h2", "title": "T2", "artist": "A2"},
            {"song_id": "h3", "title": "T3", "artist": "A3"},
        ]
        seq = iter([
            {"id": "rec1", "title": "Rec 1", "artist": "A1", "url": "https://example.invalid/r1"},
            {"id": "rec1", "title": "Rec 1 Dup", "artist": "A1", "url": "https://example.invalid/r1"},
            {"id": "rec2", "title": "Rec 2", "artist": "A2", "url": "https://example.invalid/r2"},
            {"id": "rec3", "title": "Rec 3", "artist": "A3", "url": "https://example.invalid/r3"},
        ])

        async def _rec_search(_q, **_kwargs):
            return next(seq)

        with patch("modules.music_player.get_user_history", new=AsyncMock(return_value=sample_history)), patch(
            "modules.recommendation.search_youtube", new=AsyncMock(side_effect=_rec_search)
        ):
            rec_reply = await mp.get_recommendations(1, num_recommendations=3)

        self.assertIn("Rec 1", rec_reply)
        self.assertIn("Rec 2", rec_reply)
        self.assertIn("Rec 3", rec_reply)
        self.assertNotIn("Dup", rec_reply)

    async def test_t_p121_35_queued_executor_searches_aborted_before_extract_info(self):
        from concurrent.futures import ThreadPoolExecutor
        from modules.music_player import MusicPlayer

        loop = asyncio.get_running_loop()
        orig_executor = loop._default_executor
        sample_history = [
            {"song_id": "h1", "title": "T1", "artist": "A1"},
            {"song_id": "h2", "title": "T2", "artist": "A2"},
            {"song_id": "h3", "title": "T3", "artist": "A3"},
        ]

        # 5/5 for /play and 5/5 for /recommend with a single occupied executor worker
        for kind in ("play", "recommend"):
            for i in range(5):
                pool = ThreadPoolExecutor(max_workers=1)
                loop.set_default_executor(pool)
                blocker_started = threading.Event()
                blocker_release = threading.Event()
                extract_calls: list[str] = []

                def _blocker():
                    blocker_started.set()
                    blocker_release.wait(timeout=3.0)

                class _FakeYDL:
                    def __init__(self, _opts):
                        pass

                    def __enter__(self):
                        return self

                    def __exit__(self, *_a):
                        return False

                    def extract_info(self, target, download=False):
                        extract_calls.append(str(target))
                        return {"entries": [{"id": "yt1", "title": "Song - Artist"}]}

                gid = 92300 + i
                fake_vc = types.SimpleNamespace(
                    is_connected=lambda: True,
                    is_playing=lambda: False,
                    is_paused=lambda: False,
                    play=MagicMock(),
                    stop=MagicMock(),
                )
                fake_guild = types.SimpleNamespace(id=gid, get_member=lambda _u: None)
                mp = MusicPlayer(
                    types.SimpleNamespace(get_guild=lambda g, _fg=fake_guild: _fg if g == gid else None, guilds=[fake_guild])
                )
                mp.voice_clients[gid] = fake_vc

                try:
                    blocker_fut = loop.run_in_executor(pool, _blocker)
                    # Do NOT use asyncio.to_thread() here: loop's default executor is this 1-worker pool.
                    self.assertTrue(blocker_started.wait(timeout=2.0))

                    with patch("utils.youtube_utils.yt_dlp.YoutubeDL", _FakeYDL), patch(
                        "modules.music_player.get_user_history", new=AsyncMock(return_value=sample_history)
                    ):
                        if kind == "play":
                            op_task = asyncio.create_task(
                                mp.play_song(f"queued query {i}", 1, guild_id=gid, source="written")
                            )
                        else:
                            op_task = asyncio.create_task(mp.get_recommendations(1, num_recommendations=3))

                        # Yield so search_youtube submits its worker behind _blocker
                        await asyncio.sleep(0.03)
                        self.assertEqual(extract_calls, [], msg=f"{kind}[{i}] started before blocker released")

                        # Trigger shutdown BEFORE releasing the sole worker thread
                        mp.begin_closing()
                        blocker_release.set()
                        await asyncio.wait_for(blocker_fut, timeout=2.0)
                        reply = await asyncio.wait_for(op_task, timeout=2.0)

                    self.assertEqual(
                        extract_calls,
                        [],
                        msg=f"{kind}[{i}] invoked extract_info after begin_closing()",
                    )
                    self.assertIn("apagado", reply.lower())
                finally:
                    blocker_release.set()
                    if orig_executor is not None:
                        loop.set_default_executor(orig_executor)
                    else:
                        loop._default_executor = None
                    pool.shutdown(wait=True)

    async def test_t_p121_36_single_worker_executor_positive_control_active_bot(self):
        from concurrent.futures import ThreadPoolExecutor
        from modules.music_player import MusicPlayer

        loop = asyncio.get_running_loop()
        orig_executor = loop._default_executor
        pool = ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(pool)
        extract_calls: list[str] = []

        class _FakeYDL:
            def __init__(self, _opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def extract_info(self, target, download=False):
                extract_calls.append(str(target))
                idx = len(extract_calls)
                return {"entries": [{"id": f"active_{idx}", "title": f"Track {idx} - Artist {idx}"}]}

        gid = 92360
        fake_vc = types.SimpleNamespace(
            is_connected=lambda: True,
            is_playing=lambda: False,
            is_paused=lambda: False,
            play=MagicMock(),
            stop=MagicMock(),
        )
        fake_guild = types.SimpleNamespace(id=gid, get_member=lambda _u: None)
        mp = MusicPlayer(types.SimpleNamespace(get_guild=lambda g: fake_guild if g == gid else None, guilds=[fake_guild]))
        mp.voice_clients[gid] = fake_vc
        sample_history = [
            {"song_id": "h1", "title": "T1", "artist": "A1"},
            {"song_id": "h2", "title": "T2", "artist": "A2"},
            {"song_id": "h3", "title": "T3", "artist": "A3"},
        ]

        try:
            with patch("utils.youtube_utils.yt_dlp.YoutubeDL", _FakeYDL), patch(
                "modules.music_player.add_song_to_history", new=AsyncMock()
            ), patch(
                "modules.music_player.get_user_history", new=AsyncMock(return_value=sample_history)
            ), patch.object(mp, "_launch_play_next", return_value=None):
                play_reply = await mp.play_song("active track", 1, guild_id=gid, source="written")
                rec_reply = await mp.get_recommendations(1, num_recommendations=2)

            self.assertIn("Reproduciendo", play_reply)
            self.assertIn("Track 2", rec_reply)
            self.assertGreaterEqual(len(extract_calls), 3)
        finally:
            if orig_executor is not None:
                loop.set_default_executor(orig_executor)
            else:
                loop._default_executor = None
            pool.shutdown(wait=True)

    async def test_t_p121_37_shutdown_during_running_native_extract_info_no_followup(self):
        from modules.music_player import MusicPlayer

        sample_history = [
            {"song_id": "h1", "title": "T1", "artist": "A1"},
            {"song_id": "h2", "title": "T2", "artist": "A2"},
            {"song_id": "h3", "title": "T3", "artist": "A3"},
        ]

        for kind in ("play", "recommend"):
            entered_extract = threading.Event()
            release_extract = threading.Event()
            extract_calls: list[str] = []

            class _SlowYDL:
                def __init__(self, _opts):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def extract_info(self, target, download=False):
                    extract_calls.append(str(target))
                    entered_extract.set()
                    release_extract.wait(timeout=3.0)
                    # Return empty for play so Spotify fallback would trigger if closing weren't checked
                    if kind == "play":
                        return {"entries": []}
                    return {"entries": [{"id": "n1", "title": "New 1 - A1"}]}

            gid = 92370 if kind == "play" else 92371
            fake_vc = types.SimpleNamespace(
                is_connected=lambda: True,
                is_playing=lambda: False,
                is_paused=lambda: False,
                play=MagicMock(),
                stop=MagicMock(),
            )
            fake_guild = types.SimpleNamespace(id=gid, get_member=lambda _u: None)
            mp = MusicPlayer(types.SimpleNamespace(get_guild=lambda g, _fg=fake_guild: _fg if g == gid else None, guilds=[fake_guild]))
            mp.voice_clients[gid] = fake_vc

            with patch("utils.youtube_utils.yt_dlp.YoutubeDL", _SlowYDL), patch(
                "modules.music_player.get_spotify_token"
            ) as mock_sp_tok, patch(
                "modules.music_player.search_spotify_track"
            ) as mock_sp_search, patch(
                "modules.music_player.get_user_history", new=AsyncMock(return_value=sample_history)
            ), patch("modules.music_player.add_song_to_history", new=AsyncMock()) as mock_hist:
                if kind == "play":
                    op_task = asyncio.create_task(mp.play_song("native running", 1, guild_id=gid, source="written"))
                else:
                    op_task = asyncio.create_task(mp.get_recommendations(1, num_recommendations=3))

                self.assertTrue(await asyncio.to_thread(entered_extract.wait, 2.0))
                mp.begin_closing()
                release_extract.set()
                reply = await asyncio.wait_for(op_task, timeout=2.0)

            self.assertEqual(len(extract_calls), 1, msg=f"{kind} issued extra extract_info calls")
            self.assertIn("apagado", reply.lower())
            mock_sp_tok.assert_not_called()
            mock_sp_search.assert_not_called()
            mock_hist.assert_not_awaited()
            self.assertEqual(mp.queues.get(gid, []), [])
            fake_vc.play.assert_not_called()


if __name__ == "__main__":
    unittest.main()
