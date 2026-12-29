"""Real Tortoise ORM 1.2.0 ContextVar lifecycle regressions for P1.25 (T-P125-01..10).

Verifies that:
  - main.run_bot_lifecycle() activates an explicit synchronous TortoiseContext
    in the owner task before creating startup:init_orm / lifecycle:bot_start tasks.
  - Real AutoMessage and KeywordTrigger queries succeed from bot_task and nested tasks.
  - Real OS signals (SIGINT / SIGTERM) terminate child processes physically without
    hanging on SQLite worker threads (_connection_worker_thread) or open FDs.
  - Partial init / generate_schemas failure / idempotent close / zero false positives.
  - AutoMessageSystem.load_auto_messages() fetch-before-mutate atomicity, sanitized
    error re-raise, and bot_client.on_ready() idempotent recovery without duplicates.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import tests.test_block_0a_regression as base_reg

from data import database as db_mod
from data.models import AutoMessage, KeywordTrigger
import main as main_mod
from modules import bot_client
from modules.auto_messages import AutoMessageSystem
from utils.shutdown_coordinator import ShutdownBudget, ShutdownCoordinator

ROOT_DIR = Path(__file__).resolve().parent.parent

TORTOISE_MODELS = {
    "models": [
        "data.models",
        "modules.welcome_system",
        "modules.auto_messages",
        "modules.ticket_models",
        "modules.ticket_settings",
    ]
}


def _require_real_tortoise() -> bool:
    return os.environ.get("MUSICBOT_REQUIRE_REAL_TORTOISE") == "1"


def _has_real_tortoise_and_aiosqlite() -> bool:
    if "tortoise" not in base_reg.REAL_MODULES or "aiosqlite" not in base_reg.REAL_MODULES:
        return False
    try:
        import aiosqlite
        import tortoise
        from tortoise.context import TortoiseContext  # noqa: F401
    except Exception:
        return False
    t_path = inspect.getfile(tortoise).replace("\\", "/")
    a_path = inspect.getfile(aiosqlite).replace("\\", "/")
    return "site-packages" in t_path and "site-packages" in a_path


def _sqlite_worker_threads() -> list[str]:
    return [
        t.name
        for t in threading.enumerate()
        if t.is_alive() and "_connection_worker_thread" in t.name
    ]


def _open_sqlite_fds(db_prefix: str) -> list[str]:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return []
    hits: list[str] = []
    for entry in fd_dir.iterdir():
        try:
            target = os.readlink(entry)
        except OSError:
            continue
        if db_prefix in target:
            hits.append(target)
    return hits


def _quick_check(db_path: Path) -> str:
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        rows = conn.execute("PRAGMA quick_check;").fetchall()
        return str(rows[0][0]) if rows else ""
    finally:
        conn.close()


def _sqlite_url(db_path: Path) -> str:
    return f"sqlite://{db_path.resolve().as_posix()}"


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


def _run_real_tortoise_subprocess(sig_mode: str, db_path: Path) -> tuple[int, dict, float, str]:
    script = r"""
import asyncio, json, os, signal, sys, threading, time
from pathlib import Path
from unittest.mock import patch

repo_root = sys.argv[1]
sig_mode = sys.argv[2]
db_path = Path(sys.argv[3]).resolve()
db_url = f"sqlite://{db_path.as_posix()}"
sys.path.insert(0, repo_root)

import tests.test_block_0a_regression as base_reg
assert "tortoise" in base_reg.REAL_MODULES, "Real tortoise required"
assert "aiosqlite" in base_reg.REAL_MODULES, "Real aiosqlite required"

from data import database as db_mod
from data.models import AutoMessage, KeywordTrigger
import main as main_mod
from modules.auto_messages import AutoMessageSystem
from utils.shutdown_coordinator import ShutdownBudget, ShutdownCoordinator, run_with_bounded_loop_teardown

query_ok = [False]
bot_ready = False

async def _init_real_orm():
    return await db_mod.init_orm(db_url=db_url)

async def _bot_work():
    await AutoMessage.create(
        guild_id=101, channel_id=202, message="hola", interval_seconds=3600, is_active=True
    )
    await KeywordTrigger.create(
        guild_id=101, keywords="ping", response="pong", is_active=True
    )
    class _FakeBot:
        def get_channel(self, _cid):
            return None
    ams = AutoMessageSystem(_FakeBot())
    loaded = await ams.load_auto_messages()
    assert loaded is True
    assert 101 in ams.keyword_triggers and len(ams.keyword_triggers[101]) == 1
    assert 202 in ams.timed_tasks
    await ams.stop_all(timeout=0.5)
    query_ok[0] = True
    print("TORTOISE_READY", flush=True)
    if sig_mode == "sigint_internal":
        asyncio.get_running_loop().call_later(0.05, signal.raise_signal, signal.SIGINT)
    elif sig_mode == "sigterm_internal":
        asyncio.get_running_loop().call_later(0.05, signal.raise_signal, signal.SIGTERM)
    await asyncio.Event().wait()

budget = ShutdownBudget(global_timeout_s=5.0, db_reserve_s=1.0, cancel_drain_grace_s=0.2, loop_close_timeout_s=0.5)
coord = ShutdownCoordinator(budget=budget)
force_fallback = sig_mode in ("sigterm_internal", "sigbreak_external")

async def _run():
    with patch.object(main_mod, "start_transcription_server", lambda *_a, **_kw: None):
        return await main_mod.run_bot_lifecycle(
            coordinator=coord,
            budget=budget,
            init_orm_fn=_init_real_orm,
            start_http_fn=lambda: None,
            start_bot_fn=_bot_work,
            install_signals=True,
            force_signal_fallback=force_fallback,
        )

report, loop_close_ms = run_with_bounded_loop_teardown(lambda _loop: _run(), budget=budget)
worker_threads = [t.name for t in threading.enumerate() if t.is_alive() and "_connection_worker_thread" in t.name]
alive_threads = [t.name for t in threading.enumerate() if t.is_alive()]
print("RESULT_JSON=" + json.dumps({
    "exit_code": report.exit_code,
    "first_signal": report.first_signal,
    "db_closed": report.details.get("db_closed"),
    "query_ok": query_ok[0],
    "worker_threads": worker_threads,
    "alive_threads": alive_threads,
    "loop_close_ms": loop_close_ms,
}), flush=True)
sys.exit(report.exit_code)
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT_DIR), MUSICBOT_REQUIRE_REAL_TORTOISE="1")
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", script, str(ROOT_DIR), sig_mode, str(db_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        creationflags=creationflags,
    )
    t0 = time.monotonic()
    try:
        _read_until_line(proc, "TORTOISE_READY", timeout=10.0)
        if sig_mode == "sigint_external":
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
        elif sig_mode == "sigterm_external":
            proc.send_signal(signal.SIGTERM)
        elif sig_mode == "sigbreak_external":
            proc.send_signal(signal.SIGBREAK)

        rc = proc.wait(timeout=8.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        out = proc.stdout.read() if proc.stdout else ""
        err = proc.stderr.read() if proc.stderr else ""
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate(timeout=3.0)
        raise AssertionError(
            f"Subprocess hung past 8s in mode={sig_mode} (stdout={out!r}, stderr={err!r})"
        )

    payload_line = next((l for l in out.splitlines() if l.startswith("RESULT_JSON=")), None)
    if payload_line is None:
        raise AssertionError(f"Missing RESULT_JSON in mode={sig_mode} (rc={rc}, out={out!r}, err={err!r})")
    return rc, json.loads(payload_line[len("RESULT_JSON="):]), elapsed_ms, err


class TestP125TortoiseContextLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        db_mod.reset_orm_state()
        bot_client.reset_client_shutdown_state()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="sewy_p125_")
        self.db_path = Path(self._tmpdir.name) / "p125_test.sqlite3"
        self.db_url = _sqlite_url(self.db_path)

    def tearDown(self) -> None:
        db_mod.reset_orm_state()
        bot_client.reset_client_shutdown_state()
        self._tmpdir.cleanup()

    def _require_tortoise_or_skip(self) -> None:
        if _require_real_tortoise():
            self.assertTrue(
                _has_real_tortoise_and_aiosqlite(),
                "MUSICBOT_REQUIRE_REAL_TORTOISE=1 requires real tortoise-orm and aiosqlite from site-packages",
            )
            return
        if not _has_real_tortoise_and_aiosqlite():
            self.skipTest("real tortoise-orm/aiosqlite not installed in this local interpreter")

    async def test_t_p125_01_lifecycle_shares_context_across_tasks_and_closes_cleanly(self):
        self._require_tortoise_or_skip()
        from tortoise.context import get_current_context

        observed: dict[str, object] = {}

        async def _init_real():
            ret = await db_mod.init_orm(db_url=self.db_url, modules=TORTOISE_MODELS)
            observed["init_ctx"] = get_current_context()
            observed["init_ret"] = ret
            return ret

        async def _bot_start():
            observed["bot_ctx"] = get_current_context()
            await AutoMessage.create(
                guild_id=1, channel_id=10, message="msg1", interval_seconds=120, is_active=True
            )
            await KeywordTrigger.create(
                guild_id=1, keywords="hola", response="mundo", is_active=True
            )

            async def _nested_query():
                observed["nested_ctx"] = get_current_context()
                msgs = await AutoMessage.get_all_active()
                trigs = await KeywordTrigger.get_all_active()
                return len(msgs), len(trigs)

            counts = await asyncio.create_task(_nested_query(), name="nested:orm_query")
            observed["nested_counts"] = counts

            fake_bot = types.SimpleNamespace(get_channel=lambda _cid: None)
            ams = AutoMessageSystem(fake_bot)
            loaded = await ams.load_auto_messages()
            observed["ams_loaded"] = loaded
            observed["ams_triggers"] = len(ams.keyword_triggers.get(1, []))
            observed["ams_tasks"] = len(ams.timed_tasks)
            await ams.stop_all(timeout=0.5)

        report = await main_mod.run_bot_lifecycle(
            init_orm_fn=_init_real,
            start_http_fn=lambda: None,
            start_bot_fn=_bot_start,
            install_signals=False,
        )

        self.assertEqual(report.exit_code, 0)
        self.assertTrue(report.details.get("db_closed"))
        self.assertIsNotNone(observed["init_ctx"])
        self.assertIs(observed["init_ctx"], observed["bot_ctx"])
        self.assertIs(observed["init_ctx"], observed["nested_ctx"])
        self.assertIs(observed["init_ctx"], observed["init_ret"])
        self.assertEqual(observed["nested_counts"], (1, 1))
        self.assertTrue(observed["ams_loaded"])
        self.assertEqual(observed["ams_triggers"], 1)
        self.assertEqual(observed["ams_tasks"], 1)
        self.assertIsNone(get_current_context())
        self.assertEqual(_sqlite_worker_threads(), [])
        self.assertEqual(_open_sqlite_fds(self.db_path.name), [])
        self.assertEqual(_quick_check(self.db_path), "ok")

    def test_t_p125_02_real_subprocess_sigint_terminates_cleanly_no_hang(self):
        self._require_tortoise_or_skip()
        mode = "sigint_internal" if os.name == "nt" else "sigint_external"
        rc, payload, _elapsed_ms, _err = _run_real_tortoise_subprocess(mode, self.db_path)
        self.assertEqual(rc, 0)
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["first_signal"], "SIGINT")
        self.assertTrue(payload["db_closed"])
        self.assertTrue(payload["query_ok"])
        self.assertEqual(payload["worker_threads"], [])
        self.assertEqual(payload["alive_threads"], ["MainThread"])
        self.assertEqual(_quick_check(self.db_path), "ok")

    def test_t_p125_03_real_subprocess_sigterm_terminates_cleanly_no_hang(self):
        self._require_tortoise_or_skip()
        mode = "sigterm_internal" if os.name == "nt" else "sigterm_external"
        rc, payload, _elapsed_ms, _err = _run_real_tortoise_subprocess(mode, self.db_path)
        self.assertEqual(rc, 0)
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["first_signal"], "SIGTERM")
        self.assertTrue(payload["db_closed"])
        self.assertTrue(payload["query_ok"])
        self.assertEqual(payload["worker_threads"], [])
        self.assertEqual(payload["alive_threads"], ["MainThread"])
        self.assertEqual(_quick_check(self.db_path), "ok")

    async def test_t_p125_04_signal_during_partial_real_init_cleans_up_connections(self):
        self._require_tortoise_or_skip()
        coord = ShutdownCoordinator(budget=ShutdownBudget(global_timeout_s=5.0, db_reserve_s=1.0))
        bot_called = False
        orig_gen = db_mod.Tortoise.generate_schemas

        async def _slow_gen_schemas(*args, **kwargs):
            coord.request_shutdown("SIGINT", reason="partial_init_signal", exit_code=0)
            await asyncio.sleep(0.5)
            return await orig_gen(*args, **kwargs)

        async def _init_partial():
            return await db_mod.init_orm(db_url=self.db_url, modules=TORTOISE_MODELS)

        async def _bot_never():
            nonlocal bot_called
            bot_called = True

        with patch.object(db_mod.Tortoise, "generate_schemas", side_effect=_slow_gen_schemas):
            report = await main_mod.run_bot_lifecycle(
                coordinator=coord,
                init_orm_fn=_init_partial,
                start_http_fn=lambda: None,
                start_bot_fn=_bot_never,
                install_signals=False,
            )

        self.assertFalse(bot_called)
        self.assertEqual(report.exit_code, 0)
        self.assertEqual(_sqlite_worker_threads(), [])
        self.assertEqual(_open_sqlite_fds(self.db_path.name), [])
        st = db_mod.get_orm_state()
        self.assertFalse(st.connections_acquired)
        self.assertFalse(st.schemas_ready)

    async def test_t_p125_05_schema_failure_after_real_init_cleans_up_immediately(self):
        self._require_tortoise_or_skip()
        with db_mod.orm_lifecycle_context() as ctx:
            with patch.object(
                db_mod.Tortoise, "generate_schemas", side_effect=RuntimeError("schema_boom")
            ):
                with self.assertRaises(RuntimeError):
                    await db_mod.init_orm(db_url=self.db_url, modules=TORTOISE_MODELS)
            self.assertFalse(ctx._inited)
            self.assertIsNone(ctx._connections)
        st = db_mod.get_orm_state()
        self.assertTrue(st.init_started)
        self.assertFalse(st.connections_acquired)
        self.assertFalse(st.schemas_ready)
        self.assertEqual(_sqlite_worker_threads(), [])
        self.assertEqual(_open_sqlite_fds(self.db_path.name), [])

    async def test_t_p125_06_close_orm_if_needed_is_idempotent_with_real_tortoise(self):
        self._require_tortoise_or_skip()
        with db_mod.orm_lifecycle_context() as ctx:
            await db_mod.init_orm(db_url=self.db_url, modules=TORTOISE_MODELS)
            self.assertTrue(ctx._inited)
            first = await db_mod.close_orm_if_needed()
            second = await db_mod.close_orm_if_needed()
            self.assertTrue(first)
            self.assertFalse(second)
            self.assertFalse(ctx._inited)
            self.assertIsNone(ctx._connections)
        self.assertEqual(_sqlite_worker_threads(), [])
        self.assertEqual(_open_sqlite_fds(self.db_path.name), [])

    async def test_t_p125_07_close_orm_no_false_positive_without_context_or_open_conn(self):
        self._require_tortoise_or_skip()
        # Case A: connections_acquired=True with NO active/retained TortoiseContext
        db_mod._orm_state.connections_acquired = True
        with self.assertLogs("musicbot.database", level=logging.WARNING) as cm:
            closed = await db_mod.close_orm_if_needed()
        self.assertFalse(closed)
        self.assertTrue(db_mod.get_orm_state().connections_acquired)
        self.assertTrue(any("orm_close_no_active_context" in msg for msg in cm.output))

        # Case B: close_connections leaves _connections open
        db_mod.reset_orm_state()
        with db_mod.orm_lifecycle_context() as ctx:
            fake_conns = types.SimpleNamespace(_db_config={"default": {}}, _storage={"default": object()})
            ctx._connections = fake_conns
            ctx._inited = True
            db_mod._orm_state.connections_acquired = True
            with patch.object(db_mod.Tortoise, "close_connections", new=AsyncMock(return_value=None)):
                with self.assertLogs("musicbot.database", level=logging.WARNING) as cm2:
                    closed2 = await db_mod.close_orm_if_needed()
            self.assertFalse(closed2)
            self.assertTrue(db_mod.get_orm_state().connections_acquired)
            self.assertTrue(any("orm_close_connections_still_open" in msg for msg in cm2.output))
            ctx._connections = None
            ctx._inited = False

    async def test_t_p125_08_load_auto_messages_atomic_and_sanitized_on_partial_failure(self):
        fake_bot = types.SimpleNamespace(get_channel=lambda _cid: None)
        ams = AutoMessageSystem(fake_bot)
        fake_msg = types.SimpleNamespace(channel_id=99, interval_seconds=60)
        canary = "CANARY_P125_SECRET_TOKEN"
        with patch.object(AutoMessage, "get_all_active", new=AsyncMock(return_value=[fake_msg])), patch.object(
            KeywordTrigger, "get_all_active", new=AsyncMock(side_effect=RuntimeError(canary))
        ):
            with self.assertLogs("musicbot.auto_messages", level=logging.ERROR) as cm:
                with self.assertRaises(RuntimeError):
                    await ams.load_auto_messages()
        self.assertEqual(ams.timed_tasks, {})
        self.assertEqual(ams.keyword_triggers, {})
        joined = "\n".join(cm.output)
        self.assertIn("auto_messages_load_error", joined)
        self.assertNotIn(canary, joined)

    async def test_t_p125_09_on_ready_failure_and_idempotent_recovery_real_tortoise(self):
        self._require_tortoise_or_skip()
        saved_init = bot_client._startup_initialized
        saved_auto = bot_client._auto_messages_loaded
        saved_cookie = bot_client._cookie_monitor
        saved_ams = bot_client.auto_message_system
        saved_lock = bot_client._startup_lock
        ams = AutoMessageSystem(
            types.SimpleNamespace(get_channel=lambda cid: types.SimpleNamespace(id=cid, name=f"ch{cid}"))
        )
        try:
            bot_client._startup_initialized = False
            bot_client._auto_messages_loaded = False
            bot_client._startup_lock = None
            bot_client.auto_message_system = ams
            bot_client._cookie_monitor = types.SimpleNamespace(start=lambda: None, stop=lambda: None)

            with patch.object(bot_client.bot, "change_presence", new=AsyncMock()), patch.object(
                bot_client, "load_extensions", new=AsyncMock()
            ), patch.object(
                bot_client, "_get_missing_startup_components", return_value=[]
            ), patch.object(
                bot_client.bot.tree, "sync", new=AsyncMock(return_value=[])
            ), patch.object(
                bot_client.music_player, "start_cleanup_task", new=AsyncMock()
            ), patch.object(
                bot_client.stt_queue_manager, "start"
            ), patch.object(
                bot_client.music_player, "register_voice_command_handler"
            ), patch.object(
                bot_client, "check_cookies_health", return_value={"status": "ok", "message": "ok"}
            ):
                # Attempt 1: load_auto_messages raises -> no false success, flags stay False
                with patch.object(
                    ams, "load_auto_messages", new=AsyncMock(side_effect=RuntimeError("CANARY_ON_READY"))
                ):
                    with self.assertLogs("musicbot.client", level=logging.INFO) as cm1:
                        await bot_client.on_ready()
                self.assertFalse(bot_client._auto_messages_loaded)
                self.assertFalse(bot_client._startup_initialized)
                out1 = "\n".join(cm1.output)
                self.assertNotIn("Sistema de mensajes automáticos cargado", out1)
                self.assertNotIn("CANARY_ON_READY", out1)
                self.assertIn("startup_auto_messages_error", out1)

                # Attempt 2: real TortoiseContext recovery -> loads 1 msg & 1 trigger cleanly
                with db_mod.orm_lifecycle_context():
                    try:
                        await db_mod.init_orm(db_url=self.db_url, modules=TORTOISE_MODELS)
                        await AutoMessage.create(
                            guild_id=7, channel_id=70, message="r", interval_seconds=600, is_active=True
                        )
                        await KeywordTrigger.create(
                            guild_id=7, keywords="k", response="v", is_active=True
                        )
                        await bot_client.on_ready()
                        self.assertTrue(bot_client._auto_messages_loaded)
                        self.assertTrue(bot_client._startup_initialized)
                        self.assertEqual(len(ams.timed_tasks), 1)
                        self.assertEqual(len(ams.keyword_triggers.get(7, [])), 1)
                        first_task = ams.timed_tasks[70]

                        # Direct reload is idempotent: cancels old task, zero duplicates
                        with self.assertLogs("musicbot.auto_messages", level=logging.INFO) as cm_reload:
                            self.assertTrue(await ams.load_auto_messages())
                            await asyncio.sleep(0)
                        self.assertEqual(len(ams.timed_tasks), 1)
                        self.assertEqual(len(ams.keyword_triggers.get(7, [])), 1)
                        self.assertIsNot(ams.timed_tasks[70], first_task)
                        # _auto_message_loop catches CancelledError and exits cleanly
                        self.assertTrue(first_task.done())
                        self.assertTrue(
                            any("cancelada para canal 70" in line for line in cm_reload.output)
                        )
                    finally:
                        await ams.stop_all(timeout=0.5)
                        await db_mod.close_orm_if_needed()
        finally:
            await ams.stop_all(timeout=0.5)
            bot_client._startup_initialized = saved_init
            bot_client._auto_messages_loaded = saved_auto
            bot_client._cookie_monitor = saved_cookie
            bot_client.auto_message_system = saved_ams
            bot_client._startup_lock = saved_lock

    def test_t_p125_10_orm_lifecycle_context_exit_is_sync_and_restores_contextvar(self):
        self._require_tortoise_or_skip()
        from tortoise.context import get_current_context

        self.assertIsNone(get_current_context())
        t0 = time.monotonic()
        with db_mod.orm_lifecycle_context() as ctx:
            self.assertIs(get_current_context(), ctx)
            # Simulate an unclosed connection object: __exit__ must NOT block or await it
            ctx._connections = types.SimpleNamespace(_db_config={"default": {}}, _storage={"default": object()})
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0)
        self.assertIsNone(get_current_context())
        self.assertIsNone(db_mod.get_current_orm_context())
        # Cleanup dummy attribute
        ctx._connections = None


if __name__ == "__main__":
    unittest.main()
