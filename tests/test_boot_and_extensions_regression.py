"""Boot, extension loading, reconnection idempotency, and join regressions.

Covers live-boot defects found on Oracle ARM64 with discord.py 2.7.1:
  - P1.19: translator.commands duplicate bot.tree.add_command(cog.translate_group).
  - P2.8: dev_commands.setup() async + awaited caller in bot_client.load_extensions().
  - P2.7: /join and !join respect join_voice_channel() boolean return.
  - Reconnection idempotency in bot_client.on_ready() (single extension load,
    single tree.sync, single cleanup task, single CookieMonitor).
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import tempfile
import types
import unittest
import warnings
from unittest.mock import AsyncMock, patch

import tests.test_block_0a_regression as base_reg

from modules import bot_client, dev_commands, ticket_system, welcome_system
from translator import commands as tr_commands
from translator import database as tr_db

EXPECTED_TRANSLATE_SUBCOMMANDS = {
    "join",
    "leave",
    "lang",
    "voice",
    "voices",
    "status",
    "history",
    "history_optin",
    "glossary_add",
    "glossary_remove",
    "glossary_list",
}


class _FakeCommandAlreadyRegistered(Exception):
    pass


class _FakeTree:
    """Faithful minimal CommandTree that detects duplicate top-level registration."""

    def __init__(self):
        self._commands: dict[str, object] = {}
        self.sync = AsyncMock(return_value=[])

    def command(self, name=None, description=None, **_kwargs):
        def decorator(fn):
            cmd_name = name or fn.__name__
            cmd = types.SimpleNamespace(name=cmd_name, description=description, callback=fn)
            self.add_command(cmd)
            return cmd

        return decorator

    def add_command(self, cmd):
        cmd_name = getattr(cmd, "name", None)
        if cmd_name in self._commands:
            raise _FakeCommandAlreadyRegistered(f"Command '{cmd_name}' already registered.")
        self._commands[cmd_name] = cmd

    def get_command(self, name: str):
        return self._commands.get(name)

    def get_commands(self):
        return list(self._commands.values())


class _FakeOfflineBot:
    """Faithful minimal commands.Bot used only on hosts without discord.py installed."""

    def __init__(self):
        self.user = types.SimpleNamespace(id=1586113752711962767, name="Sewy")
        self.loop = None
        self.cogs: dict[str, object] = {}
        self.extensions: dict[str, object] = {}
        self.tree = _FakeTree()
        self.help_command = None
        self.change_presence = AsyncMock()

    async def add_cog(self, cog):
        cog_name = getattr(cog, "__cog_name__", None) or {
            "TranslatorCog": "Translator",
            "WelcomeSystem": "Welcome",
            "TicketAdmin": "ticket",
        }.get(cog.__class__.__name__, cog.__class__.__name__)
        if cog_name in self.cogs:
            raise RuntimeError(f"Cog named '{cog_name}' already loaded")
        self.cogs[cog_name] = cog
        # Emulate discord.py 2.7.1 Cog.__cog_app_commands_group__ auto-registration
        for attr_name in dir(cog):
            if attr_name.startswith("_"):
                continue
            val = getattr(cog, attr_name, None)
            if val is not None and hasattr(val, "commands") and hasattr(val, "name"):
                if isinstance(val.commands, list) and val.name == "translate":
                    self.tree.add_command(val)

    def get_cog(self, name: str):
        return self.cogs.get(name)

    async def load_extension(self, name: str):
        if name in self.extensions:
            raise RuntimeError(f"Extension '{name}' already loaded")
        mod = importlib.import_module(name)
        await mod.setup(self)
        self.extensions[name] = mod


def _has_real_discord() -> bool:
    if "discord" not in base_reg.REAL_MODULES:
        return False
    import discord  # type: ignore

    return bool(getattr(discord, "__version__", None)) and hasattr(discord, "Intents")


def _make_test_bot():
    if _has_real_discord():
        import discord
        from discord.ext import commands

        intents = discord.Intents.default()
        intents.message_content = True
        intents.voice_states = True
        b = commands.Bot(command_prefix="!", intents=intents)
        return b, True
    return _FakeOfflineBot(), False


def _get_translate_groups(target_bot) -> list:
    return [c for c in target_bot.tree.get_commands() if getattr(c, "name", None) == "translate"]


def _get_subcommand_names(group) -> set[str]:
    cmds = getattr(group, "commands", [])
    return {getattr(c, "name", None) for c in cmds}


class _ErrorCaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(self.format(record))


class TestBootAndExtensionsRegression(unittest.IsolatedAsyncioTestCase):
    async def _run_with_temp_db(self, coro_fn):
        fd, tmp_db = tempfile.mkstemp(prefix="test_boot_tr_", suffix=".db")
        os.close(fd)
        try:
            with patch.object(tr_db, "DB_PATH", tmp_db), patch.object(tr_commands, "init_db", tr_db.init_db):
                await coro_fn()
        finally:
            try:
                os.unlink(tmp_db)
            except OSError:
                pass

    async def test_translator_extension_real_load_and_eleven_subcommands(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(
                _has_real_discord(),
                "CI must execute translator.commands load test against real discord.py 2.7.1",
            )

        async def _inner():
            target_bot, is_real = _make_test_bot()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                await target_bot.load_extension("translator.commands")

            runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warnings, [])
            self.assertIn("translator.commands", target_bot.extensions)
            self.assertIsNotNone(target_bot.get_cog("Translator"))

            groups = _get_translate_groups(target_bot)
            self.assertEqual(len(groups), 1)
            if is_real:
                self.assertEqual(_get_subcommand_names(groups[0]), EXPECTED_TRANSLATE_SUBCOMMANDS)
            else:
                # Verify source defines all 11 subcommands even when discord.app_commands is stubbed
                src_path = os.path.abspath(tr_commands.__file__)
                with open(src_path, "r", encoding="utf-8") as f:
                    src = f.read()
                for sub in EXPECTED_TRANSLATE_SUBCOMMANDS:
                    self.assertIn(f'name="{sub}"', src)

        await self._run_with_temp_db(_inner)

    async def test_dev_commands_async_setup_without_runtime_warning(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(
                _has_real_discord(),
                "CI must execute dev_commands.setup() against real discord.py 2.7.1",
            )

        target_bot, _is_real = _make_test_bot()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            await dev_commands.setup(target_bot)
            # Second invocation must remain idempotent
            await dev_commands.setup(target_bot)

        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warnings, [])
        self.assertIsNotNone(target_bot.get_cog("DevCommands"))

    async def test_on_ready_full_boot_and_reconnection_idempotency_real_discord(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(
                _has_real_discord(),
                "CI must execute on_ready() boot & reconnect test against real discord.py 2.7.1",
            )

        async def _inner():
            target_bot, is_real = _make_test_bot()
            if is_real:
                target_bot.change_presence = AsyncMock()
                target_bot.tree.sync = AsyncMock(return_value=[])
            target_bot.loop = asyncio.get_running_loop()

            saved_bot = bot_client.bot
            saved_init = bot_client._startup_initialized
            saved_lock = bot_client._startup_lock
            saved_monitor = bot_client._cookie_monitor
            saved_auto_msgs = bot_client._auto_messages_loaded
            saved_cleanup = bot_client.music_player.cleanup_task

            err_handler = _ErrorCaptureHandler()
            err_handler.setFormatter(logging.Formatter("%(name)s:%(levelname)s:%(message)s"))
            root_logger = logging.getLogger()
            root_logger.addHandler(err_handler)

            try:
                bot_client.bot = target_bot
                bot_client._startup_initialized = False
                bot_client._startup_lock = None
                bot_client._cookie_monitor = None
                bot_client._auto_messages_loaded = False
                bot_client.music_player.cleanup_task = None

                with warnings.catch_warnings(record=True) as caught, patch.object(
                    bot_client.auto_message_system, "load_auto_messages", new_callable=AsyncMock
                ), patch.object(
                    bot_client.stt_queue_manager, "start"
                ), patch.object(
                    bot_client,
                    "check_cookies_health",
                    return_value={"status": "ok", "message": "ok"},
                ), patch.object(
                    bot_client.music_player, "register_voice_command_handler"
                ):
                    warnings.simplefilter("always", RuntimeWarning)

                    # 1st connection
                    await bot_client.on_ready()

                    self.assertIsNotNone(target_bot.get_cog("DevCommands"))
                    self.assertIsNotNone(target_bot.get_cog("Welcome"))
                    self.assertIsNotNone(target_bot.get_cog("TicketSystem"))
                    self.assertIsNotNone(target_bot.get_cog("ticket"))
                    self.assertIsNotNone(target_bot.get_cog("Translator"))
                    self.assertEqual(len(_get_translate_groups(target_bot)), 1)
                    if is_real:
                        self.assertEqual(
                            _get_subcommand_names(_get_translate_groups(target_bot)[0]),
                            EXPECTED_TRANSLATE_SUBCOMMANDS,
                        )
                    self.assertIsNotNone(target_bot.tree.get_command("help"))
                    self.assertEqual(target_bot.tree.sync.await_count, 1)

                    first_cleanup_task = bot_client.music_player.cleanup_task
                    first_monitor = bot_client._cookie_monitor
                    first_monitor_task = first_monitor._task if first_monitor is not None else None
                    self.assertIsNotNone(first_cleanup_task)
                    self.assertIsNotNone(first_monitor_task)

                    # 2nd connection (simulated reconnect)
                    await bot_client.on_ready()

                    self.assertIs(bot_client.music_player.cleanup_task, first_cleanup_task)
                    self.assertIs(bot_client._cookie_monitor, first_monitor)
                    self.assertIs(bot_client._cookie_monitor._task, first_monitor_task)
                    self.assertEqual(target_bot.tree.sync.await_count, 1)
                    self.assertEqual(len(_get_translate_groups(target_bot)), 1)
                    self.assertIsNotNone(target_bot.get_cog("DevCommands"))

                runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
                self.assertEqual(runtime_warnings, [])
                self.assertEqual(err_handler.records, [])
            finally:
                root_logger.removeHandler(err_handler)
                if bot_client._cookie_monitor is not None:
                    bot_client._cookie_monitor.stop()
                    if bot_client._cookie_monitor._task is not None:
                        try:
                            await bot_client._cookie_monitor._task
                        except (asyncio.CancelledError, Exception):
                            pass
                if bot_client.music_player.cleanup_task is not None:
                    bot_client.music_player.cleanup_task.cancel()
                    try:
                        await bot_client.music_player.cleanup_task
                    except (asyncio.CancelledError, Exception):
                        pass
                bot_client.bot = saved_bot
                bot_client._startup_initialized = saved_init
                bot_client._startup_lock = saved_lock
                bot_client._cookie_monitor = saved_monitor
                bot_client._auto_messages_loaded = saved_auto_msgs
                bot_client.music_player.cleanup_task = saved_cleanup

        await self._run_with_temp_db(_inner)

    async def test_on_ready_skips_sync_when_extension_load_fails_and_recovers_on_reconnect(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(
                _has_real_discord(),
                "CI must execute P1.20 incomplete-sync recovery test against real discord.py 2.7.1",
            )

        class _WarnCaptureHandler(logging.Handler):
            def __init__(self) -> None:
                super().__init__(level=logging.WARNING)
                self.records: list[str] = []

            def emit(self, record: logging.LogRecord) -> None:
                self.records.append(self.format(record))

        async def _inner():
            target_bot, is_real = _make_test_bot()
            if is_real:
                target_bot.change_presence = AsyncMock()
                target_bot.tree.sync = AsyncMock(return_value=[])
            target_bot.loop = asyncio.get_running_loop()

            saved_bot = bot_client.bot
            saved_init = bot_client._startup_initialized
            saved_lock = bot_client._startup_lock
            saved_monitor = bot_client._cookie_monitor
            saved_auto_msgs = bot_client._auto_messages_loaded
            saved_cleanup = bot_client.music_player.cleanup_task

            warn_handler = _WarnCaptureHandler()
            warn_handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
            client_logger = logging.getLogger("musicbot.client")
            client_logger.addHandler(warn_handler)

            orig_load_extension = target_bot.load_extension
            attempts = {"count": 0}

            async def _flaky_load_extension(name: str):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise RuntimeError("simulated_translator_load_failure")
                return await orig_load_extension(name)

            try:
                bot_client.bot = target_bot
                bot_client._startup_initialized = False
                bot_client._startup_lock = None
                bot_client._cookie_monitor = None
                bot_client._auto_messages_loaded = False
                bot_client.music_player.cleanup_task = None

                mock_auto_msgs = AsyncMock()
                with patch.object(
                    target_bot, "load_extension", side_effect=_flaky_load_extension
                ), patch.object(
                    bot_client.auto_message_system, "load_auto_messages", mock_auto_msgs
                ), patch.object(
                    bot_client.stt_queue_manager, "start"
                ), patch.object(
                    bot_client,
                    "check_cookies_health",
                    return_value={"status": "ok", "message": "ok"},
                ), patch.object(
                    bot_client.music_player, "register_voice_command_handler"
                ):
                    # 1st connection: extension load fails -> MUST skip tree.sync()
                    await bot_client.on_ready()

                    self.assertEqual(target_bot.tree.sync.await_count, 0)
                    self.assertFalse(bot_client._startup_initialized)
                    self.assertTrue(
                        any("startup_sync_skipped_incomplete" in r for r in warn_handler.records),
                        f"Expected startup_sync_skipped_incomplete warning, got: {warn_handler.records}",
                    )
                    self.assertIsNone(target_bot.get_cog("Translator"))
                    self.assertIsNotNone(target_bot.get_cog("DevCommands"))
                    first_cleanup_task = bot_client.music_player.cleanup_task
                    first_monitor = bot_client._cookie_monitor
                    first_monitor_task = first_monitor._task if first_monitor is not None else None
                    self.assertIsNotNone(first_cleanup_task)
                    self.assertIsNotNone(first_monitor_task)
                    self.assertEqual(mock_auto_msgs.await_count, 1)

                    # 2nd connection (reconnect): transient failure cleared -> full recovery & single sync
                    await bot_client.on_ready()

                    self.assertIsNotNone(target_bot.get_cog("Translator"))
                    self.assertEqual(len(_get_translate_groups(target_bot)), 1)
                    if is_real:
                        self.assertEqual(
                            _get_subcommand_names(_get_translate_groups(target_bot)[0]),
                            EXPECTED_TRANSLATE_SUBCOMMANDS,
                        )
                    self.assertEqual(target_bot.tree.sync.await_count, 1)
                    self.assertTrue(bot_client._startup_initialized)
                    self.assertIs(bot_client.music_player.cleanup_task, first_cleanup_task)
                    self.assertIs(bot_client._cookie_monitor, first_monitor)
                    self.assertIs(bot_client._cookie_monitor._task, first_monitor_task)
                    self.assertEqual(mock_auto_msgs.await_count, 1)

                    # 3rd connection: stays idempotent, no extra tree.sync()
                    await bot_client.on_ready()
                    self.assertEqual(target_bot.tree.sync.await_count, 1)
            finally:
                client_logger.removeHandler(warn_handler)
                if bot_client._cookie_monitor is not None:
                    bot_client._cookie_monitor.stop()
                    if bot_client._cookie_monitor._task is not None:
                        try:
                            await bot_client._cookie_monitor._task
                        except (asyncio.CancelledError, Exception):
                            pass
                if bot_client.music_player.cleanup_task is not None:
                    bot_client.music_player.cleanup_task.cancel()
                    try:
                        await bot_client.music_player.cleanup_task
                    except (asyncio.CancelledError, Exception):
                        pass
                bot_client.bot = saved_bot
                bot_client._startup_initialized = saved_init
                bot_client._startup_lock = saved_lock
                bot_client._cookie_monitor = saved_monitor
                bot_client._auto_messages_loaded = saved_auto_msgs
                bot_client.music_player.cleanup_task = saved_cleanup

        await self._run_with_temp_db(_inner)

    async def test_ticket_system_partial_load_recovery_both_cogs_without_duplicates(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(
                _has_real_discord(),
                "CI must execute P2.9 partial ticket recovery test against real discord.py 2.7.1",
            )

        # Subcase A: TicketSystem loaded, TicketAdmin ("ticket") missing
        bot_a, _ = _make_test_bot()
        await bot_a.add_cog(ticket_system.TicketSystem(bot_a))
        existing_ts_a = bot_a.get_cog("TicketSystem")
        self.assertIsNotNone(existing_ts_a)
        self.assertIsNone(bot_a.get_cog("ticket"))

        await bot_client.load_extensions(bot_a)

        self.assertIs(bot_a.get_cog("TicketSystem"), existing_ts_a)
        self.assertIsNotNone(bot_a.get_cog("ticket"))
        self.assertIsNotNone(bot_a.get_cog("DevCommands"))

        # Subcase B: TicketAdmin ("ticket") loaded, TicketSystem missing
        bot_b, _ = _make_test_bot()
        await bot_b.add_cog(ticket_system.TicketAdmin(bot_b))
        existing_admin_b = bot_b.get_cog("ticket")
        self.assertIsNotNone(existing_admin_b)
        self.assertIsNone(bot_b.get_cog("TicketSystem"))

        await bot_client.load_extensions(bot_b)

        self.assertIs(bot_b.get_cog("ticket"), existing_admin_b)
        existing_ts_b = bot_b.get_cog("TicketSystem")
        self.assertIsNotNone(existing_ts_b)

        # Subcase C: setup() called again when both cogs are already present -> strict idempotency
        await ticket_system.setup(bot_b)
        self.assertIs(bot_b.get_cog("ticket"), existing_admin_b)
        self.assertIs(bot_b.get_cog("TicketSystem"), existing_ts_b)

    async def test_on_ready_welcome_setup_failure_blocks_sync_and_recovers_on_reconnect(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(
                _has_real_discord(),
                "CI must execute P1.20 welcome setup failure test against real discord.py 2.7.1",
            )

        class _LevelCaptureHandler(logging.Handler):
            def __init__(self, level: int) -> None:
                super().__init__(level=level)
                self.records: list[str] = []

            def emit(self, record: logging.LogRecord) -> None:
                self.records.append(self.format(record))

        async def _inner():
            target_bot, is_real = _make_test_bot()
            if is_real:
                target_bot.change_presence = AsyncMock()
                target_bot.tree.sync = AsyncMock(return_value=[])
            target_bot.loop = asyncio.get_running_loop()

            saved_bot = bot_client.bot
            saved_init = bot_client._startup_initialized
            saved_lock = bot_client._startup_lock
            saved_monitor = bot_client._cookie_monitor
            saved_auto_msgs = bot_client._auto_messages_loaded
            saved_cleanup = bot_client.music_player.cleanup_task

            welcome_err_handler = _LevelCaptureHandler(logging.ERROR)
            welcome_err_handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
            welcome_logger = logging.getLogger("musicbot.welcome_system")
            welcome_logger.addHandler(welcome_err_handler)

            client_warn_handler = _LevelCaptureHandler(logging.WARNING)
            client_warn_handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
            client_logger = logging.getLogger("musicbot.client")
            client_logger.addHandler(client_warn_handler)

            orig_add_cog = target_bot.add_cog
            state = {"failed_welcome_once": False}

            async def _flaky_add_cog(cog, *args, **kwargs):
                if (
                    cog.__class__.__name__ == "WelcomeSystem"
                    and not state["failed_welcome_once"]
                ):
                    state["failed_welcome_once"] = True
                    raise RuntimeError("secret_welcome_canary_token")
                return await orig_add_cog(cog, *args, **kwargs)

            try:
                bot_client.bot = target_bot
                bot_client._startup_initialized = False
                bot_client._startup_lock = None
                bot_client._cookie_monitor = None
                bot_client._auto_messages_loaded = False
                bot_client.music_player.cleanup_task = None

                mock_auto_msgs = AsyncMock()
                with patch.object(
                    target_bot, "add_cog", side_effect=_flaky_add_cog
                ), patch.object(
                    bot_client.auto_message_system, "load_auto_messages", mock_auto_msgs
                ), patch.object(
                    bot_client.stt_queue_manager, "start"
                ), patch.object(
                    bot_client,
                    "check_cookies_health",
                    return_value={"status": "ok", "message": "ok"},
                ), patch.object(
                    bot_client.music_player, "register_voice_command_handler"
                ):
                    # 1st connection: WelcomeSystem registration fails -> MUST skip sync
                    await bot_client.on_ready()

                    self.assertIsNone(target_bot.get_cog("Welcome"))
                    self.assertEqual(target_bot.tree.sync.await_count, 0)
                    self.assertFalse(bot_client._startup_initialized)
                    self.assertTrue(
                        any("welcome_setup_error" in r for r in welcome_err_handler.records),
                        f"Expected welcome_setup_error, got: {welcome_err_handler.records}",
                    )
                    self.assertFalse(
                        any("secret_welcome_canary_token" in r for r in welcome_err_handler.records),
                        f"Canary leaked in welcome_system log: {welcome_err_handler.records}",
                    )
                    self.assertTrue(
                        any(
                            "startup_missing_components" in r and "cog:Welcome" in r
                            for r in client_warn_handler.records
                        ),
                        f"Expected startup_missing_components(cog:Welcome), got: {client_warn_handler.records}",
                    )
                    self.assertTrue(
                        any("startup_sync_skipped_incomplete" in r for r in client_warn_handler.records),
                        f"Expected startup_sync_skipped_incomplete, got: {client_warn_handler.records}",
                    )
                    first_cleanup_task = bot_client.music_player.cleanup_task
                    first_monitor = bot_client._cookie_monitor
                    first_monitor_task = first_monitor._task if first_monitor is not None else None
                    self.assertIsNotNone(first_cleanup_task)
                    self.assertIsNotNone(first_monitor_task)
                    self.assertEqual(mock_auto_msgs.await_count, 1)

                    # 2nd connection (reconnect): Welcome recovers -> single sync & no duplicates
                    await bot_client.on_ready()

                    self.assertIsNotNone(target_bot.get_cog("Welcome"))
                    self.assertEqual(bot_client._get_missing_startup_components(target_bot), [])
                    self.assertEqual(target_bot.tree.sync.await_count, 1)
                    self.assertTrue(bot_client._startup_initialized)
                    self.assertIs(bot_client.music_player.cleanup_task, first_cleanup_task)
                    self.assertIs(bot_client._cookie_monitor, first_monitor)
                    self.assertIs(bot_client._cookie_monitor._task, first_monitor_task)
                    self.assertEqual(mock_auto_msgs.await_count, 1)

                    # 3rd connection: stays idempotent
                    await bot_client.on_ready()
                    self.assertEqual(target_bot.tree.sync.await_count, 1)
            finally:
                welcome_logger.removeHandler(welcome_err_handler)
                client_logger.removeHandler(client_warn_handler)
                if bot_client._cookie_monitor is not None:
                    bot_client._cookie_monitor.stop()
                    if bot_client._cookie_monitor._task is not None:
                        try:
                            await bot_client._cookie_monitor._task
                        except (asyncio.CancelledError, Exception):
                            pass
                if bot_client.music_player.cleanup_task is not None:
                    bot_client.music_player.cleanup_task.cancel()
                    try:
                        await bot_client.music_player.cleanup_task
                    except (asyncio.CancelledError, Exception):
                        pass
                bot_client.bot = saved_bot
                bot_client._startup_initialized = saved_init
                bot_client._startup_lock = saved_lock
                bot_client._cookie_monitor = saved_monitor
                bot_client._auto_messages_loaded = saved_auto_msgs
                bot_client.music_player.cleanup_task = saved_cleanup

        await self._run_with_temp_db(_inner)

    async def test_on_ready_blocks_sync_when_required_component_missing_without_exception(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(
                _has_real_discord(),
                "CI must execute P1.20 silent missing component test against real discord.py 2.7.1",
            )

        class _WarnCaptureHandler(logging.Handler):
            def __init__(self) -> None:
                super().__init__(level=logging.WARNING)
                self.records: list[str] = []

            def emit(self, record: logging.LogRecord) -> None:
                self.records.append(self.format(record))

        async def _inner():
            target_bot, is_real = _make_test_bot()
            if is_real:
                target_bot.change_presence = AsyncMock()
                target_bot.tree.sync = AsyncMock(return_value=[])
            target_bot.loop = asyncio.get_running_loop()

            saved_bot = bot_client.bot
            saved_init = bot_client._startup_initialized
            saved_lock = bot_client._startup_lock
            saved_monitor = bot_client._cookie_monitor
            saved_auto_msgs = bot_client._auto_messages_loaded
            saved_cleanup = bot_client.music_player.cleanup_task

            warn_handler = _WarnCaptureHandler()
            warn_handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
            client_logger = logging.getLogger("musicbot.client")
            client_logger.addHandler(warn_handler)

            orig_welcome_setup = welcome_system.setup
            noop_state = {"called": False}

            async def _silent_noop_welcome_setup(_b):
                noop_state["called"] = True
                return None

            try:
                bot_client.bot = target_bot
                bot_client._startup_initialized = False
                bot_client._startup_lock = None
                bot_client._cookie_monitor = None
                bot_client._auto_messages_loaded = False
                bot_client.music_player.cleanup_task = None

                mock_auto_msgs = AsyncMock()
                with patch.object(
                    welcome_system, "setup", side_effect=_silent_noop_welcome_setup
                ), patch.object(
                    bot_client.auto_message_system, "load_auto_messages", mock_auto_msgs
                ), patch.object(
                    bot_client.stt_queue_manager, "start"
                ), patch.object(
                    bot_client,
                    "check_cookies_health",
                    return_value={"status": "ok", "message": "ok"},
                ), patch.object(
                    bot_client.music_player, "register_voice_command_handler"
                ):
                    # 1st connection: silent no-op leaves ONLY Welcome missing (no exception raised)
                    await bot_client.on_ready()

                self.assertTrue(noop_state["called"])
                self.assertIsNone(target_bot.get_cog("Welcome"))
                ts_cog = target_bot.get_cog("TicketSystem")
                ticket_cog = target_bot.get_cog("ticket")
                dev_cog = target_bot.get_cog("DevCommands")
                tr_cog = target_bot.get_cog("Translator")
                self.assertIsNotNone(ts_cog)
                self.assertIsNotNone(ticket_cog)
                self.assertIsNotNone(dev_cog)
                self.assertIsNotNone(tr_cog)

                self.assertEqual(target_bot.tree.sync.await_count, 0)
                self.assertFalse(bot_client._startup_initialized)
                self.assertTrue(
                    any(
                        "startup_missing_components" in r and "cog:Welcome" in r
                        for r in warn_handler.records
                    ),
                    f"Expected startup_missing_components(cog:Welcome), got: {warn_handler.records}",
                )
                self.assertTrue(
                    any("startup_sync_skipped_incomplete" in r for r in warn_handler.records),
                    f"Expected startup_sync_skipped_incomplete, got: {warn_handler.records}",
                )
                first_cleanup_task = bot_client.music_player.cleanup_task
                first_monitor = bot_client._cookie_monitor
                first_monitor_task = first_monitor._task if first_monitor is not None else None
                self.assertIsNotNone(first_cleanup_task)
                self.assertIsNotNone(first_monitor_task)
                self.assertEqual(mock_auto_msgs.await_count, 1)

                # 2nd connection: real welcome_system.setup restored -> recovers Welcome only, no duplicates
                with patch.object(
                    bot_client.auto_message_system, "load_auto_messages", mock_auto_msgs
                ), patch.object(
                    bot_client.stt_queue_manager, "start"
                ), patch.object(
                    bot_client,
                    "check_cookies_health",
                    return_value={"status": "ok", "message": "ok"},
                ), patch.object(
                    bot_client.music_player, "register_voice_command_handler"
                ):
                    await bot_client.on_ready()

                    self.assertIsNotNone(target_bot.get_cog("Welcome"))
                    self.assertEqual(bot_client._get_missing_startup_components(target_bot), [])
                    self.assertIs(target_bot.get_cog("TicketSystem"), ts_cog)
                    self.assertIs(target_bot.get_cog("ticket"), ticket_cog)
                    self.assertIs(target_bot.get_cog("DevCommands"), dev_cog)
                    self.assertIs(target_bot.get_cog("Translator"), tr_cog)
                    self.assertEqual(target_bot.tree.sync.await_count, 1)
                    self.assertTrue(bot_client._startup_initialized)
                    self.assertIs(bot_client.music_player.cleanup_task, first_cleanup_task)
                    self.assertIs(bot_client._cookie_monitor, first_monitor)
                    self.assertIs(bot_client._cookie_monitor._task, first_monitor_task)
                    self.assertEqual(mock_auto_msgs.await_count, 1)

                    # 3rd connection: stays idempotent
                    await bot_client.on_ready()
                    self.assertEqual(target_bot.tree.sync.await_count, 1)
            finally:
                welcome_system.setup = orig_welcome_setup
                client_logger.removeHandler(warn_handler)
                if bot_client._cookie_monitor is not None:
                    bot_client._cookie_monitor.stop()
                    if bot_client._cookie_monitor._task is not None:
                        try:
                            await bot_client._cookie_monitor._task
                        except (asyncio.CancelledError, Exception):
                            pass
                if bot_client.music_player.cleanup_task is not None:
                    bot_client.music_player.cleanup_task.cancel()
                    try:
                        await bot_client.music_player.cleanup_task
                    except (asyncio.CancelledError, Exception):
                        pass
                bot_client.bot = saved_bot
                bot_client._startup_initialized = saved_init
                bot_client._startup_lock = saved_lock
                bot_client._cookie_monitor = saved_monitor
                bot_client._auto_messages_loaded = saved_auto_msgs
                bot_client.music_player.cleanup_task = saved_cleanup

        await self._run_with_temp_db(_inner)

    async def test_join_slash_and_prefix_respect_join_voice_channel_boolean_return(self):
        fake_channel = types.SimpleNamespace(id=100, name="Pruebas")
        fake_voice = types.SimpleNamespace(channel=fake_channel)

        def _make_interaction():
            resp = types.SimpleNamespace(
                defer=AsyncMock(),
                send_message=AsyncMock(),
                is_done=lambda: True,
            )
            followup = types.SimpleNamespace(send=AsyncMock())
            return types.SimpleNamespace(
                user=types.SimpleNamespace(voice=fake_voice),
                response=resp,
                followup=followup,
            )

        def _make_ctx():
            return types.SimpleNamespace(
                author=types.SimpleNamespace(voice=fake_voice),
                send=AsyncMock(),
            )

        slash_cb = getattr(bot_client.slash_join, "callback", bot_client.slash_join)
        prefix_cb = getattr(bot_client.join, "callback", bot_client.join)

        # Success case (True)
        with patch.object(
            bot_client.music_player, "join_voice_channel", new_callable=AsyncMock, return_value=True
        ):
            inter_ok = _make_interaction()
            await slash_cb(inter_ok)
            inter_ok.followup.send.assert_awaited_once_with("Me he unido a Pruebas")

            ctx_ok = _make_ctx()
            await prefix_cb(ctx_ok)
            ctx_ok.send.assert_awaited_once_with("Me he unido a Pruebas")

        # Failure case (False) — must NOT claim success
        with patch.object(
            bot_client.music_player, "join_voice_channel", new_callable=AsyncMock, return_value=False
        ):
            inter_fail = _make_interaction()
            await slash_cb(inter_fail)
            inter_fail.followup.send.assert_awaited_once_with(
                "No pude unirme al canal de voz.", ephemeral=True
            )

            ctx_fail = _make_ctx()
            await prefix_cb(ctx_fail)
            ctx_fail.send.assert_awaited_once_with("No pude unirme al canal de voz.")


if __name__ == "__main__":
    unittest.main()
