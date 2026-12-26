"""Bloque A — Regresiones DAVE, compatibilidad opcional voice_recv y aislamiento multi-guild.

Ejecutable sin conexión a Discord ni credenciales. Valida dependencias reales
(`discord.py`, `davey`) cuando están instaladas en el entorno (ej. GitHub Actions).
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

# Asegurar imports consistentes con tests/test_block_0a_regression.py
os.environ.setdefault("BOT_TOKEN", "test_token_placeholder")
os.environ.setdefault("SPOTIFY_CLIENT_ID", "test_spotify_id")
os.environ.setdefault("SPOTIFY_CLIENT_SECRET", "test_spotify_secret")

# Reutilizar harness de stubs ligeros si discord/voice_recv/yt_dlp no están en local
import tests.test_block_0a_regression as base_reg  # noqa: F401

from utils import dave_guard
from utils.dave_guard import (
    DaveNotReadyError,
    check_voice_recv_compatibility,
    ensure_dave_ready_for_receive,
    inspect_dave_state,
    install_dave_fail_closed_guard,
    is_dave_ready,
)
from utils.voice_session_manager import (
    VoiceReceiveUnavailableError,
    VoiceSessionManager,
)
from modules.music_player import MusicPlayer
from modules.voice_receiver import DiscordAudioSink
from translator.manager import TranslatorSession


class _FakeUnencryptedErr(Exception):
    pass


_FakeUnencryptedErr.__name__ = "UnencryptedWhenPassthroughDisabled"


class _FakePacket:
    def __init__(self, silence: bool = False):
        self._silence = silence

    def is_silence(self) -> bool:
        return self._silence


class _FakeGuild:
    def __init__(self, gid: int, name: str = "G"):
        self.id = gid
        self.name = name
        self.voice_client = None
        self.text_channels = []
        self._members: dict[int, _FakeMember] = {}

    def get_member(self, uid: int):
        return self._members.get(uid)


class _FakeVoiceChannel:
    def __init__(self, guild: _FakeGuild, cid: int, name: str = "VC", vc_factory=None):
        self.guild = guild
        self.id = cid
        self.name = name
        self._vc_factory = vc_factory

    async def connect(self, timeout=10.0, reconnect=True, cls=None):
        vc = self._vc_factory(self, cls=cls) if self._vc_factory else _FakeVC(self)
        self.guild.voice_client = vc
        return vc


class _FakeVoiceState:
    def __init__(self, channel: _FakeVoiceChannel | None):
        self.channel = channel


class _FakeMember:
    def __init__(self, uid: int, channel: _FakeVoiceChannel | None = None):
        self.id = uid
        self.voice = _FakeVoiceState(channel) if channel is not None else None


class _FakeDaveSession:
    def __init__(self, ready: bool = True, epoch: int | None = 1):
        self.ready = ready
        self.epoch = epoch


class _FakeConnection:
    def __init__(self, proto: int = 1, can_encrypt: bool = True, session=None):
        self.dave_protocol_version = proto
        self.can_encrypt = can_encrypt
        self.dave_session = session


class _FakeVC:
    def __init__(
        self,
        channel: _FakeVoiceChannel,
        *,
        connected: bool = True,
        supports_listen: bool = True,
        dave_conn: _FakeConnection | None = None,
        privacy_code: str | None = "SECRET-PRIVACY-CODE-9999",
    ):
        self.guild = channel.guild
        self.channel = channel
        self._connected = connected
        self._playing = False
        self._paused = False
        self._listening = False
        self._supports_listen = supports_listen
        self._connection = dave_conn
        self.voice_privacy_code = privacy_code
        self.listen_calls = 0
        self.stop_listening_calls = 0

    def is_connected(self) -> bool:
        return self._connected

    def is_playing(self) -> bool:
        return self._playing

    def is_paused(self) -> bool:
        return self._paused

    def is_listening(self) -> bool:
        return self._listening

    def play(self, source, after=None):
        self._playing = True

    def stop(self):
        self._playing = False
        self._paused = False

    def listen(self, sink):
        if not self._supports_listen:
            raise RuntimeError("No listen support")
        self.listen_calls += 1
        self._listening = True

    def stop_listening(self):
        self.stop_listening_calls += 1
        self._listening = False

    async def disconnect(self, force: bool = False):
        self._connected = False
        self._playing = False
        self._listening = False
        if self.guild.voice_client is self:
            self.guild.voice_client = None


class _FakeBot:
    def __init__(self, guilds: list[_FakeGuild]):
        self.guilds = list(guilds)
        self._by_id = {g.id: g for g in guilds}

    def get_guild(self, gid: int):
        return self._by_id.get(gid)


class TestBlockADaveGuard(unittest.TestCase):
    def test_real_dependencies_when_installed(self):
        """En CI (y entornos reales), valida discord.py >= 2.7.1 y davey."""
        if "davey" in base_reg.REAL_MODULES:
            import davey  # type: ignore

            self.assertTrue(hasattr(davey, "DaveSession"))
        if "discord" in base_reg.REAL_MODULES:
            import discord  # type: ignore

            parts = [int(p) for p in discord.__version__.split(".")[:2]]
            self.assertGreaterEqual(tuple(parts), (2, 7))
            self.assertTrue(hasattr(discord, "VoiceClient"))

    def test_compatibility_check_missing_and_incompatible_hooks(self):
        fake_discord_27 = types.SimpleNamespace(__version__="2.7.1")
        fake_vr_ok = types.SimpleNamespace(
            __version__="0.5.4a182",
            AudioSink=object,
            VoiceData=object,
            VoiceRecvClient=object,
        )
        fake_opus_missing_hook = types.SimpleNamespace(PacketDecoder=type("PD", (), {}))
        c_bad = check_voice_recv_compatibility(
            voice_recv_mod=fake_vr_ok,
            opus_mod=fake_opus_missing_hook,
            discord_mod=fake_discord_27,
        )
        self.assertTrue(c_bad.available)
        self.assertFalse(c_bad.compatible)
        self.assertIn("_dave_decrypt_inner", c_bad.reason)

        fake_vr_missing = types.SimpleNamespace(__version__="0.1.0", AudioSink=object)
        c_miss = check_voice_recv_compatibility(
            voice_recv_mod=fake_vr_missing,
            opus_mod=None,
            discord_mod=fake_discord_27,
        )
        self.assertFalse(c_miss.compatible)

        class _PDGood:
            def _dave_decrypt_inner(self, pkt):
                return True

        c_good = check_voice_recv_compatibility(
            voice_recv_mod=fake_vr_ok,
            opus_mod=types.SimpleNamespace(PacketDecoder=_PDGood),
            discord_mod=fake_discord_27,
        )
        self.assertTrue(c_good.compatible)

    def test_fail_closed_guard_idempotent_and_counts_drops(self):
        calls = {"n": 0}

        class _PD:
            def __init__(self):
                self._dave_drops = 0
                self._dave_unencrypted_drops = 0

            def _dave_decrypt_inner(self, packet):
                calls["n"] += 1
                if getattr(packet, "raise_unenc", False):
                    raise _FakeUnencryptedErr("passthrough disabled")
                return True

        opus_mod = types.SimpleNamespace(PacketDecoder=_PD)
        self.assertTrue(install_dave_fail_closed_guard(opus_mod))
        wrapped_once = _PD._dave_decrypt_inner
        self.assertTrue(install_dave_fail_closed_guard(opus_mod))
        self.assertIs(_PD._dave_decrypt_inner, wrapped_once)

        dec = _PD()
        # Silencio -> True sin contar como drop
        self.assertTrue(dec._dave_decrypt_inner(_FakePacket(silence=True)))
        self.assertEqual(dec._dave_drops, 0)
        # Descifrado válido -> True
        self.assertTrue(dec._dave_decrypt_inner(_FakePacket(silence=False)))
        self.assertEqual(dec._dave_drops, 0)
        # Excepción DAVE unencrypted -> False (fail-closed) y contadores incrementados
        bad_pkt = _FakePacket(silence=False)
        bad_pkt.raise_unenc = True
        self.assertFalse(dec._dave_decrypt_inner(bad_pkt))
        self.assertEqual(dec._dave_drops, 1)
        self.assertEqual(dec._dave_unencrypted_drops, 1)

    def test_inspect_dave_state_redacts_privacy_code(self):
        g = _FakeGuild(1)
        ch = _FakeVoiceChannel(g, 10)
        vc = _FakeVC(
            ch,
            dave_conn=_FakeConnection(proto=1, can_encrypt=True, session=_FakeDaveSession(ready=True, epoch=2)),
            privacy_code="TOP-SECRET-123456",
        )
        st = inspect_dave_state(vc)
        self.assertTrue(st.privacy_code_present)
        self.assertEqual(st.epoch, 2)
        self.assertNotIn("TOP-SECRET-123456", repr(st))


class TestBlockAVoiceMatrix(unittest.IsolatedAsyncioTestCase):
    async def test_ensure_dave_ready_wait_transition_and_block(self):
        g = _FakeGuild(10)
        ch = _FakeVoiceChannel(g, 100)
        conn = _FakeConnection(proto=1, can_encrypt=False, session=_FakeDaveSession(ready=False, epoch=0))
        vc = _FakeVC(ch, dave_conn=conn)

        # No lista -> DaveNotReadyError
        with self.assertRaises(DaveNotReadyError):
            await ensure_dave_ready_for_receive(vc, timeout_s=0.08, poll_interval_s=0.02)

        # Transición a lista durante espera -> OK
        async def _finish_handshake():
            await asyncio.sleep(0.05)
            conn.dave_session.ready = True
            conn.dave_session.epoch = 1
            conn.can_encrypt = True

        t = asyncio.create_task(_finish_handshake())
        st = await ensure_dave_ready_for_receive(vc, timeout_s=0.5, poll_interval_s=0.02)
        await t
        self.assertTrue(st.ready)
        self.assertTrue(is_dave_ready(vc))

        # Pérdida de estado tras reconexión -> bloquea nuevamente
        conn.dave_session.ready = False
        self.assertFalse(is_dave_ready(vc))
        with self.assertRaises(DaveNotReadyError):
            await ensure_dave_ready_for_receive(vc, timeout_s=0.06, poll_interval_s=0.02)

    async def test_playback_without_and_with_incompatible_voice_recv(self):
        g = _FakeGuild(20)
        std_vc_cls = type("StdVC", (_FakeVC,), {})
        ch = _FakeVoiceChannel(g, 200, vc_factory=lambda c, cls=None: std_vc_cls(c, supports_listen=False))
        vsm = VoiceSessionManager()

        # Sin voice_recv (o incompatible): reproducción estándar funciona
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", False), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", None
        ):
            vc = await vsm.ensure_voice_client(ch, require_receive=False)
            self.assertIsNotNone(vc)
            pb_tok = await vsm.acquire_music_playback(g.id, expected_vc=vc)
            vc.play(object())
            self.assertTrue(vc.is_playing())
            vsm.release_playback(g.id, pb_tok, "music")

            # /listen sin extensión -> VoiceReceiveUnavailableError controlado
            with self.assertRaises(VoiceReceiveUnavailableError):
                await vsm.ensure_voice_client(ch, require_receive=True)

            # /translate sin extensión -> VoiceReceiveUnavailableError controlado
            ts = TranslatorSession(g.id, _FakeBot([g]), session_manager=vsm)
            with self.assertRaises(VoiceReceiveUnavailableError):
                await ts.start(ch, text_channel_id=999)

    async def test_acquire_sink_blocks_when_dave_not_ready_without_breaking_music(self):
        g = _FakeGuild(30)
        conn = _FakeConnection(proto=1, can_encrypt=False, session=_FakeDaveSession(ready=False, epoch=0))
        vc_cls = base_reg.FakeVoiceRecvClient

        def _factory(c, cls=None):
            obj = vc_cls(c, hold_play=True)
            obj._connection = conn
            return obj

        ch = _FakeVoiceChannel(g, 300, vc_factory=_factory)
        vsm = VoiceSessionManager()
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
        ):
            vc = await vsm.ensure_voice_client(ch, require_receive=True)
            pb_tok = await vsm.acquire_music_playback(g.id, expected_vc=vc)
            vc.play(object())
            self.assertTrue(vc.is_playing())
            sink = DiscordAudioSink(allowed_users={42})
            with self.assertRaises(DaveNotReadyError):
                await vsm.acquire_sink(g.id, vc, "voice_commands", sink, dave_ready_timeout_s=0.05)
            # La música sigue activa tras el bloqueo fail-closed de DAVE
            self.assertTrue(vc.is_playing())
            vsm.release_playback(g.id, pb_tok, "music")

    async def test_listen_and_revoke_while_music_plays(self):
        g = _FakeGuild(40)
        conn = _FakeConnection(proto=1, can_encrypt=True, session=_FakeDaveSession(ready=True, epoch=1))
        vc_cls = base_reg.FakeVoiceRecvClient

        def _factory(c, cls=None):
            obj = vc_cls(c, hold_play=True)
            obj._connection = conn
            return obj

        ch = _FakeVoiceChannel(g, 400, vc_factory=_factory)
        vsm = VoiceSessionManager()
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
        ):
            vc = await vsm.ensure_voice_client(ch, require_receive=False)
            pb_tok = await vsm.acquire_music_playback(g.id, expected_vc=vc)
            vc.play(object())
            sink = DiscordAudioSink(allowed_users={42})
            s_tok = await vsm.acquire_sink(g.id, vc, "voice_commands", sink, dave_ready_timeout_s=0.1)
            self.assertTrue(vc.is_playing())
            self.assertTrue(vc.is_listening())
            self.assertTrue(vsm.release_sink(g.id, s_tok, vc))
            self.assertTrue(vc.is_playing())
            self.assertFalse(vc.is_listening())
            vsm.release_playback(g.id, pb_tok, "music")


class TestBlockAMultiGuildIsolation(unittest.IsolatedAsyncioTestCase):
    def _build_two_guild_player(self, user_id: int = 777):
        ga = _FakeGuild(111, "GuildA")
        gb = _FakeGuild(222, "GuildB")
        cha = _FakeVoiceChannel(
            ga, 1110, "VC-A", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        chb = _FakeVoiceChannel(
            gb, 2220, "VC-B", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        # Usuario pertenece a ambos servidores (GuildA está primero en bot.guilds!)
        ga._members[user_id] = _FakeMember(user_id, cha)
        gb._members[user_id] = _FakeMember(user_id, chb)
        bot = _FakeBot([ga, gb])
        vsm = VoiceSessionManager()
        mp = MusicPlayer(bot, session_manager=vsm)
        return mp, vsm, bot, ga, gb, cha, chb

    async def test_start_voice_command_mode_uses_explicit_guild_id_not_first(self):
        uid = 777
        mp, vsm, _bot, ga, gb, _cha, chb = self._build_two_guild_player(uid)
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", return_value=None):
            res = await mp.start_voice_command_mode(uid, guild_id=gb.id, voice_channel=chb)
            try:
                self.assertIn("activado", res)
                self.assertNotIn(ga.id, mp.voice_clients)
                self.assertIn(gb.id, mp.voice_clients)
                self.assertNotIn(ga.id, mp.voice_receivers)
                self.assertIn(gb.id, mp.voice_receivers)
                self.assertTrue(mp.voice_command_mode[gb.id][uid])
                self.assertNotIn(ga.id, mp.voice_command_mode)
            finally:
                await mp.stop_voice_command_mode(guild_id=gb.id, user_id=uid)
                await vsm.aclose()

    async def test_start_rejects_mismatched_voice_channel_guild(self):
        uid = 777
        mp, vsm, _bot, _ga, gb, cha, _chb = self._build_two_guild_player(uid)
        res = await mp.start_voice_command_mode(uid, guild_id=gb.id, voice_channel=cha)
        self.assertIn("no pertenece", res)
        self.assertNotIn(gb.id, mp.voice_clients)
        await vsm.aclose()

    async def test_start_and_play_song_without_guild_id_fail_closed_when_ambiguous(self):
        uid = 777
        mp, vsm, _bot, _ga, _gb, _cha, _chb = self._build_two_guild_player(uid)
        r_listen = await mp.start_voice_command_mode(uid, guild_id=None)
        self.assertIn("varios servidores", r_listen)
        r_play = await mp.play_song("test query", uid, guild_id=None)
        self.assertIn("varios servidores", r_play)
        await vsm.aclose()

    async def test_stop_in_guild_b_does_not_touch_guild_a(self):
        uid = 777
        mp, vsm, _bot, ga, gb, cha, chb = self._build_two_guild_player(uid)
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", return_value=None):
            await mp.start_voice_command_mode(uid, guild_id=ga.id, voice_channel=cha)
            await mp.start_voice_command_mode(uid, guild_id=gb.id, voice_channel=chb)
            # Simular música activa en Guild A
            pb_a = await vsm.acquire_music_playback(ga.id, expected_vc=mp.voice_clients[ga.id])
            mp.voice_clients[ga.id].play(object())

            await mp.stop_voice_command_mode(guild_id=gb.id, user_id=uid)
            try:
                self.assertTrue(mp.voice_command_mode[ga.id][uid])
                self.assertIn(ga.id, mp.voice_receivers)
                self.assertTrue(mp.voice_clients[ga.id].is_playing())
                self.assertFalse(mp.voice_command_mode[gb.id][uid])
                self.assertNotIn(gb.id, mp.voice_receivers)
            finally:
                vsm.release_playback(ga.id, pb_a, "music")
                await mp.stop_voice_command_mode(guild_id=ga.id, user_id=uid)
                await vsm.aclose()


if __name__ == "__main__":
    unittest.main(verbosity=2)
