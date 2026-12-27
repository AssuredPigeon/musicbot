"""Bloque A (Ronda 2) — Regresiones DAVE fail-closed auténtico PR #65, transporte
obligatorio, capacidad verificada, cancelación determinista /listen vs /stop_listen,
inicialización concurrente de VoiceReceiver y aislamiento multi-guild.

Ejecutable sin conexión a Discord ni credenciales.
"""

from __future__ import annotations

import asyncio
import os
import types
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("BOT_TOKEN", "test_token_placeholder")
os.environ.setdefault("SPOTIFY_CLIENT_ID", "test_spotify_id")
os.environ.setdefault("SPOTIFY_CLIENT_SECRET", "test_spotify_secret")

# Reutilizar harness de stubs ligeros si discord/voice_recv/davey/yt_dlp no están en local
import tests.test_block_0a_regression as base_reg  # noqa: F401

from utils.dave_guard import (
    DaveNotReadyError,
    VoiceReceiveCapability,
    check_voice_recv_compatibility,
    ensure_dave_ready_for_receive,
    inspect_dave_state,
    install_dave_fail_closed_guard,
    is_dave_ready,
)
from utils.voice_session_manager import (
    SinkAcquisitionCancelledError,
    VoiceClientUnavailableError,
    VoiceReceiveUnavailableError,
    VoiceSessionManager,
    initialize_voice_recv_support,
)
from modules.music_player import MusicPlayer
from modules.voice_receiver import DiscordAudioSink, VoiceReceiver
from translator.audio_sink import TranslatorAudioSink
from translator.manager import TranslatorSession


class _FakeUnencryptedErr(Exception):
    pass


_FakeUnencryptedErr.__name__ = "UnencryptedWhenPassthroughDisabled"


class _FakeNoValidCryptorErr(Exception):
    pass


_FakeNoValidCryptorErr.__name__ = "NoValidCryptorFound"


class _FakePacket:
    def __init__(self, payload: bytes = b"\x01\x02\x03", *, silence: bool = False, seq: int = 1):
        self.decrypted_data = payload
        self.sequence = seq
        self.timestamp = seq * 960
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
    def __init__(self, ready: bool = True, epoch: int | None = 1, decrypt_fn=None):
        self.ready = ready
        self.epoch = epoch
        self._decrypt_fn = decrypt_fn
        self.decrypt_calls = 0

    def decrypt(self, user_id: int, media_type, data: bytes) -> bytes:
        self.decrypt_calls += 1
        if self._decrypt_fn is not None:
            return self._decrypt_fn(user_id, media_type, data)
        return b"decrypted:" + data


class _FakeConnection:
    def __init__(self, proto: int = 1, can_encrypt: bool = True, session=None):
        self.dave_protocol_version = proto
        self.can_encrypt = can_encrypt
        self.dave_session = session


class _FakeBrokenConnection:
    @property
    def dave_protocol_version(self):
        raise RuntimeError("broken proto")

    @property
    def dave_session(self):
        raise RuntimeError("broken session")

    @property
    def can_encrypt(self):
        raise RuntimeError("broken can_encrypt")


class _FakeVC:
    def __init__(
        self,
        channel: _FakeVoiceChannel | None,
        *,
        connected: bool = True,
        supports_listen: bool = True,
        dave_conn: object = None,
        privacy_code: str | None = "SECRET-PRIVACY-CODE-9999",
        ssrc_map: dict[int, int] | None = None,
    ):
        self.guild = channel.guild if channel is not None else None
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
        self._ssrc_map = dict(ssrc_map or {123: 42})

    def _get_id_from_ssrc(self, ssrc: int):
        return self._ssrc_map.get(ssrc)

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
        if self.guild is not None and self.guild.voice_client is self:
            self.guild.voice_client = None


class _FakeBot:
    def __init__(self, guilds: list[_FakeGuild]):
        self.guilds = list(guilds)
        self._by_id = {g.id: g for g in guilds}

    def get_guild(self, gid: int):
        return self._by_id.get(gid)


def _build_pr65_like_opus_module():
    """Reproduce fielmente el comportamiento real de PR #65 opus.py:207-242.

    Clave P0.1: _dave_decrypt_inner captura UnencryptedWhenPassthroughDisabled y devuelve True.
    """
    fake_davey = types.SimpleNamespace(
        MediaType=types.SimpleNamespace(audio="audio", video="video")
    )

    class _PR65PacketDecoder:
        def __init__(self, vc, ssrc: int = 123):
            self.sink = types.SimpleNamespace(voice_client=vc, wants_opus=lambda: False)
            self.ssrc = ssrc
            self._cached_id = None
            self._dave_drops = 0
            self._dave_unencrypted_drops = 0
            self._drop_reasons: list[str] = []
            self.opus_calls = 0

        def _dave_log_drop(self, reason: str) -> None:
            self._dave_drops += 1
            self._drop_reasons.append(reason)

        def _dave_decrypt_inner(self, packet) -> bool:
            if packet.is_silence():
                return True
            vc = self.sink.voice_client
            state = getattr(vc, "_connection", None)
            if not getattr(state, "dave_protocol_version", 0):
                return True
            session = getattr(state, "dave_session", None)
            if session is None or not session.ready:
                self._dave_log_drop("session not ready")
                return False
            user_id = self._cached_id
            if user_id is None:
                user_id = self._cached_id = vc._get_id_from_ssrc(self.ssrc)
            if user_id is None:
                self._dave_log_drop("ssrc not mapped to a user yet")
                return False
            try:
                packet.decrypted_data = session.decrypt(
                    int(user_id), fake_davey.MediaType.audio, bytes(packet.decrypted_data)
                )
                return True
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                if "UnencryptedWhenPassthroughDisabled" in (str(e) or repr(e)):
                    # Comportamiento fail-open real de PR #65:
                    return True
                self._dave_log_drop(str(e) or type(e).__name__)
                return False

        def _process_packet(self, packet):
            if not self._dave_decrypt_inner(packet):
                return None
            self.opus_calls += 1
            return types.SimpleNamespace(packet=packet, pcm=b"decoded:" + packet.decrypted_data)

    return types.SimpleNamespace(PacketDecoder=_PR65PacketDecoder, davey=fake_davey), fake_davey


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

    def test_p01_pr65_swallowed_exception_reproduced_and_blocked(self):
        opus_mod, fake_davey = _build_pr65_like_opus_module()
        g = _FakeGuild(1)
        ch = _FakeVoiceChannel(g, 10)

        def _reject_unenc(_uid, _mt, _data):
            raise _FakeUnencryptedErr("UnencryptedWhenPassthroughDisabled")

        sess = _FakeDaveSession(ready=True, epoch=1, decrypt_fn=_reject_unenc)
        vc = _FakeVC(ch, dave_conn=_FakeConnection(proto=1, can_encrypt=True, session=sess))

        # 1. Antes del parche, PR #65 reproduce el bypass fail-open (acepta y pasa a Opus)
        unpatched = opus_mod.PacketDecoder(vc, ssrc=123)
        res_bad = unpatched._process_packet(_FakePacket(b"plain_bad"))
        self.assertIsNotNone(res_bad)
        self.assertEqual(unpatched.opus_calls, 1)
        self.assertEqual(unpatched._dave_drops, 0)

        # 2. Instalar parche estricto y verificar idempotencia
        self.assertTrue(install_dave_fail_closed_guard(opus_mod, davey_mod=fake_davey))
        patched_fn = opus_mod.PacketDecoder._dave_decrypt_inner
        self.assertTrue(install_dave_fail_closed_guard(opus_mod, davey_mod=fake_davey))
        self.assertIs(opus_mod.PacketDecoder._dave_decrypt_inner, patched_fn)

        dec = opus_mod.PacketDecoder(vc, ssrc=123)

        # (a) UnencryptedWhenPassthroughDisabled -> descartado, 0 llamadas a Opus
        self.assertIsNone(dec._process_packet(_FakePacket(b"plain_bad")))
        self.assertEqual(dec.opus_calls, 0)
        self.assertEqual(dec._dave_drops, 1)
        self.assertEqual(dec._dave_unencrypted_drops, 1)

        # (b) Silencio -> permitido sin llamar decrypt ni incrementar drops
        calls_before = sess.decrypt_calls
        sil_res = dec._process_packet(_FakePacket(b"\xf8\xff\xfe", silence=True))
        self.assertIsNotNone(sil_res)
        self.assertEqual(sess.decrypt_calls, calls_before)
        self.assertEqual(dec._dave_drops, 1)
        self.assertEqual(dec.opus_calls, 1)

        # (c) Descifrado válido -> entregado a Opus
        sess._decrypt_fn = lambda _u, _m, d: b"ok:" + d
        ok_res = dec._process_packet(_FakePacket(b"cipher"))
        self.assertIsNotNone(ok_res)
        self.assertEqual(ok_res.pcm, b"decoded:ok:cipher")
        self.assertEqual(dec.opus_calls, 2)

        # (d) Otro error DAVE (NoValidCryptorFound) -> descartado sin tocar unenc_drops
        sess._decrypt_fn = lambda _u, _m, _d: (_ for _ in ()).throw(
            _FakeNoValidCryptorErr("no valid cryptor")
        )
        self.assertIsNone(dec._process_packet(_FakePacket(b"cipher2")))
        self.assertEqual(dec.opus_calls, 2)
        self.assertEqual(dec._dave_drops, 2)
        self.assertEqual(dec._dave_unencrypted_drops, 1)

        # (e) Sesión no lista -> fail-closed
        sess.ready = False
        self.assertIsNone(dec._process_packet(_FakePacket(b"cipher3")))
        self.assertEqual(dec.opus_calls, 2)
        self.assertEqual(dec._dave_drops, 3)

        # (f) SSRC sin mapear -> fail-closed
        sess.ready = True
        dec_unmapped = opus_mod.PacketDecoder(vc, ssrc=999)
        self.assertIsNone(dec_unmapped._process_packet(_FakePacket(b"cipher4")))
        self.assertEqual(dec_unmapped.opus_calls, 0)
        self.assertEqual(dec_unmapped._dave_drops, 1)

        # (g) state None -> fail-closed
        vc_no_state = _FakeVC(ch, dave_conn=None)
        dec_nostate = opus_mod.PacketDecoder(vc_no_state, ssrc=123)
        self.assertIsNone(dec_nostate._process_packet(_FakePacket(b"cipher5")))
        self.assertEqual(dec_nostate.opus_calls, 0)
        self.assertEqual(dec_nostate._dave_drops, 1)

        # (h) Protocolo 0 (sin E2EE) -> permitido
        vc_proto0 = _FakeVC(ch, dave_conn=_FakeConnection(proto=0, can_encrypt=False, session=None))
        dec_p0 = opus_mod.PacketDecoder(vc_proto0, ssrc=123)
        self.assertIsNotNone(dec_p0._process_packet(_FakePacket(b"plain_p0")))
        self.assertEqual(dec_p0.opus_calls, 1)

    def test_p11_initialize_voice_recv_support_capability_states(self):
        fake_discord_27 = types.SimpleNamespace(__version__="2.7.1")
        opus_mod, fake_davey = _build_pr65_like_opus_module()
        fake_vr_ok = types.SimpleNamespace(
            __version__="0.5.4a182",
            AudioSink=object,
            VoiceData=object,
            VoiceRecvClient=object,
        )

        # 1. Extensión ausente (simular módulo no importable)
        with patch("utils.voice_session_manager.check_voice_recv_compatibility") as mock_chk:
            mock_chk.return_value = types.SimpleNamespace(
                available=False, compatible=False, reason="missing"
            )
            ok, cap, *_ = initialize_voice_recv_support(discord_mod=fake_discord_27)
            self.assertFalse(ok)
            self.assertEqual(cap, VoiceReceiveCapability.EXTENSION_MISSING)

        # 2. Extensión incompatible
        bad_opus = types.SimpleNamespace(PacketDecoder=type("PD", (), {}))
        ok, cap, *_ = initialize_voice_recv_support(
            voice_recv_mod=fake_vr_ok,
            opus_mod=bad_opus,
            discord_mod=fake_discord_27,
        )
        self.assertFalse(ok)
        self.assertEqual(cap, VoiceReceiveCapability.EXTENSION_INCOMPATIBLE)

        # 3. Guard devuelve False -> HAS_VOICE_RECV False (GUARD_NOT_INSTALLED)
        ok, cap, *_ = initialize_voice_recv_support(
            voice_recv_mod=fake_vr_ok,
            opus_mod=opus_mod,
            discord_mod=fake_discord_27,
            davey_mod=fake_davey,
            guard_installer=lambda: False,
        )
        self.assertFalse(ok)
        self.assertEqual(cap, VoiceReceiveCapability.GUARD_NOT_INSTALLED)

        # 4. Guard exitoso -> AVAILABLE
        ok, cap, *_ = initialize_voice_recv_support(
            voice_recv_mod=fake_vr_ok,
            opus_mod=opus_mod,
            discord_mod=fake_discord_27,
            davey_mod=fake_davey,
        )
        self.assertTrue(ok)
        self.assertEqual(cap, VoiceReceiveCapability.AVAILABLE)

    def test_inspect_dave_state_redacts_privacy_code(self):
        g = _FakeGuild(1)
        ch = _FakeVoiceChannel(g, 10)
        vc = _FakeVC(
            ch,
            dave_conn=_FakeConnection(
                proto=1, can_encrypt=True, session=_FakeDaveSession(ready=True, epoch=2)
            ),
            privacy_code="TOP-SECRET-123456",
        )
        st = inspect_dave_state(vc)
        self.assertTrue(st.privacy_code_present)
        self.assertEqual(st.epoch, 2)
        self.assertNotIn("TOP-SECRET-123456", repr(st))


class TestBlockAVoiceMatrix(unittest.IsolatedAsyncioTestCase):
    async def test_p03_missing_or_broken_dave_transport_blocks_by_default(self):
        g = _FakeGuild(5)
        ch = _FakeVoiceChannel(g, 50)
        vc_no_conn = _FakeVC(ch, dave_conn=None)
        self.assertFalse(is_dave_ready(vc_no_conn))
        with self.assertRaises(DaveNotReadyError):
            await ensure_dave_ready_for_receive(vc_no_conn, timeout_s=0.04, poll_interval_s=0.01)

        vc_broken = _FakeVC(ch, dave_conn=_FakeBrokenConnection())
        self.assertFalse(is_dave_ready(vc_broken))
        with self.assertRaises(DaveNotReadyError):
            await ensure_dave_ready_for_receive(vc_broken, timeout_s=0.04, poll_interval_s=0.01)

        # acquire_sink también bloquea por defecto si falta transporte DAVE
        vc_cls = base_reg.FakeVoiceRecvClient
        ch2 = _FakeVoiceChannel(g, 51, vc_factory=lambda c, cls=None: vc_cls(c, dave_ready=False))
        vsm = VoiceSessionManager()
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
        ):
            vc2 = await vsm.ensure_voice_client(ch2, require_receive=True)
            with self.assertRaises(DaveNotReadyError):
                await vsm.acquire_sink(
                    g.id, vc2, "voice_commands", DiscordAudioSink(allowed_users={1}), dave_ready_timeout_s=0.04
                )
        await vsm.aclose()

    async def test_p03_voice_receiver_without_guild_id_fails_closed(self):
        vc_no_guild = _FakeVC(None, dave_conn=_FakeConnection(1, True, _FakeDaveSession(True, 1)))
        vr = VoiceReceiver(voice_client=vc_no_guild, guild_id=None)
        with self.assertRaises(VoiceClientUnavailableError):
            await vr.setup_receiver()
        self.assertEqual(vc_no_guild.listen_calls, 0)

    async def test_ensure_dave_ready_wait_transition_and_block(self):
        g = _FakeGuild(10)
        ch = _FakeVoiceChannel(g, 100)
        conn = _FakeConnection(proto=1, can_encrypt=False, session=_FakeDaveSession(ready=False, epoch=0))
        vc = _FakeVC(ch, dave_conn=conn)

        with self.assertRaises(DaveNotReadyError):
            await ensure_dave_ready_for_receive(vc, timeout_s=0.08, poll_interval_s=0.02)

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

        conn.dave_session.ready = False
        self.assertFalse(is_dave_ready(vc))
        with self.assertRaises(DaveNotReadyError):
            await ensure_dave_ready_for_receive(vc, timeout_s=0.06, poll_interval_s=0.02)

    async def test_playback_without_and_with_incompatible_voice_recv(self):
        g = _FakeGuild(20)
        std_vc_cls = type("StdVC", (_FakeVC,), {})
        ch = _FakeVoiceChannel(g, 200, vc_factory=lambda c, cls=None: std_vc_cls(c, supports_listen=False))
        vsm = VoiceSessionManager()

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", False), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", None
        ):
            vc = await vsm.ensure_voice_client(ch, require_receive=False)
            self.assertIsNotNone(vc)
            pb_tok = await vsm.acquire_music_playback(g.id, expected_vc=vc)
            vc.play(object())
            self.assertTrue(vc.is_playing())
            vsm.release_playback(g.id, pb_tok, "music")

            with self.assertRaises(VoiceReceiveUnavailableError):
                await vsm.ensure_voice_client(ch, require_receive=True)

            ts = TranslatorSession(g.id, _FakeBot([g]), session_manager=vsm)
            with self.assertRaises(VoiceReceiveUnavailableError):
                await ts.start(ch, text_channel_id=999)
        await vsm.aclose()

    async def test_acquire_sink_blocks_when_dave_not_ready_without_breaking_music(self):
        g = _FakeGuild(30)
        conn = _FakeConnection(proto=1, can_encrypt=False, session=_FakeDaveSession(ready=False, epoch=0))
        vc_cls = base_reg.FakeVoiceRecvClient

        def _factory(c, cls=None):
            return vc_cls(c, hold_play=True, dave_conn=conn)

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
            self.assertTrue(vc.is_playing())
            vsm.release_playback(g.id, pb_tok, "music")
        await vsm.aclose()

    async def test_listen_and_revoke_while_music_plays(self):
        g = _FakeGuild(40)
        conn = _FakeConnection(proto=1, can_encrypt=True, session=_FakeDaveSession(ready=True, epoch=1))
        vc_cls = base_reg.FakeVoiceRecvClient

        def _factory(c, cls=None):
            return vc_cls(c, hold_play=True, dave_conn=conn)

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
        await vsm.aclose()


class TestBlockAListenRacesAndConcurrency(unittest.IsolatedAsyncioTestCase):
    def _build_player(self, user_ids=(7, 8)):
        g = _FakeGuild(500, "RaceGuild")
        ch = _FakeVoiceChannel(
            g, 5000, "VC-Race", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        for uid in user_ids:
            g._members[uid] = _FakeMember(uid, ch)
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        mp = MusicPlayer(bot, session_manager=vsm)
        return mp, vsm, g, ch

    async def test_p02_stop_listen_during_dave_wait_prevents_activation(self):
        mp, vsm, g, ch = self._build_player((7,))
        entered = asyncio.Event()
        release = asyncio.Event()
        orig_acquire = vsm.acquire_sink

        async def _gated_acquire(*args, **kwargs):
            entered.set()
            await release.wait()
            return await orig_acquire(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(vsm, "acquire_sink", side_effect=_gated_acquire), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            start_task = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch))
            await entered.wait()

            stop_msg = await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
            self.assertIn("desactivado", stop_msg)

            release.set()
            start_msg = await start_task
            self.assertIn("cancelada", start_msg)
            self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
            self.assertNotIn(g.id, mp.voice_receivers)
            self.assertIsNone(vsm.get_active_owner(g.id))
        await vsm.aclose()

    async def test_p02_stop_listen_during_join_prevents_receiver_creation(self):
        mp, vsm, g, ch = self._build_player((7,))
        entered = asyncio.Event()
        release = asyncio.Event()
        orig_join = mp.join_voice_channel
        acquire_called = False

        async def _gated_join(*args, **kwargs):
            entered.set()
            await release.wait()
            return await orig_join(*args, **kwargs)

        orig_acquire = vsm.acquire_sink

        async def _spy_acquire(*args, **kwargs):
            nonlocal acquire_called
            acquire_called = True
            return await orig_acquire(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(mp, "join_voice_channel", side_effect=_gated_join), patch.object(
            vsm, "acquire_sink", side_effect=_spy_acquire
        ), patch.object(MusicPlayer, "_voice_command_loop", return_value=None):
            t = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch))
            await entered.wait()
            stop_msg = await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
            self.assertIn("desactivado", stop_msg)
            release.set()
            res = await t
            self.assertIn("cancelada", res)
            self.assertFalse(acquire_called)
            self.assertNotIn(g.id, mp.voice_receivers)
        await vsm.aclose()

    async def test_p02_stale_request_does_not_corrupt_new_session(self):
        mp, vsm, g, ch = self._build_player((7,))
        first_entered = asyncio.Event()
        first_release = asyncio.Event()
        orig_join = mp.join_voice_channel
        calls = 0

        async def _gated_first_join(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_entered.set()
                await first_release.wait()
            return await orig_join(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(mp, "join_voice_channel", side_effect=_gated_first_join), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t1 = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch))
            await first_entered.wait()
            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)

            # Nueva sesión legítima gen=3
            r2 = await mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch)
            self.assertIn("activado", r2)
            gen_new = mp._listen_gen[(g.id, 7)]

            # Liberar la solicitud antigua gen=1 -> NO debe afectar gen=3
            first_release.set()
            r1 = await t1
            self.assertIn("cancelada", r1)
            self.assertEqual(mp._listen_gen[(g.id, 7)], gen_new)
            self.assertTrue(mp.voice_command_mode[g.id][7])
            self.assertIn(g.id, mp.voice_receivers)

            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
        await vsm.aclose()

    async def test_p02_disconnect_revoke_and_cleanup_invalidate_pending(self):
        # (a) Desconexión / reemplazo VC durante handshake
        mp, vsm, g, ch = self._build_player((7,))
        entered = asyncio.Event()
        release = asyncio.Event()
        orig_acquire = vsm.acquire_sink

        async def _gated_acquire(*args, **kwargs):
            entered.set()
            await release.wait()
            return await orig_acquire(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(vsm, "acquire_sink", side_effect=_gated_acquire), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch))
            await entered.wait()
            mp._on_vc_lifecycle_change(g.id, physically_disconnected=True)
            release.set()
            res = await t
            self.assertIn("cancelada", res)
            self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
        await vsm.aclose()

        # (b) Revocación de sink (/translate) durante handshake
        mp2, vsm2, g2, ch2 = self._build_player((7,))
        entered2 = asyncio.Event()
        release2 = asyncio.Event()
        orig_acquire2 = vsm2.acquire_sink

        async def _gated_acquire2(*args, **kwargs):
            entered2.set()
            await release2.wait()
            return await orig_acquire2(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(vsm2, "acquire_sink", side_effect=_gated_acquire2), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t2 = asyncio.create_task(mp2.start_voice_command_mode(7, guild_id=g2.id, voice_channel=ch2))
            await entered2.wait()
            mp2._on_voice_sink_revoked(g2.id)
            release2.set()
            res2 = await t2
            self.assertIn("cancelada", res2)
            self.assertFalse(mp2.voice_command_mode.get(g2.id, {}).get(7, False))
        await vsm2.aclose()

        # (c) MusicPlayer.cleanup() durante handshake
        mp3, vsm3, g3, ch3 = self._build_player((7,))
        entered3 = asyncio.Event()
        release3 = asyncio.Event()
        orig_join3 = mp3.join_voice_channel

        async def _gated_join3(*args, **kwargs):
            entered3.set()
            await release3.wait()
            return await orig_join3(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(mp3, "join_voice_channel", side_effect=_gated_join3), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t3 = asyncio.create_task(mp3.start_voice_command_mode(7, guild_id=g3.id, voice_channel=ch3))
            await entered3.wait()
            await mp3.cleanup()
            release3.set()
            res3 = await t3
            self.assertIn("cancelada", res3)
            self.assertFalse(mp3.voice_command_mode.get(g3.id, {}).get(7, False))
        await vsm3.aclose()

    async def test_p02_stop_u1_preserves_u2_and_music(self):
        mp, vsm, g, ch = self._build_player((7, 8))
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", return_value=None):
            await mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch)
            await mp.start_voice_command_mode(8, guild_id=g.id, voice_channel=ch)
            pb = await vsm.acquire_music_playback(g.id, expected_vc=mp.voice_clients[g.id])
            mp.voice_clients[g.id].play(object())

            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
            self.assertFalse(mp.voice_command_mode[g.id][7])
            self.assertTrue(mp.voice_command_mode[g.id][8])
            self.assertIn(g.id, mp.voice_receivers)
            self.assertTrue(mp.voice_clients[g.id].is_playing())
            self.assertEqual(mp.voice_receivers[g.id]._sink.get_allowed_users(), {8})

            vsm.release_playback(g.id, pb, "music")
            await mp.stop_voice_command_mode(guild_id=g.id, user_id=8)
        await vsm.aclose()

    async def test_p12_concurrent_listen_two_users_single_acquire_no_partial_sink(self):
        mp, vsm, g, ch = self._build_player((7, 8))
        entered = asyncio.Event()
        release = asyncio.Event()
        orig_acquire = vsm.acquire_sink
        acquire_count = 0

        async def _gated_acquire(*args, **kwargs):
            nonlocal acquire_count
            acquire_count += 1
            entered.set()
            await release.wait()
            return await orig_acquire(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(vsm, "acquire_sink", side_effect=_gated_acquire), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t1 = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch))
            await entered.wait()
            # Mientras u1 espera acquire_sink, ningún receptor parcial está publicado
            self.assertNotIn(g.id, mp.voice_receivers)

            t2 = asyncio.create_task(mp.start_voice_command_mode(8, guild_id=g.id, voice_channel=ch))
            await asyncio.sleep(0)
            self.assertNotIn(g.id, mp.voice_receivers)

            release.set()
            r1, r2 = await asyncio.gather(t1, t2)
            self.assertIn("activado", r1)
            self.assertIn("activado", r2)
            self.assertEqual(acquire_count, 1)
            self.assertEqual(mp.voice_receivers[g.id]._sink.get_allowed_users(), {7, 8})

            await mp.stop_voice_command_mode(guild_id=g.id)
        await vsm.aclose()

    async def test_p12_concurrent_listen_same_user_invalidates_older(self):
        mp, vsm, g, ch = self._build_player((7,))
        first_entered = asyncio.Event()
        first_release = asyncio.Event()
        orig_join = mp.join_voice_channel
        n = 0

        async def _gated_first(*args, **kwargs):
            nonlocal n
            n += 1
            if n == 1:
                first_entered.set()
                await first_release.wait()
            return await orig_join(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(mp, "join_voice_channel", side_effect=_gated_first), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t1 = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch))
            await first_entered.wait()
            r2 = await mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch)
            self.assertIn("activado", r2)
            first_release.set()
            r1 = await t1
            self.assertIn("cancelada", r1)
            self.assertTrue(mp.voice_command_mode[g.id][7])
            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
        await vsm.aclose()

    async def test_p12_u1_failure_or_cancel_does_not_block_u2(self):
        mp, vsm, g, ch = self._build_player((7, 8))
        entered = asyncio.Event()
        release = asyncio.Event()
        orig_acquire = vsm.acquire_sink
        calls = 0

        async def _fail_first(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await release.wait()
                raise DaveNotReadyError("handshake failed")
            return await orig_acquire(*args, **kwargs)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(vsm, "acquire_sink", side_effect=_fail_first), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t1 = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch))
            await entered.wait()
            t2 = asyncio.create_task(mp.start_voice_command_mode(8, guild_id=g.id, voice_channel=ch))
            await asyncio.sleep(0)
            release.set()
            r1, r2 = await asyncio.gather(t1, t2)
            self.assertIn("handshake failed", r1)
            self.assertIn("activado", r2)
            self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
            self.assertTrue(mp.voice_command_mode[g.id][8])
            self.assertEqual(mp.voice_receivers[g.id]._sink.get_allowed_users(), {8})
            await mp.stop_voice_command_mode(guild_id=g.id, user_id=8)
        await vsm.aclose()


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


def _unwrap_cmd_cb(cmd):
    return getattr(cmd, "callback", cmd)


def _call_cog_cb(cmd, cog, interaction):
    cb = _unwrap_cmd_cb(cmd)
    if getattr(cb, "__self__", None) is not None:
        return cb(interaction)
    return cb(cog, interaction)


class _FakeInteractionResponse:
    def __init__(self, defer_entered: asyncio.Event | None = None, defer_release: asyncio.Event | None = None):
        self._done = False
        self.messages: list[tuple[str, bool]] = []
        self._defer_entered = defer_entered
        self._defer_release = defer_release

    def is_done(self) -> bool:
        return self._done

    async def defer(self, *, thinking: bool = False):
        if self._defer_entered is not None:
            self._defer_entered.set()
        if self._defer_release is not None:
            await self._defer_release.wait()
        self._done = True

    async def send_message(self, content: str, *, ephemeral: bool = False):
        self._done = True
        self.messages.append((content, ephemeral))


class _FakeFollowup:
    def __init__(self):
        self.messages: list[tuple[str, bool]] = []

    async def send(self, content: str, *, ephemeral: bool = False):
        self.messages.append((content, ephemeral))


class _FakeInteraction:
    def __init__(
        self,
        guild_id: int,
        channel_id: int,
        user: _FakeMember,
        *,
        defer_entered: asyncio.Event | None = None,
        defer_release: asyncio.Event | None = None,
    ):
        self.guild_id = guild_id
        self.channel_id = channel_id
        self.user = user
        self.response = _FakeInteractionResponse(defer_entered, defer_release)
        self.followup = _FakeFollowup()


class _FakeCtx:
    def __init__(self, guild: _FakeGuild, channel_id: int, author: _FakeMember):
        self.guild = guild
        self.channel = types.SimpleNamespace(id=channel_id)
        self.author = author
        self.messages: list[str] = []

    async def send(self, content: str):
        self.messages.append(content)


class TestBlockARound3BotHandlersP04(unittest.IsolatedAsyncioTestCase):
    def _build_env(self):
        import modules.bot_client as bc

        g = _FakeGuild(700, "HandlersGuild")
        ch = _FakeVoiceChannel(
            g, 7000, "VC-Handlers", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        member = _FakeMember(7, ch)
        g._members[7] = member
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        mp = MusicPlayer(bot, session_manager=vsm)
        return bc, mp, vsm, g, ch, member

    async def test_p04_slash_listen_stop_during_join_single_join_and_no_text_channel_leak(self):
        bc, mp, vsm, g, ch, member = self._build_env()
        entered = asyncio.Event()
        release = asyncio.Event()
        join_calls = 0
        orig_join = mp.join_voice_channel

        async def _gated_join(*args, **kwargs):
            nonlocal join_calls
            join_calls += 1
            entered.set()
            await release.wait()
            return await orig_join(*args, **kwargs)

        slash_listen_cb = _unwrap_cmd_cb(bc.slash_listen)
        slash_stop_cb = _unwrap_cmd_cb(bc.slash_stop_listen)

        inter_start = _FakeInteraction(g.id, 9001, member)
        inter_stop = _FakeInteraction(g.id, 9002, member)

        with patch.object(bc, "music_player", mp), patch(
            "utils.voice_session_manager.HAS_VOICE_RECV", True
        ), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(mp, "join_voice_channel", side_effect=_gated_join), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t_start = asyncio.create_task(slash_listen_cb(inter_start))
            await entered.wait()
            await slash_stop_cb(inter_stop)
            self.assertIn("desactivado", inter_stop.followup.messages[0][0])

            release.set()
            await t_start
            self.assertEqual(join_calls, 1)
            self.assertIn("cancelada", inter_start.followup.messages[0][0])
            self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
            self.assertNotIn(g.id, mp._voice_text_channels)
            self.assertEqual(mp._pending_listen_requests, {})
        await vsm.aclose()

    async def test_p04_slash_listen_stop_during_defer_skips_join(self):
        bc, mp, vsm, g, _ch, member = self._build_env()
        defer_entered = asyncio.Event()
        defer_release = asyncio.Event()
        join_calls = 0

        async def _spy_join(*args, **kwargs):
            nonlocal join_calls
            join_calls += 1
            return True

        slash_listen_cb = _unwrap_cmd_cb(bc.slash_listen)
        slash_stop_cb = _unwrap_cmd_cb(bc.slash_stop_listen)
        inter_start = _FakeInteraction(
            g.id, 9001, member, defer_entered=defer_entered, defer_release=defer_release
        )
        inter_stop = _FakeInteraction(g.id, 9002, member)

        with patch.object(bc, "music_player", mp), patch.object(
            mp, "join_voice_channel", side_effect=_spy_join
        ):
            t_start = asyncio.create_task(slash_listen_cb(inter_start))
            await defer_entered.wait()
            await slash_stop_cb(inter_stop)
            self.assertIn("desactivado", inter_stop.followup.messages[0][0])

            defer_release.set()
            await t_start
            self.assertEqual(join_calls, 0)
            self.assertIn("cancelada", inter_start.followup.messages[0][0])
            self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
            self.assertNotIn(g.id, mp._voice_text_channels)
            self.assertEqual(mp._pending_listen_requests, {})
        await vsm.aclose()

    async def test_p04_prefix_listen_stop_during_join_single_join(self):
        bc, mp, vsm, g, _ch, member = self._build_env()
        entered = asyncio.Event()
        release = asyncio.Event()
        join_calls = 0
        orig_join = mp.join_voice_channel

        async def _gated_join(*args, **kwargs):
            nonlocal join_calls
            join_calls += 1
            entered.set()
            await release.wait()
            return await orig_join(*args, **kwargs)

        prefix_listen_cb = _unwrap_cmd_cb(bc.listen)
        prefix_stop_cb = _unwrap_cmd_cb(bc.stop_listen)
        ctx_start = _FakeCtx(g, 9003, member)
        ctx_stop = _FakeCtx(g, 9004, member)

        with patch.object(bc, "music_player", mp), patch(
            "utils.voice_session_manager.HAS_VOICE_RECV", True
        ), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(mp, "join_voice_channel", side_effect=_gated_join), patch.object(
            MusicPlayer, "_voice_command_loop", return_value=None
        ):
            t_start = asyncio.create_task(prefix_listen_cb(ctx_start))
            await entered.wait()
            await prefix_stop_cb(ctx_stop)
            self.assertIn("desactivado", ctx_stop.messages[0])

            release.set()
            await t_start
            self.assertEqual(join_calls, 1)
            self.assertIn("cancelada", ctx_start.messages[0])
            self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
            self.assertNotIn(g.id, mp._voice_text_channels)
            self.assertEqual(mp._pending_listen_requests, {})
        await vsm.aclose()

    async def test_p04_stale_slash_stop_suspended_in_defer_does_not_kill_newer_listen(self):
        bc, mp, vsm, g, _ch, member = self._build_env()
        stop_defer_entered = asyncio.Event()
        stop_defer_release = asyncio.Event()
        slash_listen_cb = _unwrap_cmd_cb(bc.slash_listen)
        slash_stop_cb = _unwrap_cmd_cb(bc.slash_stop_listen)

        with patch.object(bc, "music_player", mp), patch(
            "utils.voice_session_manager.HAS_VOICE_RECV", True
        ), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", return_value=None):
            inter_1 = _FakeInteraction(g.id, 9101, member)
            await slash_listen_cb(inter_1)
            self.assertTrue(mp.voice_command_mode[g.id][7])

            inter_stop = _FakeInteraction(
                g.id, 9102, member, defer_entered=stop_defer_entered, defer_release=stop_defer_release
            )
            t_stop = asyncio.create_task(slash_stop_cb(inter_stop))
            await stop_defer_entered.wait()

            # Mientras /stop_listen espera su defer(), llega un nuevo /listen legítimo
            inter_2 = _FakeInteraction(g.id, 9103, member)
            await slash_listen_cb(inter_2)
            gen_after_new = mp._listen_gen[(g.id, 7)]
            self.assertTrue(mp.voice_command_mode[g.id][7])
            self.assertIn(g.id, mp.voice_receivers)

            # Reanudar /stop_listen antiguo -> NO debe desactivar la sesión nueva
            stop_defer_release.set()
            await t_stop
            self.assertEqual(mp._listen_gen[(g.id, 7)], gen_after_new)
            self.assertTrue(mp.voice_command_mode[g.id][7])
            self.assertIn(g.id, mp.voice_receivers)

            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
        await vsm.aclose()


class TestBlockARound3SinkOwnerProtectionP05(unittest.IsolatedAsyncioTestCase):
    async def test_p05_cancelled_listen_preserves_translator_owner_and_deferred_disconnect(self):
        g = _FakeGuild(800, "OwnerGuild")
        vc_cls = base_reg.FakeVoiceRecvClient
        conn = _FakeConnection(proto=1, can_encrypt=False, session=_FakeDaveSession(ready=False, epoch=0))

        def _factory(c, cls=None):
            obj = vc_cls(c, hold_play=True, dave_conn=conn)
            obj.listen_calls = 0
            orig_listen = obj.listen

            def _spy_listen(sink):
                obj.listen_calls += 1
                return orig_listen(sink)

            obj.listen = _spy_listen
            return obj

        ch = _FakeVoiceChannel(g, 8000, "VC-Owner", vc_factory=_factory)
        g._members[7] = _FakeMember(7, ch)
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        mp = MusicPlayer(bot, session_manager=vsm)

        revoked_calls = 0

        def _on_tr_revoked():
            nonlocal revoked_calls
            revoked_calls += 1

        tr_sink = types.SimpleNamespace(cleanup=lambda: None)
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
        ), patch.object(MusicPlayer, "_voice_command_loop", return_value=None):
            vc = await vsm.ensure_voice_client(ch, require_receive=True)
            # Translator adquiere inicialmente con DAVE listo
            conn.dave_session.ready = True
            conn.can_encrypt = True
            tr_tok = await vsm.acquire_sink(g.id, vc, "translator", tr_sink, on_revoked=_on_tr_revoked)
            self.assertEqual(vc.listen_calls, 1)

            # Poner DAVE en renegociación para retener /listen en ensure_dave_ready_for_receive
            conn.dave_session.ready = False
            conn.can_encrypt = False
            dave_entered = asyncio.Event()
            dave_release = asyncio.Event()

            import utils.voice_session_manager as vsm_mod

            orig_ensure_dave = vsm_mod.ensure_dave_ready_for_receive

            async def _gated_ensure_dave(*args, **kwargs):
                # Registrar desconexión diferida pendiente una vez pasada la conexión inicial
                # para verificar que la revalidación bajo lock en acquire_sink() NO la cancela.
                vsm._deferred_disconnects[g.id] = (999, vc, lambda _c: None)
                dave_entered.set()
                await dave_release.wait()
                return await orig_ensure_dave(*args, **kwargs)

            with patch.object(vsm_mod, "ensure_dave_ready_for_receive", side_effect=_gated_ensure_dave):
                t_listen = asyncio.create_task(
                    mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch)
                )
                await dave_entered.wait()

                # Cancelar /listen mientras espera DAVE
                stop_msg = await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
                self.assertIn("desactivado", stop_msg)

                # Terminar espera DAVE con sesión lista -> NO debe revocar al traductor
                conn.dave_session.ready = True
                conn.can_encrypt = True
                dave_release.set()
                listen_msg = await t_listen

            self.assertIn("cancelada", listen_msg)
            self.assertEqual(revoked_calls, 0)
            self.assertEqual(vc.listen_calls, 1)
            self.assertEqual(vc.stop_listening_calls, 0)
            self.assertEqual(vsm.get_active_owner(g.id), "translator")
            self.assertEqual(vsm.get_active_token(g.id), tr_tok)
            self.assertIn(g.id, vsm._deferred_disconnects)

            vsm._deferred_disconnects.pop(g.id, None)
            vsm.release_sink(g.id, tr_tok, vc)
        await vsm.aclose()

    async def test_p05_cancelled_translator_start_preserves_voice_commands_owner(self):
        g = _FakeGuild(801, "OwnerGuildTr")
        vc_cls = base_reg.FakeVoiceRecvClient
        ch = _FakeVoiceChannel(g, 8010, "VC-OwnerTr", vc_factory=lambda c, cls=None: vc_cls(c, hold_play=True))
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()

        vc_revoked = 0

        def _on_vc_revoked():
            nonlocal vc_revoked
            vc_revoked += 1

        vc_sink = DiscordAudioSink(allowed_users={99})
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
        ):
            vc = await vsm.ensure_voice_client(ch, require_receive=True)
            vc_tok = await vsm.acquire_sink(
                g.id, vc, "voice_commands", vc_sink, on_revoked=_on_vc_revoked
            )
            sess = TranslatorSession(g.id, bot, session_manager=vsm)

            dave_entered = asyncio.Event()
            dave_release = asyncio.Event()
            import utils.voice_session_manager as vsm_mod

            orig_ensure_dave = vsm_mod.ensure_dave_ready_for_receive

            async def _gated_ensure_dave(*args, **kwargs):
                dave_entered.set()
                await dave_release.wait()
                return await orig_ensure_dave(*args, **kwargs)

            with patch.object(vsm_mod, "ensure_dave_ready_for_receive", side_effect=_gated_ensure_dave):
                t_tr = asyncio.create_task(sess.start(ch, text_channel_id=555))
                await dave_entered.wait()
                await sess.stop()
                dave_release.set()
                with self.assertRaises(vsm_mod.SinkAcquisitionCancelledError):
                    await t_tr

            self.assertEqual(vc_revoked, 0)
            self.assertEqual(vsm.get_active_owner(g.id), "voice_commands")
            self.assertEqual(vsm.get_active_token(g.id), vc_tok)
            self.assertFalse(sess._listening_active)
            self.assertIsNone(sess._tts_task)
            self.assertIsNone(sess._text_channel_id)
            vsm.release_sink(g.id, vc_tok, vc)
        await vsm.aclose()


class TestBlockARound3RepeatedListenP14(unittest.IsolatedAsyncioTestCase):
    def _build_env(self):
        g = _FakeGuild(900, "RepeatGuild")
        ch1 = _FakeVoiceChannel(
            g, 9001, "VC-1", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        ch2 = _FakeVoiceChannel(
            g, 9002, "VC-2", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        member = _FakeMember(7, ch1)
        g._members[7] = member
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        mp = MusicPlayer(bot, session_manager=vsm)
        return mp, vsm, g, ch1, ch2, member

    async def _hold_loop(self, _gid, _uid, *, listen_gen=None):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise

    async def test_p14_repeated_listen_same_channel_is_idempotent(self):
        mp, vsm, g, ch1, _ch2, _m = self._build_env()
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", side_effect=self._hold_loop):
            r1 = await mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch1, text_channel_id=101)
            self.assertIn("activado", r1)
            gen1 = mp._listen_gen[(g.id, 7)]
            task1 = mp._voice_command_tasks[(g.id, 7)]
            rec1 = mp.voice_receivers[g.id]
            tok1 = vsm.get_active_token(g.id)

            join_spy_calls = 0
            acq_spy_calls = 0

            async def _no_join(*a, **k):
                nonlocal join_spy_calls
                join_spy_calls += 1
                return True

            async def _no_acq(*a, **k):
                nonlocal acq_spy_calls
                acq_spy_calls += 1
                return 999

            with patch.object(mp, "join_voice_channel", side_effect=_no_join), patch.object(
                vsm, "acquire_sink", side_effect=_no_acq
            ):
                r2 = await mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch1, text_channel_id=101)
                self.assertIn("ya está activado", r2)

            self.assertEqual(join_spy_calls, 0)
            self.assertEqual(acq_spy_calls, 0)
            self.assertEqual(mp._listen_gen[(g.id, 7)], gen1)
            self.assertIs(mp._voice_command_tasks[(g.id, 7)], task1)
            self.assertFalse(task1.done())
            self.assertIs(mp.voice_receivers[g.id], rec1)
            self.assertTrue(mp.voice_command_mode[g.id][7])
            self.assertEqual(rec1._sink.get_allowed_users(), {7})
            self.assertEqual(vsm.get_active_owner(g.id), "voice_commands")
            self.assertEqual(vsm.get_active_token(g.id), tok1)
            self.assertEqual(mp._pending_listen_requests, {})

            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
        await vsm.aclose()

    async def test_p14_second_listen_failure_or_cancel_keeps_prior_active_session(self):
        mp, vsm, g, ch1, _ch2, _m = self._build_env()
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", side_effect=self._hold_loop):
            await mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch1, text_channel_id=201)
            gen1 = mp._listen_gen[(g.id, 7)]
            task1 = mp._voice_command_tasks[(g.id, 7)]
            tok1 = vsm.get_active_token(g.id)

            # Forzar fallo de conexión en una segunda solicitud simulando receptor no listo para saltar fast-path
            orig_has_active = mp._has_active_valid_listen_session
            with patch.object(mp, "_has_active_valid_listen_session", return_value=False), patch.object(
                mp, "join_voice_channel", side_effect=DaveNotReadyError("reconnect fail")
            ):
                r_fail = await mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch1, text_channel_id=202)
                self.assertIn("reconnect fail", r_fail)

            self.assertEqual(mp._listen_gen[(g.id, 7)], gen1)
            self.assertIs(mp._voice_command_tasks[(g.id, 7)], task1)
            self.assertFalse(task1.done())
            self.assertTrue(mp.voice_command_mode[g.id][7])
            self.assertEqual(mp._voice_text_channels[g.id], 201)
            self.assertEqual(vsm.get_active_token(g.id), tok1)
            self.assertEqual(mp._pending_listen_requests, {})

            # Segunda solicitud cancelada durante inicialización sin tocar la primera
            entered = asyncio.Event()
            release = asyncio.Event()

            async def _slow_join(*a, **k):
                entered.set()
                await release.wait()
                return True

            with patch.object(mp, "_has_active_valid_listen_session", return_value=False), patch.object(
                mp, "join_voice_channel", side_effect=_slow_join
            ):
                t2 = asyncio.create_task(
                    mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch1, text_channel_id=203)
                )
                await entered.wait()
                # Reemplazar por un ticket nuevo que se libera sin activar -> cancela t2 sin subir gen1
                ticket_prev = mp._pending_listen_requests[(g.id, 7)]
                ticket_prev.cancelled = True
                release.set()
                r_cancel = await t2
                self.assertIn("cancelada", r_cancel)

            self.assertEqual(mp._listen_gen[(g.id, 7)], gen1)
            self.assertTrue(orig_has_active(g.id, 7, ch1.id))
            self.assertEqual(mp._voice_text_channels[g.id], 201)
            self.assertEqual(mp._pending_listen_requests, {})
            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
        await vsm.aclose()

    async def test_p14_channel_switch_sink_fail_disconnect_and_cleanup(self):
        # (a) Cambio de canal durante solicitud pendiente -> cancelada fail-closed
        mp, vsm, g, ch1, ch2, member = self._build_env()
        entered = asyncio.Event()
        release = asyncio.Event()
        orig_join = mp.join_voice_channel

        async def _gated_join(*a, **k):
            entered.set()
            await release.wait()
            return await orig_join(*a, **k)

        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(mp, "join_voice_channel", side_effect=_gated_join), patch.object(
            MusicPlayer, "_voice_command_loop", side_effect=self._hold_loop
        ):
            t = asyncio.create_task(mp.start_voice_command_mode(7, guild_id=g.id, voice_channel=ch1))
            await entered.wait()
            member.voice.channel = ch2
            release.set()
            res = await t
            self.assertIn("cancelada", res)
            self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
            self.assertEqual(mp._pending_listen_requests, {})
        await vsm.aclose()

        # (b) Fallo de instalación del sink existiendo receptor previo -> sin estados huérfanos
        mp2, vsm2, g2, ch1_b, _ch2_b, _m2 = self._build_env()
        with patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", side_effect=self._hold_loop):
            await mp2.start_voice_command_mode(7, guild_id=g2.id, voice_channel=ch1_b)
            # Invalidar receptor simulado y fallar acquire_sink
            mp2.voice_receivers[g2.id]._state = "FAILED"
            with patch.object(vsm2, "acquire_sink", side_effect=DaveNotReadyError("sink boom")):
                r_err = await mp2.start_voice_command_mode(7, guild_id=g2.id, voice_channel=ch1_b)
                self.assertIn("sink boom", r_err)
            self.assertEqual(mp2._pending_listen_requests, {})
            self.assertNotIn(g2.id, mp2.voice_receivers)
            # Limpieza final por desconexión y cleanup
            await mp2.cleanup()
            self.assertEqual(mp2._pending_listen_requests, {})
            self.assertEqual(mp2._voice_command_tasks, {})
            self.assertFalse(mp2.voice_command_mode.get(g2.id, {}).get(7, False))
            self.assertIsNone(vsm2.get_active_owner(g2.id))
        await vsm2.aclose()


class _FailingDeferResponse:
    def __init__(self, exc: BaseException):
        self._exc = exc
        self._done = False

    def is_done(self) -> bool:
        return self._done

    async def defer(self, *, thinking: bool = False):
        raise self._exc

    async def send_message(self, content: str, *, ephemeral: bool = False):
        self._done = True


class TestBlockARound4RevocationAndTranslator(unittest.IsolatedAsyncioTestCase):
    def _build_listen_env(self):
        import modules.bot_client as bc

        g = _FakeGuild(1000, "R4ListenGuild")
        ch = _FakeVoiceChannel(
            g, 10001, "VC-R4", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        member = _FakeMember(7, ch)
        g._members[7] = member
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        mp = MusicPlayer(bot, session_manager=vsm)
        return bc, mp, vsm, g, ch, member

    async def _hold_loop(self, _gid, _uid, *, listen_gen=None):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise

    def _build_translator_env(self, gid: int = 1100):
        from translator import commands as tr_cmds, manager as tr_mgr

        g = _FakeGuild(gid, f"R4TrGuild-{gid}")
        ch = _FakeVoiceChannel(
            g, gid * 10 + 1, "VC-R4Tr", vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True)
        )
        m1 = _FakeMember(11, ch)
        m2 = _FakeMember(22, ch)
        g._members[11] = m1
        g._members[22] = m2
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        cog = tr_cmds.TranslatorCog(bot)
        # Limpiar estado global del módulo antes de cada caso
        tr_mgr._sessions.clear()
        tr_mgr._pending_translate_joins.clear()
        tr_mgr._translate_user_gen.clear()
        return tr_cmds, tr_mgr, cog, bot, vsm, g, ch, m1, m2

    async def test_p06_slash_stop_listen_defer_error_and_cancelled_revokes_and_rejects_pcm(self):
        pcm_chunk = b"\x01\x02" * 1920  # 3840 bytes (20ms PCM estéreo 48kHz)
        for defer_exc in (RuntimeError("discord defer boom"), asyncio.CancelledError("defer cancelled")):
            bc, mp, vsm, g, _ch, member = self._build_listen_env()
            slash_listen_cb = _unwrap_cmd_cb(bc.slash_listen)
            slash_stop_cb = _unwrap_cmd_cb(bc.slash_stop_listen)

            with patch.object(bc, "music_player", mp), patch(
                "utils.voice_session_manager.HAS_VOICE_RECV", True
            ), patch(
                "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
            ), patch.object(MusicPlayer, "_voice_command_loop", side_effect=self._hold_loop):
                inter_start = _FakeInteraction(g.id, 7701, member)
                await slash_listen_cb(inter_start)
                sink = mp.voice_receivers[g.id]._sink
                self.assertIsNotNone(sink)
                self.assertIn(7, sink.get_allowed_users())

                inter_stop = _FakeInteraction(g.id, 7702, member)
                inter_stop.response = _FailingDeferResponse(defer_exc)

                if isinstance(defer_exc, asyncio.CancelledError):
                    with self.assertRaises(asyncio.CancelledError):
                        await slash_stop_cb(inter_stop)
                else:
                    await slash_stop_cb(inter_stop)

                self.assertFalse(mp.voice_command_mode.get(g.id, {}).get(7, False))
                self.assertNotIn(7, sink.get_allowed_users())
                self.assertEqual(sink.get_buffer_size(7), 0)
                # write() debe rechazar cualquier PCM posterior a la revocación
                sink.write(types.SimpleNamespace(id=7), types.SimpleNamespace(pcm=pcm_chunk))
                self.assertEqual(sink.get_buffer_size(7), 0)
                self.assertNotIn(g.id, mp.voice_receivers)
                self.assertIsNone(vsm.get_active_owner(g.id))
            await vsm.aclose()

    async def test_p06_stale_stop_listen_with_failed_or_suspended_defer_does_not_revoke_newer_listen(self):
        pcm_chunk = b"\x03\x04" * 1920
        bc, mp, vsm, g, _ch, member = self._build_listen_env()
        slash_listen_cb = _unwrap_cmd_cb(bc.slash_listen)
        slash_stop_cb = _unwrap_cmd_cb(bc.slash_stop_listen)
        stop_entered = asyncio.Event()
        stop_release = asyncio.Event()

        class _FailAfterWaitResponse(_FakeInteractionResponse):
            async def defer(self, *, thinking: bool = False):
                stop_entered.set()
                await stop_release.wait()
                raise RuntimeError("late discord error")

        with patch.object(bc, "music_player", mp), patch(
            "utils.voice_session_manager.HAS_VOICE_RECV", True
        ), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ), patch.object(MusicPlayer, "_voice_command_loop", side_effect=self._hold_loop):
            await slash_listen_cb(_FakeInteraction(g.id, 7801, member))

            inter_stop = _FakeInteraction(g.id, 7802, member)
            inter_stop.response = _FailAfterWaitResponse()
            t_stop = asyncio.create_task(slash_stop_cb(inter_stop))
            await stop_entered.wait()

            # Nueva escucha legítima mientras el stop anterior sigue suspendido en defer()
            await slash_listen_cb(_FakeInteraction(g.id, 7803, member))
            gen_new = mp._listen_gen[(g.id, 7)]
            sink_new = mp.voice_receivers[g.id]._sink

            stop_release.set()
            await t_stop

            self.assertEqual(mp._listen_gen[(g.id, 7)], gen_new)
            self.assertTrue(mp.voice_command_mode[g.id][7])
            self.assertIn(7, sink_new.get_allowed_users())
            sink_new.write(types.SimpleNamespace(id=7), types.SimpleNamespace(pcm=pcm_chunk))
            self.assertEqual(sink_new.get_buffer_size(7), len(pcm_chunk))

            await mp.stop_voice_command_mode(guild_id=g.id, user_id=7)
        await vsm.aclose()

    async def test_p07_translate_leave_during_defer_prefs_connect_and_dave_wait(self):
        # Probar los 4 puntos de suspensión: defer, get_user_settings, ensure_voice_client y acquire_sink (DAVE)
        for stage in ("defer", "prefs", "connect", "dave"):
            tr_cmds, tr_mgr, cog, bot, vsm, g, ch, m1, _m2 = self._build_translator_env(1110 + len(stage))
            join_cb = cog.translate_join
            leave_cb = cog.translate_leave
            entered = asyncio.Event()
            release = asyncio.Event()
            vc_cls = base_reg.FakeVoiceRecvClient

            async def _prefs(uid):
                if stage == "prefs":
                    entered.set()
                    await release.wait()
                return {"target_lang": "en", "save_history": 0}

            orig_ensure_vc = vsm.ensure_voice_client

            async def _gated_ensure_vc(*a, **k):
                if stage == "connect":
                    entered.set()
                    await release.wait()
                return await orig_ensure_vc(*a, **k)

            orig_acquire = vsm.acquire_sink

            async def _gated_acquire(*a, **k):
                if stage == "dave":
                    entered.set()
                    await release.wait()
                return await orig_acquire(*a, **k)

            inter_join = _FakeInteraction(
                g.id,
                5001,
                m1,
                defer_entered=entered if stage == "defer" else None,
                defer_release=release if stage == "defer" else None,
            )
            inter_leave = _FakeInteraction(g.id, 5002, m1)

            with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
                tr_mgr, "init_db", new_callable=AsyncMock
            ), patch.object(
                tr_cmds, "get_user_settings", side_effect=_prefs
            ), patch.object(vsm, "ensure_voice_client", side_effect=_gated_ensure_vc), patch.object(
                vsm, "acquire_sink", side_effect=_gated_acquire
            ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
                "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
            ):
                t_join = asyncio.create_task(_call_cog_cb(join_cb, cog, inter_join))
                await entered.wait()
                await _call_cog_cb(leave_cb, cog, inter_leave)
                release.set()
                await t_join

            self.assertIn("cancelada", inter_join.followup.messages[0][0])
            self.assertEqual(tr_mgr._pending_translate_joins, {})
            self.assertIsNone(vsm.get_active_owner(g.id))
            self.assertNotIn(g.id, tr_mgr._sessions)
            self.assertNotIn(g.id, vsm._active_owners)
            self.assertNotIn(g.id, vsm._active_tokens)
            self.assertNotIn(g.id, vsm._active_sinks)
            await tr_mgr.close_all_sessions()
            await vsm.aclose()

    async def test_p15_two_concurrent_translate_joins_inverted_completion_order(self):
        tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2 = self._build_translator_env(1200)
        join_cb = cog.translate_join
        first_entered = asyncio.Event()
        first_release = asyncio.Event()
        vc_cls = base_reg.FakeVoiceRecvClient
        ensure_calls = 0
        acquire_calls = 0
        orig_ensure_vc = vsm.ensure_voice_client
        orig_acquire = vsm.acquire_sink

        async def _gated_ensure(*a, **k):
            nonlocal ensure_calls
            ensure_calls += 1
            if ensure_calls == 1:
                first_entered.set()
                await first_release.wait()
            return await orig_ensure_vc(*a, **k)

        async def _spy_acquire(*a, **k):
            nonlocal acquire_calls
            acquire_calls += 1
            return await orig_acquire(*a, **k)

        with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
            tr_mgr, "init_db", new_callable=AsyncMock
        ), patch.object(
            tr_cmds, "get_user_settings", return_value={"target_lang": "en", "save_history": 0}
        ), patch.object(vsm, "ensure_voice_client", side_effect=_gated_ensure), patch.object(
            vsm, "acquire_sink", side_effect=_spy_acquire
        ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
        ):
            t1 = asyncio.create_task(_call_cog_cb(join_cb, cog, _FakeInteraction(g.id, 6001, m1)))
            await first_entered.wait()
            # El segundo usuario termina ANTES que el primero (orden invertido)
            inter2 = _FakeInteraction(g.id, 6002, m2)
            await _call_cog_cb(join_cb, cog, inter2)
            sess = tr_mgr._sessions[g.id]
            tok_after_u2 = sess._session_token
            self.assertTrue(sess.is_active)
            self.assertEqual(sess._active_users, {22})

            first_release.set()
            await t1

            # Ambos autorizados sobre el MISMO sink único y MISMO token
            self.assertEqual(acquire_calls, 1)
            self.assertTrue(sess.is_active)
            self.assertEqual(sess._active_users, {11, 22})
            self.assertEqual(sess._session_token, tok_after_u2)
            self.assertEqual(vsm.get_active_owner(g.id), "translator")
            self.assertEqual(vsm.get_active_token(g.id), tok_after_u2)
            self.assertEqual(tr_mgr._pending_translate_joins, {})

        await tr_mgr.close_all_sessions()
        await vsm.aclose()

    async def test_p15_stale_start_cancellation_or_error_after_new_token_preserves_active_session(self):
        for stale_exc in (
            asyncio.CancelledError("stale cancelled"),
            RuntimeError("stale boom"),
        ):
            _tr_cmds, tr_mgr, _cog, bot, vsm, g, ch, _m1, _m2 = self._build_translator_env(1300)
            vc_cls = base_reg.FakeVoiceRecvClient
            sess = TranslatorSession(g.id, bot, session_manager=vsm)
            first_entered = asyncio.Event()
            first_release = asyncio.Event()
            ensure_calls = 0
            orig_ensure_vc = vsm.ensure_voice_client

            async def _gated_ensure(*a, **k):
                nonlocal ensure_calls
                ensure_calls += 1
                if ensure_calls == 1:
                    first_entered.set()
                    await first_release.wait()
                    raise stale_exc
                return await orig_ensure_vc(*a, **k)

            with patch.object(vsm, "ensure_voice_client", side_effect=_gated_ensure), patch(
                "utils.voice_session_manager.HAS_VOICE_RECV", True
            ), patch("utils.voice_session_manager.VoiceRecvClientCls", vc_cls):
                t_old = asyncio.create_task(sess.start(ch, text_channel_id=10, user_id=11))
                await first_entered.wait()

                # Nueva solicitud completa primero y publica su token y sink
                await sess.start(ch, text_channel_id=20, user_id=22)
                tok_new = sess._session_token
                sink_new = sess.sink
                self.assertTrue(sess.is_active)
                self.assertIsNotNone(tok_new)

                # Liberar la solicitud antigua para que falle/se cancele DESPUÉS de publicar tok_new
                first_release.set()
                with self.assertRaises(type(stale_exc)):
                    await t_old

                # El estado activo nuevo permanece 100% intacto y consistente con VSM
                self.assertTrue(sess.is_active)
                self.assertEqual(sess._session_token, tok_new)
                self.assertIs(sess.sink, sink_new)
                self.assertEqual(sess._text_channel_id, 20)
                self.assertEqual(vsm.get_active_owner(g.id), "translator")
                self.assertEqual(vsm.get_active_token(g.id), tok_new)

            await sess.stop()
            await vsm.aclose()

    async def test_p07_two_translator_users_independent_leave_and_pcm_rejection(self):
        pcm_chunk = b"\x10\x20" * 1920  # 3840 bytes (PCM estéreo int16)
        tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2 = self._build_translator_env(1400)
        join_cb = cog.translate_join
        leave_cb = cog.translate_leave
        vc_cls = base_reg.FakeVoiceRecvClient

        with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
            tr_mgr, "init_db", new_callable=AsyncMock
        ), patch.object(
            tr_cmds, "get_user_settings", return_value={"target_lang": "en", "save_history": 0}
        ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", vc_cls
        ):
            await _call_cog_cb(join_cb, cog, _FakeInteraction(g.id, 8001, m1))
            await _call_cog_cb(join_cb, cog, _FakeInteraction(g.id, 8002, m2))
            sess = tr_mgr._sessions[g.id]
            sink = sess.sink
            tok = sess._session_token
            self.assertEqual(sess._active_users, {11, 22})

            # u1 sale incluso con defer() fallido -> u1 revocado y PCM rechazado; u2 sigue activo
            inter_leave_1 = _FakeInteraction(g.id, 8003, m1)
            inter_leave_1.response = _FailingDeferResponse(RuntimeError("defer failed"))
            await _call_cog_cb(leave_cb, cog, inter_leave_1)

            self.assertNotIn(11, sess._active_users)
            self.assertIn(22, sess._active_users)
            self.assertTrue(sess.is_active)
            self.assertEqual(vsm.get_active_token(g.id), tok)

            sink.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=pcm_chunk))
            sink.write(types.SimpleNamespace(id=22), types.SimpleNamespace(pcm=pcm_chunk))
            self.assertEqual(sink._buffer_bytes.get(11, 0), 0)
            self.assertEqual(sink._buffer_bytes.get(22, 0), len(pcm_chunk))

            # u2 sale -> sesión destruida, sink liberado, VSM limpio
            inter_leave_2 = _FakeInteraction(g.id, 8004, m2)
            await _call_cog_cb(leave_cb, cog, inter_leave_2)
            self.assertNotIn(g.id, tr_mgr._sessions)
            self.assertIsNone(vsm.get_active_owner(g.id))
            self.assertIsNone(vsm.get_active_token(g.id))
            self.assertEqual(tr_mgr._pending_translate_joins, {})

        await vsm.aclose()


class TestBlockARound5TranslatorLifecycleP08P16(unittest.IsolatedAsyncioTestCase):
    """Regresiones determinísticas para P0.8 y P1.6 usando get_or_create_session REAL."""

    def _build_env(self, gid: int = 2100):
        from translator import commands as tr_cmds, manager as tr_mgr

        g = _FakeGuild(gid, f"R5TrGuild-{gid}")
        ch = _FakeVoiceChannel(
            g,
            gid * 10 + 1,
            "VC-R5Tr",
            vc_factory=lambda c, cls=None: base_reg.FakeVoiceRecvClient(c, hold_play=True),
        )
        m1 = _FakeMember(11, ch)
        m2 = _FakeMember(22, ch)
        m3 = _FakeMember(33, ch)
        g._members[11] = m1
        g._members[22] = m2
        g._members[33] = m3
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        cog = tr_cmds.TranslatorCog(bot)
        tr_mgr._sessions.clear()
        tr_mgr._pending_translate_joins.clear()
        tr_mgr._translate_user_gen.clear()
        tr_mgr._guild_destroy_epoch.clear()
        tr_mgr._closing_all_depth = 0
        return tr_cmds, tr_mgr, cog, bot, vsm, g, ch, m1, m2, m3

    def _assert_guild_clean(self, tr_mgr, vsm, gid: int):
        self.assertNotIn(gid, tr_mgr._sessions)
        self.assertEqual(tr_mgr._pending_translate_joins, {})
        self.assertNotIn(gid, vsm._active_owners)
        self.assertNotIn(gid, vsm._active_tokens)
        self.assertNotIn(gid, vsm._active_sinks)
        self.assertIsNone(vsm.get_active_owner(gid))
        self.assertIsNone(vsm.get_active_token(gid))

    async def test_p08_concurrent_initial_joins_both_completion_orders_single_session(self):
        for idx, order in enumerate(("A_then_B", "B_then_A")):
            tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2, _m3 = self._build_env(2100 + idx)
            entered_a = asyncio.Event()
            entered_b = asyncio.Event()
            release_a = asyncio.Event()
            release_b = asyncio.Event()
            init_calls = 0
            acquire_calls = 0
            orig_acquire = vsm.acquire_sink

            async def _gated_init_db():
                nonlocal init_calls
                init_calls += 1
                if init_calls == 1:
                    entered_a.set()
                    await release_a.wait()
                else:
                    entered_b.set()
                    await release_b.wait()

            async def _spy_acquire(*a, **k):
                nonlocal acquire_calls
                acquire_calls += 1
                return await orig_acquire(*a, **k)

            with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
                tr_mgr, "init_db", side_effect=_gated_init_db
            ), patch.object(
                tr_cmds, "get_user_settings", return_value={"target_lang": "en", "save_history": 0}
            ), patch.object(vsm, "acquire_sink", side_effect=_spy_acquire), patch(
                "utils.voice_session_manager.HAS_VOICE_RECV", True
            ), patch("utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient):
                t_a = asyncio.create_task(
                    _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9101, m1))
                )
                await entered_a.wait()
                t_b = asyncio.create_task(
                    _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9102, m2))
                )
                await entered_b.wait()

                if order == "A_then_B":
                    release_a.set()
                    await t_a
                    sess_first = tr_mgr._sessions[g.id]
                    tok_first = sess_first._session_token
                    release_b.set()
                    await t_b
                else:
                    release_b.set()
                    await t_b
                    sess_first = tr_mgr._sessions[g.id]
                    tok_first = sess_first._session_token
                    release_a.set()
                    await t_a

                sess_second = tr_mgr._sessions[g.id]
                self.assertIs(sess_first, sess_second)
                self.assertEqual(init_calls, 2)
                self.assertEqual(acquire_calls, 1)
                self.assertTrue(sess_second.is_active)
                self.assertEqual(sess_second._active_users, {11, 22})
                self.assertEqual(sess_second._session_token, tok_first)
                self.assertEqual(vsm.get_active_owner(g.id), "translator")
                self.assertEqual(vsm.get_active_token(g.id), tok_first)
                self.assertIs(vsm._active_sinks[g.id], sess_second.sink)
                self.assertEqual(tr_mgr._pending_translate_joins, {})

            await tr_mgr.close_all_sessions()
            await vsm.aclose()

    async def test_p08_second_join_leaves_after_init_db_first_leave_revokes_pcm(self):
        pcm_chunk = b"\x10\x20" * 1920  # 3840 bytes
        tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2, _m3 = self._build_env(2200)
        entered_a = asyncio.Event()
        entered_b = asyncio.Event()
        release_a = asyncio.Event()
        release_b = asyncio.Event()
        init_calls = 0

        async def _gated_init_db():
            nonlocal init_calls
            init_calls += 1
            if init_calls == 1:
                entered_a.set()
                await release_a.wait()
            else:
                entered_b.set()
                await release_b.wait()

        with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
            tr_mgr, "init_db", side_effect=_gated_init_db
        ), patch.object(
            tr_cmds, "get_user_settings", return_value={"target_lang": "en", "save_history": 0}
        ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ):
            t_a = asyncio.create_task(
                _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9201, m1))
            )
            await entered_a.wait()
            t_b = asyncio.create_task(
                _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9202, m2))
            )
            await entered_b.wait()

            # A termina primero y activa sink
            release_a.set()
            await t_a
            sess_a = tr_mgr._sessions[g.id]
            sink_a = sess_a.sink
            self.assertTrue(sess_a.is_active)
            self.assertEqual(sess_a._active_users, {11})

            # B sale del canal justo cuando termina init_db()
            m2.voice = None
            release_b.set()
            await t_b

            # La sesión autoritativa de A NO fue sobreescrita por B
            self.assertIs(tr_mgr._sessions.get(g.id), sess_a)
            self.assertEqual(sess_a._active_users, {11})
            self.assertEqual(tr_mgr._pending_translate_joins, {})

            # A ejecuta /translate leave -> cierra limpiamente y rechaza PCM
            inter_leave_a = _FakeInteraction(g.id, 9203, m1)
            await _call_cog_cb(cog.translate_leave, cog, inter_leave_a)
            self.assertEqual(inter_leave_a.followup.messages[0][0], "Sesion de traduccion finalizada.")
            self.assertFalse(sess_a.is_active)
            self.assertEqual(sess_a._active_users, set())
            self.assertIsNone(sess_a._session_token)
            self.assertIsNone(sess_a.sink)
            sink_a.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=pcm_chunk))
            self.assertEqual(sink_a._buffer_bytes.get(11, 0), 0)
            self._assert_guild_clean(tr_mgr, vsm, g.id)

        await vsm.aclose()

    async def test_p08_second_join_fails_after_first_activates_preserves_session(self):
        pcm_chunk = b"\x10\x20" * 1920
        tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2, _m3 = self._build_env(2250)
        entered_a = asyncio.Event()
        entered_b = asyncio.Event()
        release_a = asyncio.Event()
        release_b = asyncio.Event()
        init_calls = 0

        async def _gated_init_db():
            nonlocal init_calls
            init_calls += 1
            if init_calls == 1:
                entered_a.set()
                await release_a.wait()
            else:
                entered_b.set()
                await release_b.wait()

        with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
            tr_mgr, "init_db", side_effect=_gated_init_db
        ), patch.object(
            tr_cmds, "get_user_settings", return_value={"target_lang": "en", "save_history": 0}
        ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ):
            t_a = asyncio.create_task(
                _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9251, m1))
            )
            await entered_a.wait()
            inter_b = _FakeInteraction(g.id, 9252, m2)
            t_b = asyncio.create_task(_call_cog_cb(cog.translate_join, cog, inter_b))
            await entered_b.wait()

            release_a.set()
            await t_a
            sess_a = tr_mgr._sessions[g.id]
            sink_a = sess_a.sink
            tok_a = sess_a._session_token

            with patch.object(
                sess_a, "start", side_effect=DaveNotReadyError("dave failed for B")
            ):
                release_b.set()
                await t_b
            self.assertIn("dave failed for B", inter_b.followup.messages[0][0])

            self.assertIs(tr_mgr._sessions.get(g.id), sess_a)
            self.assertTrue(sess_a.is_active)
            self.assertIs(sess_a.sink, sink_a)
            self.assertEqual(sess_a._session_token, tok_a)
            self.assertEqual(sess_a._active_users, {11})
            self.assertEqual(vsm.get_active_owner(g.id), "translator")
            self.assertEqual(vsm.get_active_token(g.id), tok_a)
            self.assertEqual(tr_mgr._pending_translate_joins, {})
            sink_a.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=pcm_chunk))
            self.assertEqual(sink_a._buffer_bytes.get(11, 0), len(pcm_chunk))

        await tr_mgr.close_all_sessions()
        await vsm.aclose()

    async def test_p16_last_active_user_leaves_while_pending_join_fails_cancels_or_leaves_channel(self):
        pcm_chunk = b"\x10\x20" * 1920
        for idx, failure_mode in enumerate(("channel_leave", "settings_error", "task_cancelled")):
            tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2, _m3 = self._build_env(2300 + idx)
            prefs_entered = asyncio.Event()
            prefs_release = asyncio.Event()

            async def _prefs(uid):
                if uid == 22:
                    prefs_entered.set()
                    await prefs_release.wait()
                    if failure_mode == "settings_error":
                        raise RuntimeError("db error during join")
                return {"target_lang": "en", "save_history": 0}

            with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
                tr_mgr, "init_db", new_callable=AsyncMock
            ), patch.object(tr_cmds, "get_user_settings", side_effect=_prefs), patch(
                "utils.voice_session_manager.HAS_VOICE_RECV", True
            ), patch("utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient):
                await _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9301, m1))
                sess_1 = tr_mgr._sessions[g.id]
                sink_1 = sess_1.sink
                self.assertTrue(sess_1.is_active)
                self.assertEqual(sess_1._active_users, {11})

                t_b = asyncio.create_task(
                    _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9302, m2))
                )
                await prefs_entered.wait()

                # A sale mientras B sigue pendiente: la sesión se mantiene temporalmente vacía
                await _call_cog_cb(cog.translate_leave, cog, _FakeInteraction(g.id, 9303, m1))
                self.assertIs(tr_mgr._sessions.get(g.id), sess_1)
                self.assertEqual(sess_1._active_users, set())
                self.assertTrue(tr_mgr.has_pending_translate_joins(g.id))

                if failure_mode == "channel_leave":
                    m2.voice = None
                    prefs_release.set()
                    await t_b
                elif failure_mode == "settings_error":
                    prefs_release.set()
                    with self.assertRaises(RuntimeError):
                        await t_b
                else:
                    t_b.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await t_b

                self.assertFalse(sess_1.is_active)
                self.assertEqual(sess_1._active_users, set())
                self.assertIsNone(sess_1._session_token)
                self.assertIsNone(sess_1.sink)
                sink_1.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=pcm_chunk))
                self.assertEqual(sink_1._buffer_bytes.get(11, 0), 0)
                self._assert_guild_clean(tr_mgr, vsm, g.id)

            await vsm.aclose()

    async def test_p16_pending_join_fails_during_defer_before_session_fetch_cleans_empty_session(self):
        pcm_chunk = b"\x10\x20" * 1920
        tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2, _m3 = self._build_env(2400)
        defer_entered = asyncio.Event()
        defer_release = asyncio.Event()

        class _GatedFailDefer(_FakeInteractionResponse):
            async def defer(self, *, thinking: bool = False):
                defer_entered.set()
                await defer_release.wait()
                raise RuntimeError("defer boom before session fetch")

        with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
            tr_mgr, "init_db", new_callable=AsyncMock
        ), patch.object(
            tr_cmds, "get_user_settings", return_value={"target_lang": "en", "save_history": 0}
        ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ):
            await _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9401, m1))
            sess_1 = tr_mgr._sessions[g.id]
            sink_1 = sess_1.sink

            inter_b = _FakeInteraction(g.id, 9402, m2)
            inter_b.response = _GatedFailDefer()
            t_b = asyncio.create_task(_call_cog_cb(cog.translate_join, cog, inter_b))
            await defer_entered.wait()

            # A sale mientras B sigue en defer() (session local de B es None)
            await _call_cog_cb(cog.translate_leave, cog, _FakeInteraction(g.id, 9403, m1))
            self.assertIs(tr_mgr._sessions.get(g.id), sess_1)

            defer_release.set()
            with self.assertRaises(RuntimeError):
                await t_b

            self.assertFalse(sess_1.is_active)
            sink_1.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=pcm_chunk))
            self.assertEqual(sink_1._buffer_bytes.get(11, 0), 0)
            self._assert_guild_clean(tr_mgr, vsm, g.id)

        await vsm.aclose()

    async def test_p16_new_legitimate_join_during_stale_cleanup_not_destroyed_and_preserves_other_owners(self):
        pcm_chunk = b"\x10\x20" * 1920
        # (a) Nuevo join legítimo (C) llega mientras reconcile_empty_session ejecuta sess_1.stop()
        tr_cmds, tr_mgr, cog, _bot, vsm, g, _ch, m1, m2, m3 = self._build_env(2500)
        prefs_entered = asyncio.Event()
        prefs_release = asyncio.Event()
        stop_entered = asyncio.Event()
        stop_release = asyncio.Event()

        async def _prefs(uid):
            if uid == 22:
                prefs_entered.set()
                await prefs_release.wait()
            return {"target_lang": "en", "save_history": 0}

        with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
            tr_mgr, "init_db", new_callable=AsyncMock
        ), patch.object(tr_cmds, "get_user_settings", side_effect=_prefs), patch(
            "utils.voice_session_manager.HAS_VOICE_RECV", True
        ), patch("utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient):
            await _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9501, m1))
            sess_1 = tr_mgr._sessions[g.id]
            orig_stop_1 = sess_1.stop

            async def _gated_stop_1():
                stop_entered.set()
                await stop_release.wait()
                return await orig_stop_1()

            sess_1.stop = _gated_stop_1

            t_b = asyncio.create_task(
                _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9502, m2))
            )
            await prefs_entered.wait()
            await _call_cog_cb(cog.translate_leave, cog, _FakeInteraction(g.id, 9503, m1))

            # B abandona el canal -> reconcile_empty_session despublica sess_1 y entra en stop()
            m2.voice = None
            prefs_release.set()
            await stop_entered.wait()

            # Mientras sess_1.stop() está suspendido, C realiza un /translate join legítimo
            await _call_cog_cb(cog.translate_join, cog, _FakeInteraction(g.id, 9504, m3))
            sess_2 = tr_mgr._sessions[g.id]
            tok_2 = sess_2._session_token
            sink_2 = sess_2.sink
            self.assertIsNot(sess_2, sess_1)
            self.assertTrue(sess_2.is_active)

            # Finaliza la limpieza obsoleta de sess_1
            stop_release.set()
            await t_b

            # sess_2 permanece completamente intacta y sin desconexión diferida
            self.assertIs(tr_mgr._sessions.get(g.id), sess_2)
            self.assertTrue(sess_2.is_active)
            self.assertEqual(sess_2._active_users, {33})
            self.assertEqual(vsm.get_active_owner(g.id), "translator")
            self.assertEqual(vsm.get_active_token(g.id), tok_2)
            self.assertIs(vsm._active_sinks[g.id], sink_2)
            self.assertNotIn(g.id, vsm._deferred_disconnects)
            self.assertEqual(tr_mgr._pending_translate_joins, {})
            sink_2.write(types.SimpleNamespace(id=33), types.SimpleNamespace(pcm=pcm_chunk))
            self.assertEqual(sink_2._buffer_bytes.get(33, 0), len(pcm_chunk))

        await tr_mgr.close_all_sessions()
        await vsm.aclose()

        # (b) Limpieza obsoleta con música activa u otro owner (voice_command) no desconecta ni revoca
        tr_cmds_b, tr_mgr_b, cog_b, bot_b, vsm_b, g_b, ch_b, m1_b, _m2_b, _m3_b = self._build_env(2550)
        mp_stub = types.SimpleNamespace(
            is_music_active=lambda gid: gid == g_b.id,
            can_play_auxiliary_audio=lambda _gid: False,
        )
        bot_b._music_player = mp_stub
        with patch.object(tr_mgr_b, "voice_session_manager", vsm_b), patch.object(
            tr_mgr_b, "init_db", new_callable=AsyncMock
        ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
            "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
        ):
            sess_old = await tr_mgr_b.get_or_create_session(g_b.id, bot_b)
            vc_b = await vsm_b.ensure_voice_client(ch_b, require_receive=True)
            other_sink = TranslatorAudioSink(on_speech=AsyncMock(), active_users={11})
            other_token = await vsm_b.acquire_sink(
                guild_id=g_b.id,
                voice_client=vc_b,
                owner_mode="voice_command",
                sink=other_sink,
                on_revoked=None,
            )
            cleaned = await tr_mgr_b.reconcile_empty_session(g_b.id, expected_session=sess_old)
            self.assertTrue(cleaned)
            self.assertNotIn(g_b.id, tr_mgr_b._sessions)
            self.assertEqual(vsm_b.get_active_owner(g_b.id), "voice_command")
            self.assertEqual(vsm_b.get_active_token(g_b.id), other_token)
            self.assertIs(vsm_b._active_sinks[g_b.id], other_sink)
            self.assertTrue(vc_b.is_connected())
            self.assertNotIn(g_b.id, vsm_b._deferred_disconnects)

        await vsm_b.aclose()

    async def test_p08_concurrent_close_all_and_destroy_session_during_init_db_blocks_stale_publication(self):
        for idx, close_mode in enumerate(("close_all_sessions", "destroy_session")):
            # (a) Llamada directa a get_or_create_session()
            tr_cmds, tr_mgr, cog, bot, vsm, g, _ch, m1, _m2, _m3 = self._build_env(2600 + idx)
            entered = asyncio.Event()
            release = asyncio.Event()

            async def _gated_init_db():
                entered.set()
                await release.wait()

            with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
                tr_mgr, "init_db", side_effect=_gated_init_db
            ):
                t_create = asyncio.create_task(tr_mgr.get_or_create_session(g.id, bot))
                await entered.wait()
                if close_mode == "close_all_sessions":
                    await tr_mgr.close_all_sessions()
                else:
                    await tr_mgr.destroy_session(g.id)
                release.set()
                with self.assertRaises(SinkAcquisitionCancelledError):
                    await t_create
                self._assert_guild_clean(tr_mgr, vsm, g.id)

            # (b) Vía comando /translate join
            entered.clear()
            release.clear()
            inter = _FakeInteraction(g.id, 9600 + idx, m1)
            with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
                tr_mgr, "init_db", side_effect=_gated_init_db
            ), patch.object(
                tr_cmds, "get_user_settings", return_value={"target_lang": "en", "save_history": 0}
            ), patch("utils.voice_session_manager.HAS_VOICE_RECV", True), patch(
                "utils.voice_session_manager.VoiceRecvClientCls", base_reg.FakeVoiceRecvClient
            ):
                t_cmd = asyncio.create_task(_call_cog_cb(cog.translate_join, cog, inter))
                await entered.wait()
                if close_mode == "close_all_sessions":
                    await tr_mgr.close_all_sessions()
                else:
                    await tr_mgr.destroy_session(g.id)
                release.set()
                await t_cmd
                self.assertIn("cancelada", inter.followup.messages[0][0])
                self._assert_guild_clean(tr_mgr, vsm, g.id)

            # Después de close_all_sessions(), una nueva creación legítima vuelve a funcionar
            with patch.object(tr_mgr, "voice_session_manager", vsm), patch.object(
                tr_mgr, "init_db", new_callable=AsyncMock
            ):
                fresh = await tr_mgr.get_or_create_session(g.id, bot)
                self.assertIs(tr_mgr._sessions.get(g.id), fresh)
            await tr_mgr.close_all_sessions()
            await vsm.aclose()


if __name__ == "__main__":
    unittest.main(verbosity=2)
