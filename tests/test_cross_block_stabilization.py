"""Estabilización transversal post-congelamiento (review/voice-dave-beta.2 -> dev/voice-dave-integration).

Regresiones deterministas mediante eventos y barreras (sin sleeps frágiles):
  - P0.13: Aislamiento de destino textual por (user_id, consent_gen) y revalidación pre-envío.
  - P0.14: Revocación individual del clip TTS activo preservando otros usuarios y música.
  - P0.15: Sanitización integral de excepciones (traducción, TTS, entrega, voz y /transcription).
  - P0.16: Sanitización de consultas musicales y errores de proveedores externos (YouTube/Spotify/reproducción).
  - P1.17: Revalidación de pertenencia física al canal de voz y revocación en desconexión/movimiento.
  - P1.18: Propiedad exclusiva de buffers y contabilidad thread-safe en cancelación de DSP.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

# Reutilizar harness de stubs ligeros para dependencias opcionales (discord, voice_recv, etc.)
import tests.test_block_0a_regression as base_reg  # noqa: F401

from modules import bot_client, transcription_server
from modules.music_player import MusicOpToken, MusicPlayer
from modules.voice_commands import VoiceCommandHandler
from modules.voice_receiver import VoiceReceiver
from translator import manager as tr_manager
from translator import translate as tr_translate
from translator import tts as tr_tts
from translator.manager import TranslatorSession
from utils import spotify_utils, youtube_utils
from utils.audio_segmentation import SegmentedUtterance
from utils.voice_session_manager import VoiceSessionManager


class _FakePerms:
    def __init__(self, *, view_channel: bool = True, read_messages: bool = True):
        self.view_channel = view_channel
        self.read_messages = read_messages


class _FakeTextChannel:
    def __init__(self, channel_id: int, guild: _FakeGuild, *, perms: _FakePerms | None = None):
        self.id = channel_id
        self.guild = guild
        self.sent: list[dict] = []
        self._perms = perms or _FakePerms()
        self.send_hook = None

    def permissions_for(self, _member):
        return self._perms

    async def send(self, content=None, embed=None, **_kwargs):
        if self.send_hook is not None:
            await self.send_hook(content=content, embed=embed)
        self.sent.append({"content": content, "embed": embed})


class _FakeVoiceState:
    def __init__(self, channel):
        self.channel = channel


class _FakeMember:
    def __init__(self, user_id: int, guild: _FakeGuild, channel=None):
        self.id = user_id
        self.guild = guild
        self.voice = _FakeVoiceState(channel) if channel is not None else _FakeVoiceState(None)


class _FakeVoiceChannel:
    def __init__(self, channel_id: int, guild: _FakeGuild, name: str = "VC"):
        self.id = channel_id
        self.guild = guild
        self.name = name


class _FakeGuild:
    def __init__(self, guild_id: int):
        self.id = guild_id
        self.name = f"Guild-{guild_id}"
        self._channels: dict[int, _FakeTextChannel] = {}
        self._members: dict[int, _FakeMember] = {}
        self.text_channels: list[_FakeTextChannel] = []
        self.voice_client = None

    def add_channel(self, ch: _FakeTextChannel) -> _FakeTextChannel:
        self._channels[ch.id] = ch
        self.text_channels.append(ch)
        return ch

    def add_member(self, m: _FakeMember) -> _FakeMember:
        self._members[m.id] = m
        return m

    def get_channel(self, channel_id: int):
        return self._channels.get(channel_id)

    def get_member(self, user_id: int):
        return self._members.get(user_id)


class _FakeBot:
    def __init__(self, guilds: list[_FakeGuild], *, bot_user_id: int = 999999):
        self._guilds = {g.id: g for g in guilds}
        self.guilds = list(guilds)
        self.user = types.SimpleNamespace(id=bot_user_id)
        self._music_player = None

    def get_guild(self, guild_id: int):
        return self._guilds.get(guild_id)


class _FakeVoiceClient:
    def __init__(self, channel: _FakeVoiceChannel):
        self.channel = channel
        self.guild = channel.guild
        self.connected = True
        self.playing = False
        self.paused = False
        self.play_calls: list[tuple[object, object]] = []
        self.stop_calls = 0
        self.on_play = None
        self.on_stop = None

    def is_connected(self) -> bool:
        return self.connected

    def is_playing(self) -> bool:
        return self.playing

    def is_paused(self) -> bool:
        return self.paused

    def is_listening(self) -> bool:
        return False

    def stop_listening(self) -> None:
        pass

    def play(self, source, after=None):
        self.playing = True
        self.play_calls.append((source, after))
        if self.on_play is not None:
            self.on_play(source, after)

    def stop(self):
        self.stop_calls += 1
        self.playing = False
        if self.on_stop is not None:
            self.on_stop()


class _FakeAudioSource:
    def __init__(self, path: str):
        self.path = path
        self.cleaned = False

    def cleanup(self) -> None:
        self.cleaned = True


def _has_real_flask() -> bool:
    """Detecta Flask real usando el registro de test_block_0a_regression sin find_spec (P2.5)."""
    return "flask" in base_reg.REAL_MODULES and hasattr(transcription_server.app, "test_client")


class _CaptureLogs(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(self.format(record))


async def _wait_until(predicate, *, timeout: float = 2.0, step: float = 0.005) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("Tiempo agotado esperando condición determinista.")
        await asyncio.sleep(step)


class TestP013TextChannelIsolation(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        await tr_manager.close_all_sessions()

    async def test_two_users_same_voice_channel_route_translations_to_own_text_channels(self):
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g, "Voice-1")
        ch10 = g.add_channel(_FakeTextChannel(10, g))
        ch20 = g.add_channel(_FakeTextChannel(20, g))
        ch30 = g.add_channel(_FakeTextChannel(30, g))
        g.add_member(_FakeMember(111, g, vc_ch))
        g.add_member(_FakeMember(222, g, vc_ch))
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        vc = _FakeVoiceClient(vc_ch)
        g.voice_client = vc

        sess = TranslatorSession(g.id, bot, session_manager=vsm)
        with patch.object(vsm, "ensure_voice_client", new_callable=AsyncMock, return_value=vc), patch.object(
            vsm, "acquire_sink", new_callable=AsyncMock, return_value=77
        ):
            await sess.start(vc_ch, text_channel_id=10, user_id=111)
            await sess.start(vc_ch, text_channel_id=20, user_id=222)

        gen_a = sess.get_user_consent_generation(111)
        gen_b = sess.get_user_consent_generation(222)
        await sess._send_to_text_channel(111, "orig A", "trad A", "en", "es", job_token=77, consent_gen=gen_a)
        await sess._send_to_text_channel(222, "orig B", "trad B", "en", "es", job_token=77, consent_gen=gen_b)

        self.assertEqual(len(ch10.sent), 1)
        self.assertEqual(len(ch20.sent), 1)
        self.assertEqual(len(ch30.sent), 0)
        f1 = getattr(ch10.sent[0]["embed"].footer, "text", ch10.sent[0]["embed"].footer)
        f2 = getattr(ch20.sent[0]["embed"].footer, "text", ch20.sent[0]["embed"].footer)
        self.assertIn("111", str(f1))
        self.assertIn("222", str(f2))

        # Revocar A y re-ingresar desde canal 30: generación antigua NO puede enviar a canal 10 ni 30
        sess.remove_user(111)
        sess.add_user(111, text_channel_id=30)
        gen_a_new = sess.get_user_consent_generation(111)
        self.assertGreater(gen_a_new, gen_a)

        await sess._send_to_text_channel(111, "stale", "stale", "en", "es", job_token=77, consent_gen=gen_a)
        self.assertEqual(len(ch10.sent), 1)
        self.assertEqual(len(ch30.sent), 0)

        await sess._send_to_text_channel(111, "fresh", "fresh", "en", "es", job_token=77, consent_gen=gen_a_new)
        self.assertEqual(len(ch30.sent), 1)
        self.assertEqual(len(ch10.sent), 1)

        await sess.stop()
        await vsm.aclose()

    async def test_invalid_cross_guild_denied_perm_and_multiguild_isolation(self):
        g1 = _FakeGuild(1)
        g2 = _FakeGuild(2)
        vc_ch1 = _FakeVoiceChannel(101, g1)
        vc_ch2 = _FakeVoiceChannel(202, g2)
        ch_denied = g1.add_channel(_FakeTextChannel(11, g1, perms=_FakePerms(view_channel=False)))
        ch_foreign = _FakeTextChannel(999, g2)
        g1._channels[999] = ch_foreign  # Simula referencia cruzada de guild
        ch_g1_ok = g1.add_channel(_FakeTextChannel(12, g1))
        ch_g2_ok = g2.add_channel(_FakeTextChannel(22, g2))
        g1.add_member(_FakeMember(10, g1, vc_ch1))
        g2.add_member(_FakeMember(10, g2, vc_ch2))

        bot = _FakeBot([g1, g2])
        vsm = VoiceSessionManager()
        vc1 = _FakeVoiceClient(vc_ch1)
        vc2 = _FakeVoiceClient(vc_ch2)

        s1 = TranslatorSession(g1.id, bot, session_manager=vsm)
        s2 = TranslatorSession(g2.id, bot, session_manager=vsm)
        s1._session_token = 1
        s1._listening_active = True
        s1._authorized_voice_channel_id = vc_ch1.id
        s1.voice_client = vc1
        s2._session_token = 2
        s2._listening_active = True
        s2._authorized_voice_channel_id = vc_ch2.id
        s2.voice_client = vc2

        s1.add_user(10, text_channel_id=ch_denied.id)
        s2.add_user(10, text_channel_id=ch_g2_ok.id)
        await s1._send_to_text_channel(10, "a", "b", "en", "es", job_token=1, consent_gen=s1.get_user_consent_generation(10))
        self.assertEqual(len(ch_denied.sent), 0)

        s1._user_text_channels[(10, s1.get_user_consent_generation(10))] = ch_foreign.id
        await s1._send_to_text_channel(10, "a", "b", "en", "es", job_token=1, consent_gen=s1.get_user_consent_generation(10))
        self.assertEqual(len(ch_foreign.sent), 0)

        # G2 no se ve afectado por los cambios/fallos en G1
        await s2._send_to_text_channel(10, "x", "y", "en", "es", job_token=2, consent_gen=s2.get_user_consent_generation(10))
        self.assertEqual(len(ch_g2_ok.sent), 1)
        self.assertEqual(len(ch_g1_ok.sent), 0)

        await vsm.aclose()

    async def test_rejoin_same_channel_is_idempotent_and_different_channel_invalidates_old_gen(self):
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g, "Voice-1")
        ch10 = g.add_channel(_FakeTextChannel(10, g))
        ch20 = g.add_channel(_FakeTextChannel(20, g))
        g.add_member(_FakeMember(111, g, vc_ch))
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        vc = _FakeVoiceClient(vc_ch)
        g.voice_client = vc

        sess = TranslatorSession(g.id, bot, session_manager=vsm)
        with patch.object(vsm, "ensure_voice_client", new_callable=AsyncMock, return_value=vc), patch.object(
            vsm, "acquire_sink", new_callable=AsyncMock, return_value=77
        ), patch.object(vsm, "get_active_owner", return_value="translator"), patch.object(
            vsm, "get_active_token", return_value=77
        ):
            await sess.start(vc_ch, text_channel_id=20, user_id=111)
            gen1 = sess.get_user_consent_generation(111)

            stt_entered = asyncio.Event()
            stt_release = asyncio.Event()

            async def _gated_stt(_arr, **_kw):
                stt_entered.set()
                await stt_release.wait()
                return {"text": "hello", "language": "en", "confidence": 0.95}

            with patch.object(
                tr_manager, "get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}
            ), patch.object(
                tr_manager.stt, "preprocess_audio", return_value=np.zeros(16, dtype=np.float32)
            ), patch.object(tr_manager.stt, "transcribe", side_effect=_gated_stt), patch.object(
                tr_manager.tr, "translate_text", new_callable=AsyncMock, return_value={"translated": "hola"}
            ), patch.object(tr_manager.tts, "synthesize", new_callable=AsyncMock, return_value=None):
                # 1. Reingreso al MISMO canal (20): idempotente, no incrementa generación y entrega en 20
                t1 = asyncio.create_task(sess._on_speech(111, bytearray(b"\x01\x02" * 64), consent_gen=gen1))
                await stt_entered.wait()
                await sess.start(vc_ch, text_channel_id=20, user_id=111)
                self.assertEqual(sess.get_user_consent_generation(111), gen1)
                stt_release.set()
                await t1
                self.assertEqual(len(ch20.sent), 1)
                self.assertEqual(len(ch10.sent), 0)

                # 2. Reingreso a OTRO canal (10): invalida gen1 y descarta frase pendiente (cero entregas)
                stt_entered.clear()
                stt_release.clear()
                t2 = asyncio.create_task(sess._on_speech(111, bytearray(b"\x01\x02" * 64), consent_gen=gen1))
                await stt_entered.wait()
                await sess.start(vc_ch, text_channel_id=10, user_id=111)
                gen2 = sess.get_user_consent_generation(111)
                self.assertGreater(gen2, gen1)
                stt_release.set()
                try:
                    await t2
                except asyncio.CancelledError:
                    pass
                self.assertEqual(len(ch20.sent), 1)
                self.assertEqual(len(ch10.sent), 0)

                # 3. Nueva frase en gen2 sí entrega en canal 10 y no en 20
                await sess._on_speech(111, bytearray(b"\x01\x02" * 64), consent_gen=gen2)
                self.assertEqual(len(ch10.sent), 1)
                self.assertEqual(len(ch20.sent), 1)

        await sess.stop()
        await vsm.aclose()


class TestP014ActiveTTSRevocation(unittest.IsolatedAsyncioTestCase):
    def _make_temp_mp3(self) -> str:
        fd, path = tempfile.mkstemp(suffix=".mp3", prefix="test_p014_")
        os.write(fd, b"FAKE_MP3")
        os.close(fd)
        return path

    async def test_remove_user_stops_only_revoked_active_tts_preserving_other_user_and_music(self):
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        g.add_member(_FakeMember(111, g, vc_ch))
        g.add_member(_FakeMember(222, g, vc_ch))
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        vsm.voice_clients[g.id] = vc

        sess = TranslatorSession(g.id, bot, session_manager=vsm)
        sess._listening_active = True
        sess._session_token = 55
        sess.voice_client = vc
        sess._authorized_voice_channel_id = vc_ch.id
        sess.add_user(111, text_channel_id=10)
        sess.add_user(222, text_channel_id=20)
        gen_a = sess.get_user_consent_generation(111)
        gen_b = sess.get_user_consent_generation(222)

        play_started = asyncio.Event()
        vc.on_play = lambda _src, _after: play_started.set()

        path_a = self._make_temp_mp3()
        with patch.object(tr_manager.discord, "FFmpegPCMAudio", side_effect=_FakeAudioSource):
            tts_task = asyncio.create_task(sess._tts_player_loop())
            sess._enqueue_tts(path_a, 111, 55, gen_a)
            await play_started.wait()

            self.assertEqual(vsm.get_playback_owner(g.id), "tts")
            self.assertEqual(vc.stop_calls, 0)

            # Revocar A: detiene inmediatamente el clip activo de A, libera playback y preserva B
            sess.remove_user(111)
            await _wait_until(lambda: not os.path.exists(path_a))

            self.assertEqual(vc.stop_calls, 1)
            self.assertIsNone(vsm.get_playback_owner(g.id))
            self.assertNotIn(111, sess._active_users)
            self.assertIn(222, sess._active_users)

            # Caso inverso: TTS de B sonando; revocar de nuevo a A NO detiene B
            play_started_b = asyncio.Event()
            vc.on_play = lambda _src, _after: play_started_b.set()
            path_b = self._make_temp_mp3()
            sess._enqueue_tts(path_b, 222, 55, gen_b)
            await play_started_b.wait()
            stop_before = vc.stop_calls
            sess.remove_user(111)
            self.assertEqual(vc.stop_calls, stop_before)
            self.assertEqual(vsm.get_playback_owner(g.id), "tts")

            # Terminar B limpiamente
            _src_b, after_b = vc.play_calls[-1]
            vc.playing = False
            after_b(None)
            await _wait_until(lambda: vsm.get_playback_owner(g.id) is None)

            # Caso música: música es dueña de reproducción; remove_user(B) NO detiene música
            music_tok = vsm._issue_playback_token(g.id, "music", expected_vc=vc)
            self.assertIsNotNone(music_tok)
            stop_before_music = vc.stop_calls
            sess.remove_user(222)
            self.assertEqual(vc.stop_calls, stop_before_music)
            self.assertEqual(vsm.get_playback_owner(g.id), "music")
            vsm.release_playback(g.id, playback_token=music_tok, owner="music")

            tts_task.cancel()
            try:
                await tts_task
            except asyncio.CancelledError:
                pass

        await vsm.aclose()

    async def test_late_after_callback_from_real_thread_and_duplicate_callbacks_never_affect_next_tts_or_music(self):
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        g.add_member(_FakeMember(111, g, vc_ch))
        g.add_member(_FakeMember(222, g, vc_ch))
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        vsm.voice_clients[g.id] = vc

        sess = TranslatorSession(g.id, bot, session_manager=vsm)
        sess._listening_active = True
        sess._session_token = 55
        sess.voice_client = vc
        sess._authorized_voice_channel_id = vc_ch.id
        sess.add_user(111, text_channel_id=10)
        sess.add_user(222, text_channel_id=20)
        gen_a = sess.get_user_consent_generation(111)
        gen_b = sess.get_user_consent_generation(222)

        play_a = asyncio.Event()
        play_b = asyncio.Event()
        sources_created: list[_FakeAudioSource] = []

        def _make_src(p: str) -> _FakeAudioSource:
            s = _FakeAudioSource(p)
            sources_created.append(s)
            return s

        path_a = self._make_temp_mp3()
        path_b = self._make_temp_mp3()
        with patch.object(tr_manager.discord, "FFmpegPCMAudio", side_effect=_make_src):
            tts_task = asyncio.create_task(sess._tts_player_loop())

            vc.on_play = lambda _src, _after: play_a.set()
            sess._enqueue_tts(path_a, 111, 55, gen_a)
            await play_a.wait()
            _src_a, after_a = vc.play_calls[0]
            tok_a = vsm.get_playback_token(g.id)
            self.assertIsNotNone(tok_a)

            # Revocar A: detiene A sin esperar su callback tardío
            sess.remove_user(111)
            await _wait_until(lambda: vsm.get_playback_owner(g.id) is None)

            # Inicia TTS de B con nuevo token y nueva fuente
            vc.on_play = lambda _src, _after: play_b.set()
            sess._enqueue_tts(path_b, 222, 55, gen_b)
            await play_b.wait()
            src_b, after_b = vc.play_calls[1]
            tok_b = vsm.get_playback_token(g.id)
            self.assertIsNotNone(tok_b)
            self.assertNotEqual(tok_a, tok_b)

            # Disparar callback tardío y duplicado de A desde un hilo real
            def _fire_a():
                after_a(None)
                after_a(RuntimeError("duplicate"))

            t_late_a = threading.Thread(target=_fire_a)
            t_late_a.start()
            t_late_a.join(timeout=2.0)
            self.assertFalse(t_late_a.is_alive())
            await asyncio.sleep(0.02)

            # B permanece completamente intacto
            self.assertEqual(vsm.get_playback_token(g.id), tok_b)
            self.assertEqual(vsm.get_playback_owner(g.id), "tts")
            self.assertFalse(src_b.cleaned)
            self.assertIsNotNone(sess._active_tts)
            self.assertEqual(sess._active_tts.user_id, 222)
            self.assertTrue(vc.playing)

            # Completar B desde hilo real (con callback duplicado)
            def _fire_b():
                vc.playing = False
                after_b(None)
                after_b(None)

            t_done_b = threading.Thread(target=_fire_b)
            t_done_b.start()
            t_done_b.join(timeout=2.0)
            await _wait_until(lambda: vsm.get_playback_owner(g.id) is None)
            self.assertTrue(src_b.cleaned)

            # Iniciar música y reenviar callback tardío de B desde hilo real: música intacta
            music_tok = vsm._issue_playback_token(g.id, "music", expected_vc=vc)
            t_dup_b = threading.Thread(target=lambda: after_b(None))
            t_dup_b.start()
            t_dup_b.join(timeout=2.0)
            await asyncio.sleep(0.02)
            self.assertEqual(vsm.get_playback_token(g.id), music_tok)
            self.assertEqual(vsm.get_playback_owner(g.id), "music")
            vsm.release_playback(g.id, playback_token=music_tok, owner="music")

            tts_task.cancel()
            try:
                await tts_task
            except asyncio.CancelledError:
                pass

        await vsm.aclose()


class TestP015LogSanitization(unittest.IsolatedAsyncioTestCase):
    async def test_no_canary_leaks_across_translation_tts_delivery_voice_and_http(self):
        canaries = [
            "CANARY_TRANSLATION",
            "CANARY_SPEECH",
            "CANARY_DELIVERY",
            "CANARY_VOICE_CMD",
            "CANARY_HTTP_TRANSCRIPT",
            "CANARY_VOICE_LOOP",
        ]
        cap = _CaptureLogs()
        root = logging.getLogger()
        root.addHandler(cap)
        old_level = root.level
        root.setLevel(logging.DEBUG)
        try:
            # 1. GoogleTranslator
            fake_gt = types.ModuleType("deep_translator")

            class _BoomTranslator:
                def __init__(self, **_kw):
                    pass

                def translate(self, _text):
                    raise RuntimeError("boom CANARY_TRANSLATION")

            fake_gt.GoogleTranslator = _BoomTranslator
            with patch.dict("sys.modules", {"deep_translator": fake_gt}), patch.object(
                tr_translate, "apply_glossary", new_callable=AsyncMock, side_effect=lambda _u, t, _l, direction="pre": t
            ):
                await tr_translate.translate_text("CANARY_TRANSLATION", "es", "en", user_id=1)

            # 2. edge-tts
            fake_edge = types.ModuleType("edge_tts")

            class _BoomComm:
                def __init__(self, _text, _voice):
                    pass

                async def save(self, _path):
                    raise RuntimeError("boom CANARY_SPEECH")

            async def _boom_voices():
                raise RuntimeError("boom CANARY_SPEECH")

            fake_edge.Communicate = _BoomComm
            fake_edge.list_voices = _boom_voices
            with patch.dict("sys.modules", {"edge_tts": fake_edge}):
                self.assertIsNone(await tr_tts.synthesize("CANARY_SPEECH", "es-MX-JorgeNeural"))
                self.assertEqual(await tr_tts.list_voices_for_lang("es"), [])

            # 3. _send_to_text_channel delivery error
            g = _FakeGuild(1)
            vc_ch = _FakeVoiceChannel(100, g)
            ch = g.add_channel(_FakeTextChannel(10, g))

            async def _boom_send(**_kw):
                raise RuntimeError("boom CANARY_DELIVERY")

            ch.send_hook = _boom_send
            g.add_member(_FakeMember(11, g, vc_ch))
            bot = _FakeBot([g])
            vsm = VoiceSessionManager()
            sess = TranslatorSession(g.id, bot, session_manager=vsm)
            sess._session_token = 9
            sess._listening_active = True
            sess.add_user(11, text_channel_id=10)
            await sess._send_to_text_channel(
                11, "CANARY_DELIVERY", "CANARY_DELIVERY", "en", "es", job_token=9, consent_gen=sess.get_user_consent_generation(11)
            )
            await vsm.aclose()

            # 4. VoiceCommandHandler
            mp_boom = AsyncMock()
            mp_boom.play_song = AsyncMock(side_effect=RuntimeError("boom CANARY_VOICE_CMD"))
            vch = VoiceCommandHandler(bot=bot, music_player=mp_boom)
            await vch.handle_voice_command(11, 1, "play_song", [{"type": "song", "value": "x"}], "CANARY_VOICE_CMD")

            # 5. MusicPlayer._voice_command_loop
            mp = MusicPlayer.__new__(MusicPlayer)
            mp.bot = bot
            mp._vsm = VoiceSessionManager()
            mp.voice_clients = {1: _FakeVoiceClient(vc_ch)}
            mp.voice_command_mode = {1: {11: True}}
            mp._listen_gen = {(1, 11): 1}
            mp.voice_receivers = {1: types.SimpleNamespace(is_ready=True, voice_client=mp.voice_clients[1], start_recording=AsyncMock(), stop_recording=AsyncMock(), cleanup=AsyncMock())}
            mp._has_active_or_pending_listeners = lambda _gid: False
            mp._notify_user = AsyncMock()
            with patch("modules.music_player.capture_and_process_voice", new_callable=AsyncMock, side_effect=RuntimeError("boom CANARY_VOICE_LOOP")):
                await mp._voice_command_loop(1, 11, listen_gen=1)

            # 6. /transcription HTTP route (cuando Flask real está disponible)
            has_flask = _has_real_flask()
            if has_flask:
                transcription_server.reset_request_ledger()
                bot_http = types.SimpleNamespace(loop=asyncio.get_running_loop())

                def _boom_rcts(coro, _loop):
                    coro.close()
                    raise RuntimeError("boom CANARY_HTTP_TRANSCRIPT")

                with patch.object(transcription_server, "_get_configured_token", return_value="secret-tok"), patch.object(
                    transcription_server, "bot", bot_http
                ), patch.object(
                    transcription_server, "voice_command_handler", vch
                ), patch.object(
                    transcription_server.asyncio,
                    "run_coroutine_threadsafe",
                    side_effect=_boom_rcts,
                ):
                    client = transcription_server.app.test_client()
                    resp = client.post(
                        "/transcription",
                        json={
                            "user_id": 11,
                            "guild_id": 1,
                            "transcription": "CANARY_HTTP_TRANSCRIPT",
                            "request_id": "req-canary-p015",
                        },
                        headers={"X-Transcription-Token": "secret-tok"},
                    )
                    self.assertEqual(resp.status_code, 500)
        finally:
            root.removeHandler(cap)
            root.setLevel(old_level)

        combined = "\n".join(cap.records)
        for canary in canaries:
            if canary == "CANARY_HTTP_TRANSCRIPT" and not has_flask:
                continue
            self.assertNotIn(canary, combined)
        self.assertIn("translation_provider_error", combined)
        self.assertIn("tts_synthesis_error", combined)
        self.assertIn("translation_delivery_error", combined)
        self.assertIn("voice_command_error", combined)
        self.assertIn("voice_loop_error", combined)

    def test_has_real_flask_handles_stub_with_none_spec(self):
        fake_flask = types.ModuleType("flask")
        fake_flask.__spec__ = None
        orig_real = set(base_reg.REAL_MODULES)
        try:
            with patch.dict(sys.modules, {"flask": fake_flask}), patch.object(
                base_reg, "REAL_MODULES", orig_real - {"flask"}
            ):
                self.assertFalse(_has_real_flask())
        finally:
            base_reg.REAL_MODULES = orig_real


class TestP117VoiceChannelMembershipRevalidation(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        await tr_manager.close_all_sessions()

    async def test_voice_command_loop_drops_skip_when_user_leaves_during_capture(self):
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g)
        member = g.add_member(_FakeMember(11, g, vc_ch))
        vc = _FakeVoiceClient(vc_ch)
        bot = _FakeBot([g])

        mp = MusicPlayer.__new__(MusicPlayer)
        mp.bot = bot
        mp._vsm = VoiceSessionManager()
        mp.voice_clients = {1: vc}
        mp.voice_command_mode = {1: {11: True}}
        mp._listen_gen = {(1, 11): 1}
        mp._pending_listen_requests = {}
        mp._voice_command_tasks = {}
        mp.voice_receivers = {
            1: types.SimpleNamespace(
                is_ready=True,
                voice_client=vc,
                start_recording=AsyncMock(),
                stop_recording=AsyncMock(),
                cleanup=AsyncMock(),
            )
        }
        mp._notify_user = AsyncMock()
        mp._has_active_or_pending_listeners = lambda _gid: False
        skip_mock = AsyncMock(return_value="skipped")
        mp.voice_command_handler = VoiceCommandHandler(
            bot=bot, music_player=types.SimpleNamespace(skip=skip_mock)
        )

        capture_entered = asyncio.Event()
        capture_release = asyncio.Event()
        cancel_seen: list[bool] = []

        async def _gated_capture(_uid, _gid, _vr, is_cancelled_cb=None):
            capture_entered.set()
            await capture_release.wait()
            cancel_seen.append(bool(is_cancelled_cb()) if is_cancelled_cb else False)
            return ("salta", "skip", [])

        with patch("modules.music_player.capture_and_process_voice", side_effect=_gated_capture):
            task = asyncio.create_task(mp._voice_command_loop(1, 11, listen_gen=1))
            await capture_entered.wait()
            # Usuario abandona físicamente el canal durante la captura
            member.voice.channel = None
            capture_release.set()
            await task

        self.assertEqual(cancel_seen, [True])
        self.assertEqual(skip_mock.await_count, 0)
        self.assertFalse(mp.voice_command_mode[1][11])

    async def test_voice_state_update_revokes_only_departing_user_in_music_and_translator(self):
        g = _FakeGuild(1)
        g2 = _FakeGuild(2)
        vc_ch1 = _FakeVoiceChannel(100, g)
        vc_ch1_other = _FakeVoiceChannel(101, g)
        vc_ch2 = _FakeVoiceChannel(200, g2)
        m1 = g.add_member(_FakeMember(11, g, vc_ch1))
        m2 = g.add_member(_FakeMember(22, g, vc_ch1))
        g2.add_member(_FakeMember(11, g2, vc_ch2))
        bot = _FakeBot([g, g2])

        mp = MusicPlayer.__new__(MusicPlayer)
        mp.bot = bot
        mp._vsm = VoiceSessionManager()
        mp.voice_clients = {1: _FakeVoiceClient(vc_ch1), 2: _FakeVoiceClient(vc_ch2)}
        mp.voice_command_mode = {1: {11: True, 22: True}, 2: {11: True}}
        mp._listen_gen = {(1, 11): 1, (1, 22): 1, (2, 11): 1}
        mp._pending_listen_requests = {}
        mp._listen_initial_join_tickets = {}
        mp._voice_command_tasks = {}
        mp.voice_receivers = {}
        mp._has_active_or_pending_listeners = lambda gid: any(mp.voice_command_mode.get(gid, {}).values())

        # m1 se mueve a otro canal en guild 1 -> revoca solo (1, 11)
        m1.voice.channel = vc_ch1_other
        revoked = await mp.handle_member_voice_state_update(
            m1, _FakeVoiceState(vc_ch1), _FakeVoiceState(vc_ch1_other)
        )
        self.assertTrue(revoked)
        self.assertFalse(mp.voice_command_mode[1][11])
        self.assertTrue(mp.voice_command_mode[1][22])
        self.assertTrue(mp.voice_command_mode[2][11])

        # Traductor: m1 sale del canal mientras m2 sigue activo -> revoca solo m1 y detiene TTS de m1
        vsm = VoiceSessionManager()
        vc = _FakeVoiceClient(vc_ch1)
        vsm.voice_clients[g.id] = vc
        tr_manager._sessions.clear()
        sess = TranslatorSession(g.id, bot, session_manager=vsm)
        sess._session_token = 88
        sess._listening_active = True
        sess.voice_client = vc
        sess._authorized_voice_channel_id = vc_ch1.id
        sess.add_user(11, text_channel_id=10)
        sess.add_user(22, text_channel_id=20)
        tr_manager._sessions[g.id] = sess

        m1.voice.channel = None
        tr_revoked = await tr_manager.handle_voice_state_update(
            m1, _FakeVoiceState(vc_ch1), _FakeVoiceState(None)
        )
        self.assertTrue(tr_revoked)
        self.assertNotIn(11, sess._active_users)
        self.assertIn(22, sess._active_users)
        self.assertIs(tr_manager._sessions.get(g.id), sess)

        # m2 abandona -> sesión destruida
        m2.voice.channel = None
        tr_revoked_2 = await tr_manager.handle_voice_state_update(
            m2, _FakeVoiceState(vc_ch1), _FakeVoiceState(None)
        )
        self.assertTrue(tr_revoked_2)
        self.assertIsNone(tr_manager._sessions.get(g.id))

        # Verificar que bot_client expone on_voice_state_update
        self.assertTrue(callable(bot_client.on_voice_state_update))
        await vsm.aclose()


class TestP118DSPBufferOwnershipOnCancel(unittest.IsolatedAsyncioTestCase):
    async def test_voice_receiver_dsp_cancel_preserves_input_until_worker_exits_and_wipes_late_output(self):
        vsm = VoiceSessionManager()
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        vr = VoiceReceiver(vc, guild_id=g.id, session_manager=vsm)
        vr._state = "ACTIVE"
        vr._session_token = 1
        vr._allowed_users.add(11)

        orig_buf = bytearray([7] * 64)
        utt = SegmentedUtterance(
            user_id=11,
            generation=0,
            pcm_data=orig_buf,
            close_reason="silence",
            voiced_bytes=len(orig_buf),
            duration_s=0.1,
            created_at=time.monotonic(),
        )

        class _FakeSink:
            def get_user_generation(self, _uid):
                return 0

            async def wait_utterance(self, _uid, **_kw):
                return utt

        vr._sink = _FakeSink()

        dsp_entered = threading.Event()
        dsp_release = threading.Event()
        dsp_exited = threading.Event()
        seen_during_dsp: list[int] = []
        late_outputs: list[np.ndarray] = []

        def _blocked_dsp(buf, **_kw):
            dsp_entered.set()
            dsp_release.wait(timeout=2.0)
            seen_during_dsp.extend(buf)
            out = np.full(16, 0.75, dtype=np.float32)
            late_outputs.append(out)
            dsp_exited.set()
            return out

        with patch("modules.voice_receiver.pcm_48k_stereo_to_16k_mono_float32", side_effect=_blocked_dsp):
            task = asyncio.create_task(vr.capture_utterance_audio(11))
            await _wait_until(dsp_entered.is_set)

            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            # Mientras el hilo DSP sigue activo, orig_buf NO ha sido sobrescrito
            self.assertFalse(dsp_exited.is_set())
            self.assertTrue(all(b == 7 for b in orig_buf))

            # Al terminar el hilo DSP: leyó datos intactos, input queda en 0x00 y salida tardía en 0.0
            dsp_release.set()
            await _wait_until(lambda: dsp_exited.is_set() and all(b == 0 for b in orig_buf))
            self.assertTrue(all(b == 7 for b in seen_during_dsp))
            self.assertEqual(len(late_outputs), 1)
            await _wait_until(lambda: float(np.max(np.abs(late_outputs[0]))) == 0.0)

        await vsm.aclose()

    async def test_translator_dsp_cancel_keeps_inflight_accounting_and_wipes_after_exit(self):
        g = _FakeGuild(1)
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        sess = TranslatorSession(g.id, bot, session_manager=vsm)
        sess._listening_active = True
        sess._session_token = 66
        sess.add_user(11, text_channel_id=10)
        gen = sess.get_user_consent_generation(11)

        orig_buf = bytearray([7] * 64)
        dsp_entered = threading.Event()
        dsp_release = threading.Event()
        dsp_exited = threading.Event()
        seen_during_dsp: list[int] = []
        late_outputs: list[np.ndarray] = []

        def _blocked_preprocess(buf):
            dsp_entered.set()
            dsp_release.wait(timeout=2.0)
            seen_during_dsp.extend(buf)
            out = np.full(16, 0.5, dtype=np.float32)
            late_outputs.append(out)
            dsp_exited.set()
            return out

        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.preprocess_audio", side_effect=_blocked_preprocess
        ):
            task = asyncio.create_task(sess._on_speech(11, orig_buf, consent_gen=gen))
            await _wait_until(dsp_entered.is_set)

            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            # Mientras el hilo DSP sigue pendiente: buffer intacto y contabilidad en vuelo > 0
            self.assertFalse(dsp_exited.is_set())
            self.assertTrue(all(b == 7 for b in orig_buf))
            self.assertEqual(sess.get_memory_stats(11)["inflight_bytes"], 64)

            dsp_release.set()
            await _wait_until(lambda: sess.get_memory_stats(11)["inflight_bytes"] == 0)
            self.assertTrue(all(b == 7 for b in seen_during_dsp))
            self.assertTrue(all(b == 0 for b in orig_buf))
            self.assertEqual(len(late_outputs), 1)
            self.assertEqual(float(np.max(np.abs(late_outputs[0]))), 0.0)

        await vsm.aclose()

    async def test_smart_record_audio_vad_cancel_preserves_mono_probe_and_wipes_candidate_pcm(self):
        vsm = VoiceSessionManager()
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        vr = VoiceReceiver(vc, guild_id=g.id, session_manager=vsm)
        vr._state = "ACTIVE"
        vr._session_token = 1
        vr._allowed_users.add(11)

        # 960 frames estéreo int16 = 3,840 bytes -> 960 muestras mono float32
        orig_pcm = bytearray([7] * 3840)
        candidate = SegmentedUtterance(
            user_id=11,
            generation=0,
            pcm_data=orig_pcm,
            close_reason="max_record_time_flush",
            voiced_bytes=len(orig_pcm),
            duration_s=0.02,
            created_at=time.monotonic(),
        )

        class _FakeSinkFlush:
            _segmenter = object()

            async def wait_utterance(self, _uid, **_kw):
                return None

            def flush_user(self, _uid, **_kw):
                return candidate

        vr._sink = _FakeSinkFlush()

        vad_entered = threading.Event()
        vad_release = threading.Event()
        vad_exited = threading.Event()
        probe_refs: list[np.ndarray] = []
        nonzero_seen_inside: list[int] = []

        def _blocked_vad(arr, **_kw):
            probe_refs.append(arr)
            vad_entered.set()
            vad_release.wait(timeout=2.0)
            nonzero_seen_inside.append(int(np.count_nonzero(arr)))
            vad_exited.set()
            return False

        with patch("modules.voice_receiver.detect_voice_activity", side_effect=_blocked_vad):
            task = asyncio.create_task(vr.smart_record_audio(11, max_record_time=0.05))
            await _wait_until(vad_entered.is_set)

            self.assertEqual(len(probe_refs), 1)
            self.assertEqual(int(np.count_nonzero(probe_refs[0])), 960)

            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            # Mientras el hilo VAD sigue suspendido: mono_probe intacto y candidate.pcm_data ya limpio
            self.assertFalse(vad_exited.is_set())
            self.assertEqual(int(np.count_nonzero(probe_refs[0])), 960)
            self.assertTrue(all(b == 0 for b in orig_pcm))
            self.assertEqual(len(candidate.pcm_data), 0)

            vad_release.set()
            await _wait_until(lambda: vad_exited.is_set() and int(np.count_nonzero(probe_refs[0])) == 0)
            self.assertEqual(nonzero_seen_inside, [960])

        await vsm.aclose()


class _CaptureLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class TestP016MusicSearchPrivacySanitization(unittest.IsolatedAsyncioTestCase):
    def _attach_capture(self) -> tuple[_CaptureLogHandler, logging.Logger, int]:
        root = logging.getLogger()
        old_level = root.level
        handler = _CaptureLogHandler()
        handler.setFormatter(logging.Formatter("%(name)s:%(levelname)s:%(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        return handler, root, old_level

    async def test_voice_play_song_youtube_timeout_never_leaks_query_in_logs_or_response(self):
        sentinel_query = "centinela_busqueda_71"
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        g.add_member(_FakeMember(111, g, vc_ch))
        bot = _FakeBot([g])
        mp = MusicPlayer(bot)
        mp.voice_clients[g.id] = vc
        mp.is_connected = lambda _gid: True  # type: ignore[method-assign]
        handler_cmd = VoiceCommandHandler(bot, mp)

        capture, root, old_level = self._attach_capture()
        try:
            async def _fake_wait_for(aw, **_kw):
                if hasattr(aw, "cancel"):
                    aw.cancel()
                if hasattr(aw, "close"):
                    aw.close()
                raise asyncio.TimeoutError("centinela_timeout_detail_71")

            class _QuietYDL:
                def __init__(self, _opts):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def extract_info(self, *_args, **_kw):
                    return None

            with patch.object(youtube_utils.yt_dlp, "YoutubeDL", _QuietYDL), patch.object(
                youtube_utils.asyncio, "wait_for", side_effect=_fake_wait_for
            ), patch("modules.music_player.get_spotify_token", return_value=None):
                resp = await handler_cmd.handle_voice_command(
                    111,
                    g.id,
                    "play_song",
                    [{"type": "song", "value": sentinel_query}],
                    f"reproduce {sentinel_query}",
                )
        finally:
            root.removeHandler(capture)
            root.setLevel(old_level)

        joined_logs = "\n".join(capture.messages)
        self.assertIn("youtube_search_timeout", joined_logs)
        self.assertNotIn(sentinel_query, joined_logs)
        self.assertNotIn("centinela_timeout_detail_71", joined_logs)
        self.assertNotIn(sentinel_query, resp)
        self.assertNotIn("centinela_timeout_detail_71", resp)
        self.assertIn("No pude encontrar resultados", resp)

    async def test_voice_play_song_provider_exceptions_never_leak_query_or_error_in_logs_or_response(self):
        sentinel_query = "centinela_busqueda_71"
        sentinels = (
            sentinel_query,
            "centinela_error_71",
            "centinela_spotify_err_71",
            "centinela_play_err_71",
            "centinela_token_err_71",
            "centinela_url_err_71",
        )
        g = _FakeGuild(1)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        g.add_member(_FakeMember(111, g, vc_ch))
        bot = _FakeBot([g])
        mp = MusicPlayer(bot)
        mp.voice_clients[g.id] = vc
        mp.is_connected = lambda _gid: True  # type: ignore[method-assign]
        handler_cmd = VoiceCommandHandler(bot, mp)

        capture, root, old_level = self._attach_capture()
        responses: list[str] = []
        try:
            # Subcaso A: fallos internos de YouTube (yt_dlp) y Spotify
            class _BrokenYDL:
                def __init__(self, _opts):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def extract_info(self, *_args, **_kw):
                    raise RuntimeError(f"centinela_error_71: upstream detail for {sentinel_query}")

            with patch.object(youtube_utils.yt_dlp, "YoutubeDL", _BrokenYDL), patch(
                "modules.music_player.get_spotify_token", return_value="fake-tok"
            ), patch.object(
                spotify_utils.requests,
                "get",
                side_effect=RuntimeError(f"centinela_spotify_err_71: {sentinel_query}"),
            ):
                responses.append(
                    await handler_cmd.handle_voice_command(
                        111,
                        g.id,
                        "play_song",
                        [{"type": "song", "value": sentinel_query}],
                        f"reproduce {sentinel_query}",
                    )
                )

            # Subcaso B: excepción que alcanza directamente el except de MusicPlayer.play_song()
            with patch(
                "modules.music_player.search_youtube",
                new_callable=AsyncMock,
                side_effect=RuntimeError(f"centinela_play_err_71: {sentinel_query}"),
            ):
                responses.append(
                    await handler_cmd.handle_voice_command(
                        111,
                        g.id,
                        "play_song",
                        [{"type": "song", "value": sentinel_query}],
                        f"reproduce {sentinel_query}",
                    )
                )

            # Subcaso C: get_spotify_token y extract_youtube_info
            spotify_utils._spotify_token = None
            spotify_utils._token_expiry = 0
            with patch.object(
                spotify_utils.requests,
                "post",
                side_effect=RuntimeError("centinela_token_err_71"),
            ):
                self.assertIsNone(spotify_utils.get_spotify_token())

            class _BrokenExtractYDL(_BrokenYDL):
                def extract_info(self, *_args, **_kw):
                    raise RuntimeError(f"centinela_url_err_71: {sentinel_query}")

            with patch.object(youtube_utils.yt_dlp, "YoutubeDL", _BrokenExtractYDL):
                self.assertIsNone(
                    await youtube_utils.extract_youtube_info(f"https://yt/watch?v={sentinel_query}")
                )
        finally:
            root.removeHandler(capture)
            root.setLevel(old_level)

        joined_logs = "\n".join(capture.messages)
        joined_resps = "\n".join(responses)
        self.assertIn("youtube_search_error", joined_logs)
        self.assertIn("spotify_search_unexpected_error", joined_logs)
        self.assertIn("play_song_error", joined_logs)
        self.assertIn("spotify_token_unexpected_error", joined_logs)
        self.assertIn("youtube_extract_error", joined_logs)
        for s in sentinels:
            self.assertNotIn(s, joined_logs)
            self.assertNotIn(s, joined_resps)

    async def test_try_extract_info_and_play_next_sanitize_external_exception_details(self):
        g = _FakeGuild(1)
        bot = _FakeBot([g])
        mp = MusicPlayer(bot)
        notified: list[str] = []

        async def _fake_notify(_gid, msg):
            notified.append(msg)

        mp._notify_error = _fake_notify  # type: ignore[method-assign]

        def _make_failing_ydl(err_msg: str):
            class _FailYDL:
                def __init__(self, _opts):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def extract_info(self, *_args, **_kw):
                    raise RuntimeError(err_msg)

            return _FailYDL

        capture, root, old_level = self._attach_capture()
        try:
            with patch("modules.music_player.yt_dlp.YoutubeDL", _make_failing_ydl("centinela_ytdlp_err_71")), patch(
                "modules.music_player.asyncio.sleep", new_callable=AsyncMock
            ):
                with self.assertRaises(Exception) as ctx_generic:
                    await mp._try_extract_info("https://yt/watch?v=centinela_busqueda_71", retries=1)

            with patch(
                "modules.music_player.yt_dlp.YoutubeDL",
                _make_failing_ydl("Sign in to confirm you're not a bot centinela_cookie_err_71"),
            ), patch("modules.music_player.asyncio.sleep", new_callable=AsyncMock), patch(
                "modules.music_player.is_cookie_error", return_value=True
            ):
                with self.assertRaises(Exception) as ctx_cookie:
                    await mp._try_extract_info("https://yt/watch?v=centinela_busqueda_71", retries=1)
        finally:
            root.removeHandler(capture)
            root.setLevel(old_level)

        joined_logs = "\n".join(capture.messages)
        for forbidden in ("centinela_ytdlp_err_71", "centinela_cookie_err_71", "centinela_busqueda_71"):
            self.assertNotIn(forbidden, joined_logs)
            self.assertNotIn(forbidden, str(ctx_generic.exception))
            self.assertNotIn(forbidden, str(ctx_cookie.exception))
        self.assertIn("yt_extract_failed", str(ctx_generic.exception))
        self.assertIn("cookies de YouTube", str(ctx_cookie.exception))
        self.assertIn("yt_extract_retry_error", joined_logs)

    async def test_play_next_download_failure_sanitizes_logs_stdout_stderr_and_channel_message(self):
        g = _FakeGuild(1)
        ch = _FakeTextChannel(10, g)
        ch.name = "music"
        g.add_channel(ch)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        vsm.voice_clients[g.id] = vc
        mp = MusicPlayer(bot, session_manager=vsm)
        mp.voice_clients[g.id] = vc

        song = {
            "url": "https://example.invalid/URL_CENTINELA",
            "title": "Prueba",
            "song_id": "s_p016_dl",
            "artist": "Art",
            "requester": 111,
        }
        mp.queues[g.id] = [song]

        seen_opts: list[dict] = []

        class _FailingDownloadYDL:
            def __init__(self, opts):
                seen_opts.append(dict(opts))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=False):
                assert download is True
                ydl_logger = seen_opts[-1]["logger"]
                ydl_logger.debug(f"DEBUG: {url}")
                ydl_logger.warning(f"WARNING: {url}")
                ydl_logger.error(f"ERROR: {url}")
                raise RuntimeError(url)

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        capture, root, old_level = self._attach_capture()
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf), patch(
                "modules.music_player.yt_dlp.YoutubeDL", _FailingDownloadYDL
            ):
                await mp._play_next(g.id, max_retries=0)
        finally:
            root.removeHandler(capture)
            root.setLevel(old_level)

        self.assertEqual(len(seen_opts), 1)
        self.assertTrue(seen_opts[0]["quiet"])
        self.assertTrue(seen_opts[0]["no_warnings"])
        self.assertTrue(seen_opts[0]["noprogress"])
        self.assertTrue(callable(getattr(seen_opts[0]["logger"], "error", None)))

        joined_logs = "\n".join(capture.messages)
        stdout_text = out_buf.getvalue()
        stderr_text = err_buf.getvalue()
        sent_text = "\n".join(str(item.get("content") or "") for item in ch.sent)

        self.assertIn("playback_error", joined_logs)
        self.assertEqual(len(ch.sent), 1)
        self.assertIn("playback_extract_failed", sent_text)
        for forbidden in ("URL_CENTINELA", "example.invalid"):
            self.assertNotIn(forbidden, joined_logs)
            self.assertNotIn(forbidden, stdout_text)
            self.assertNotIn(forbidden, stderr_text)
            self.assertNotIn(forbidden, sent_text)
        await vsm.aclose()

    async def test_on_song_finished_in_loop_sanitizes_current_and_suppresses_obsolete_error_callbacks(self):
        g = _FakeGuild(1)
        ch = _FakeTextChannel(10, g)
        ch.name = "music"
        g.add_channel(ch)
        vc_ch = _FakeVoiceChannel(100, g)
        vc = _FakeVoiceClient(vc_ch)
        bot = _FakeBot([g])
        vsm = VoiceSessionManager()
        vsm.voice_clients[g.id] = vc
        mp = MusicPlayer(bot, session_manager=vsm)
        mp.voice_clients[g.id] = vc

        # Subcaso A: callback vigente con error centinela
        pb_curr = vsm._issue_playback_token(g.id, "music", expected_vc=vc)
        self.assertIsNotNone(pb_curr)
        gen = mp._music_gen.get(g.id, 0)
        op_curr = MusicOpToken(guild_id=g.id, gen=gen, song_token=101)
        mp._active_op_tokens[g.id] = op_curr
        mp._track_playback_tokens[g.id] = pb_curr
        mp.is_playing[g.id] = True
        mp._in_use_cache_files[(g.id, op_curr.song_token)] = mp._in_use_cache_files.get(
            (g.id, op_curr.song_token), os.path.abspath(__file__)
        )

        out_a, err_a = io.StringIO(), io.StringIO()
        cap_a, root, old_level = self._attach_capture()
        try:
            with contextlib.redirect_stdout(out_a), contextlib.redirect_stderr(err_a):
                mp._on_song_finished_in_loop(
                    RuntimeError("CALLBACK_CENTINELA_CURRENT"), g.id, op_curr, pb_curr
                )
                await asyncio.sleep(0)
                await asyncio.sleep(0)
        finally:
            root.removeHandler(cap_a)
            root.setLevel(old_level)

        logs_a = "\n".join(cap_a.messages)
        sent_a = "\n".join(str(item.get("content") or "") for item in ch.sent)
        self.assertIsNone(vsm.get_playback_owner(g.id))
        self.assertNotIn((g.id, op_curr.song_token), mp._in_use_cache_files)
        self.assertIn("playback_after_error", logs_a)
        self.assertIn("current=True", logs_a)
        self.assertEqual(len(ch.sent), 1)
        self.assertIn("playback_after_error", sent_a)
        for txt in (logs_a, out_a.getvalue(), err_a.getvalue(), sent_a):
            self.assertNotIn("CALLBACK_CENTINELA_CURRENT", txt)

        # Subcaso B: callback obsoleto con error centinela (no notifica, sí limpia pin propio y preserva token nuevo)
        ch.sent.clear()
        pb_new = vsm._issue_playback_token(g.id, "music", expected_vc=vc)
        self.assertIsNotNone(pb_new)
        op_old = MusicOpToken(guild_id=g.id, gen=gen, song_token=201)
        op_new = MusicOpToken(guild_id=g.id, gen=gen, song_token=202)
        mp._active_op_tokens[g.id] = op_new
        mp._track_playback_tokens[g.id] = pb_new
        mp.is_playing[g.id] = True
        mp._in_use_cache_files[(g.id, op_old.song_token)] = os.path.abspath(__file__)

        out_b, err_b = io.StringIO(), io.StringIO()
        cap_b, root, old_level = self._attach_capture()
        try:
            with contextlib.redirect_stdout(out_b), contextlib.redirect_stderr(err_b):
                mp._on_song_finished_in_loop(
                    RuntimeError("CALLBACK_CENTINELA_STALE"), g.id, op_old, pb_curr
                )
                await asyncio.sleep(0)
                await asyncio.sleep(0)
        finally:
            root.removeHandler(cap_b)
            root.setLevel(old_level)

        logs_b = "\n".join(cap_b.messages)
        self.assertEqual(vsm.get_playback_owner(g.id), "music")
        self.assertEqual(vsm.get_playback_token(g.id), pb_new)
        self.assertEqual(mp._active_op_tokens[g.id], op_new)
        self.assertTrue(mp.is_playing[g.id])
        self.assertNotIn((g.id, op_old.song_token), mp._in_use_cache_files)
        self.assertIn("playback_after_error", logs_b)
        self.assertIn("current=False", logs_b)
        self.assertEqual(len(ch.sent), 0)
        for txt in (logs_b, out_b.getvalue(), err_b.getvalue()):
            self.assertNotIn("CALLBACK_CENTINELA_STALE", txt)
        await vsm.aclose()

    async def test_notify_error_failure_and_ytdlp_search_logger_suppress_sentinels(self):
        g = _FakeGuild(1)
        ch = _FakeTextChannel(10, g)
        ch.name = "music"

        async def _boom_send(*_args, **_kwargs):
            raise RuntimeError("NOTIFY_CENTINELA_73")

        ch.send_hook = _boom_send
        g.add_channel(ch)
        bot = _FakeBot([g])
        mp = MusicPlayer(bot)

        seen_opts: list[dict] = []

        class _NoisyYDL:
            def __init__(self, opts):
                seen_opts.append(dict(opts))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, target, download=False):
                ydl_logger = seen_opts[-1]["logger"]
                ydl_logger.debug(f"debug {target}")
                ydl_logger.warning(f"warn {target}")
                ydl_logger.error(f"err {target}")
                return None

        out_buf, err_buf = io.StringIO(), io.StringIO()
        capture, root, old_level = self._attach_capture()
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                await mp._notify_error(g.id, "safe message")
                with patch.object(youtube_utils.yt_dlp, "YoutubeDL", _NoisyYDL):
                    self.assertIsNone(await youtube_utils.search_youtube("QUERY_CENTINELA_73"))
                    self.assertIsNone(
                        await youtube_utils.extract_youtube_info(
                            "https://example.invalid/EXTRACT_CENTINELA_73"
                        )
                    )
        finally:
            root.removeHandler(capture)
            root.setLevel(old_level)

        self.assertEqual(len(seen_opts), 2)
        for opts in seen_opts:
            self.assertTrue(opts["quiet"])
            self.assertTrue(opts["no_warnings"])
            self.assertTrue(opts["noprogress"])
            self.assertIsNotNone(opts.get("logger"))

        joined_logs = "\n".join(capture.messages)
        self.assertIn("playback_notify_error", joined_logs)
        for forbidden in ("NOTIFY_CENTINELA_73", "QUERY_CENTINELA_73", "EXTRACT_CENTINELA_73"):
            self.assertNotIn(forbidden, joined_logs)
            self.assertNotIn(forbidden, out_buf.getvalue())
            self.assertNotIn(forbidden, err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
