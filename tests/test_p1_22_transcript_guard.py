"""Deterministic offline regression suite for P1.22 (T-P122-01..20).

Zero external network, zero human audio, zero real provider calls.
Covers:
  - utils/transcript_guard.py (pure module, Discord/STT/DB-agnostic)
  - STTBackendResponse per-segment metadata (missing, partial, NaN/inf, multi-segment)
  - STTQueueManager DROPPED_ANOMALOUS + strict precedence (cancel/revoke > wipe > empty > anomalous)
  - Short-loop single-token (>=6 voice/http, >=7+share translate) & 2-3 word cycle containment
  - Natural Spanish emphasis in /translate (4x "Sí, sí, sí, sí, ya te escucho bien...")
  - WHISPER_USE_API=true anomalous API output does NOT fallback to local STT
  - HTTP /transcription Layer 1 (400 rejected_anomalous_transcript) & Layer 2 (400 rejected_anomalous_query)
    preserving request_id idempotency and never returning 200 executed
  - VoiceCommandHandler removes fallback to raw transcription when song entity is missing
  - MusicPlayer.play_song(), !play, and /play reject BEFORE join_voice_channel() and external calls
  - Strict urlsplit URL validation (case, credentials, spoofed hosts, 512 vs 513, source restrictions)
  - Positive controls (20 Spanish commands, 16 repeated titles, long titles, URLs, /translate, HTTP)
  - Sanitized logging (zero literal transcript or query text leaked)
"""
from __future__ import annotations

import asyncio
import math
import struct
import threading
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

import tests.test_block_0a_regression as gate0a_mod  # noqa: F401
from modules import transcription_server, voice_processor
from modules.intent_processor import IntentProcessor
from modules.music_player import MusicPlayer
from modules.voice_commands import VoiceCommandHandler
from translator import manager as tr_manager
from translator import stt as tr_stt
from utils.stt_backends import (
    FasterWhisperBackend,
    OpenAIWhisperBackend,
    STTBackendConfig,
    STTBackendRequest,
    STTBackendResponse,
    STTErrorCode,
)
from utils.stt_queue import STTQueueManager, STTStatus
from utils.transcript_guard import (
    ALLOWED_MUSIC_URL_HOSTS,
    MAX_MUSIC_QUERY_CHARS_HTTP,
    MAX_MUSIC_QUERY_CHARS_VOICE,
    MAX_MUSIC_QUERY_CHARS_WRITTEN,
    MAX_MUSIC_QUERY_WORDS,
    MAX_MUSIC_URL_CHARS,
    MAX_TRANSCRIPT_CHARS_TRANSLATE,
    MAX_TRANSCRIPT_CHARS_VOICE,
    SegmentMetadata,
    evaluate_music_query,
    evaluate_transcript,
    validate_music_url,
)


def _has_real_flask() -> bool:
    return "flask" in gate0a_mod.REAL_MODULES and hasattr(transcription_server.app, "test_client")


class _FakeBackend:
    """In-memory deterministic STTBackend double returning scripted responses."""

    def __init__(self, response: STTBackendResponse):
        self._resp = response
        self.loaded = False
        self.transcribe_calls = 0

    @property
    def name(self) -> str:
        return "fake_backend"

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    @property
    def compute_type_effective(self) -> str | None:
        return "fake"

    def load(self) -> float:
        self.loaded = True
        return 0.001

    def transcribe(self, request: STTBackendRequest) -> STTBackendResponse:
        self.transcribe_calls += 1
        return self._resp

    def unload(self) -> None:
        self.loaded = False


class TestP122TranscriptGuard(unittest.TestCase):
    # ── T-P122-01 & 02: Equivalent 668/3.08 and 390/0.84 anomalies ──
    def test_T_P122_01_and_02_long_and_dense_anomalies_zero_external_effects(self):
        anomalies = [
            (("pausa la musica " * 42).strip()[:668], 3.08),
            (("Pon " + "la musica " * 68).strip()[:668], 3.08),
            (("Reproduce " + "salta otra vez " * 45).strip()[:668], 3.08),
            (("Play " + "volume up " * 70).strip()[:668], 3.08),
            (("Quiero escuchar " + "cancion nueva " * 48).strip()[:668], 3.08),
            (("sube el volumen " * 25).strip()[:390], 0.84),
            (("Pon " + "la cancion de moda " * 22).strip()[:390], 0.84),
            (("Reproduce " + "rock en espanol " * 25).strip()[:390], 0.84),
        ]

        async def _run() -> None:
            for text, dur in anomalies:
                backend = _FakeBackend(
                    STTBackendResponse(text=text, language="es", confidence=0.95, backend_name="fake")
                )
                mgr = STTQueueManager(backend=backend)
                audio = np.zeros(int(16_000 * dur), dtype=np.float32)
                try:
                    with (
                        patch.object(voice_processor, "stt_queue_manager", mgr),
                        patch.object(voice_processor.intent_processor, "process_text", new=AsyncMock()) as m_nlu,
                        patch("modules.music_player.search_youtube", new=AsyncMock()) as m_yt,
                        patch("modules.music_player.get_spotify_token", return_value=None) as m_sp,
                        patch("modules.music_player.add_song_to_history", new=AsyncMock()) as m_hist,
                        patch.object(voice_processor.config, "WHISPER_USE_API", False),
                    ):
                        out = await voice_processor.process_audio_array(audio, user_id=11)
                        self.assertIsNone(out)
                        self.assertEqual(m_nlu.await_count, 0)
                        self.assertEqual(m_yt.await_count, 0)
                        self.assertEqual(m_sp.call_count, 0)
                        self.assertEqual(m_hist.await_count, 0)
                        self.assertEqual(mgr.metrics["dropped_anomalous"], 1)
                finally:
                    await mgr.shutdown()

        asyncio.run(_run())

    # ── T-P122-03: Reviewer's short-loop cases & 2-3 word cycles ──
    def test_T_P122_03_short_single_token_and_cycle_loops_blocked(self):
        short_loops = [
            "Pon " + ("mariposa " * 8).strip(),
            "Pon " + ("corazón " * 7).strip(),
            "Pon " + ("estrellas " * 9).strip(),
            "Pon " + ("la luna " * 4).strip(),
            "Pon " + ("sol mar azul " * 4).strip(),
        ]
        ip = IntentProcessor()
        fake_member = MagicMock(voice=MagicMock(channel=MagicMock(id=555)))
        fake_guild = MagicMock(id=777, get_member=lambda uid: fake_member)
        fake_bot = MagicMock(get_guild=lambda gid: fake_guild if gid == 777 else None, guilds=[fake_guild])
        mp = MusicPlayer(fake_bot)
        mp.is_connected = MagicMock(return_value=True)
        handler = VoiceCommandHandler(fake_bot, mp)

        async def _run() -> None:
            with (
                patch("modules.music_player.search_youtube", new=AsyncMock()) as m_yt,
                patch("modules.music_player.get_spotify_token", return_value=None) as m_sp,
                patch("modules.music_player.add_song_to_history", new=AsyncMock()) as m_hist,
            ):
                for txt in short_loops:
                    for prof in ("voice", "http"):
                        dec = evaluate_transcript(txt, profile=prof, duration_s=None)
                        self.assertFalse(dec.allowed, f"Expected reject for {prof}: {txt}")
                        self.assertFalse(voice_processor._is_valid_transcription(txt))
                    res = await ip.process_text(txt)
                    await handler.handle_voice_command(11, 777, res["intent"], res["entities"], txt, source="http")
                self.assertEqual(m_yt.await_count, 0)
                self.assertEqual(m_sp.call_count, 0)
                self.assertEqual(m_hist.await_count, 0)

        asyncio.run(_run())

    # ── T-P122-04..06: Punctuation/Unicode, cyclic TTR, CJK/char loops, density ──
    def test_T_P122_04_to_06_unicode_punct_ttr_cjk_and_density(self):
        cases = [
            ("pausa, pausa, pausa, pausa, pausa, pausa, pausa, pausa, pausa, pausa, pausa, pausa", "voice", 2.0),
            ("Pon ñandú; ñandú; ñandú; ñandú; ñandú; ñandú; ñandú; ñandú; ñandú; ñandú; ñandú; ñandú", "voice", 2.1),
            ("n\u0303andu\u0301, ñandú, n\u0303andu\u0301, ñandú, n\u0303andu\u0301, ñandú, n\u0303andu\u0301, ñandú", "voice", 2.0),
            ("Pon " + ("a" * 120), "voice", 2.0),
            ("ja" * 100, "voice", 2.0),
            ("音楽を再生して" * 18, "translate", 3.0),
            ("hola que tal como estas hoy amigo todo muy bien si", "voice", 0.35),
        ]
        for txt, prof, dur in cases:
            dec = evaluate_transcript(txt, profile=prof, duration_s=dur)
            self.assertFalse(dec.allowed, f"Expected reject for {prof}: {txt[:40]}")
            self.assertNotIn(txt[:10], str(dec.metrics))

        # C01: cyclic low-TTR caught by music query guard R7 (0.35) even without metadata.
        c01 = "alpha beta gamma alpha delta beta alpha gamma beta delta alpha beta gamma alpha delta beta"
        q_dec = evaluate_music_query(c01, source="voice")
        self.assertFalse(q_dec.allowed)
        self.assertEqual(q_dec.reason, "query_low_ttr")

    # ── T-P122-07: Per-segment Whisper metadata (joint evaluation, partial, NaN/inf, multi-seg) ──
    def test_T_P122_07_per_segment_metadata_and_no_cross_segment_mixing(self):
        # Absent / partial / non-finite metadata must NOT break or false-reject normal text.
        normal = "Quiero escuchar música tranquila de piano para estudiar."
        self.assertTrue(evaluate_transcript(normal, profile="voice", metadata=None).allowed)
        self.assertTrue(evaluate_transcript(normal, profile="voice", metadata=()).allowed)
        bad_vals = (
            SegmentMetadata(
                text_len=len(normal),
                compression_ratio=float("nan"),
                no_speech_prob=float("inf"),
                avg_logprob=float("-inf"),
            ),
        )
        self.assertTrue(evaluate_transcript(normal, profile="voice", metadata=bad_vals).allowed)

        # Multi-segment: high no_speech_prob on tiny segment A MUST NOT combine with low avg_logprob on clean segment B!
        mixed_safe = (
            SegmentMetadata(text_len=10, compression_ratio=1.1, no_speech_prob=0.99, avg_logprob=-0.10),
            SegmentMetadata(text_len=80, compression_ratio=1.2, no_speech_prob=0.05, avg_logprob=-1.50),
        )
        self.assertTrue(evaluate_transcript(normal, profile="voice", metadata=mixed_safe).allowed)

        # Dominant looping segment triggers decoder_compression_ratio.
        dominant_loop = (
            SegmentMetadata(text_len=10, compression_ratio=1.1, no_speech_prob=0.05, avg_logprob=-0.20),
            SegmentMetadata(text_len=70, compression_ratio=3.1, no_speech_prob=0.20, avg_logprob=-1.40),
        )
        d_comp = evaluate_transcript(normal, profile="voice", metadata=dominant_loop)
        self.assertFalse(d_comp.allowed)
        self.assertEqual(d_comp.reason, "decoder_compression_ratio")

        # Dominant high no_speech + low avg_logprob on same segment triggers decoder_no_speech.
        dominant_nsp = (
            SegmentMetadata(text_len=60, compression_ratio=1.2, no_speech_prob=0.95, avg_logprob=-1.30),
        )
        d_nsp = evaluate_transcript(normal, profile="voice", metadata=dominant_nsp)
        self.assertFalse(d_nsp.allowed)
        self.assertEqual(d_nsp.reason, "decoder_no_speech")

        # Verify OpenAIWhisperBackend and FasterWhisperBackend extract per-segment metadata safely.
        cfg = STTBackendConfig(backend="openai_whisper", model_size="base")
        oa_backend = OpenAIWhisperBackend(
            cfg,
            model_loader=lambda: types.SimpleNamespace(
                transcribe=lambda *_a, **_kw: {
                    "text": "hola mundo",
                    "language": "es",
                    "segments": [
                        {"text": "hola", "avg_logprob": -0.2, "compression_ratio": 1.3, "no_speech_prob": 0.05},
                        {"text": "mundo", "avg_logprob": float("nan"), "compression_ratio": True, "no_speech_prob": 0.1},
                    ],
                }
            ),
        )
        oa_resp = oa_backend.transcribe(STTBackendRequest(audio_input=np.zeros(1600, dtype=np.float32)))
        self.assertEqual(len(oa_resp.segment_metadata), 2)
        self.assertEqual(oa_resp.segment_metadata[0].compression_ratio, 1.3)
        self.assertIsNone(oa_resp.segment_metadata[1].avg_logprob)
        self.assertIsNone(oa_resp.segment_metadata[1].compression_ratio)

        fw_backend = FasterWhisperBackend(
            STTBackendConfig(backend="faster_whisper", model_size="base"),
            model_factory=lambda *_a, **_kw: types.SimpleNamespace(
                model=types.SimpleNamespace(compute_type="int8"),
                transcribe=lambda *_a, **_kw: (
                    iter([
                        types.SimpleNamespace(text="uno dos", avg_logprob=-0.3, compression_ratio=1.4, no_speech_prob=0.02),
                    ]),
                    types.SimpleNamespace(language="es", language_probability=0.98),
                ),
            ),
        )
        fw_resp = fw_backend.transcribe(STTBackendRequest(audio_input=np.zeros(1600, dtype=np.float32)))
        self.assertEqual(len(fw_resp.segment_metadata), 1)
        self.assertEqual(fw_resp.segment_metadata[0].compression_ratio, 1.4)
        self.assertEqual(fw_resp.segment_metadata[0].no_speech_prob, 0.02)

    # ── T-P122-08: WHISPER_USE_API=true anomalous API output does NOT fallback to local ──
    def test_T_P122_08_api_anomalous_no_local_fallback_but_api_error_keeps_fallback(self):
        import os, tempfile

        async def _run() -> None:
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                anomalous = "Pon " + ("mariposa " * 8).strip()
                with (
                    patch.object(voice_processor.config, "WHISPER_USE_API", True),
                    patch.object(voice_processor, "_transcribe_with_api", new=AsyncMock(return_value=anomalous)) as m_api,
                    patch.object(voice_processor, "_transcribe_with_local", new=AsyncMock(return_value="pausa")) as m_loc,
                ):
                    out = await voice_processor.transcribe_audio(path, audio_duration_s=2.0)
                    self.assertIsNone(out)
                    self.assertEqual(m_api.await_count, 1)
                    self.assertEqual(m_loc.await_count, 0)

                # API failure (None) still falls back to local STT as documented.
                with (
                    patch.object(voice_processor.config, "WHISPER_USE_API", True),
                    patch.object(voice_processor, "_transcribe_with_api", new=AsyncMock(return_value=None)) as m_api2,
                    patch.object(voice_processor, "_transcribe_with_local", new=AsyncMock(return_value="pausa")) as m_loc2,
                ):
                    out2 = await voice_processor.transcribe_audio(path, audio_duration_s=2.0)
                    self.assertEqual(out2, "pausa")
                    self.assertEqual(m_api2.await_count, 1)
                    self.assertEqual(m_loc2.await_count, 1)
            finally:
                if os.path.exists(path):
                    os.remove(path)

        asyncio.run(_run())

    # ── T-P122-09: HTTP /transcription Layer 1 & Layer 2 + idempotency ──
    @unittest.skipUnless(_has_real_flask(), "Real Flask required for HTTP endpoint test")
    def test_T_P122_09_http_layer1_and_layer2_reject_with_400_and_preserve_idempotency(self):
        transcription_server.reset_request_ledger()
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()
        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(loop_ready.set)
            loop.run_forever()

        t = threading.Thread(target=_run_loop, daemon=True)
        t.start()
        self.assertTrue(loop_ready.wait(timeout=1.0))

        fake_bot = types.SimpleNamespace(loop=loop)
        fake_handler = MagicMock()
        fake_handler.handle_voice_command = AsyncMock(return_value="ok")
        orig_bot = transcription_server.bot
        orig_handler = transcription_server.voice_command_handler
        transcription_server.bot = fake_bot
        transcription_server.voice_command_handler = fake_handler
        client = transcription_server.app.test_client()
        try:
            with patch.object(transcription_server.config, "TRANSCRIPTION_API_TOKEN", "tok-test"):
                # 1) Layer 1 rejection (short loop < 300 chars): HTTP 400 + deduplicated + payload_mismatch 409
                r1 = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": "Pon " + ("mariposa " * 8).strip()},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-l1"},
                )
                self.assertEqual(r1.status_code, 400)
                j1 = r1.get_json()
                self.assertFalse(j1["accepted"])
                self.assertEqual(j1["status"], "rejected_anomalous_transcript")
                self.assertEqual(fake_handler.handle_voice_command.await_count, 0)

                r1_dup = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": "Pon " + ("mariposa " * 8).strip()},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-l1"},
                )
                self.assertEqual(r1_dup.status_code, 400)
                self.assertTrue(r1_dup.get_json().get("deduplicated"))

                r1_mismatch = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": "pausa"},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-l1"},
                )
                self.assertEqual(r1_mismatch.status_code, 409)

                # 2) Layer 2 rejection (passes Layer 1, rejected by R7 music query guard: >180 chars or >24 words)
                long_music = (
                    "Reproduce Concierto para Violín y Orquesta en Re Mayor Opus Treinta y Cinco Primer Movimiento "
                    "Allegro Moderato Interpretado por la Orquesta Filarmónica de Viena en Vivo en la Sala Dorada Remasterizada"
                )
                self.assertTrue(evaluate_transcript(long_music, profile="http", duration_s=None).allowed)
                r2 = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": long_music},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-l2"},
                )
                self.assertEqual(r2.status_code, 400)
                j2 = r2.get_json()
                self.assertFalse(j2["accepted"])
                self.assertEqual(j2["status"], "rejected_anomalous_query")
                self.assertEqual(fake_handler.handle_voice_command.await_count, 0)

                # 3) Positive control: valid command executes (HTTP 200 executed)
                r3 = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": "reproduce Bohemian Rhapsody de Queen"},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-ok"},
                )
                self.assertEqual(r3.status_code, 200)
                self.assertTrue(r3.get_json()["accepted"])
                self.assertEqual(r3.get_json()["status"], "executed")
                self.assertEqual(fake_handler.handle_voice_command.await_count, 1)
                self.assertEqual(fake_handler.handle_voice_command.await_args.kwargs.get("source"), "http")
        finally:
            transcription_server.bot = orig_bot
            transcription_server.voice_command_handler = orig_handler
            transcription_server.reset_request_ledger()
            loop.call_soon_threadsafe(loop.stop)
            t.join(timeout=1.0)
            loop.close()

    # ── T-P122-10: /translate anomaly blocks translate, Discord, TTS, and DB ──
    def test_T_P122_10_translate_blocks_anomalous_zero_downstream_effects(self):
        async def _run() -> None:
            anom = ("hola mundo otra vez " * 35).strip()[:668]
            backend = _FakeBackend(
                STTBackendResponse(text=anom, language="es", confidence=0.95, backend_name="fake")
            )
            mgr = STTQueueManager(backend=backend)
            try:
                with (
                    patch.object(tr_stt, "stt_queue_manager", mgr),
                    patch.object(tr_manager.tr, "translate_text", new=AsyncMock()) as m_tr,
                    patch.object(tr_manager.tts, "synthesize", new=AsyncMock()) as m_tts,
                    patch.object(tr_manager, "save_translation", new=AsyncMock()) as m_db,
                    patch.object(tr_manager, "get_user_settings", new=AsyncMock(return_value={"target_lang": "en", "save_history": 1})),
                    patch.object(tr_manager, "build_whisper_prompt", new=AsyncMock(return_value="")),
                ):
                    send_spy = AsyncMock()
                    fake_ch = types.SimpleNamespace(send=send_spy)
                    fake_guild = types.SimpleNamespace(get_channel=lambda cid: fake_ch)
                    fake_bot = types.SimpleNamespace(get_guild=lambda gid: fake_guild)
                    sess = tr_manager.TranslatorSession(777, fake_bot)
                    sess._listening_active = True
                    sess._session_token = 1
                    sess.voice_client = types.SimpleNamespace(is_connected=lambda: True, is_playing=lambda: False, is_paused=lambda: False)
                    sess.add_user(11, text_channel_id=100)
                    gen = sess.get_user_consent_generation(11)
                    await sess._on_speech(11, bytearray(int(48_000 * 2 * 2 * 3.08)), consent_gen=gen)
                    self.assertEqual(m_tr.await_count, 0)
                    self.assertEqual(send_spy.await_count, 0)
                    self.assertEqual(m_tts.await_count, 0)
                    self.assertEqual(m_db.await_count, 0)
                    self.assertEqual(mgr.metrics["dropped_anomalous"], 1)
            finally:
                await mgr.shutdown()

        asyncio.run(_run())

    # ── T-P122-11: VoiceCommandHandler removes fallback to raw transcription ──
    def test_T_P122_11_voice_command_handler_no_transcription_fallback(self):
        mp = MagicMock()
        mp.play_song = AsyncMock(return_value="played")
        handler = VoiceCommandHandler(MagicMock(), mp)

        async def _run() -> None:
            reply = await handler.handle_voice_command(
                11, 777, "play_song", [], "Pon " + ("mariposa " * 8).strip()
            )
            self.assertEqual(mp.play_song.await_count, 0)
            self.assertIn("canción", reply.lower())

        asyncio.run(_run())

    # ── T-P122-12: !play, /play, and play_song() reject BEFORE join_voice_channel() ──
    def test_T_P122_12_play_rejects_before_join_and_external_calls(self):
        from modules import bot_client

        async def _run() -> None:
            fake_vc_ch = types.SimpleNamespace(id=555, guild=types.SimpleNamespace(id=777))
            fake_author = types.SimpleNamespace(id=11, voice=types.SimpleNamespace(channel=fake_vc_ch))
            fake_guild = types.SimpleNamespace(id=777, get_member=lambda uid: fake_author)
            fake_mp = MagicMock()
            fake_mp.is_connected = MagicMock(return_value=False)
            fake_mp.join_voice_channel = AsyncMock(return_value=True)
            fake_mp.play_song = AsyncMock(return_value="played")

            bad_query = "mariposa " * 8
            ctx = types.SimpleNamespace(author=fake_author, guild=fake_guild, send=AsyncMock())
            with patch.object(bot_client, "music_player", fake_mp):
                await bot_client.play.callback(ctx, query=bad_query)
            self.assertEqual(fake_mp.join_voice_channel.await_count, 0)
            self.assertEqual(fake_mp.play_song.await_count, 0)
            self.assertEqual(ctx.send.await_count, 1)

            inter = types.SimpleNamespace(
                user=fake_author,
                guild_id=777,
                response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                followup=types.SimpleNamespace(send=AsyncMock()),
            )
            with patch.object(bot_client, "music_player", fake_mp):
                await bot_client.slash_play.callback(inter, query=bad_query)
            self.assertEqual(fake_mp.join_voice_channel.await_count, 0)
            self.assertEqual(fake_mp.play_song.await_count, 0)
            self.assertEqual(inter.response.send_message.await_count, 1)

            # Defensive check inside MusicPlayer.play_song() directly.
            mp_real = MusicPlayer(MagicMock(get_guild=lambda gid: fake_guild, guilds=[fake_guild]))
            mp_real.is_connected = MagicMock(return_value=False)
            with (
                patch.object(mp_real, "join_voice_channel", new=AsyncMock()) as m_join,
                patch("modules.music_player.search_youtube", new=AsyncMock()) as m_yt,
                patch("modules.music_player.get_spotify_token", return_value=None) as m_sp,
                patch("modules.music_player.add_song_to_history", new=AsyncMock()) as m_hist,
            ):
                resp = await mp_real.play_song(bad_query, 11, guild_id=777, source="voice")
                self.assertIn("búsqueda", resp.lower())
                self.assertEqual(m_join.await_count, 0)
                self.assertEqual(m_yt.await_count, 0)
                self.assertEqual(m_sp.call_count, 0)
                self.assertEqual(m_hist.await_count, 0)

        asyncio.run(_run())

    # ── T-P122-13: Strict urlsplit URL validation ──
    def test_T_P122_13_strict_url_validation(self):
        self.assertIn("youtube.com", ALLOWED_MUSIC_URL_HOSTS)
        valid_urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "HTTPS://WWW.YOUTUBE.COM/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ?t=42",
            "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc123",
            "https://soundcloud.com/artist/track-name",
            "https://www.youtube.com/watch?v=" + ("a" * (MAX_MUSIC_URL_CHARS - len("https://www.youtube.com/watch?v="))),
        ]
        for u in valid_urls:
            self.assertEqual(validate_music_url(u), (True, "ok_url"), f"Expected valid: {u}")
            self.assertTrue(evaluate_music_query(u, source="written").allowed)
            self.assertFalse(evaluate_music_query(u, source="voice").allowed)
            self.assertFalse(evaluate_music_query(u, source="http").allowed)

        invalid_urls = [
            "https://www.youtube.com/watch?v=" + ("a" * 500),  # > 512
            "https://user:pass@www.youtube.com/watch?v=abc",
            "https://evil.com/youtube.com/watch?v=abc",
            "https://youtube.com.evil.com/watch?v=abc",
            "https://www.youtube.com/",
            "ftp://www.youtube.com/watch?v=abc",
            "https://www.youtube.com/watch?v=abc def",
        ]
        for u in invalid_urls:
            self.assertFalse(evaluate_music_query(u, source="written").allowed, f"Expected invalid: {u}")

    # ── T-P122-14..18: Positive controls across commands, titles, written, /translate ──
    def test_T_P122_14_to_18_positive_controls(self):
        # Threshold constants locked to review decisions.
        self.assertEqual(MAX_TRANSCRIPT_CHARS_VOICE, 300)
        self.assertEqual(MAX_TRANSCRIPT_CHARS_TRANSLATE, 500)
        self.assertEqual(MAX_MUSIC_QUERY_CHARS_VOICE, 180)
        self.assertEqual(MAX_MUSIC_QUERY_CHARS_HTTP, 180)
        self.assertEqual(MAX_MUSIC_QUERY_CHARS_WRITTEN, 220)
        self.assertEqual(MAX_MUSIC_QUERY_WORDS, 24)

        voice_cmds = [
            ("Ayuda", 0.7),
            ("Pausa la música", 1.3),
            ("Continúa la música", 1.5),
            ("Volumen treinta y cinco", 1.9),
            ("Qué hay en la cola", 1.6),
            ("Reproduce Bye Bye Bye de NSYNC", 2.5),
            ("Pon Gimme! Gimme! Gimme! de ABBA", 2.4),
            ("Pon Money, Money, Money", 1.9),
            ("Reproduce La La Land", 1.8),
            ("Pon Duran Duran", 1.5),
            ("Pon Talk Talk", 1.4),
            ("Reproduce Around the World Around the World", 2.8),
            ("Reproduce El Triste de José José", 2.4),
            ("Reproduce Bohemian Rhapsody de Queen en vivo en Wembley", 4.5),
        ]
        for txt, dur in voice_cmds:
            self.assertTrue(evaluate_transcript(txt, profile="voice", duration_s=dur).allowed, txt)

        # Reviewer's natural Spanish emphasis in /translate MUST pass!
        emphasis_tr = "Sí, sí, sí, sí, ya te escucho bien, ¿me puedes repetir la dirección?"
        self.assertTrue(evaluate_transcript(emphasis_tr, profile="translate", duration_s=4.5).allowed)
        long_tr = (
            "Actually, when I talked to her yesterday afternoon, she mentioned that the presentation starts at "
            "three o'clock sharp, so we should probably arrive fifteen minutes earlier just to test the projector "
            "and audio setup properly."
        )
        self.assertTrue(evaluate_transcript(long_tr, profile="translate", duration_s=13.0).allowed)
        cjk_tr = "今日は会議の資料を確認してから、午後に新しい機能のテストを進める予定です。"
        self.assertTrue(evaluate_transcript(cjk_tr, profile="translate", duration_s=6.5).allowed)

        # Written title 181..220 chars and <= 24 words passes written source (rejected in voice 180).
        written_196_21w = (
            "Concerto for Piano and Orchestra No 2 in C minor Opus 18 Moderato "
            "Performed by Sergei Rachmaninoff Philadelphia Orchestra Historical Remastered"
        )
        self.assertLessEqual(len(written_196_21w), 220)
        self.assertTrue(evaluate_music_query(written_196_21w, source="written").allowed)

        # F08 (202 chars, 29 words) is rejected by the independent 24-word cap.
        f08 = (
            "Concierto para Violín y Orquesta en Re Mayor Opus Treinta y Cinco Primer Movimiento Allegro "
            "Moderato Interpretado por la Orquesta Filarmónica de Viena en Grabación Histórica Remasterizada 2024"
        )
        f08_dec = evaluate_music_query(f08, source="written")
        self.assertFalse(f08_dec.allowed)
        self.assertEqual(f08_dec.reason, "query_max_words")

    # ── T-P122-19 & 20: Precedence, buffer wipe, zero literal logs, compat ──
    def test_T_P122_19_and_20_precedence_sanitized_logs_and_compat(self):
        async def _run() -> None:
            secret_marker = "SECRET_ANOMALY_TOKEN"
            anom = ("Pon " + f"{secret_marker} " * 20).strip()
            # Response without segment_metadata (legacy mock compatibility).
            backend = _FakeBackend(
                STTBackendResponse(text=anom, language="es", confidence=0.95, backend_name="fake")
            )
            mgr = STTQueueManager(backend=backend)
            try:
                audio_cancelled = np.full(16000, 0.25, dtype=np.float32)
                res_cancel = await mgr.transcribe(
                    audio_cancelled,
                    audio_duration_s=1.0,
                    is_cancelled_cb=lambda: True,
                    take_buffer_ownership=True,
                )
                self.assertIs(res_cancel.status, STTStatus.DROPPED_CANCELLED)
                self.assertTrue(np.all(audio_cancelled == 0.0))

                audio_anom = np.full(16000, 0.25, dtype=np.float32)
                with self.assertLogs("musicbot.stt_queue", level="WARNING") as cm:
                    res_anom = await mgr.transcribe(
                        audio_anom,
                        audio_duration_s=1.0,
                        take_buffer_ownership=True,
                    )
                self.assertIs(res_anom.status, STTStatus.DROPPED_ANOMALOUS)
                self.assertEqual(res_anom.error, STTErrorCode.ANOMALOUS_TRANSCRIPT.value)
                self.assertEqual(res_anom.text, "")
                self.assertTrue(np.all(audio_anom == 0.0))
                self.assertNotIn(secret_marker, "\n".join(cm.output))
            finally:
                await mgr.shutdown()

        asyncio.run(_run())

    # ── T-P122-21: P1.22-A wrapped, embedded, malformed URLs vs. legit titles ──
    def test_T_P122_21_wrapped_embedded_and_malformed_urls_unit(self):
        url_reject_cases = [
            ("https://youtu.be/abc", "ok_url"),
            ("<https://youtu.be/abc>", "url_wrapped_disallowed"),
            ("(https://youtu.be/abc)", "url_wrapped_disallowed"),
            ("[https://youtu.be/abc]", "url_wrapped_disallowed"),
            ('"https://youtu.be/abc"', "url_wrapped_disallowed"),
            ("`https://youtu.be/abc`", "url_wrapped_disallowed"),
            ("«https://youtu.be/abc»", "url_wrapped_disallowed"),
            ("[tema](https://youtu.be/abc)", "url_wrapped_disallowed"),
            ("<https://user:pass_synth@youtu.be/abc>", "url_credentials_disallowed"),
            ("[tema](https://user:pass_synth@youtu.be/abc)", "url_credentials_disallowed"),
            ("el video https://user:pass_synth@example.org/abc", "url_credentials_disallowed"),
            ("user:pass_synth@youtu.be/abc", "url_credentials_disallowed"),
            ("el video https://example.org/abc", "url_embedded_disallowed"),
            ("https://youtu.be/abc extra", "url_embedded_disallowed"),
            ("https://youtu.be/abc)", "url_malformed"),
            ("https:/example.org/abc", "url_malformed"),
            ("https:\\example.org\\abc", "url_malformed"),
            ("http:example.org/abc", "url_malformed"),
            ("//youtu.be/abc", "url_scheme_unsupported"),
            ("www.youtube.com/watch?v=abc", "url_scheme_unsupported"),
            ("youtu.be/abc", "url_scheme_unsupported"),
            ("open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT", "url_scheme_unsupported"),
            ("javascript:alert(1)", "url_scheme_unsupported"),
            ("mailto:test@example.org", "url_scheme_unsupported"),
            ("data:text/html,hi", "url_scheme_unsupported"),
            ("<https://evil.com/abc>", "url_host_unsupported"),
            ("<ftp://youtu.be/abc>", "url_scheme_unsupported"),
        ]
        for query, expected_written_reason in url_reject_cases:
            for src in ("voice", "http"):
                dec = evaluate_music_query(query, source=src)
                self.assertFalse(dec.allowed, f"Expected reject ({src}): {query}")
                self.assertEqual(dec.reason, "url_not_allowed_for_source", query)
                self.assertTrue(dec.metrics.get("is_url"), query)

            w_dec = evaluate_music_query(query, source="written")
            if expected_written_reason == "ok_url":
                self.assertTrue(w_dec.allowed, query)
            else:
                self.assertFalse(w_dec.allowed, f"Expected written reject: {query}")
            self.assertEqual(w_dec.reason, expected_written_reason, query)

        # Positive controls: legitimate titles with dots, slashes, colons, brackets must pass!
        legit_titles = [
            "AC/DC",
            "AC/DC - Back in Black",
            "will.i.am Scream and Shout",
            "Mr. Brightside",
            "St. Vincent",
            "B.B. King - The Thrill Is Gone",
            "R.E.M. - Losing My Religion",
            "Dr. Dre - Still D.R.E.",
            "24/7 de Celina",
            "50/50",
            "Love/Hate",
            "Re:Zero opening",
            "2001: A Space Odyssey",
            "HTTP: The Song",
            "Track 1 // Track 2",
            "Song [Live] (Remastered)",
        ]
        for title in legit_titles:
            for src in ("voice", "http", "written"):
                dec = evaluate_music_query(title, source=src)
                self.assertTrue(dec.allowed, f"False positive ({src}): {title} -> {dec.reason}")
                self.assertFalse(dec.metrics.get("is_url"), f"Flagged as URL: {title}")

    # ── T-P122-22: P1.22-A E2E Flask /transcription + !play + /play with full spies ──
    @unittest.skipUnless(_has_real_flask(), "Real Flask required for E2E HTTP URL guard test")
    def test_T_P122_22_wrapped_embedded_urls_e2e_http_and_play_spies(self):
        from modules import bot_client

        transcription_server.reset_request_ledger()
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(loop_ready.set)
            loop.run_forever()

        t = threading.Thread(target=_run_loop, daemon=True)
        t.start()
        self.assertTrue(loop_ready.wait(timeout=1.0))

        fake_vc_ch = types.SimpleNamespace(id=555, guild=types.SimpleNamespace(id=777))
        fake_member = types.SimpleNamespace(id=11, voice=types.SimpleNamespace(channel=fake_vc_ch))
        fake_guild = types.SimpleNamespace(id=777, get_member=lambda uid: fake_member if uid == 11 else None)
        fake_bot = types.SimpleNamespace(loop=loop, get_guild=lambda gid: fake_guild if gid == 777 else None, guilds=[fake_guild])
        mp_real = MusicPlayer(fake_bot)
        mp_real.is_connected = MagicMock(return_value=False)
        handler_real = VoiceCommandHandler(fake_bot, mp_real)

        orig_bot = transcription_server.bot
        orig_handler = transcription_server.voice_command_handler
        transcription_server.bot = fake_bot
        transcription_server.voice_command_handler = handler_real
        client = transcription_server.app.test_client()

        synth_secret = "synth_cred_do_not_leak_991"
        http_blocked_cases = [
            "Pon https://youtu.be/abc",
            "Pon <https://youtu.be/abc>",
            "Pon el video https://example.org/abc",
            "Pon https:/example.org/abc",
            "Pon //youtu.be/abc",
            f"Pon <https://user:{synth_secret}@youtu.be/abc>",
            "Pon [tema](https://youtu.be/abc)",
            "Pon www.youtube.com/watch?v=abc",
            "Pon youtu.be/abc",
        ]
        try:
            with (
                patch.object(transcription_server.config, "TRANSCRIPTION_API_TOKEN", "tok-test"),
                patch.object(mp_real, "join_voice_channel", new=AsyncMock(return_value=True)) as m_join,
                patch("modules.music_player.search_youtube", new=AsyncMock(return_value=None)) as m_yt,
                patch("modules.music_player.get_spotify_token", return_value="sp-tok") as m_sp_tok,
                patch("modules.music_player.search_spotify_track", return_value=None) as m_sp_track,
                patch("modules.music_player.add_song_to_history", new=AsyncMock()) as m_hist,
                patch.object(mp_real, "enqueue_song", return_value=True) as m_enq,
            ):
                with self.assertLogs("musicbot.transcription_server", level="WARNING") as log_cm:
                    for idx, phrase in enumerate(http_blocked_cases):
                        req_id = f"req-url-blk-{idx}"
                        resp = client.post(
                            "/transcription",
                            json={"user_id": 11, "guild_id": 777, "transcription": phrase},
                            headers={"X-Transcription-Token": "tok-test", "X-Request-ID": req_id},
                        )
                        self.assertEqual(resp.status_code, 400, f"Expected 400 for {phrase}")
                        body = resp.get_json()
                        self.assertFalse(body["accepted"])
                        self.assertEqual(body["status"], "rejected_anomalous_query")
                        self.assertEqual(m_join.await_count, 0, phrase)
                        self.assertEqual(m_yt.await_count, 0, phrase)
                        self.assertEqual(m_sp_tok.call_count, 0, phrase)
                        self.assertEqual(m_sp_track.call_count, 0, phrase)
                        self.assertEqual(m_hist.await_count, 0, phrase)
                        self.assertEqual(m_enq.call_count, 0, phrase)

                    # Replay idempotency & payload mismatch on wrapped credentialed URL
                    cred_phrase = f"Pon <https://user:{synth_secret}@youtu.be/abc>"
                    replay = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": cred_phrase},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-url-blk-5"},
                    )
                    self.assertEqual(replay.status_code, 400)
                    self.assertTrue(replay.get_json().get("deduplicated"))

                    mismatch = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": "pausa"},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-url-blk-5"},
                    )
                    self.assertEqual(mismatch.status_code, 409)
                    self.assertEqual(mismatch.get_json()["status"], "payload_mismatch")

                self.assertNotIn(synth_secret, "\n".join(log_cm.output))

                # Positive controls execute cleanly via HTTP -> IntentProcessor -> Handler -> MusicPlayer
                m_yt.return_value = {
                    "url": "https://www.youtube.com/watch?v=ok1",
                    "id": "ok1",
                    "title": "OK Track",
                    "artist": "Artist",
                }
                for idx, ok_phrase in enumerate([
                    "Pon De Música Ligera",
                    "Pon AC/DC Back in Black",
                    "Pon Mr. Brightside",
                ]):
                    resp = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": ok_phrase},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": f"req-url-ok-{idx}"},
                    )
                    self.assertEqual(resp.status_code, 200, ok_phrase)
                    self.assertTrue(resp.get_json()["accepted"])
                    self.assertEqual(resp.get_json()["status"], "executed")
                self.assertEqual(m_join.await_count, 3)
                self.assertEqual(m_yt.await_count, 3)
                self.assertEqual(m_enq.call_count, 3)

                # !play and /play reject wrapped/embedded URLs BEFORE join_voice_channel()
                async def _run_play_checks() -> None:
                    fake_mp = MagicMock()
                    fake_mp.is_connected = MagicMock(return_value=False)
                    fake_mp.join_voice_channel = AsyncMock(return_value=True)
                    fake_mp.play_song = AsyncMock(return_value="played")

                    for bad in (f"<https://user:{synth_secret}@youtu.be/abc>", "el video https://example.org/abc"):
                        ctx = types.SimpleNamespace(author=fake_member, guild=fake_guild, send=AsyncMock())
                        with patch.object(bot_client, "music_player", fake_mp):
                            await bot_client.play.callback(ctx, query=bad)
                        inter = types.SimpleNamespace(
                            user=fake_member,
                            guild_id=777,
                            response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                            followup=types.SimpleNamespace(send=AsyncMock()),
                        )
                        with patch.object(bot_client, "music_player", fake_mp):
                            await bot_client.slash_play.callback(inter, query=bad)

                    self.assertEqual(fake_mp.join_voice_channel.await_count, 0)
                    self.assertEqual(fake_mp.play_song.await_count, 0)

                    # Bare valid URL is still allowed in written /play
                    inter_ok = types.SimpleNamespace(
                        user=fake_member,
                        guild_id=777,
                        response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                        followup=types.SimpleNamespace(send=AsyncMock()),
                    )
                    with patch.object(bot_client, "music_player", fake_mp):
                        await bot_client.slash_play.callback(inter_ok, query="https://youtu.be/dQw4w9WgXcQ")
                    self.assertEqual(fake_mp.join_voice_channel.await_count, 1)
                    self.assertEqual(fake_mp.play_song.await_count, 1)

                asyncio.run_coroutine_threadsafe(_run_play_checks(), loop).result(timeout=5.0)
        finally:
            transcription_server.bot = orig_bot
            transcription_server.voice_command_handler = orig_handler
            transcription_server.reset_request_ledger()
            loop.call_soon_threadsafe(loop.stop)
            t.join(timeout=1.0)
            loop.close()

    # ── T-P122-23: P1.22-B Unicode NFC/NFD consistency (no NFKC) ──
    def test_T_P122_23_nfc_nfd_consistency_across_all_rules_and_profiles(self):
        import unicodedata

        # 1) Reviewer's exact title: 177 chars NFC vs 190 chars NFD (23 tokens)
        title = (
            "Sinfonía número veintidós para violín y orquesta sinfónica, edición histórica "
            "remasterizada, interpretación acústica de la filarmónica de México en el auditorio, "
            "versión íntegra"
        )
        t_nfc = unicodedata.normalize("NFC", title)
        t_nfd = unicodedata.normalize("NFD", title)
        self.assertEqual(len(t_nfc), 177)
        self.assertEqual(len(t_nfd), 190)
        for src in ("voice", "http", "written"):
            d_nfc = evaluate_music_query(t_nfc, source=src)
            d_nfd = evaluate_music_query(t_nfd, source=src)
            self.assertEqual(d_nfc, d_nfd, f"NFC/NFD mismatch on music query ({src})")
            self.assertTrue(d_nfc.allowed)
            self.assertEqual(d_nfc.metrics["text_len"], 177)
            self.assertEqual(d_nfc.metrics["token_count"], 23)

        # 2) Reviewer's exact density boundary phrase: 37 NFC vs 42 NFD at 0.7s translate
        phrase = "¡Sí, claro! ¿Qué día será la reunión?"
        p_nfc = unicodedata.normalize("NFC", phrase)
        p_nfd = unicodedata.normalize("NFD", phrase)
        self.assertEqual(len(p_nfc), 37)
        self.assertEqual(len(p_nfd), 42)
        dp_nfc = evaluate_transcript(p_nfc, profile="translate", duration_s=0.7)
        dp_nfd = evaluate_transcript(p_nfd, profile="translate", duration_s=0.7)
        self.assertEqual(dp_nfc, dp_nfd)
        self.assertTrue(dp_nfc.allowed)
        self.assertEqual(dp_nfc.metrics["text_len"], 37)

        # 3) Parameterized boundary checks across char caps, density, char loops, short loops, zlib, profiles
        transcript_cases = [
            (("á" * 10 + "b" * 290), "voice", 10.0),      # exactly 300 NFC (>300 NFD)
            (("á" * 10 + "b" * 291), "voice", 10.0),      # 301 NFC
            (("é" * 10 + "x" * 490), "translate", 15.0),  # exactly 500 NFC (>500 NFD)
            (("é" * 10 + "x" * 491), "translate", 15.0),  # 501 NFC
            (("á" * 10 + "b" * 290), "http", None),       # http 300 NFC
            (("á" * 12), "voice", 2.0),                   # char loop NFC vs NFD ("a\u0301"*12)
            ("ñandú " * 6, "voice", 2.0),                 # single-token repeat with ñ & accent
            ("café té " * 4, "http", None),               # short cycle with accents
            ("canción única melódica " * 5, "translate", 8.0),  # zlib/repeat boundary
        ]
        for text, prof, dur in transcript_cases:
            nfc_dec = evaluate_transcript(unicodedata.normalize("NFC", text), profile=prof, duration_s=dur)
            nfd_dec = evaluate_transcript(unicodedata.normalize("NFD", text), profile=prof, duration_s=dur)
            self.assertEqual(nfc_dec, nfd_dec, f"Transcript NFC/NFD mismatch ({prof}): {text[:24]!r}")

        music_cases = [
            ("á" * 10 + " ".join(f"w{i}" for i in range(12)) + " " + "z" * (180 - 10 - len(" ".join(f"w{i}" for i in range(12))) - 1), "voice"),
            ("á" * 10 + " ".join(f"w{i}" for i in range(12)) + " " + "z" * (181 - 10 - len(" ".join(f"w{i}" for i in range(12))) - 1), "voice"),
            ("é" * 10 + " ".join(f"p{i}" for i in range(14)) + " " + "k" * (220 - 10 - len(" ".join(f"p{i}" for i in range(14))) - 1), "written"),
            ("é" * 10 + " ".join(f"p{i}" for i in range(14)) + " " + "k" * (221 - 10 - len(" ".join(f"p{i}" for i in range(14))) - 1), "written"),
            (" ".join(f"música{i}" for i in range(24)), "written"),  # 24 words exact
            (" ".join(f"música{i}" for i in range(25)), "written"),  # 25 words exact
            ("ó" * 12, "voice"),                                     # char loop NFC vs NFD
        ]
        for query, src in music_cases:
            nfc_dec = evaluate_music_query(unicodedata.normalize("NFC", query), source=src)
            nfd_dec = evaluate_music_query(unicodedata.normalize("NFD", query), source=src)
            self.assertEqual(nfc_dec, nfd_dec, f"Music NFC/NFD mismatch ({src}): {query[:24]!r}")

        # 4) Verify NFKC is NOT applied (superscripts, fractions, ligatures remain uncollapsed)
        nfkc_sample = "Canción ² ½ ﬁ"
        d_nfkc = evaluate_transcript(nfkc_sample, profile="voice", duration_s=2.0)
        self.assertEqual(d_nfkc.metrics["text_len"], len(unicodedata.normalize("NFC", nfkc_sample)))
        self.assertNotEqual(
            d_nfkc.metrics["text_len"], len(unicodedata.normalize("NFKC", nfkc_sample))
        )

    # ── T-P122-24: P1.22-A Discord Markdown wrapped URLs & nested URL/creds ──
    def test_T_P122_24_discord_markdown_urls_and_nested_creds_unit(self):
        discord_wrapped_cases = [
            ("**youtu.be/abc**", "url_scheme_unsupported"),
            ("||youtu.be/abc||", "url_scheme_unsupported"),
            ("*youtu.be/abc*", "url_scheme_unsupported"),
            ("_youtu.be/abc_", "url_scheme_unsupported"),
            ("__youtu.be/abc__", "url_scheme_unsupported"),
            ("~~youtu.be/abc~~", "url_scheme_unsupported"),
            ("***||youtu.be/abc||***", "url_scheme_unsupported"),
            ("__**||www.youtube.com/watch?v=abc||**__", "url_scheme_unsupported"),
            ("||//youtu.be/abc||", "url_scheme_unsupported"),
            ("**https:/example.org/abc**", "url_malformed"),
            ("||https://youtu.be/abc||", "url_wrapped_disallowed"),
            ("**https://youtu.be/abc**", "url_wrapped_disallowed"),
            ("***||<https://youtu.be/abc>||***", "url_wrapped_disallowed"),
            ("||<https://user:pass_synth@youtu.be/abc>||", "url_credentials_disallowed"),
            ("~~open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT~~", "url_scheme_unsupported"),
            ("https://youtu.be/abc?next=https://demo:canary@example.org/abc", "url_credentials_disallowed"),
            ("https://youtu.be/abc?next=https%3A%2F%2Fdemo%3Acanary%40example.org%2Fabc", "url_credentials_disallowed"),
            ("https://youtu.be/abc?next=https%253A%252F%252Fdemo%253Acanary%2540example.org%252Fabc", "url_credentials_disallowed"),
            ("https://youtu.be/abc#https://demo:canary@example.org/abc", "url_credentials_disallowed"),
            ("https://youtu.be/abc?next=demo:canary@example.org/abc", "url_credentials_disallowed"),
            ("https://youtu.be/abc?next=//demo:canary@example.org/abc", "url_credentials_disallowed"),
            ("https://youtu.be/abc?next=https://example.org/other", "url_embedded_disallowed"),
            ("https://youtu.be/abc?next=//example.org/other", "url_embedded_disallowed"),
        ]
        for query, expected_written_reason in discord_wrapped_cases:
            for src in ("voice", "http"):
                dec = evaluate_music_query(query, source=src)
                self.assertFalse(dec.allowed, f"Expected reject ({src}): {query}")
                self.assertEqual(dec.reason, "url_not_allowed_for_source", query)
                self.assertTrue(dec.metrics.get("is_url"), query)

            w_dec = evaluate_music_query(query, source="written")
            self.assertFalse(w_dec.allowed, f"Expected written reject: {query}")
            self.assertEqual(w_dec.reason, expected_written_reason, query)

        # Legitimate music URLs with normal query parameters MUST still pass in written source.
        legit_urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL1234&index=2&t=42s",
            "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc123&utm_source=copy-link",
            "https://soundcloud.com/artist/track-name?in=artist/sets/album",
            "https://youtu.be/dQw4w9WgXcQ?feature=youtu.be&t=15",
        ]
        for u in legit_urls:
            self.assertEqual(validate_music_url(u), (True, "ok_url"), u)
            self.assertTrue(evaluate_music_query(u, source="written").allowed, u)
            self.assertFalse(evaluate_music_query(u, source="voice").allowed, u)
            self.assertFalse(evaluate_music_query(u, source="http").allowed, u)

        # Legitimate titles with Discord formatting or punctuation MUST pass (is_url=False).
        legit_titles = [
            "**AC/DC - Back in Black**",
            "||Mr. Brightside||",
            "__will.i.am__ Scream and Shout",
            "~~24/7~~ de Celina",
            "*Re:Zero* opening",
            "Track 1 // Track 2",
            "Song [Live] (Remastered)",
        ]
        for title in legit_titles:
            for src in ("voice", "http", "written"):
                dec = evaluate_music_query(title, source=src)
                self.assertTrue(dec.allowed, f"False positive ({src}): {title} -> {dec.reason}")
                self.assertFalse(dec.metrics.get("is_url"), f"Flagged as URL: {title}")

    # ── T-P122-25: P1.22-A E2E spies for Discord Markdown URLs & nested creds ──
    @unittest.skipUnless(_has_real_flask(), "Real Flask required for E2E Discord Markdown URL test")
    def test_T_P122_25_discord_markdown_and_nested_creds_e2e_spies(self):
        from modules import bot_client

        transcription_server.reset_request_ledger()
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(loop_ready.set)
            loop.run_forever()

        t = threading.Thread(target=_run_loop, daemon=True)
        t.start()
        self.assertTrue(loop_ready.wait(timeout=1.0))

        fake_vc_ch = types.SimpleNamespace(id=555, guild=types.SimpleNamespace(id=777))
        fake_member = types.SimpleNamespace(id=11, voice=types.SimpleNamespace(channel=fake_vc_ch))
        fake_guild = types.SimpleNamespace(id=777, get_member=lambda uid: fake_member if uid == 11 else None)
        fake_bot = types.SimpleNamespace(loop=loop, get_guild=lambda gid: fake_guild if gid == 777 else None, guilds=[fake_guild])
        mp_real = MusicPlayer(fake_bot)
        mp_real.is_connected = MagicMock(return_value=False)
        handler_real = VoiceCommandHandler(fake_bot, mp_real)

        orig_bot = transcription_server.bot
        orig_handler = transcription_server.voice_command_handler
        transcription_server.bot = fake_bot
        transcription_server.voice_command_handler = handler_real
        client = transcription_server.app.test_client()

        canary = "canary_nested_e2e_97"
        nested_url = f"https://youtu.be/abc?next=https://demo:{canary}@example.org/abc"
        nested_url_enc = f"https://youtu.be/abc?next=https%3A%2F%2Fdemo%3A{canary}%40example.org%2Fabc"
        http_blocked_cases = [
            "Pon **youtu.be/abc**",
            "Pon ||youtu.be/abc||",
            "Pon ***||www.youtube.com/watch?v=abc||***",
            f"Pon {nested_url}",
        ]
        try:
            with (
                patch.object(transcription_server.config, "TRANSCRIPTION_API_TOKEN", "tok-test"),
                patch.object(mp_real, "join_voice_channel", new=AsyncMock(return_value=True)) as m_join,
                patch("modules.music_player.search_youtube", new=AsyncMock(return_value=None)) as m_yt,
                patch("modules.music_player.get_spotify_token", return_value="sp-tok") as m_sp_tok,
                patch("modules.music_player.search_spotify_track", return_value=None) as m_sp_track,
                patch("modules.music_player.add_song_to_history", new=AsyncMock()) as m_hist,
                patch.object(mp_real, "enqueue_song", return_value=True) as m_enq,
            ):
                with self.assertLogs("musicbot.transcription_server", level="WARNING") as http_logs:
                    for idx, phrase in enumerate(http_blocked_cases):
                        resp = client.post(
                            "/transcription",
                            json={"user_id": 11, "guild_id": 777, "transcription": phrase},
                            headers={"X-Transcription-Token": "tok-test", "X-Request-ID": f"req-r97-{idx}"},
                        )
                        self.assertEqual(resp.status_code, 400, f"Expected 400 for {phrase}")
                        body = resp.get_json()
                        self.assertFalse(body["accepted"])
                        self.assertEqual(body["status"], "rejected_anomalous_query")
                        self.assertEqual(m_join.await_count, 0, phrase)
                        self.assertEqual(m_yt.await_count, 0, phrase)
                        self.assertEqual(m_sp_tok.call_count, 0, phrase)
                        self.assertEqual(m_sp_track.call_count, 0, phrase)
                        self.assertEqual(m_hist.await_count, 0, phrase)
                        self.assertEqual(m_enq.call_count, 0, phrase)

                    # Replay idempotency & payload mismatch on nested credentialed URL
                    replay = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": f"Pon {nested_url}"},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r97-3"},
                    )
                    self.assertEqual(replay.status_code, 400)
                    self.assertTrue(replay.get_json().get("deduplicated"))

                    mismatch = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": "pausa"},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r97-3"},
                    )
                    self.assertEqual(mismatch.status_code, 409)
                    self.assertEqual(mismatch.get_json()["status"], "payload_mismatch")

                self.assertNotIn(canary, "\n".join(http_logs.output))

                # Written path (!play, /play, and direct MusicPlayer.play_song) with full spies
                async def _run_written_checks() -> None:
                    fake_mp = MagicMock()
                    fake_mp.is_connected = MagicMock(return_value=False)
                    fake_mp.join_voice_channel = AsyncMock(return_value=True)
                    fake_mp.play_song = AsyncMock(return_value="played")
                    written_bad = ("**youtu.be/abc**", "||youtu.be/abc||", nested_url, nested_url_enc)
                    with self.assertLogs("musicbot.player", level="WARNING") as player_logs:
                        for bad in written_bad:
                            ctx = types.SimpleNamespace(author=fake_member, guild=fake_guild, send=AsyncMock())
                            with patch.object(bot_client, "music_player", fake_mp):
                                await bot_client.play.callback(ctx, query=bad)
                            inter = types.SimpleNamespace(
                                user=fake_member,
                                guild_id=777,
                                response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                                followup=types.SimpleNamespace(send=AsyncMock()),
                            )
                            with patch.object(bot_client, "music_player", fake_mp):
                                await bot_client.slash_play.callback(inter, query=bad)
                            res = await mp_real.play_song(bad, 11, guild_id=777, source="written")
                            self.assertIn("búsqueda", res.lower())

                    self.assertEqual(fake_mp.join_voice_channel.await_count, 0)
                    self.assertEqual(fake_mp.play_song.await_count, 0)
                    self.assertEqual(m_join.await_count, 0)
                    self.assertEqual(m_yt.await_count, 0)
                    self.assertEqual(m_sp_tok.call_count, 0)
                    self.assertEqual(m_sp_track.call_count, 0)
                    self.assertEqual(m_hist.await_count, 0)
                    self.assertEqual(m_enq.call_count, 0)
                    self.assertNotIn(canary, "\n".join(player_logs.output))

                    # Positive control: legitimate written YouTube URL with playlist/time params
                    ok_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL1234&index=2&t=42s"
                    inter_ok = types.SimpleNamespace(
                        user=fake_member,
                        guild_id=777,
                        response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                        followup=types.SimpleNamespace(send=AsyncMock()),
                    )
                    with patch.object(bot_client, "music_player", fake_mp):
                        await bot_client.slash_play.callback(inter_ok, query=ok_url)
                    self.assertEqual(fake_mp.join_voice_channel.await_count, 1)
                    self.assertEqual(fake_mp.play_song.await_count, 1)

                asyncio.run_coroutine_threadsafe(_run_written_checks(), loop).result(timeout=5.0)

                # Positive control via HTTP
                m_yt.return_value = {
                    "url": "https://www.youtube.com/watch?v=ok97",
                    "id": "ok97",
                    "title": "De Música Ligera",
                    "artist": "Soda Stereo",
                }
                ok_resp = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": "Pon De Música Ligera"},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r97-ok"},
                )
                self.assertEqual(ok_resp.status_code, 200)
                self.assertTrue(ok_resp.get_json()["accepted"])
                self.assertEqual(ok_resp.get_json()["status"], "executed")
                self.assertEqual(m_join.await_count, 1)
                self.assertEqual(m_yt.await_count, 1)
                self.assertEqual(m_enq.call_count, 1)
        finally:
            transcription_server.bot = orig_bot
            transcription_server.voice_command_handler = orig_handler
            transcription_server.reset_request_ledger()
            loop.call_soon_threadsafe(loop.stop)
            t.join(timeout=1.0)
            loop.close()

    # ── T-P122-26: P1.22-A bare & nested credentials containing =, ;, & ──
    def test_T_P122_26_bare_and_nested_credentials_with_special_chars_unit(self):
        cred_cases = [
            "demo:canary@example.org/abc",
            "demo:canary=test@example.org/abc",
            "demo:canary==@example.org/abc",
            "demo:canary;a&b@example.org/abc",
            "user=1:pass==@example.org/abc",
            "**demo:canary==@example.org/abc**",
            "||demo:canary=test@example.org/abc||",
            "https://youtu.be/abc?next=demo:canary==@example.org/abc",
            "https://youtu.be/abc?demo:canary==@example.org/abc",
            "https://youtu.be/abc?next=https://demo:canary==@example.org/abc",
        ]
        for query in cred_cases:
            for src in ("voice", "http"):
                dec = evaluate_music_query(query, source=src)
                self.assertFalse(dec.allowed, f"Expected reject ({src}): {query}")
                self.assertEqual(dec.reason, "url_not_allowed_for_source", query)
                self.assertTrue(dec.metrics.get("is_url"), query)

            w_dec = evaluate_music_query(query, source="written")
            self.assertFalse(w_dec.allowed, f"Expected written reject: {query}")
            self.assertEqual(w_dec.reason, "url_credentials_disallowed", query)

        # Unrelated query params with : and @ across & must NOT false-trigger.
        legit_urls = [
            "https://www.youtube.com/watch?v=abc&t=1:30&author=@artist.name",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL1234&index=2&t=42s",
            "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc123&utm_source=copy-link",
        ]
        for u in legit_urls:
            self.assertEqual(validate_music_url(u), (True, "ok_url"), u)
            self.assertTrue(evaluate_music_query(u, source="written").allowed, u)
            self.assertFalse(evaluate_music_query(u, source="voice").allowed, u)
            self.assertFalse(evaluate_music_query(u, source="http").allowed, u)

        # mailto: keeps url_scheme_unsupported (not confused with credentials).
        mailto_dec = evaluate_music_query("mailto:test@example.org", source="written")
        self.assertFalse(mailto_dec.allowed)
        self.assertEqual(mailto_dec.reason, "url_scheme_unsupported")

        # Legitimate titles with punctuation remain allowed.
        for title in ("AC/DC - Back in Black", "**Mr. Brightside**", "will.i.am Scream and Shout"):
            for src in ("voice", "http", "written"):
                dec = evaluate_music_query(title, source=src)
                self.assertTrue(dec.allowed, f"False positive ({src}): {title}")
                self.assertFalse(dec.metrics.get("is_url"), title)

    # ── T-P122-27: P1.22-A E2E spies for credentials containing = ──
    @unittest.skipUnless(_has_real_flask(), "Real Flask required for E2E credential regression test")
    def test_T_P122_27_credentials_with_equals_e2e_http_and_play_spies(self):
        from modules import bot_client

        transcription_server.reset_request_ledger()
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(loop_ready.set)
            loop.run_forever()

        t = threading.Thread(target=_run_loop, daemon=True)
        t.start()
        self.assertTrue(loop_ready.wait(timeout=1.0))

        fake_vc_ch = types.SimpleNamespace(id=555, guild=types.SimpleNamespace(id=777))
        fake_member = types.SimpleNamespace(id=11, voice=types.SimpleNamespace(channel=fake_vc_ch))
        fake_guild = types.SimpleNamespace(id=777, get_member=lambda uid: fake_member if uid == 11 else None)
        fake_bot = types.SimpleNamespace(loop=loop, get_guild=lambda gid: fake_guild if gid == 777 else None, guilds=[fake_guild])
        mp_real = MusicPlayer(fake_bot)
        mp_real.is_connected = MagicMock(return_value=False)
        handler_real = VoiceCommandHandler(fake_bot, mp_real)

        orig_bot = transcription_server.bot
        orig_handler = transcription_server.voice_command_handler
        transcription_server.bot = fake_bot
        transcription_server.voice_command_handler = handler_real
        client = transcription_server.app.test_client()

        canary = "canary_eq_98"
        blocked_queries = (
            f"demo:{canary}=test@example.org/abc",
            f"demo:{canary}==@example.org/abc",
            f"https://youtu.be/abc?next=demo:{canary}==@example.org/abc",
        )
        try:
            with (
                patch.object(transcription_server.config, "TRANSCRIPTION_API_TOKEN", "tok-test"),
                patch.object(mp_real, "join_voice_channel", new=AsyncMock(return_value=True)) as m_join,
                patch("modules.music_player.search_youtube", new=AsyncMock(return_value=None)) as m_yt,
                patch("modules.music_player.get_spotify_token", return_value="sp-tok") as m_sp_tok,
                patch("modules.music_player.search_spotify_track", return_value=None) as m_sp_track,
                patch("modules.music_player.add_song_to_history", new=AsyncMock()) as m_hist,
                patch.object(mp_real, "enqueue_song", return_value=True) as m_enq,
            ):
                with self.assertLogs("musicbot.transcription_server", level="WARNING") as http_logs:
                    for idx, q in enumerate(blocked_queries):
                        phrase = f"Pon {q}"
                        resp = client.post(
                            "/transcription",
                            json={"user_id": 11, "guild_id": 777, "transcription": phrase},
                            headers={"X-Transcription-Token": "tok-test", "X-Request-ID": f"req-r98-{idx}"},
                        )
                        self.assertEqual(resp.status_code, 400, f"Expected 400 for {phrase}")
                        body = resp.get_json()
                        self.assertFalse(body["accepted"])
                        self.assertEqual(body["status"], "rejected_anomalous_query")
                        self.assertEqual(m_join.await_count, 0, phrase)
                        self.assertEqual(m_yt.await_count, 0, phrase)
                        self.assertEqual(m_sp_tok.call_count, 0, phrase)
                        self.assertEqual(m_sp_track.call_count, 0, phrase)
                        self.assertEqual(m_hist.await_count, 0, phrase)
                        self.assertEqual(m_enq.call_count, 0, phrase)

                    replay = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": f"Pon {blocked_queries[1]}"},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r98-1"},
                    )
                    self.assertEqual(replay.status_code, 400)
                    self.assertTrue(replay.get_json().get("deduplicated"))

                    mismatch = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": "pausa"},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r98-1"},
                    )
                    self.assertEqual(mismatch.status_code, 409)
                    self.assertEqual(mismatch.get_json()["status"], "payload_mismatch")

                self.assertNotIn(canary, "\n".join(http_logs.output))

                async def _run_written_checks() -> None:
                    fake_mp = MagicMock()
                    fake_mp.is_connected = MagicMock(return_value=False)
                    fake_mp.join_voice_channel = AsyncMock(return_value=True)
                    fake_mp.play_song = AsyncMock(return_value="played")
                    with self.assertLogs("musicbot.player", level="WARNING") as player_logs:
                        for bad in blocked_queries:
                            ctx = types.SimpleNamespace(author=fake_member, guild=fake_guild, send=AsyncMock())
                            with patch.object(bot_client, "music_player", fake_mp):
                                await bot_client.play.callback(ctx, query=bad)
                            inter = types.SimpleNamespace(
                                user=fake_member,
                                guild_id=777,
                                response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                                followup=types.SimpleNamespace(send=AsyncMock()),
                            )
                            with patch.object(bot_client, "music_player", fake_mp):
                                await bot_client.slash_play.callback(inter, query=bad)
                            res = await mp_real.play_song(bad, 11, guild_id=777, source="written")
                            self.assertIn("búsqueda", res.lower())

                    self.assertEqual(fake_mp.join_voice_channel.await_count, 0)
                    self.assertEqual(fake_mp.play_song.await_count, 0)
                    self.assertEqual(m_join.await_count, 0)
                    self.assertEqual(m_yt.await_count, 0)
                    self.assertEqual(m_sp_tok.call_count, 0)
                    self.assertEqual(m_sp_track.call_count, 0)
                    self.assertEqual(m_hist.await_count, 0)
                    self.assertEqual(m_enq.call_count, 0)
                    self.assertNotIn(canary, "\n".join(player_logs.output))

                    # Positive control: query params with : and @ separated by & remain allowed in /play
                    ok_url = "https://www.youtube.com/watch?v=abc&t=1:30&author=@artist.name"
                    inter_ok = types.SimpleNamespace(
                        user=fake_member,
                        guild_id=777,
                        response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                        followup=types.SimpleNamespace(send=AsyncMock()),
                    )
                    with patch.object(bot_client, "music_player", fake_mp):
                        await bot_client.slash_play.callback(inter_ok, query=ok_url)
                    self.assertEqual(fake_mp.join_voice_channel.await_count, 1)
                    self.assertEqual(fake_mp.play_song.await_count, 1)

                asyncio.run_coroutine_threadsafe(_run_written_checks(), loop).result(timeout=5.0)

                m_yt.return_value = {
                    "url": "https://www.youtube.com/watch?v=ok98",
                    "id": "ok98",
                    "title": "De Música Ligera",
                    "artist": "Soda Stereo",
                }
                ok_resp = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": "Pon De Música Ligera"},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r98-ok"},
                )
                self.assertEqual(ok_resp.status_code, 200)
                self.assertTrue(ok_resp.get_json()["accepted"])
                self.assertEqual(ok_resp.get_json()["status"], "executed")
                self.assertEqual(m_join.await_count, 1)
                self.assertEqual(m_yt.await_count, 1)
                self.assertEqual(m_enq.call_count, 1)
        finally:
            transcription_server.bot = orig_bot
            transcription_server.voice_command_handler = orig_handler
            transcription_server.reset_request_ledger()
            loop.call_soon_threadsafe(loop.stop)
            t.join(timeout=1.0)
            loop.close()

    # ── T-P122-28: P1.22-A 32-char ASCII punctuation matrix & structural boundaries ──
    def test_T_P122_28_ascii_punctuation_differential_matrix_and_structural_boundaries(self):
        import string

        # Every printable ASCII punctuation char inside bare credentials:
        # only '/' acts as the RFC 3986 path separator boundary; all other 31/32 MUST be rejected.
        for ch in string.punctuation:
            query = f"demo:canary{ch}x@example.org/abc"
            if ch == "/":
                for src in ("voice", "http", "written"):
                    dec = evaluate_music_query(query, source=src)
                    self.assertTrue(
                        dec.allowed,
                        f"Expected RFC 3986 path boundary allow ({src}): {query!r} -> {dec.reason}",
                    )
                    self.assertFalse(dec.metrics.get("is_url"), query)
            else:
                for src in ("voice", "http"):
                    dec = evaluate_music_query(query, source=src)
                    self.assertFalse(dec.allowed, f"Expected reject ({src}) for ch={ch!r}: {query!r}")
                    self.assertEqual(dec.reason, "url_not_allowed_for_source", f"ch={ch!r}")
                    self.assertTrue(dec.metrics.get("is_url"), f"ch={ch!r}")
                w_dec = evaluate_music_query(query, source="written")
                self.assertFalse(w_dec.allowed, f"Expected written reject for ch={ch!r}: {query!r}")
                self.assertEqual(w_dec.reason, "url_credentials_disallowed", f"ch={ch!r}")
                self.assertTrue(w_dec.metrics.get("is_url"), f"ch={ch!r}")

        # Outer wrappers, Markdown links with balanced parens, scheme raw-authority chars,
        # and nested query/fragment credentials (raw, 1x, 2x percent-encoded).
        structural_cred_cases = [
            "path/demo:canary@example.org/abc",
            "demo:canary(1)@example.org/abc",
            "demo:canary'x@example.org/abc",
            "**demo:canary(1)@example.org/abc**",
            "||demo:canary'x@example.org/abc||",
            "(demo:canary(1)@example.org/abc)",
            "[click](demo:canary(1)@example.org/abc)",
            "~~demo:canary==@example.org/abc~~",
            "https://demo:canary#x@example.org/abc",
            "https://demo:canary'x@example.org/abc",
            "https://demo:canary?x@example.org/abc",
            "https://youtu.be/abc?next=demo:canary(1)@example.org/abc",
            "https://youtu.be/abc?next=demo:canary'x@example.org/abc",
            "https://youtu.be/abc?next=demo:canary==@example.org/abc",
            "https://youtu.be/abc?next=demo%3Acanary%281%29%40example.org%2Fabc",
            "https://youtu.be/abc?next=demo%253Acanary%25281%2529%2540example.org%252Fabc",
            "https://youtu.be/abc#demo:canary(1)@example.org/abc",
            "https://youtu.be/abc?next=demo%3Acanary%27x%26a%3D1%40example.org%2Fabc",
        ]
        for query in structural_cred_cases:
            for src in ("voice", "http"):
                dec = evaluate_music_query(query, source=src)
                self.assertFalse(dec.allowed, f"Expected reject ({src}): {query!r}")
                self.assertEqual(dec.reason, "url_not_allowed_for_source", query)
                self.assertTrue(dec.metrics.get("is_url"), query)
            w_dec = evaluate_music_query(query, source="written")
            self.assertFalse(w_dec.allowed, f"Expected written reject: {query!r}")
            self.assertEqual(w_dec.reason, "url_credentials_disallowed", query)

        # Wrapped legitimate URL with : and @ query params MUST be url_wrapped_disallowed (not creds).
        wrapped_legit = "**https://www.youtube.com/watch?v=abc&t=1:30&author=@artist.name**"
        wl_dec = evaluate_music_query(wrapped_legit, source="written")
        self.assertFalse(wl_dec.allowed)
        self.assertEqual(wl_dec.reason, "url_wrapped_disallowed")

        # Legitimate URLs with normal parameters (incl. :port, : in timestamp, @ in author) stay allowed in written.
        legit_urls = [
            "https://www.youtube.com/watch?v=abc&t=1:30&author=@artist.name",
            "https://youtu.be:443/abc?t=1:30&author=@artist.name",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL1234&index=2&t=42s",
            "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc123&utm_source=copy-link",
        ]
        for u in legit_urls:
            self.assertEqual(validate_music_url(u), (True, "ok_url"), u)
            self.assertTrue(evaluate_music_query(u, source="written").allowed, u)
            self.assertFalse(evaluate_music_query(u, source="voice").allowed, u)
            self.assertFalse(evaluate_music_query(u, source="http").allowed, u)

        # Non-credential inline schemes keep url_scheme_unsupported even when wrapped.
        for mailto_q in ("mailto:test@example.org", "**mailto:test@example.org**"):
            m_dec = evaluate_music_query(mailto_q, source="written")
            self.assertFalse(m_dec.allowed, mailto_q)
            self.assertEqual(m_dec.reason, "url_scheme_unsupported", mailto_q)

        # Legitimate music titles with punctuation MUST pass with is_url=False.
        legit_titles = (
            "AC/DC - Back in Black",
            "will.i.am Scream and Shout",
            "Mr. Brightside",
            "Re:Zero opening",
            "24/7",
            "Track 1 // Track 2",
            "Song [Live] (Remastered)",
        )
        for title in legit_titles:
            for src in ("voice", "http", "written"):
                dec = evaluate_music_query(title, source=src)
                self.assertTrue(dec.allowed, f"False positive ({src}): {title!r} -> {dec.reason}")
                self.assertFalse(dec.metrics.get("is_url"), title)

    # ── T-P122-29: P1.22-A E2E spies for structural credential parsing ──
    @unittest.skipUnless(_has_real_flask(), "Real Flask required for E2E structural credential test")
    def test_T_P122_29_structural_credentials_e2e_http_and_play_spies(self):
        from modules import bot_client

        transcription_server.reset_request_ledger()
        loop = asyncio.new_event_loop()
        loop_ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(loop_ready.set)
            loop.run_forever()

        t = threading.Thread(target=_run_loop, daemon=True)
        t.start()
        self.assertTrue(loop_ready.wait(timeout=1.0))

        fake_vc_ch = types.SimpleNamespace(id=555, guild=types.SimpleNamespace(id=777))
        fake_member = types.SimpleNamespace(id=11, voice=types.SimpleNamespace(channel=fake_vc_ch))
        fake_guild = types.SimpleNamespace(id=777, get_member=lambda uid: fake_member if uid == 11 else None)
        fake_bot = types.SimpleNamespace(loop=loop, get_guild=lambda gid: fake_guild if gid == 777 else None, guilds=[fake_guild])
        mp_real = MusicPlayer(fake_bot)
        mp_real.is_connected = MagicMock(return_value=False)
        handler_real = VoiceCommandHandler(fake_bot, mp_real)

        orig_bot = transcription_server.bot
        orig_handler = transcription_server.voice_command_handler
        transcription_server.bot = fake_bot
        transcription_server.voice_command_handler = handler_real
        client = transcription_server.app.test_client()

        canary = "canary_struct_99"
        blocked_queries = (
            f"demo:{canary}(1)@example.org/abc",
            f"demo:{canary}'x@example.org/abc",
            f"demo:{canary}#x@example.org/abc",
            f"**demo:{canary}(1)@example.org/abc**",
            f"https://youtu.be/abc?next=demo:{canary}(1)@example.org/abc",
        )
        try:
            with (
                patch.object(transcription_server.config, "TRANSCRIPTION_API_TOKEN", "tok-test"),
                patch.object(mp_real, "join_voice_channel", new=AsyncMock(return_value=True)) as m_join,
                patch("modules.music_player.search_youtube", new=AsyncMock(return_value=None)) as m_yt,
                patch("modules.music_player.get_spotify_token", return_value="sp-tok") as m_sp_tok,
                patch("modules.music_player.search_spotify_track", return_value=None) as m_sp_track,
                patch("modules.music_player.add_song_to_history", new=AsyncMock()) as m_hist,
                patch.object(mp_real, "enqueue_song", return_value=True) as m_enq,
            ):
                with self.assertLogs("musicbot.transcription_server", level="WARNING") as http_logs:
                    for idx, q in enumerate(blocked_queries):
                        phrase = f"Pon {q}"
                        resp = client.post(
                            "/transcription",
                            json={"user_id": 11, "guild_id": 777, "transcription": phrase},
                            headers={"X-Transcription-Token": "tok-test", "X-Request-ID": f"req-r99-{idx}"},
                        )
                        self.assertEqual(resp.status_code, 400, f"Expected 400 for {phrase}")
                        body = resp.get_json()
                        self.assertFalse(body["accepted"])
                        self.assertEqual(body["status"], "rejected_anomalous_query")
                        self.assertEqual(m_join.await_count, 0, phrase)
                        self.assertEqual(m_yt.await_count, 0, phrase)
                        self.assertEqual(m_sp_tok.call_count, 0, phrase)
                        self.assertEqual(m_sp_track.call_count, 0, phrase)
                        self.assertEqual(m_hist.await_count, 0, phrase)
                        self.assertEqual(m_enq.call_count, 0, phrase)

                    replay = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": f"Pon {blocked_queries[0]}"},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r99-0"},
                    )
                    self.assertEqual(replay.status_code, 400)
                    self.assertTrue(replay.get_json().get("deduplicated"))

                    mismatch = client.post(
                        "/transcription",
                        json={"user_id": 11, "guild_id": 777, "transcription": "pausa"},
                        headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r99-0"},
                    )
                    self.assertEqual(mismatch.status_code, 409)
                    self.assertEqual(mismatch.get_json()["status"], "payload_mismatch")

                self.assertNotIn(canary, "\n".join(http_logs.output))

                async def _run_written_checks() -> None:
                    fake_mp = MagicMock()
                    fake_mp.is_connected = MagicMock(return_value=False)
                    fake_mp.join_voice_channel = AsyncMock(return_value=True)
                    fake_mp.play_song = AsyncMock(return_value="played")
                    with self.assertLogs("musicbot.player", level="WARNING") as player_logs:
                        for bad in blocked_queries:
                            ctx = types.SimpleNamespace(author=fake_member, guild=fake_guild, send=AsyncMock())
                            with patch.object(bot_client, "music_player", fake_mp):
                                await bot_client.play.callback(ctx, query=bad)
                            inter = types.SimpleNamespace(
                                user=fake_member,
                                guild_id=777,
                                response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                                followup=types.SimpleNamespace(send=AsyncMock()),
                            )
                            with patch.object(bot_client, "music_player", fake_mp):
                                await bot_client.slash_play.callback(inter, query=bad)
                            res = await mp_real.play_song(bad, 11, guild_id=777, source="written")
                            self.assertIn("búsqueda", res.lower())

                    self.assertEqual(fake_mp.join_voice_channel.await_count, 0)
                    self.assertEqual(fake_mp.play_song.await_count, 0)
                    self.assertEqual(m_join.await_count, 0)
                    self.assertEqual(m_yt.await_count, 0)
                    self.assertEqual(m_sp_tok.call_count, 0)
                    self.assertEqual(m_sp_track.call_count, 0)
                    self.assertEqual(m_hist.await_count, 0)
                    self.assertEqual(m_enq.call_count, 0)
                    self.assertNotIn(canary, "\n".join(player_logs.output))

                    ok_url = "https://www.youtube.com/watch?v=abc&t=1:30&author=@artist.name"
                    inter_ok = types.SimpleNamespace(
                        user=fake_member,
                        guild_id=777,
                        response=types.SimpleNamespace(send_message=AsyncMock(), defer=AsyncMock(), is_done=lambda: False),
                        followup=types.SimpleNamespace(send=AsyncMock()),
                    )
                    with patch.object(bot_client, "music_player", fake_mp):
                        await bot_client.slash_play.callback(inter_ok, query=ok_url)
                    self.assertEqual(fake_mp.join_voice_channel.await_count, 1)
                    self.assertEqual(fake_mp.play_song.await_count, 1)

                asyncio.run_coroutine_threadsafe(_run_written_checks(), loop).result(timeout=5.0)

                m_yt.return_value = {
                    "url": "https://www.youtube.com/watch?v=ok99",
                    "id": "ok99",
                    "title": "De Música Ligera",
                    "artist": "Soda Stereo",
                }
                ok_resp = client.post(
                    "/transcription",
                    json={"user_id": 11, "guild_id": 777, "transcription": "Pon De Música Ligera"},
                    headers={"X-Transcription-Token": "tok-test", "X-Request-ID": "req-r99-ok"},
                )
                self.assertEqual(ok_resp.status_code, 200)
                self.assertTrue(ok_resp.get_json()["accepted"])
                self.assertEqual(ok_resp.get_json()["status"], "executed")
                self.assertEqual(m_join.await_count, 1)
                self.assertEqual(m_yt.await_count, 1)
                self.assertEqual(m_enq.call_count, 1)
        finally:
            transcription_server.bot = orig_bot
            transcription_server.voice_command_handler = orig_handler
            transcription_server.reset_request_ledger()
            loop.call_soon_threadsafe(loop.stop)
            t.join(timeout=1.0)
            loop.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
