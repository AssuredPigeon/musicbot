"""Bloque B — Regresiones deterministas para DSP (resample_poly), segmentación VAD/onset,
pre-roll, DTX, límites de memoria/sobrecarga, revocación, borrado 0x00, concurrencia
multihilo y aislamiento multiusuario/multi-guild.

Ejecutable sin Discord, sin red, sin ffmpeg y sin descargas de modelos.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import threading
import types
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

# Cargar harness de stubs ligeros solo para dependencias ausentes (discord, tortoise, etc.)
import tests.test_block_0a_regression as base_reg  # noqa: F401

from modules import voice_processor as vp
from modules.voice_receiver import DiscordAudioSink, VoiceReceiver
from translator import stt as tr_stt
from translator.audio_sink import TranslatorAudioSink
from translator.manager import MAX_PENDING_SPEECH_PER_USER, TranslatorSession
from utils.audio_segmentation import (
    AudioSegmenter,
    EndpointingConfig,
    TRANSLATOR_ENDPOINTING_CONFIG,
    VOICE_COMMANDS_ENDPOINTING_CONFIG,
)
from utils.audio_utils import (
    compute_frame_energy,
    detect_voice_activity,
    is_silence,
    pcm_48k_stereo_to_16k_mono_float32,
    pcm_int16_to_mono_float32,
    resample_audio_float32,
    zero_bytearray,
    zero_numpy_array,
)
from utils.stt_queue import STTResult, STTStatus
from utils.voice_session_manager import VoiceSessionManager

SR_48K = 48_000
FRAME_SAMPLES = 960  # 20 ms a 48 kHz
FRAME_BYTES = FRAME_SAMPLES * 2 * 2  # stereo int16 = 3840 B


def _make_stereo_tone_frame(
    freq_hz: float,
    amplitude: float = 0.25,
    *,
    phase_offset_rad: float = 0.0,
    sr: int = SR_48K,
    samples: int = FRAME_SAMPLES,
) -> bytes:
    idx = np.arange(samples, dtype=np.float64)
    wave_f = amplitude * np.sin(2.0 * math.pi * freq_hz * idx / sr + phase_offset_rad)
    s_i16 = np.clip(np.round(wave_f * 32767.0), -32768, 32767).astype("<i2")
    stereo = np.column_stack((s_i16, s_i16)).reshape(-1)
    return stereo.tobytes()


def _make_constant_frame(sample_val: int, samples: int = FRAME_SAMPLES) -> bytes:
    arr = np.full(samples * 2, int(sample_val), dtype="<i2")
    return arr.tobytes()


def _silence_frame(samples: int = FRAME_SAMPLES) -> bytes:
    return b"\x00" * (samples * 4)


def _stream_frames(
    amp: float,
    count: int,
    *,
    freq_hz: float = 440.0,
    start_ts: float = 0.0,
    step_s: float = 0.02,
) -> list[tuple[float, bytes]]:
    frames = []
    for i in range(count):
        t0 = start_ts + i * step_s
        pcm = _make_stereo_tone_frame(freq_hz, amp, phase_offset_rad=2.0 * math.pi * freq_hz * t0)
        frames.append((t0, pcm))
    return frames


class TestBlockBDSPPipeline(unittest.TestCase):
    def test_int16_to_mono_float32_no_overflow_and_alignment(self):
        # (-32768, -32768) no debe desbordar int16 ni salir de [-1.0, 1.0]
        neg_raw = _make_constant_frame(-32768, samples=16)
        mono_neg = pcm_int16_to_mono_float32(neg_raw, channels=2)
        self.assertEqual(mono_neg.dtype, np.float32)
        self.assertEqual(len(mono_neg), 16)
        self.assertAlmostEqual(float(np.min(mono_neg)), -1.0, places=5)
        self.assertAlmostEqual(float(np.max(mono_neg)), -1.0, places=5)

        pos_raw = _make_constant_frame(32767, samples=16)
        mono_pos = pcm_int16_to_mono_float32(pos_raw, channels=2)
        self.assertAlmostEqual(float(np.min(mono_pos)), 32767.0 / 32768.0, places=5)
        self.assertLessEqual(float(np.max(mono_pos)), 1.0)

        # Bytes desalineados se truncan al frame completo
        odd_raw = pos_raw + b"\x01\x02\x03"
        self.assertEqual(len(pcm_int16_to_mono_float32(odd_raw, channels=2)), 16)
        self.assertEqual(len(pcm_int16_to_mono_float32(b"\x01\x02", channels=2)), 0)

    def test_resample_poly_passband_aliasing_and_no_double_normalization(self):
        # Banda pasante (1 kHz) preservada dentro de ±0.5 dB
        dur_s = 0.25
        n_48k = int(SR_48K * dur_s)
        t = np.arange(n_48k, dtype=np.float64) / SR_48K
        sig_1k = (0.35 * np.sin(2.0 * math.pi * 1000.0 * t)).astype(np.float32)
        out_1k = resample_audio_float32(sig_1k, orig_sr=48_000, target_sr=16_000)
        self.assertEqual(out_1k.dtype, np.float32)
        self.assertEqual(len(out_1k), int(16_000 * dur_s))
        rms_in = float(np.sqrt(np.mean(sig_1k[200:-200] ** 2)))
        rms_out = float(np.sqrt(np.mean(out_1k[100:-100] ** 2)))
        ratio_db = 20.0 * math.log10(rms_out / rms_in)
        self.assertGreater(ratio_db, -0.5)
        self.assertLess(ratio_db, 0.5)

        # Aliasing severo (12 kHz y 18 kHz > Nyquist 8 kHz): atenuación >= 40 dB con resample_poly
        for hi_freq in (12_000.0, 18_000.0):
            hi_sig = (0.5 * np.sin(2.0 * math.pi * hi_freq * t)).astype(np.float32)
            out_hi = resample_audio_float32(hi_sig, orig_sr=48_000, target_sr=16_000)
            rms_hi_in = float(np.sqrt(np.mean(hi_sig[300:-300] ** 2)))
            rms_hi_out = float(np.sqrt(np.mean(out_hi[150:-150] ** 2)))
            atten_db = 20.0 * math.log10(max(rms_hi_out, 1e-9) / rms_hi_in)
            self.assertLessEqual(atten_db, -40.0, f"Atenuación insuficiente a {hi_freq} Hz: {atten_db:.1f} dB")

        # Cero doble normalización: float32 [-1, 1] vs int16 equivalente producen igual nivel
        sig_i16 = np.round(sig_1k * 32768.0).clip(-32768, 32767).astype(np.int16)
        out_from_i16 = resample_audio_float32(sig_i16, orig_sr=48_000, target_sr=16_000)
        self.assertTrue(np.allclose(out_1k, out_from_i16, atol=2e-4))
        self.assertLessEqual(float(np.max(np.abs(out_1k))), 1.0)

        # Reutilización idéntica entre translator.stt.preprocess_audio y VoiceReceiver._resample
        raw_stereo = _make_stereo_tone_frame(1000.0, 0.3, samples=4800)
        tr_out = tr_stt.preprocess_audio(raw_stereo, sample_rate=48_000)
        mono = pcm_int16_to_mono_float32(raw_stereo, channels=2)
        vr_out = VoiceReceiver._resample(mono, 48_000, 16_000)
        self.assertTrue(np.allclose(tr_out, vr_out, atol=1e-6))
        self.assertTrue(np.allclose(tr_out, pcm_48k_stereo_to_16k_mono_float32(raw_stereo), atol=1e-6))

        # is_silence y detect_voice_activity seguros con int16 extremo (sin overflow)
        extreme = np.full(2048, -32768, dtype=np.int16)
        self.assertFalse(is_silence(extreme, threshold=500))
        self.assertTrue(detect_voice_activity(extreme, threshold=0.0005))

    def test_zero_bytearray_and_zero_numpy_array(self):
        ba = bytearray(b"\x55\xAA" * 64)
        zero_bytearray(ba)
        self.assertEqual(ba, bytearray(len(ba)))
        arr = np.full(128, 0.42, dtype=np.float32)
        zero_numpy_array(arr)
        self.assertTrue(np.all(arr == 0.0))


class TestBlockBAudioSegmenter(unittest.TestCase):
    def test_endpointing_config_validation_and_presets(self):
        self.assertEqual(VOICE_COMMANDS_ENDPOINTING_CONFIG.vad_threshold, 0.0005)
        self.assertEqual(VOICE_COMMANDS_ENDPOINTING_CONFIG.onset_min_frames, 3)
        self.assertEqual(VOICE_COMMANDS_ENDPOINTING_CONFIG.pre_roll_ms, 300)
        self.assertEqual(VOICE_COMMANDS_ENDPOINTING_CONFIG.trailing_silence_ms, 700)
        self.assertEqual(TRANSLATOR_ENDPOINTING_CONFIG.trailing_silence_ms, 800)
        self.assertGreater(
            TRANSLATOR_ENDPOINTING_CONFIG.min_speech_ms,
            VOICE_COMMANDS_ENDPOINTING_CONFIG.min_speech_ms,
        )

        for bad_kwargs in (
            {"vad_threshold": -0.01},
            {"vad_threshold": float("nan")},
            {"vad_threshold": float("inf")},
            {"onset_min_frames": 0},
            {"pre_roll_ms": -10},
            {"trailing_silence_ms": 0},
            {"min_speech_ms": -1},
            {"max_utterance_s": 0.0},
            {"min_speech_ms": 500, "max_utterance_s": 0.2},
            {"max_user_buffer_bytes": 2},
            {"max_pending_utterances": 0},
            {"overload_policy": "invalid"},
        ):
            with self.assertRaises(ValueError, msg=f"Debía fallar con {bad_kwargs}"):
                EndpointingConfig(**bad_kwargs)

    def test_silence_noise_spikes_and_soft_speech(self):
        seg = AudioSegmenter(VOICE_COMMANDS_ENDPOINTING_CONFIG)
        uid = 10
        t = 0.0
        # 1. Silencio total (50 frames = 1.0s)
        for _ in range(50):
            self.assertEqual(seg.push_pcm(uid, _silence_frame(), now_ts=t), [])
            t += 0.02

        # 2. Ruido bajo umbral (< 0.0005 -> amp=0.01 tiene energía 5e-5)
        for _ in range(30):
            pcm = _make_stereo_tone_frame(200.0, 0.01)
            self.assertLess(compute_frame_energy(pcm), 0.0005)
            self.assertEqual(seg.push_pcm(uid, pcm, now_ts=t), [])
            t += 0.02

        # 3. Picos aislados de 1 y 2 frames rechazados por onset_min_frames=3
        loud = _make_stereo_tone_frame(500.0, 0.3)
        seg.push_pcm(uid, loud, now_ts=t); t += 0.02
        seg.push_pcm(uid, _silence_frame(), now_ts=t); t += 0.02
        seg.push_pcm(uid, loud, now_ts=t); t += 0.02
        seg.push_pcm(uid, loud, now_ts=t); t += 0.02
        seg.push_pcm(uid, _silence_frame(), now_ts=t); t += 0.02
        self.assertGreaterEqual(seg.noise_spikes_rejected, 2)
        self.assertEqual(seg.emitted_utterances, 0)

        # 4. Habla suave (~-28 dBFS -> amp=0.055, energía ~0.0015 > 0.0005) sí dispara emisión
        soft_frames = _stream_frames(0.055, 16, start_ts=t)  # 320 ms (> 240 ms min_speech)
        for ts, pcm in soft_frames:
            seg.push_pcm(uid, pcm, now_ts=ts)
        t = soft_frames[-1][0] + 0.02
        emitted = []
        for _ in range(40):  # 800 ms de silencio (> 700 ms)
            emitted.extend(seg.push_pcm(uid, _silence_frame(), now_ts=t))
            t += 0.02

        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].close_reason, "trailing_silence")
        self.assertGreaterEqual(emitted[0].voiced_bytes, VOICE_COMMANDS_ENDPOINTING_CONFIG.min_speech_bytes)
        emitted[0].wipe()
        self.assertEqual(len(emitted[0].pcm_data), 0)

    def test_preroll_preserves_initial_phonemes_and_consecutive_utterances(self):
        cfg = EndpointingConfig(
            vad_threshold=0.0005,
            onset_min_frames=3,
            pre_roll_ms=300,
            trailing_silence_ms=700,
            min_speech_ms=240,
            max_utterance_s=5.0,
        )
        seg = AudioSegmenter(cfg)
        uid = 20
        t = 0.0
        # 20 frames de silencio seguidos de un marcador reconocible 100 ms antes del onset
        for _ in range(15):
            seg.push_pcm(uid, _silence_frame(), now_ts=t)
            t += 0.02
        marker_pcm = _make_constant_frame(120)  # amplitud sub-umbral (energía ~1.3e-5) dentro de pre-roll
        self.assertLess(compute_frame_energy(marker_pcm), cfg.vad_threshold)
        seg.push_pcm(uid, marker_pcm, now_ts=t); t += 0.02
        for _ in range(4):  # 80 ms más antes del onset
            seg.push_pcm(uid, _silence_frame(), now_ts=t); t += 0.02

        # Emisión 1: 15 frames de voz (300 ms) + silencio final
        for ts, pcm in _stream_frames(0.25, 15, start_ts=t):
            seg.push_pcm(uid, pcm, now_ts=ts)
            t = ts + 0.02
        em1 = []
        for _ in range(40):
            em1.extend(seg.push_pcm(uid, _silence_frame(), now_ts=t))
            t += 0.02
        self.assertEqual(len(em1), 1)
        # El marcador sub-umbral del pre-roll DEBE estar preservado dentro de la emisión 1
        self.assertIn(marker_pcm, bytes(em1[0].pcm_data))
        em1[0].wipe()

        # Emisión 2 consecutiva (frase corta válida: 14 frames = 280 ms)
        for ts, pcm in _stream_frames(0.28, 14, freq_hz=660.0, start_ts=t):
            seg.push_pcm(uid, pcm, now_ts=ts)
            t = ts + 0.02
        em2 = []
        for _ in range(40):
            em2.extend(seg.push_pcm(uid, _silence_frame(), now_ts=t))
            t += 0.02
        self.assertEqual(len(em2), 1)
        self.assertNotIn(marker_pcm, bytes(em2[0].pcm_data))
        em2[0].wipe()

    def test_dtx_without_packets_and_gap_before_next_speech(self):
        cfg = EndpointingConfig(
            vad_threshold=0.0005,
            onset_min_frames=3,
            pre_roll_ms=300,
            trailing_silence_ms=700,
            min_speech_ms=240,
            max_utterance_s=8.0,
        )
        # (a) DTX sin llegada de paquetes nuevos -> poll_timeouts cierra como dtx_silence_timeout
        seg = AudioSegmenter(cfg)
        uid = 30
        t = 1.0
        for ts, pcm in _stream_frames(0.3, 15, start_ts=t):
            seg.push_pcm(uid, pcm, now_ts=ts)
            t = ts + 0.02
        self.assertEqual(seg.poll_timeouts(now_ts=t + 0.30), [])
        closed = seg.poll_timeouts(now_ts=t + 0.75)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0].close_reason, "dtx_silence_timeout")
        closed[0].wipe()

        # (b) DTX seguido de nueva voz antes de poll_timeouts -> cierra emisión previa ANTES de anexar
        seg2 = AudioSegmenter(cfg)
        t2 = 1.0
        for ts, pcm in _stream_frames(0.3, 15, freq_hz=440.0, start_ts=t2):
            seg2.push_pcm(uid, pcm, now_ts=ts)
            t2 = ts + 0.02
        # Salto DTX de 1.2s y nueva frase de 15 frames a 880 Hz
        t_next = t2 + 1.2
        first_emitted = []
        for ts, pcm in _stream_frames(0.3, 15, freq_hz=880.0, start_ts=t_next):
            first_emitted.extend(seg2.push_pcm(uid, pcm, now_ts=ts))
            t_next = ts + 0.02
        self.assertEqual(len(first_emitted), 1)
        self.assertEqual(first_emitted[0].close_reason, "dtx_gap_before_next_speech")
        self.assertGreaterEqual(seg2.dtx_gap_count, 1)
        first_emitted[0].wipe()

        second = seg2.poll_timeouts(now_ts=t_next + 0.8)
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0].close_reason, "dtx_silence_timeout")
        second[0].wipe()

    def test_duration_memory_and_overload_policies(self):
        # (a) max_duration
        cfg_dur = EndpointingConfig(
            vad_threshold=0.0005,
            onset_min_frames=2,
            pre_roll_ms=0,
            trailing_silence_ms=700,
            min_speech_ms=200,
            max_utterance_s=0.40,
            max_pending_utterances=2,
            overload_policy="drop_oldest",
        )
        seg = AudioSegmenter(cfg_dur)
        uid = 40
        t = 0.0
        emitted = []
        for _ in range(80):  # 1.6s continuos -> varias emisiones max_duration con overflow en cola
            emitted.extend(seg.push_pcm(uid, _make_stereo_tone_frame(440.0, 0.3), now_ts=t))
            t += 0.02
        self.assertTrue(any(u.close_reason == "max_duration" for u in emitted))
        self.assertGreaterEqual(seg.dropped_utterances_overload, 1)
        stats = seg.get_stats()
        self.assertLessEqual(stats["pending_utterances"], 2)

        # (b) drop_newest policy
        cfg_new = EndpointingConfig(
            vad_threshold=0.0005,
            onset_min_frames=2,
            pre_roll_ms=0,
            trailing_silence_ms=700,
            min_speech_ms=200,
            max_utterance_s=0.30,
            max_pending_utterances=1,
            overload_policy="drop_newest",
        )
        seg_new = AudioSegmenter(cfg_new)
        t = 0.0
        for _ in range(50):
            seg_new.push_pcm(uid, _make_stereo_tone_frame(440.0, 0.3), now_ts=t)
            t += 0.02
        self.assertGreaterEqual(seg_new.dropped_utterances_overload, 1)
        first = seg_new.pop_utterance(uid)
        self.assertIsNotNone(first)
        self.assertIsNone(seg_new.pop_utterance(uid))
        first.wipe()

        # (c) max_user_buffer_bytes acotado
        cfg_mem = EndpointingConfig(
            vad_threshold=0.0005,
            onset_min_frames=3,
            pre_roll_ms=300,
            trailing_silence_ms=700,
            min_speech_ms=200,
            max_utterance_s=2.0,
            max_user_buffer_bytes=FRAME_BYTES * 3,
        )
        seg_mem = AudioSegmenter(cfg_mem)
        for i in range(10):
            seg_mem.push_pcm(uid, _make_stereo_tone_frame(440.0, 0.3), now_ts=i * 0.02)
        self.assertLessEqual(seg_mem.buffered_bytes(uid), FRAME_BYTES * 3)
        self.assertGreater(seg_mem.dropped_bytes, 0)


class TestBlockBConcurrencyPrivacyAndIsolation(unittest.IsolatedAsyncioTestCase):
    async def test_slow_stt_does_not_drop_or_block_incoming_audio_and_translator_queue_cap(self):
        # 1. VoiceReceiver + voice_processor: mientras STT está bloqueado, siguen llegando emisiones
        vc = base_reg.FakeVoiceRecvClient(base_reg.FakeVoiceChannel(base_reg.FakeGuild(3001), 1, "VC"))
        vsm = VoiceSessionManager()
        vsm.voice_clients[3001] = vc
        vr = VoiceReceiver(voice_client=vc, guild_id=3001, session_manager=vsm)
        await vr.setup_receiver()
        vr.authorize_user(11)

        stt_entered = asyncio.Event()
        stt_release = asyncio.Event()
        seen_arrays: list[int] = []

        async def _slow_transcribe(audio_arr, **_kw):
            seen_arrays.append(len(audio_arr))
            if len(seen_arrays) == 1:
                stt_entered.set()
                await stt_release.wait()
            return STTResult(status=STTStatus.OK, text="pausa la musica", language="es", confidence=0.95)

        t = 0.0
        for _ in range(15):
            vr._sink.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=_make_stereo_tone_frame(440.0, 0.3)), now_ts=t)
            t += 0.02
        vr._sink.poll_timeouts(now_ts=t + 0.8)

        with patch.object(vp.stt_queue_manager, "transcribe", side_effect=_slow_transcribe), patch.object(
            vp.config, "WHISPER_USE_API", False
        ):
            t_proc = asyncio.create_task(vp.capture_and_process_voice(11, 3001, vr))
            await stt_entered.wait()

            # Llega una segunda emisión completa mientras STT sigue ocupado
            t2 = t + 2.0
            for _ in range(15):
                vr._sink.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=_make_stereo_tone_frame(550.0, 0.3)), now_ts=t2)
                t2 += 0.02
            vr._sink.poll_timeouts(now_ts=t2 + 0.8)
            self.assertTrue(vr._sink._segmenter.has_pending_utterances(11))

            stt_release.set()
            res1 = await t_proc
            self.assertIsNotNone(res1)

            res2 = await vp.capture_and_process_voice(11, 3001, vr)
            self.assertIsNotNone(res2)
            self.assertEqual(len(seen_arrays), 2)

        await vr.cleanup()
        await vsm.aclose()

        # 2. TranslatorSession: cola acotada por usuario con drop_oldest + wipe 0x00
        g = base_reg.FakeGuild(3002)
        bot = types.SimpleNamespace(get_guild=lambda _gid: g, loop=asyncio.get_running_loop())
        vsm2 = VoiceSessionManager()
        sess = TranslatorSession(3002, bot, session_manager=vsm2)
        sess._listening_active = True
        sess._revoked = False
        sess._session_token = 7
        sess.add_user(99)

        tr_entered = asyncio.Event()
        tr_release = asyncio.Event()
        tr_calls = 0

        async def _gated_stt(_arr, **_kw):
            nonlocal tr_calls
            tr_calls += 1
            if tr_calls == 1:
                tr_entered.set()
                await tr_release.wait()
            return {"text": "hello world", "language": "en", "confidence": 0.9}

        p0 = bytearray(_make_stereo_tone_frame(440.0, 0.3))
        extra_bufs = [bytearray(_make_stereo_tone_frame(440.0, 0.3)) for _ in range(MAX_PENDING_SPEECH_PER_USER + 2)]
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_gated_stt
        ), patch("translator.manager.tr.translate_text", new_callable=AsyncMock, return_value={"translated": "hola mundo"}), patch(
            "translator.manager.tts.synthesize", new_callable=AsyncMock, return_value=None
        ):
            task = asyncio.create_task(sess._on_speech(99, p0))
            await tr_entered.wait()
            for eb in extra_bufs:
                await sess._on_speech(99, eb)

            self.assertEqual(sess.dropped_pending_utterances, 2)
            # Los 2 más antiguos fueron puestos en 0x00 inmediatamente
            self.assertEqual(extra_bufs[0], bytearray(len(extra_bufs[0])))
            self.assertEqual(extra_bufs[1], bytearray(len(extra_bufs[1])))

            tr_release.set()
            await task
            self.assertEqual(p0, bytearray(len(p0)))
            for eb in extra_bufs:
                self.assertEqual(eb, bytearray(len(eb)))
            self.assertEqual(tr_calls, 1 + MAX_PENDING_SPEECH_PER_USER)

        await vsm2.aclose()

    async def test_revocation_during_capture_and_processing_and_no_audio_in_logs(self):
        vc = base_reg.FakeVoiceRecvClient(base_reg.FakeVoiceChannel(base_reg.FakeGuild(3010), 1, "VC"))
        vsm = VoiceSessionManager()
        vsm.voice_clients[3010] = vc
        vr = VoiceReceiver(voice_client=vc, guild_id=3010, session_manager=vsm)
        await vr.setup_receiver()
        vr.authorize_user(7)

        # Escritura de voz y revocación durante captura -> wake inmediato y buffer en 0x00
        vr._sink.write(types.SimpleNamespace(id=7), types.SimpleNamespace(pcm=_make_stereo_tone_frame(440.0, 0.3)), now_ts=1.0)
        cap_task = asyncio.create_task(vr.capture_utterance_audio(7, max_wait_s=5.0))
        await asyncio.sleep(0.01)
        vr.revoke_user(7)
        self.assertIsNone(await cap_task)
        self.assertEqual(vr._sink.get_buffer_size(7), 0)

        # Revocación durante procesamiento + verificación de ausencia de texto literal en logs
        secret_phrase = "frase secreta privada 12345"
        audio_arr = np.full(1600, 0.2, dtype=np.float32)
        stt_entered = asyncio.Event()
        stt_release = asyncio.Event()
        cancelled_flag = {"val": False}

        async def _slow_stt(*_a, **_kw):
            stt_entered.set()
            await stt_release.wait()
            return STTResult(status=STTStatus.OK, text=secret_phrase, language="es", confidence=0.95)

        with self.assertLogs("musicbot.voice", level="INFO") as cm, patch.object(
            vp.stt_queue_manager, "transcribe", side_effect=_slow_stt
        ), patch.object(vp.config, "WHISPER_USE_API", False):
            pt = asyncio.create_task(
                vp.process_audio_array(audio_arr, 7, is_cancelled_cb=lambda: cancelled_flag["val"])
            )
            await stt_entered.wait()
            cancelled_flag["val"] = True
            stt_release.set()
            res = await pt
            self.assertIsNone(res)

        self.assertTrue(np.all(audio_arr == 0.0))
        self.assertFalse(any(secret_phrase in line for line in cm.output))

        await vr.cleanup()
        await vsm.aclose()

    async def test_real_thread_writes_multiuser_multiguild_and_idempotent_cleanup(self):
        loop = asyncio.get_running_loop()
        vsm = VoiceSessionManager()
        g1 = base_reg.FakeGuild(3021)
        g2 = base_reg.FakeGuild(3022)
        vc1 = base_reg.FakeVoiceRecvClient(base_reg.FakeVoiceChannel(g1, 1, "G1"))
        vc2 = base_reg.FakeVoiceRecvClient(base_reg.FakeVoiceChannel(g2, 2, "G2"))
        vsm.voice_clients[3021] = vc1
        vsm.voice_clients[3022] = vc2

        vr1 = VoiceReceiver(voice_client=vc1, guild_id=3021, session_manager=vsm)
        vr2 = VoiceReceiver(voice_client=vc2, guild_id=3022, session_manager=vsm)
        await vr1.setup_receiver()
        await vr2.setup_receiver()
        vr1.authorize_user(101)
        vr1.authorize_user(202)
        vr2.authorize_user(303)

        # Escrituras reales desde threading.Thread para A (101), B (202), no autorizado (999) y Guild 2 (303)
        def _writer():
            t = 10.0
            for _ in range(16):
                vr1._sink.write(types.SimpleNamespace(id=101), types.SimpleNamespace(pcm=_make_stereo_tone_frame(440.0, 0.3)), now_ts=t)
                vr1._sink.write(types.SimpleNamespace(id=202), types.SimpleNamespace(pcm=_make_stereo_tone_frame(660.0, 0.3)), now_ts=t)
                vr1._sink.write(types.SimpleNamespace(id=999), types.SimpleNamespace(pcm=_make_stereo_tone_frame(880.0, 0.3)), now_ts=t)
                vr2._sink.write(types.SimpleNamespace(id=303), types.SimpleNamespace(pcm=_make_stereo_tone_frame(520.0, 0.3)), now_ts=t)
                t += 0.02
            for _ in range(40):
                vr1._sink.write(types.SimpleNamespace(id=101), types.SimpleNamespace(pcm=_silence_frame()), now_ts=t)
                vr1._sink.write(types.SimpleNamespace(id=202), types.SimpleNamespace(pcm=_silence_frame()), now_ts=t)
                vr2._sink.write(types.SimpleNamespace(id=303), types.SimpleNamespace(pcm=_silence_frame()), now_ts=t)
                t += 0.02

        th = threading.Thread(target=_writer, name="block-b-audio-writer")
        th.start()
        th.join(timeout=3.0)

        # No autorizado -> 0 bytes
        self.assertEqual(vr1._sink.get_buffer_size(999), 0)
        self.assertIsNone(vr1._sink.pop_utterance(999))

        # Revocar A (101) NO afecta a B (202) ni a Guild 2 (303)
        vr1.revoke_user(101)
        self.assertIsNone(vr1._sink.pop_utterance(101))
        utt_b = vr1._sink.pop_utterance(202)
        self.assertIsNotNone(utt_b)
        utt_b.wipe()

        # Limpiar Guild 1 NO afecta a Guild 2; cleanup() repetido es idempotente
        await vr1.cleanup()
        await vr1.cleanup()
        utt_g2 = vr2._sink.pop_utterance(303)
        self.assertIsNotNone(utt_g2)
        utt_g2.wipe()

        # Cambio de propietario en VSM limpia el sink anterior de forma segura
        t_sink = TranslatorAudioSink(on_speech=lambda _u, _p: asyncio.sleep(0), active_users={303}, loop=loop)
        await vsm.acquire_sink(3022, vc2, "translator", t_sink, on_revoked=None)
        self.assertFalse(vr2.is_ready)
        self.assertEqual(vsm.get_active_owner(3022), "translator")
        t_sink.cleanup()
        t_sink.cleanup()
        self.assertEqual(t_sink._buffer_bytes, {})
        await vsm.aclose()


class TestBlockBRound2ConsentFIFOBudget(unittest.IsolatedAsyncioTestCase):
    """Regresiones deterministas de Bloque B Ronda 2: P0.9, P1.7 y P1.8."""

    def _make_session(
        self,
        gid: int,
        *,
        max_pending_count: int = MAX_PENDING_SPEECH_PER_USER,
        max_pending_bytes: int = TRANSLATOR_ENDPOINTING_CONFIG.max_user_buffer_bytes,
    ):
        g = base_reg.FakeGuild(gid)
        bot = types.SimpleNamespace(get_guild=lambda _gid: g, loop=asyncio.get_running_loop())
        vsm = VoiceSessionManager()
        sess = TranslatorSession(
            gid,
            bot,
            session_manager=vsm,
            max_pending_speech_per_user=max_pending_count,
            max_pending_speech_bytes_per_user=max_pending_bytes,
        )
        sess._listening_active = True
        sess._revoked = False
        sess._session_token = 42
        return g, bot, vsm, sess

    async def test_p09_leave_and_rejoin_during_stt_with_second_user_preserves_session_but_blocks_revoked_utterance(self):
        _g, _bot, vsm, sess = self._make_session(4101)
        sess.add_user(101)
        sess.add_user(202)
        gen_old = sess.get_user_consent_generation(101)

        stt_entered = asyncio.Event()
        stt_release = asyncio.Event()
        cancel_seen: list[bool] = []
        tr_calls = 0

        async def _slow_stt(_arr, *, initial_prompt="", is_cancelled_cb=None):
            stt_entered.set()
            await stt_release.wait()
            if is_cancelled_cb is not None:
                cancel_seen.append(bool(is_cancelled_cb()))
            return {"text": "revoked phrase", "language": "en", "confidence": 0.95}

        async def _spy_tr(**_kw):
            nonlocal tr_calls
            tr_calls += 1
            return {"translated": "frase revocada"}

        p_old = bytearray(_make_stereo_tone_frame(440.0, 0.3))
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_slow_stt
        ), patch("translator.manager.tr.translate_text", side_effect=_spy_tr), patch(
            "translator.manager.tts.synthesize", new_callable=AsyncMock, return_value=None
        ):
            t_old = asyncio.create_task(sess._on_speech(101, p_old, consent_gen=gen_old))
            await stt_entered.wait()

            # A sale (B mantiene la sesión con el mismo _session_token=42) y A vuelve a entrar
            sess.remove_user(101)
            self.assertEqual(sess._session_token, 42)
            self.assertIn(202, sess._active_users)
            sess.add_user(101)
            gen_new = sess.get_user_consent_generation(101)
            self.assertGreater(gen_new, gen_old)

            stt_release.set()
            try:
                await t_old
            except asyncio.CancelledError:
                pass

            if cancel_seen:
                self.assertEqual(cancel_seen, [True])
            self.assertEqual(tr_calls, 0)
            self.assertEqual(p_old, bytearray(len(p_old)))
            self.assertIn(202, sess._active_users)
            self.assertIn(101, sess._active_users)

        await vsm.aclose()

    async def test_p09_revoke_and_rejoin_between_sink_dispatch_and_callback_execution(self):
        loop = asyncio.get_running_loop()
        observed: list[tuple[int, int, int]] = []
        cb_entered = asyncio.Event()

        async def _on_speech(uid: int, pcm: bytearray, *, consent_gen: int):
            observed.append((uid, len(pcm), consent_gen))
            cb_entered.set()

        sink = TranslatorAudioSink(on_speech=_on_speech, active_users={101, 202}, loop=loop, pass_generation=True)
        sink.sync_user_generation(101, 1)

        # Ventana 1: entre call_soon_threadsafe() y la ejecución de _schedule_task()
        t = 0.0
        for _ in range(28):  # 560 ms (> 500 ms min_speech translator)
            sink.write(types.SimpleNamespace(id=101), types.SimpleNamespace(pcm=_make_stereo_tone_frame(440.0, 0.3)), now_ts=t)
            t += 0.02
        for _ in range(42):
            sink.write(types.SimpleNamespace(id=101), types.SimpleNamespace(pcm=_silence_frame()), now_ts=t)
            t += 0.02

        # Antes de ceder el loop, revocar y reincorporar usuario 101 con generación nueva
        sink.remove_user(101)
        new_gen = sink.sync_user_generation(101, sink.get_user_generation(101) + 1)
        sink.set_active_users({101, 202})
        self.assertGreater(new_gen, 1)

        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(observed, [])
        self.assertEqual(sink.get_pending_callback_bytes(), 0)

        # Ventana 2: tras create_task() antes de entrar efectivamente a _on_speech()
        _g, _bot, vsm, sess = self._make_session(4102)
        sess.add_user(101)
        old_gen = sess.get_user_consent_generation(101)
        p_stale = bytearray(_make_stereo_tone_frame(440.0, 0.3))
        stt_calls = 0

        async def _spy_stt(_arr, **_kw):
            nonlocal stt_calls
            stt_calls += 1
            return {"text": "old", "language": "en", "confidence": 0.9}

        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_spy_stt
        ):
            t_cb = asyncio.create_task(sess._on_speech(101, p_stale, consent_gen=old_gen))
            # Revocar y reincorporar antes de que t_cb ejecute su primera línea
            sess.remove_user(101)
            sess.add_user(101)
            try:
                await t_cb
            except asyncio.CancelledError:
                pass
            self.assertEqual(stt_calls, 0)
            self.assertEqual(p_stale, bytearray(len(p_stale)))

        sink.cleanup()
        await vsm.aclose()

    async def test_p09_revoke_and_rejoin_during_translation_tts_and_queued_tts_playback(self):
        for stage in ("translate", "tts"):
            _g, _bot, vsm, sess = self._make_session(4103 + (0 if stage == "translate" else 1))
            sess.add_user(101)
            sess.add_user(202)
            gen_old = sess.get_user_consent_generation(101)
            entered = asyncio.Event()
            release = asyncio.Event()
            tts_calls = 0
            text_calls = 0
            saved_calls = 0

            async def _tr(**_kw):
                if stage == "translate":
                    entered.set()
                    await release.wait()
                return {"translated": "hola"}

            async def _send_txt(*_a, **_kw):
                nonlocal text_calls
                text_calls += 1

            async def _tts(*_a, **_kw):
                nonlocal tts_calls
                tts_calls += 1
                if stage == "tts":
                    entered.set()
                    await release.wait()
                return None

            async def _save(**_kw):
                nonlocal saved_calls
                saved_calls += 1

            with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 1}), patch(
                "translator.manager.build_whisper_prompt", new_callable=AsyncMock, return_value=""
            ), patch(
                "translator.manager.stt.transcribe", new_callable=AsyncMock, return_value={"text": "hi", "language": "en", "confidence": 0.95}
            ), patch("translator.manager.tr.translate_text", side_effect=_tr), patch.object(
                sess, "_send_to_text_channel", side_effect=_send_txt
            ), patch("translator.manager.tts.synthesize", side_effect=_tts), patch(
                "translator.manager.save_translation", side_effect=_save
            ):
                t_old = asyncio.create_task(
                    sess._on_speech(101, bytearray(_make_stereo_tone_frame(440.0, 0.3)), consent_gen=gen_old)
                )
                await entered.wait()
                sess.remove_user(101)
                sess.add_user(101)
                release.set()
                try:
                    await t_old
                except asyncio.CancelledError:
                    pass

                if stage == "translate":
                    self.assertEqual(text_calls, 0)
                    self.assertEqual(tts_calls, 0)
                self.assertEqual(saved_calls, 0)
                self.assertTrue(sess._tts_queue.empty())

            await vsm.aclose()

        # Clip TTS ya encolado con generación antigua -> descartado en _tts_player_loop tras leave+rejoin
        import tempfile
        import os

        g, _bot, vsm, sess = self._make_session(4105)
        vc = base_reg.FakeVoiceRecvClient(base_reg.FakeVoiceChannel(g, 1, "VC"))
        vsm.voice_clients[4105] = vc
        sess.voice_client = vc
        sess.add_user(101)
        old_gen = sess.get_user_consent_generation(101)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.write(b"fakewav")
        tmp.close()
        sess._enqueue_tts(tmp.name, 101, sess._session_token, old_gen)
        sess.remove_user(101)
        sess.add_user(101)
        self.assertFalse(sess._is_current(101, sess._session_token, old_gen))
        play_called = False
        orig_play = vc.play

        def _spy_play(*a, **k):
            nonlocal play_called
            play_called = True
            return orig_play(*a, **k)

        vc.play = _spy_play
        loop_task = asyncio.create_task(sess._tts_player_loop())
        await asyncio.sleep(0.05)
        loop_task.cancel()
        try:
            await loop_task
        except asyncio.CancelledError:
            pass
        self.assertFalse(play_called)
        self.assertFalse(os.path.exists(tmp.name))
        await vsm.aclose()

    async def test_p09_old_generation_unwinding_does_not_block_or_wipe_new_generation_work(self):
        _g, _bot, vsm, sess = self._make_session(4106)
        sess.add_user(101)
        gen_old = sess.get_user_consent_generation(101)
        old_entered = asyncio.Event()
        old_release = asyncio.Event()
        results: list[str] = []

        async def _stt_dispatch(_arr, *, is_cancelled_cb=None, **_kw):
            if not old_entered.is_set():
                old_entered.set()
                try:
                    await old_release.wait()
                except asyncio.CancelledError:
                    await old_release.wait()
                return {"text": "old_text", "language": "en", "confidence": 0.95}
            return {"text": "new_text", "language": "en", "confidence": 0.95}

        async def _tr_dispatch(text="", **_kw):
            results.append(text)
            return {"translated": f"es:{text}"}

        p_new = bytearray(_make_stereo_tone_frame(660.0, 0.3))
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_stt_dispatch
        ), patch("translator.manager.tr.translate_text", side_effect=_tr_dispatch), patch(
            "translator.manager.tts.synthesize", new_callable=AsyncMock, return_value=None
        ):
            t_old = asyncio.create_task(
                sess._on_speech(101, bytearray(_make_stereo_tone_frame(440.0, 0.3)), consent_gen=gen_old)
            )
            await old_entered.wait()

            # Revoca gen_old (cancela t_old, que sigue unwinding) y reincorpora gen_new
            sess.remove_user(101)
            sess.add_user(101)
            gen_new = sess.get_user_consent_generation(101)
            self.assertGreater(gen_new, gen_old)

            # gen_new completa SIN esperar ni ser limpiado por t_old
            await sess._on_speech(101, p_new, consent_gen=gen_new)
            old_release.set()
            try:
                await t_old
            except asyncio.CancelledError:
                pass

            self.assertEqual(results, ["new_text"])
            self.assertEqual(sess._pending_speech, {})
            self.assertEqual(sess._active_workers, {})
            self.assertEqual(sess._processing, set())

        await vsm.aclose()

    async def test_p17_exception_in_first_utterance_drains_pending_utterances_without_orphans(self):
        _g, _bot, vsm, sess = self._make_session(4110)
        sess.add_user(55)
        gen = sess.get_user_consent_generation(55)
        stt_entered = asyncio.Event()
        stt_release = asyncio.Event()
        calls = 0

        async def _stt(_arr, **_kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                stt_entered.set()
                await stt_release.wait()
                raise RuntimeError("transient stt failure on utterance 1")
            return {"text": "second ok", "language": "en", "confidence": 0.95}

        p1 = bytearray(_make_constant_frame(1000))
        p2 = bytearray(_make_constant_frame(2000))
        tr_seen: list[str] = []
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_stt
        ), patch(
            "translator.manager.tr.translate_text",
            side_effect=lambda text="", **_kw: (tr_seen.append(text), {"translated": "ok"})[1],
        ), patch("translator.manager.tts.synthesize", new_callable=AsyncMock, return_value=None):
            t1 = asyncio.create_task(sess._on_speech(55, p1, consent_gen=gen))
            await stt_entered.wait()
            await sess._on_speech(55, p2, consent_gen=gen)
            stt_release.set()
            await t1

        self.assertEqual(calls, 2)
        self.assertEqual(tr_seen, ["second ok"])
        self.assertEqual(sess._pending_speech, {})
        self.assertEqual(sess._pending_speech_bytes, {})
        self.assertEqual(sess._processing, set())
        self.assertEqual(p1, bytearray(len(p1)))
        self.assertEqual(p2, bytearray(len(p2)))
        await vsm.aclose()

    async def test_p17_fifo_order_preserved_1_2_3_after_recoverable_error_in_first(self):
        _g, _bot, vsm, sess = self._make_session(4111)
        sess.add_user(66)
        gen = sess.get_user_consent_generation(66)
        stt_entered_1 = asyncio.Event()
        stt_release_1 = asyncio.Event()
        stt_entered_2 = asyncio.Event()
        stt_release_2 = asyncio.Event()
        seen_order: list[int] = []

        def _fake_preprocess(raw_pcm):
            # Identificar emisión por valor de muestra constante (1000, 2000, 3000)
            arr = np.frombuffer(raw_pcm[:4], dtype="<i2")
            return np.full(8, float(arr[0]), dtype=np.float32)

        async def _stt(arr, **_kw):
            tag = int(round(float(arr[0])))
            seen_order.append(tag)
            if tag == 1000:
                stt_entered_1.set()
                await stt_release_1.wait()
                raise RuntimeError("recoverable error on #1")
            if tag == 2000:
                stt_entered_2.set()
                await stt_release_2.wait()
            return {"text": f"msg_{tag}", "language": "en", "confidence": 0.95}

        p1 = bytearray(_make_constant_frame(1000))
        p2 = bytearray(_make_constant_frame(2000))
        p3 = bytearray(_make_constant_frame(3000))
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.preprocess_audio", side_effect=_fake_preprocess
        ), patch("translator.manager.stt.transcribe", side_effect=_stt), patch(
            "translator.manager.tr.translate_text", new_callable=AsyncMock, return_value={"translated": "ok"}
        ), patch("translator.manager.tts.synthesize", new_callable=AsyncMock, return_value=None):
            t1 = asyncio.create_task(sess._on_speech(66, p1, consent_gen=gen))
            await stt_entered_1.wait()
            await sess._on_speech(66, p2, consent_gen=gen)
            stt_release_1.set()

            await stt_entered_2.wait()
            # Llega la emisión 3 después del error de la 1 mientras la 2 está en curso
            await sess._on_speech(66, p3, consent_gen=gen)
            stt_release_2.set()
            await t1

        self.assertEqual(seen_order, [1000, 2000, 3000])
        self.assertEqual(sess._pending_speech, {})
        self.assertEqual(sess._processing, set())
        await vsm.aclose()

    async def test_p17_no_orphan_queues_and_zero_wipe_on_cancellation_and_revocation(self):
        _g, _bot, vsm, sess = self._make_session(4112)
        sess.add_user(77)
        gen = sess.get_user_consent_generation(77)
        entered = asyncio.Event()

        async def _hold_stt(_arr, **_kw):
            entered.set()
            await asyncio.Event().wait()

        p1 = bytearray(_make_constant_frame(1111))
        p2 = bytearray(_make_constant_frame(2222))
        p3 = bytearray(_make_constant_frame(3333))
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_hold_stt
        ):
            task = asyncio.create_task(sess._on_speech(77, p1, consent_gen=gen))
            await entered.wait()
            await sess._on_speech(77, p2, consent_gen=gen)
            await sess._on_speech(77, p3, consent_gen=gen)

            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(sess._pending_speech, {})
        self.assertEqual(sess._pending_speech_bytes, {})
        self.assertEqual(sess._inflight_speech_bytes, {})
        self.assertEqual(sess._processing, set())
        for buf in (p1, p2, p3):
            self.assertEqual(buf, bytearray(len(buf)))
        await vsm.aclose()

    async def test_p18_aggregate_user_memory_budget_with_long_utterances_and_consistent_voiced_bytes(self):
        # Reproducción exacta: 4 emisiones de ~9.8 s sin consumir con presupuesto de 2,304,000 B
        seg = AudioSegmenter(VOICE_COMMANDS_ENDPOINTING_CONFIG)
        uid = 88
        cap = VOICE_COMMANDS_ENDPOINTING_CONFIG.max_user_buffer_bytes
        t = 0.0
        for _ in range(4):
            for _ in range(490):  # 9.8 s de voz
                seg.push_pcm(uid, _make_stereo_tone_frame(440.0, 0.3), now_ts=t)
                t += 0.02
            for _ in range(40):  # 0.8 s de silencio para cerrar
                seg.push_pcm(uid, _silence_frame(), now_ts=t)
                t += 0.02
            self.assertLessEqual(seg.buffered_bytes(uid), cap)
            self.assertEqual(
                seg.buffered_bytes(uid),
                seg.active_buffered_bytes(uid) + seg.pending_utterance_bytes(uid),
            )

        stats = seg.get_stats()
        self.assertEqual(stats["max_user_buffer_bytes"], cap)
        self.assertLessEqual(stats["buffered_bytes"], cap)
        self.assertEqual(
            stats["buffered_bytes"],
            stats["active_buffered_bytes"] + stats["pending_utterance_bytes"],
        )
        self.assertGreater(stats["dropped_bytes"], 0)
        self.assertGreater(stats["dropped_utterances_overload"], 0)

        while True:
            utt = seg.pop_utterance(uid)
            if utt is None:
                break
            self.assertGreaterEqual(utt.voiced_bytes, 0)
            self.assertLessEqual(utt.voiced_bytes, len(utt.pcm_data))
            utt.wipe()

        # Verificar también truncado de active_packets con voz mantiene voiced_bytes <= active_bytes
        cfg_tight = EndpointingConfig(
            vad_threshold=0.0005,
            onset_min_frames=2,
            pre_roll_ms=100,
            trailing_silence_ms=700,
            min_speech_ms=200,
            max_utterance_s=2.0,
            max_user_buffer_bytes=FRAME_BYTES * 6,
            overload_policy="drop_newest",
        )
        seg_tight = AudioSegmenter(cfg_tight)
        for i in range(15):
            seg_tight.push_pcm(uid, _make_stereo_tone_frame(440.0, 0.3), now_ts=i * 0.02)
        self.assertLessEqual(seg_tight.buffered_bytes(uid), FRAME_BYTES * 6)
        flushed = seg_tight.flush_user(uid, require_min_speech=False)
        self.assertIsNotNone(flushed)
        self.assertLessEqual(flushed.voiced_bytes, len(flushed.pcm_data))
        flushed.wipe()

        # Presupuesto agregado en TranslatorSession.get_memory_stats()
        _g, _bot, vsm, sess = self._make_session(4120, max_pending_count=4, max_pending_bytes=FRAME_BYTES * 2)
        sess.add_user(88)
        gen = sess.get_user_consent_generation(88)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _hold(_arr, **_kw):
            entered.set()
            await release.wait()
            return {"text": "", "language": "en", "confidence": 0.0}

        b1 = bytearray(_make_constant_frame(100))
        b2 = bytearray(_make_constant_frame(200))
        b3 = bytearray(_make_constant_frame(300))
        b4 = bytearray(_make_constant_frame(400))
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_hold
        ):
            t_s = asyncio.create_task(sess._on_speech(88, b1, consent_gen=gen))
            await entered.wait()
            await sess._on_speech(88, b2, consent_gen=gen)
            await sess._on_speech(88, b3, consent_gen=gen)
            await sess._on_speech(88, b4, consent_gen=gen)
            mem = sess.get_memory_stats(88)
            self.assertLessEqual(mem["pending_queue_bytes"], FRAME_BYTES * 2)
            self.assertGreater(sess.dropped_pending_bytes, 0)
            self.assertEqual(b2, bytearray(len(b2)))  # desalojado y puesto en 0x00
            release.set()
            await t_s
        await vsm.aclose()

    async def test_p18_overload_drop_oldest_and_drop_newest_under_byte_and_count_caps(self):
        for policy in ("drop_oldest", "drop_newest"):
            cfg = EndpointingConfig(
                vad_threshold=0.0005,
                onset_min_frames=2,
                pre_roll_ms=0,
                trailing_silence_ms=100,
                min_speech_ms=100,
                max_utterance_s=1.0,
                max_user_buffer_bytes=FRAME_BYTES * 16,
                max_pending_utterances=4,
                overload_policy=policy,
            )
            seg = AudioSegmenter(cfg)
            uid = 90
            t = 0.0
            tags = (1000, 2000, 3000)
            for tag in tags:
                for _ in range(6):  # 6 frames * 3840 = 23040 B; 6+5=11 <= 16; 3*6=18 > 16 -> caben 2
                    seg.push_pcm(uid, _make_constant_frame(tag), now_ts=t)
                    t += 0.02
                for _ in range(7):
                    seg.push_pcm(uid, _silence_frame(), now_ts=t)
                    t += 0.02

            self.assertLessEqual(seg.buffered_bytes(uid), cfg.max_user_buffer_bytes)
            kept_tags: list[int] = []
            while True:
                utt = seg.pop_utterance(uid)
                if utt is None:
                    break
                kept_tags.append(int(np.frombuffer(utt.pcm_data[:2], dtype="<i2")[0]))
                utt.wipe()

            self.assertEqual(len(kept_tags), 2)
            if policy == "drop_oldest":
                self.assertEqual(kept_tags, [2000, 3000])
            else:
                self.assertEqual(kept_tags, [1000, 2000])

    async def test_p09_p17_p18_multiuser_and_multiguild_isolation(self):
        _g1, _b1, vsm1, sess1 = self._make_session(4201)
        _g2, _b2, vsm2, sess2 = self._make_session(4202)
        sess1.add_user(101)
        sess1.add_user(202)
        sess2.add_user(101)
        g1_a = sess1.get_user_consent_generation(101)
        g1_b = sess1.get_user_consent_generation(202)
        g2_a = sess2.get_user_consent_generation(101)

        # Revocar usuario 101 en Guild 1 NO afecta a usuario 202 en Guild 1 ni a usuario 101 en Guild 2
        sess1.remove_user(101)
        self.assertFalse(sess1._is_current(101, sess1._session_token, g1_a))
        self.assertTrue(sess1._is_current(202, sess1._session_token, g1_b))
        self.assertTrue(sess2._is_current(101, sess2._session_token, g2_a))

        await sess1.stop()
        self.assertFalse(sess1._is_current(202, sess1._session_token, g1_b))
        self.assertTrue(sess2._is_current(101, sess2._session_token, g2_a))
        await sess2.stop()
        await vsm1.aclose()
        await vsm2.aclose()


class TestBlockBRound3DispatchBudgetAndInflight(unittest.IsolatedAsyncioTestCase):
    """Regresiones deterministas de Bloque B Ronda 3: P1.9."""

    def _emit_600ms(self, sink: TranslatorAudioSink, uid: int, *, start_ts: float = 0.0) -> float:
        t = start_ts
        for _ in range(30):  # 30 * 20ms = 600ms (115,200 B)
            sink.write(types.SimpleNamespace(id=uid), types.SimpleNamespace(pcm=_make_stereo_tone_frame(440.0, 0.3)), now_ts=t)
            t += 0.02
        for _ in range(42):  # 840ms silencio (> 800ms traductor)
            sink.write(types.SimpleNamespace(id=uid), types.SimpleNamespace(pcm=_silence_frame()), now_ts=t)
            t += 0.02
        return t

    def _make_session_with_sink(self, gid: int, loop: asyncio.AbstractEventLoop):
        g = base_reg.FakeGuild(gid)
        bot = types.SimpleNamespace(get_guild=lambda _gid: g, loop=loop)
        vsm = VoiceSessionManager()
        sess = TranslatorSession(gid, bot, session_manager=vsm)
        sess._listening_active = True
        sess._revoked = False
        sess._session_token = 99
        sink = TranslatorAudioSink(
            on_speech=sess._on_speech,
            active_users=set(),
            loop=loop,
            pass_generation=True,
            owner_tracks_inflight=True,
        )
        sess.sink = sink
        return g, bot, vsm, sess, sink

    async def test_p19_stopped_event_loop_with_40_utterances_enforces_budget_and_coalesces_notify(self):
        loop = asyncio.get_running_loop()
        scheduled_cbs: list[tuple] = []
        observed: list[int] = []

        async def _cb(uid: int, pcm: bytearray, *, consent_gen: int):
            observed.append(len(pcm))

        cfg_exact = dataclasses.replace(TRANSLATOR_ENDPOINTING_CONFIG, pre_roll_ms=0)
        sink = TranslatorAudioSink(
            on_speech=_cb,
            active_users={101},
            loop=loop,
            endpointing_config=cfg_exact,
            pass_generation=True,
            max_dispatch_utterances=4,
            max_dispatch_bytes=1_920_000,
        )
        sink.sync_user_generation(101, 1)

        with patch.object(loop, "call_soon_threadsafe", side_effect=lambda fn, *args: scheduled_cbs.append((fn, args))):
            t = 0.0
            for _ in range(40):
                t = self._emit_600ms(sink, 101, start_ts=t)

        # Solo 1 notificación coalescida, <= 4 emisiones y <= 4 * 115200 B retenidos
        self.assertEqual(len(scheduled_cbs), 1)
        self.assertEqual(sink.drain_notifications_scheduled, 1)
        stats = sink.get_stats()
        self.assertEqual(stats["pending_dispatch_utterances"], 4)
        self.assertEqual(stats["pending_callback_bytes"], 4 * 30 * FRAME_BYTES)
        self.assertLessEqual(stats["pending_callback_bytes"], 1_920_000)
        self.assertEqual(stats["dropped_dispatch_utterances"], 36)
        self.assertEqual(stats["dropped_dispatch_bytes"], 36 * 30 * FRAME_BYTES)

        # Ejecutar la notificación drenadora y verificar drenaje limpio FIFO de exactamente 4
        fn, args = scheduled_cbs.pop(0)
        fn(*args)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(len(observed), 4)
        self.assertEqual(sink.get_pending_callback_bytes(), 0)
        self.assertEqual(sink.get_stats()["active_drain_tasks"], 0)
        sink.cleanup()

    async def test_p19_dispatch_overload_by_count_and_bytes_drop_oldest_and_drop_newest(self):
        loop = asyncio.get_running_loop()
        from utils.audio_segmentation import SegmentedUtterance

        # (a) drop_oldest por bytes
        cfg_old = EndpointingConfig(
            vad_threshold=0.0005,
            onset_min_frames=2,
            pre_roll_ms=0,
            trailing_silence_ms=200,
            min_speech_ms=100,
            max_utterance_s=2.0,
            max_user_buffer_bytes=FRAME_BYTES * 6,
            max_pending_utterances=10,
            overload_policy="drop_oldest",
        )
        sink_old = TranslatorAudioSink(
            on_speech=AsyncMock(),
            active_users={1},
            loop=loop,
            endpointing_config=cfg_old,
            max_buffer_bytes=FRAME_BYTES * 6,
            max_dispatch_utterances=10,
            max_dispatch_bytes=FRAME_BYTES * 2,
        )
        sink_old.sync_user_generation(1, 1)
        u1 = SegmentedUtterance(1, 1, bytearray(_make_constant_frame(111)), "t", FRAME_BYTES, 0.02, 0.0)
        u2 = SegmentedUtterance(1, 1, bytearray(_make_constant_frame(222)), "t", FRAME_BYTES, 0.02, 0.1)
        u3 = SegmentedUtterance(1, 1, bytearray(_make_constant_frame(333)), "t", FRAME_BYTES, 0.02, 0.2)
        with patch.object(loop, "call_soon_threadsafe", lambda *_a: None):
            sink_old._dispatch_utterance(u1)
            sink_old._dispatch_utterance(u2)
            sink_old._dispatch_utterance(u3)
        self.assertEqual(u1.pcm_data, bytearray())
        self.assertEqual(sink_old.get_pending_callback_bytes(1), FRAME_BYTES * 2)
        self.assertEqual(sink_old.dropped_dispatch_utterances, 1)
        self.assertEqual(sink_old.dropped_dispatch_bytes, FRAME_BYTES)
        kept = [u.pcm_data for u in sink_old._dispatch_queues[(1, 1)]]
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0][:2], _make_constant_frame(222)[:2])
        self.assertEqual(kept[1][:2], _make_constant_frame(333)[:2])
        sink_old.cleanup()

        # (b) drop_newest por cantidad
        cfg_new = dataclasses.replace(cfg_old, overload_policy="drop_newest")
        sink_new = TranslatorAudioSink(
            on_speech=AsyncMock(),
            active_users={1},
            loop=loop,
            endpointing_config=cfg_new,
            max_buffer_bytes=FRAME_BYTES * 6,
            max_dispatch_utterances=2,
            max_dispatch_bytes=FRAME_BYTES * 10,
        )
        sink_new.sync_user_generation(1, 1)
        n1 = SegmentedUtterance(1, 1, bytearray(_make_constant_frame(111)), "t", FRAME_BYTES, 0.02, 0.0)
        n2 = SegmentedUtterance(1, 1, bytearray(_make_constant_frame(222)), "t", FRAME_BYTES, 0.02, 0.1)
        n3 = SegmentedUtterance(1, 1, bytearray(_make_constant_frame(333)), "t", FRAME_BYTES, 0.02, 0.2)
        with patch.object(loop, "call_soon_threadsafe", lambda *_a: None):
            sink_new._dispatch_utterance(n1)
            sink_new._dispatch_utterance(n2)
            sink_new._dispatch_utterance(n3)
        self.assertEqual(n3.pcm_data, bytearray())
        self.assertEqual(sink_new.get_pending_callback_bytes(1), FRAME_BYTES * 2)
        self.assertEqual(sink_new.dropped_dispatch_utterances, 1)
        kept_new = [u.pcm_data for u in sink_new._dispatch_queues[(1, 1)]]
        self.assertEqual(kept_new[0][:2], _make_constant_frame(111)[:2])
        self.assertEqual(kept_new[1][:2], _make_constant_frame(222)[:2])
        sink_new.cleanup()

    async def test_p19_window_between_callback_and_task_start_keeps_bytes_accounted_with_single_task(self):
        loop = asyncio.get_running_loop()
        _g, _bot, vsm, sess, sink = self._make_session_with_sink(5101, loop)
        sess.add_user(101)
        scheduled_cbs: list[tuple] = []
        with patch.object(loop, "call_soon_threadsafe", side_effect=lambda fn, *args: scheduled_cbs.append((fn, args))):
            t = 0.0
            for _ in range(3):
                t = self._emit_600ms(sink, 101, start_ts=t)

        self.assertEqual(len(scheduled_cbs), 1)
        gen_u = sess.get_user_consent_generation(101)
        expected_bytes = sum(len(u.pcm_data) for u in sink._dispatch_queues[(101, gen_u)])
        self.assertGreaterEqual(expected_bytes, 3 * 30 * FRAME_BYTES)
        # Ejecutar SOLO la notificación del callback (sin ceder el loop a la corrutina)
        fn, args = scheduled_cbs.pop(0)
        fn(*args)

        # En la ventana exacta entre create_task() e inicio de la corrutina:
        # 1 sola tarea y 100% de bytes siguen contabilizados en total_bytes (> 0)
        self.assertEqual(len(sink._drain_tasks), 1)
        mem = sess.get_memory_stats(101)
        self.assertEqual(mem["pending_callback_bytes"], expected_bytes)
        self.assertEqual(mem["sink_active_bytes"], 2 * FRAME_BYTES)
        self.assertEqual(mem["total_bytes"], mem["sink_active_bytes"] + expected_bytes)

        # Ahora permitir que se ejecute y verifique drenaje completo a 0
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", new_callable=AsyncMock, return_value={"text": "", "language": "en", "confidence": 0.0}
        ):
            drain_task = next(iter(sink._drain_tasks.values()))
            await drain_task

        mem_after = sess.get_memory_stats(101)
        self.assertEqual(mem_after["pending_callback_bytes"], 0)
        self.assertEqual(mem_after["pending_queue_bytes"], 0)
        self.assertEqual(mem_after["inflight_bytes"], 0)
        self.assertEqual(mem_after["total_bytes"], mem_after["sink_active_bytes"])
        sink.cleanup()
        self.assertEqual(sess.get_memory_stats(101)["total_bytes"], 0)
        await vsm.aclose()

    async def test_p19_revocation_before_drain_wipes_dispatch_queue_and_zeroes_counters(self):
        loop = asyncio.get_running_loop()
        scheduled_cbs: list[tuple] = []
        calls = 0

        async def _cb(*_a, **_kw):
            nonlocal calls
            calls += 1

        sink = TranslatorAudioSink(on_speech=_cb, active_users={101}, loop=loop, pass_generation=True)
        sink.sync_user_generation(101, 1)
        with patch.object(loop, "call_soon_threadsafe", side_effect=lambda fn, *args: scheduled_cbs.append((fn, args))):
            self._emit_600ms(sink, 101)

        self.assertGreater(sink.get_pending_callback_bytes(101), 0)
        utt_ref = sink._dispatch_queues[(101, 1)][0].pcm_data
        sink.remove_user(101)
        self.assertEqual(utt_ref, bytearray())
        self.assertEqual(sink.get_pending_callback_bytes(101), 0)
        self.assertEqual(sink.get_stats()["total_tracked_bytes"], 0)

        for fn, args in scheduled_cbs:
            fn(*args)
        await asyncio.sleep(0)
        self.assertEqual(calls, 0)
        sink.cleanup()

    async def test_p19_cancel_drain_task_before_coroutine_starts_wipes_and_cleans_counters(self):
        loop = asyncio.get_running_loop()
        scheduled_cbs: list[tuple] = []
        calls = 0

        async def _cb(*_a, **_kw):
            nonlocal calls
            calls += 1

        sink = TranslatorAudioSink(on_speech=_cb, active_users={101}, loop=loop, pass_generation=True)
        sink.sync_user_generation(101, 1)
        with patch.object(loop, "call_soon_threadsafe", side_effect=lambda fn, *args: scheduled_cbs.append((fn, args))):
            self._emit_600ms(sink, 101)

        utt_ref = sink._dispatch_queues[(101, 1)][0].pcm_data
        fn, args = scheduled_cbs.pop(0)
        fn(*args)
        drain_task = sink._drain_tasks[(101, 1)]
        drain_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await drain_task

        self.assertEqual(utt_ref, bytearray())
        self.assertEqual(calls, 0)
        self.assertEqual(sink.get_pending_callback_bytes(), 0)
        self.assertEqual(sink._drain_tasks, {})
        self.assertEqual(sink.get_stats()["pending_dispatch_utterances"], 0)
        sink.cleanup()

    async def test_p19_generation_change_drops_old_dispatch_without_affecting_new_generation(self):
        loop = asyncio.get_running_loop()
        scheduled_cbs: list[tuple] = []
        seen_gens: list[int] = []

        async def _cb(_uid: int, _pcm: bytearray, *, consent_gen: int):
            seen_gens.append(consent_gen)

        sink = TranslatorAudioSink(on_speech=_cb, active_users={101}, loop=loop, pass_generation=True)
        sink.sync_user_generation(101, 1)
        with patch.object(loop, "call_soon_threadsafe", side_effect=lambda fn, *args: scheduled_cbs.append((fn, args))):
            self._emit_600ms(sink, 101, start_ts=0.0)
            old_ref = sink._dispatch_queues[(101, 1)][0].pcm_data
            # leave (gen 2) + rejoin (gen 3)
            sink.remove_user(101)
            sink.sync_user_generation(101, 3)
            sink.set_active_users({101})
            self._emit_600ms(sink, 101, start_ts=5.0)

        self.assertEqual(old_ref, bytearray())
        for fn, args in scheduled_cbs:
            fn(*args)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(seen_gens, [3])
        self.assertEqual(sink.get_pending_callback_bytes(), 0)
        sink.cleanup()

    async def test_p19_suspended_stt_keeps_live_ndarray_nbytes_in_inflight_and_total_bytes(self):
        loop = asyncio.get_running_loop()
        _g, _bot, vsm, sess, sink = self._make_session_with_sink(5102, loop)
        sess.add_user(101)
        gen = sess.get_user_consent_generation(101)
        stt_entered = asyncio.Event()
        stt_release = asyncio.Event()
        live_arr_ref: dict[str, np.ndarray] = {}

        async def _gated_stt(arr: np.ndarray, **_kw):
            live_arr_ref["arr"] = arr
            stt_entered.set()
            await stt_release.wait()
            return {"text": "", "language": "en", "confidence": 0.0}

        pcm = bytearray(_make_stereo_tone_frame(440.0, 0.3, samples=4800))  # 1600 muestras float32 -> 6400 B
        with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
            "translator.manager.stt.transcribe", side_effect=_gated_stt
        ):
            t_proc = asyncio.create_task(sess._on_speech(101, pcm, consent_gen=gen))
            await stt_entered.wait()

            arr = live_arr_ref["arr"]
            self.assertGreater(arr.nbytes, 0)
            mem_during = sess.get_memory_stats(101)
            self.assertEqual(mem_during["inflight_bytes"], arr.nbytes)
            self.assertEqual(mem_during["total_bytes"], arr.nbytes)
            # PCM original ya fue sobrescrito con 0x00
            self.assertEqual(pcm, bytearray(len(pcm)))

            stt_release.set()
            await t_proc

        self.assertTrue(np.all(live_arr_ref["arr"] == 0.0))
        mem_after = sess.get_memory_stats(101)
        self.assertEqual(mem_after["inflight_bytes"], 0)
        self.assertEqual(mem_after["total_bytes"], 0)
        sink.cleanup()
        await vsm.aclose()

    async def test_p19_error_and_cancellation_during_inference_reset_all_memory_counters_to_zero(self):
        for exc in (RuntimeError("boom stt"), asyncio.CancelledError("cancel stt")):
            loop = asyncio.get_running_loop()
            _g, _bot, vsm, sess, sink = self._make_session_with_sink(5103 + (0 if isinstance(exc, RuntimeError) else 1), loop)
            sess.add_user(101)
            gen = sess.get_user_consent_generation(101)
            arr_holder: dict[str, np.ndarray] = {}

            async def _fail_stt(arr: np.ndarray, **_kw):
                arr_holder["arr"] = arr
                raise exc

            pcm = bytearray(_make_stereo_tone_frame(440.0, 0.3, samples=4800))
            with patch("translator.manager.get_user_settings", new_callable=AsyncMock, return_value={"target_lang": "es", "save_history": 0}), patch(
                "translator.manager.stt.transcribe", side_effect=_fail_stt
            ):
                if isinstance(exc, asyncio.CancelledError):
                    with self.assertRaises(asyncio.CancelledError):
                        await sess._on_speech(101, pcm, consent_gen=gen)
                else:
                    await sess._on_speech(101, pcm, consent_gen=gen)

            self.assertEqual(pcm, bytearray(len(pcm)))
            self.assertTrue(np.all(arr_holder["arr"] == 0.0))
            mem = sess.get_memory_stats(101)
            self.assertEqual(mem["sink_active_bytes"], 0)
            self.assertEqual(mem["sink_pending_bytes"], 0)
            self.assertEqual(mem["pending_callback_bytes"], 0)
            self.assertEqual(mem["pending_queue_bytes"], 0)
            self.assertEqual(mem["inflight_bytes"], 0)
            self.assertEqual(mem["total_bytes"], 0)
            sink.cleanup()
            await vsm.aclose()

    async def test_p19_multiuser_and_multiguild_dispatch_isolation(self):
        loop = asyncio.get_running_loop()
        seen: list[tuple[str, int]] = []

        async def _cb_g1(uid: int, _pcm: bytearray, *, consent_gen: int):
            seen.append(("g1", uid))

        async def _cb_g2(uid: int, _pcm: bytearray, *, consent_gen: int):
            seen.append(("g2", uid))

        s1 = TranslatorAudioSink(on_speech=_cb_g1, active_users={101, 202}, loop=loop, pass_generation=True, max_dispatch_utterances=2)
        s2 = TranslatorAudioSink(on_speech=_cb_g2, active_users={101}, loop=loop, pass_generation=True, max_dispatch_utterances=2)
        s1.sync_user_generation(101, 1)
        s1.sync_user_generation(202, 1)
        s2.sync_user_generation(101, 1)

        cbs: list[tuple] = []
        with patch.object(loop, "call_soon_threadsafe", side_effect=lambda fn, *args: cbs.append((fn, args))):
            t = 0.0
            for _ in range(6):  # sobrecarga SOLO para usuario 101 en Guild 1
                t = self._emit_600ms(s1, 101, start_ts=t)
            self._emit_600ms(s1, 202, start_ts=0.0)
            self._emit_600ms(s2, 101, start_ts=0.0)

        # Revocar 101 en Guild 1 NO afecta a 202 en Guild 1 ni a 101 en Guild 2
        s1.remove_user(101)
        self.assertEqual(s1.get_pending_callback_bytes(101), 0)
        self.assertGreater(s1.get_pending_callback_bytes(202), 0)
        self.assertGreater(s2.get_pending_callback_bytes(101), 0)

        for fn, args in cbs:
            fn(*args)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(sorted(seen), [("g1", 202), ("g2", 101)])
        self.assertEqual(s1.get_pending_callback_bytes(), 0)
        self.assertEqual(s2.get_pending_callback_bytes(), 0)
        s1.cleanup()
        s2.cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
