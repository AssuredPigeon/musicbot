"""Deterministic offline regression suite for opt-in voice diagnostic telemetry
and independent structural `help` diagnostics (T-DIAG-01..T-DIAG-18).

Zero Discord connections, zero external network, zero human audio, zero skipped tests.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import struct
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np

import tests.test_block_0a_regression as gate0a_mod  # noqa: F401 - installs test stubs and env before config
import config
from modules.intent_processor import IntentProcessor
from modules.voice_processor import _VOICE_COMMANDS_PROMPT, process_audio_array
from modules.voice_receiver import DiscordAudioSink, VoiceReceiver
from utils.audio_segmentation import (
    AudioSegmenter,
    VOICE_COMMANDS_ENDPOINTING_CONFIG,
)
from utils.help_diagnostics import build_help_diagnostic_summary, emit_help_diagnostic
from utils.stt_backends import STTBackend, STTBackendRequest, STTBackendResponse
from utils.stt_queue import STTQueueManager
from utils.transcript_guard import SegmentMetadata
from utils.voice_session_manager import VoiceSessionManager
from utils.voice_telemetry import (
    SinkMetricsSnapshot,
    TransportMetricsSnapshot,
    compute_sink_delta,
    compute_transport_delta,
    emit_session_telemetry,
    emit_utterance_telemetry,
    flush_voice_telemetry,
    telemetry_logger,
)
from utils.voice_transport_gate import (
    BarrierSocketReader,
    BarrierState,
    ConsentTransportGate,
)


FRAME_BYTES = 48_000 * 2 * 2 // 50  # 20 ms stereo int16 @ 48 kHz = 3,840 bytes


def _make_pcm_frame(amplitude: int = 0) -> bytes:
    if amplitude == 0:
        return b"\x00" * FRAME_BYTES
    sample = struct.pack("<hh", amplitude, amplitude)
    return sample * (FRAME_BYTES // 4)


def _make_rtp(seq16: int, ssrc: int, payload: bytes = b"\xaa\xbb\xcc\xdd") -> bytes:
    ts = (seq16 * 960) & 0xFFFFFFFF
    return struct.pack("!BBHII", 0x80, 120, seq16 & 0xFFFF, ts, ssrc & 0xFFFFFFFF) + payload


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self) -> list[str]:
        return [r.getMessage() for r in self.records]

    def parsed_events(self, event_name: str | None = None) -> list[dict]:
        out: list[dict] = []
        for msg in self.messages():
            idx = msg.find("{")
            if idx < 0:
                continue
            try:
                obj = json.loads(msg[idx:])
            except Exception:
                continue
            if event_name is None or obj.get("event") == event_name:
                out.append(obj)
        return out


class _DummyUser:
    def __init__(self, user_id: int) -> None:
        self.id = user_id


class _DummyPCMData:
    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm


class _FakeDecoder:
    def __init__(self) -> None:
        self.reset_calls = 0
        self._buffer: list = []
        self._decoder = object()
        self._last_seq = -1
        self._last_ts = -1
        self._dave_ok: set = set()
        self._dave_bad: set = set()
        self._cached_id = None

    def reset(self) -> None:
        self.reset_calls += 1

    def set_user_id(self, uid: int | None) -> None:
        self._cached_id = uid


class _FakeRouter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.decoders: dict[int, _FakeDecoder] = {}


class _FakeReader:
    """Minimal synchronous BarrierSocketReader double for deterministic gate tests."""

    def __init__(self) -> None:
        self._cb = None
        self._gen = 1

    def register(self, cb) -> None:
        self._cb = cb

    def unregister(self, cb=None) -> None:
        self._cb = None

    def fail_all_pending(self, state, error_type=None) -> None:
        return None

    class _CommitCtx:
        def __enter__(self):
            return True, None

        def __exit__(self, exc_type, exc, tb):
            return False

    def acquire_for_commit(self, expected_reader_gen: int):
        return self._CommitCtx()

    def submit_barrier(
        self,
        *,
        kind,
        user_id,
        expected_control_gen,
        expected_transport_id,
        expected_session_token,
        apply_fn,
        timeout=1.0,
        on_timeout_compensate=None,
    ):
        from utils.voice_transport_gate import BarrierRequest

        req = BarrierRequest(
            req_id=1,
            kind=kind,
            user_id=user_id,
            expected_control_gen=expected_control_gen,
            expected_transport_id=expected_transport_id,
            expected_session_token=expected_session_token,
            apply_fn=apply_fn,
            expected_reader_gen=self._gen,
        )
        req.try_begin_committing()
        state = apply_fn(req, 0)
        return state, req

    async def submit_barrier_async(self, **kwargs):
        return self.submit_barrier(**kwargs)


class _FakeVoiceClient:
    def __init__(self, guild_id: int, gate: ConsentTransportGate) -> None:
        self.guild = types.SimpleNamespace(id=guild_id)
        self.channel = types.SimpleNamespace(id=guild_id * 10 + 1)
        self._listening = False
        self._sink = None
        self._connection = types.SimpleNamespace(
            _transport_gate=gate,
            _socket_reader=gate._reader,
            dave_protocol_version=1,
            dave_session=types.SimpleNamespace(ready=True, epoch=1),
            can_encrypt=True,
        )

    def is_connected(self) -> bool:
        return True

    def is_listening(self) -> bool:
        return self._listening

    def listen(self, sink) -> None:
        self._sink = sink
        self._listening = True

    def stop_listening(self) -> None:
        self._listening = False
        self._sink = None


class _FakeSTTBackend(STTBackend):
    def __init__(
        self,
        responses: list[STTBackendResponse],
    ) -> None:
        self._responses = list(responses)
        self._idx = 0
        self._loaded = False

    @property
    def name(self) -> str:
        return "fake_diag_backend"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> float:
        self._loaded = True
        return 0.01

    def transcribe(self, request: STTBackendRequest) -> STTBackendResponse:
        self.load()
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp

    def unload(self) -> None:
        self._loaded = False


def _feed_utterance_pcm(
    sink: DiscordAudioSink,
    user_id: int,
    *,
    start_ts: float,
    pre_roll_silent: int = 0,
    voiced_frames: int = 16,
    trailing_silent: int = 36,
    amplitude: int = 4000,
) -> float:
    ts = start_ts
    user = _DummyUser(user_id)
    for _ in range(pre_roll_silent):
        sink.write(user, _DummyPCMData(_make_pcm_frame(0)), now_ts=ts)
        ts += 0.02
    for _ in range(voiced_frames):
        sink.write(user, _DummyPCMData(_make_pcm_frame(amplitude)), now_ts=ts)
        ts += 0.02
    for _ in range(trailing_silent):
        sink.write(user, _DummyPCMData(_make_pcm_frame(0)), now_ts=ts)
        ts += 0.02
    return ts


class TestVoiceDiagnosticTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self._handler = _ListHandler()
        telemetry_logger.addHandler(self._handler)
        self._prev_level = telemetry_logger.level
        self._prev_prop = telemetry_logger.propagate
        telemetry_logger.setLevel(logging.INFO)
        telemetry_logger.propagate = False

    def tearDown(self) -> None:
        telemetry_logger.removeHandler(self._handler)
        telemetry_logger.setLevel(self._prev_level)
        telemetry_logger.propagate = self._prev_prop

    def _make_gate_and_vsm(self, guild_id: int = 100, *, diagnostics_enabled: bool = True):
        reader = _FakeReader()
        router = _FakeRouter()
        ssrc_map: dict[int, int] = {}
        gate = ConsentTransportGate(
            reader,
            ssrc_to_id=ssrc_map,
            router_getter=lambda: router,
            diagnostics_enabled=diagnostics_enabled,
        )
        vsm = VoiceSessionManager()
        vc = _FakeVoiceClient(guild_id, gate)
        vsm.voice_clients[guild_id] = vc
        return reader, router, ssrc_map, gate, vsm, vc

    def test_t_diag_01_disabled_by_default(self) -> None:
        self.assertFalse(config.VOICE_TELEMETRY_ENABLED)
        self.assertFalse(config.VOICE_HELP_DIAGNOSTICS_ENABLED)

        _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=False)
        vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=False)
        asyncio.run(self._run_basic_capture(vr, gate, ssrc_map, user_id=42, ssrc=1111))

        self.assertEqual(len(self._handler.records), 0)
        self.assertEqual(len(gate._user_diag), 0)
        self.assertIsNone(vr.pop_last_utterance_telemetry(42))

    async def _run_basic_capture(
        self,
        vr: VoiceReceiver,
        gate: ConsentTransportGate,
        ssrc_map: dict[int, int],
        *,
        user_id: int,
        ssrc: int,
        start_ts: float = 10.0,
        pre_roll_silent: int = 0,
        voiced_frames: int = 16,
    ):
        await vr.setup_receiver()
        ok = await vr.authorize_user_async(user_id)
        self.assertTrue(ok)
        ssrc_map[ssrc] = user_id
        for seq in range(1, 6):
            gate._on_socket_datagram(_make_rtp(seq, ssrc))
        _feed_utterance_pcm(
            vr._sink,
            user_id,
            start_ts=start_ts,
            pre_roll_silent=pre_roll_silent,
            voiced_frames=voiced_frames,
        )
        arr = await vr.capture_utterance_audio(user_id, max_wait_s=1.0)
        self.assertIsNotNone(arr)
        return arr

    def test_t_diag_02_enabled_end_to_end_pipeline(self) -> None:
        async def _run() -> None:
            _r, router, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            router.decoders[1111] = _FakeDecoder()
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            arr = await self._run_basic_capture(vr, gate, ssrc_map, user_id=42, ssrc=1111, pre_roll_silent=2)
            ctx = vr.pop_last_utterance_telemetry(42)
            self.assertIsNotNone(ctx)
            self.assertEqual(ctx.utterance_idx, 1)
            self.assertEqual(ctx.transport_delta["gate_user_fwd_pkts"], 5)
            self.assertGreater(ctx.sink_delta["sink_pcm_callbacks"], 0)
            self.assertGreater(ctx.stt_input_samples, 0)
            self.assertGreater(ctx.stt_input_duration_ms, 0.0)
            self.assertIsNotNone(ctx.segmentation)
            self.assertEqual(ctx.segmentation.pre_roll_frames_used, 2)

            backend = _FakeSTTBackend([
                STTBackendResponse(
                    text="Pausa la música.",
                    language="es",
                    confidence=0.9,
                    avg_logprob=-0.25,
                    segments_count=1,
                    inference_s=0.04,
                    backend_name="fake_diag_backend",
                    segment_metadata=(SegmentMetadata(text_len=16, compression_ratio=1.1, no_speech_prob=0.05, avg_logprob=-0.25),),
                )
            ])
            mgr = STTQueueManager(backend=backend)
            with patch("modules.voice_processor.stt_queue_manager", mgr), patch.object(
                config, "WHISPER_USE_API", False
            ):
                res = await process_audio_array(arr, 42, telemetry_ctx=ctx)
            await mgr.shutdown()
            self.assertIsNotNone(res)
            self.assertEqual(res["intent"], "pause")

            vr.revoke_user(42)
            await vr.cleanup()
            self.assertTrue(flush_voice_telemetry(timeout=2.0))

            utt_events = self._handler.parsed_events("voice_utterance_telemetry")
            sess_events = self._handler.parsed_events("voice_session_telemetry")
            self.assertEqual(len(utt_events), 1)
            self.assertEqual(len(sess_events), 1)
            ev = utt_events[0]
            self.assertTrue(ev["is_first_utterance"])
            self.assertEqual(ev["intent"], "pause")
            self.assertEqual(ev["stt_status"], "ok")
            self.assertTrue(ev["transport"]["baseline_valid"])
            self.assertEqual(ev["transport"]["delta_status"], "ok")
            self.assertTrue(ev["sink"]["baseline_valid"])
            self.assertEqual(ev["sink"]["delta_status"], "ok")
            self.assertEqual(ev["measurement_window"]["snapshot_point"], "pre_dsp_post_extract")
            self.assertIsNotNone(ev["stt_queue_wait_ms"])
            self.assertIsNotNone(ev["stt_inference_ms"])
            self.assertIsNotNone(ev["stt_model_load_ms"])
            self.assertIsNotNone(ev["transport"]["first_auth_pkt_rel_ms"])
            self.assertIsNotNone(ev["sink"]["first_pcm_rel_ms"])
            self.assertIsNotNone(sess_events[0]["user_segmenter_totals"])
            self.assertIsNone(sess_events[0]["global_segmenter_totals"])

        asyncio.run(_run())

    def test_t_diag_03_two_consecutive_sessions_non_destructive(self) -> None:
        async def _run() -> None:
            _r, router, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            router.decoders[2001] = _FakeDecoder()
            gate.add_socket_listener(lambda _d: None)

            # Session 1
            vr1 = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await self._run_basic_capture(vr1, gate, ssrc_map, user_id=7, ssrc=2001, start_ts=1.0)
            ctx1 = vr1.pop_last_utterance_telemetry(7)
            self.assertEqual(ctx1.utterance_idx, 1)
            self.assertEqual(ctx1.transport_delta["gate_user_fwd_pkts"], 5)
            await vr1.cleanup()
            fwd_after_s1 = gate.forwarded_packets
            self.assertEqual(fwd_after_s1, 5)

            # Session 2: cumulative counters must NOT be reset destructively
            vr2 = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr2.setup_receiver()
            self.assertTrue(await vr2.authorize_user_async(7))
            for seq in range(6, 9):
                gate._on_socket_datagram(_make_rtp(seq, 2001))
            _feed_utterance_pcm(vr2._sink, 7, start_ts=5.0, voiced_frames=16)
            arr2 = await vr2.capture_utterance_audio(7, max_wait_s=1.0)
            self.assertIsNotNone(arr2)
            ctx2 = vr2.pop_last_utterance_telemetry(7)
            self.assertEqual(ctx2.utterance_idx, 1)
            self.assertEqual(ctx2.transport_delta["gate_user_fwd_pkts"], 3)
            self.assertEqual(gate.forwarded_packets, 8)
            await vr2.cleanup()

        asyncio.run(_run())

    def test_t_diag_04_first_vs_subsequent_utterance_deltas(self) -> None:
        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            self.assertTrue(await vr.authorize_user_async(9))
            ssrc_map[3001] = 9

            for seq in range(1, 5):
                gate._on_socket_datagram(_make_rtp(seq, 3001))
            t = _feed_utterance_pcm(vr._sink, 9, start_ts=1.0, voiced_frames=15)
            a1 = await vr.capture_utterance_audio(9, max_wait_s=1.0)
            self.assertIsNotNone(a1)
            c1 = vr.pop_last_utterance_telemetry(9)

            for seq in range(5, 11):
                gate._on_socket_datagram(_make_rtp(seq, 3001))
            _feed_utterance_pcm(vr._sink, 9, start_ts=t + 0.5, voiced_frames=18)
            a2 = await vr.capture_utterance_audio(9, max_wait_s=1.0)
            self.assertIsNotNone(a2)
            c2 = vr.pop_last_utterance_telemetry(9)

            self.assertEqual(c1.utterance_idx, 1)
            self.assertEqual(c1.transport_delta["gate_user_fwd_pkts"], 4)
            self.assertEqual(c2.utterance_idx, 2)
            self.assertEqual(c2.transport_delta["gate_user_fwd_pkts"], 6)
            self.assertEqual(
                c1.transport_delta["first_auth_pkt_rel_ms"],
                c2.transport_delta["first_auth_pkt_rel_ms"],
            )
            await vr.cleanup()

        asyncio.run(_run())

    def test_t_diag_05_concurrent_users_isolated_attribution(self) -> None:
        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            self.assertTrue(await vr.authorize_user_async(101))
            self.assertTrue(await vr.authorize_user_async(202))
            ssrc_map[501] = 101
            ssrc_map[502] = 202

            for seq in range(1, 4):
                gate._on_socket_datagram(_make_rtp(seq, 501))
            for seq in range(1, 8):
                gate._on_socket_datagram(_make_rtp(seq, 502))

            # Trigger a noise spike ONLY on User B before User A emits -> must not bleed into User A
            vr._sink.write(_DummyUser(202), _DummyPCMData(_make_pcm_frame(3000)), now_ts=1.90)
            vr._sink.write(_DummyUser(202), _DummyPCMData(_make_pcm_frame(0)), now_ts=1.92)

            _feed_utterance_pcm(vr._sink, 101, start_ts=2.0, voiced_frames=16)
            _feed_utterance_pcm(vr._sink, 202, start_ts=2.0, voiced_frames=16)
            await vr.capture_utterance_audio(101, max_wait_s=1.0)
            c_a = vr.pop_last_utterance_telemetry(101)
            await vr.capture_utterance_audio(202, max_wait_s=1.0)
            c_b = vr.pop_last_utterance_telemetry(202)

            self.assertEqual(c_a.transport_delta["gate_user_fwd_pkts"], 3)
            self.assertEqual(c_a.transport_delta["gate_other_auth_fwd_pkts"], 7)
            self.assertEqual(c_b.transport_delta["gate_user_fwd_pkts"], 7)
            self.assertEqual(c_b.transport_delta["gate_other_auth_fwd_pkts"], 3)
            self.assertEqual(c_a.segmentation.noise_spikes_rejected_delta, 0)
            self.assertEqual(c_b.segmentation.noise_spikes_rejected_delta, 1)
            self.assertNotEqual(c_a.participant_slot, c_b.participant_slot)
            await vr.cleanup()

        asyncio.run(_run())

    def test_t_diag_06_multi_guild_isolation(self) -> None:
        async def _run() -> None:
            _r1, _rt1, sm1, g1, vsm1, vc1 = self._make_gate_and_vsm(guild_id=10, diagnostics_enabled=True)
            _r2, _rt2, sm2, g2, vsm2, vc2 = self._make_gate_and_vsm(guild_id=20, diagnostics_enabled=True)
            g1.add_socket_listener(lambda _d: None)
            g2.add_socket_listener(lambda _d: None)
            vr1 = VoiceReceiver(voice_client=vc1, guild_id=10, session_manager=vsm1, diagnostics_enabled=True)
            vr2 = VoiceReceiver(voice_client=vc2, guild_id=20, session_manager=vsm2, diagnostics_enabled=True)

            await self._run_basic_capture(vr1, g1, sm1, user_id=1, ssrc=1010)
            c1 = vr1.pop_last_utterance_telemetry(1)
            await vr2.setup_receiver()
            self.assertTrue(await vr2.authorize_user_async(1))
            sm2[2020] = 1
            for seq in range(1, 3):
                g2._on_socket_datagram(_make_rtp(seq, 2020))
            _feed_utterance_pcm(vr2._sink, 1, start_ts=3.0, voiced_frames=16)
            await vr2.capture_utterance_audio(1, max_wait_s=1.0)
            c2 = vr2.pop_last_utterance_telemetry(1)

            self.assertEqual(c1.transport_delta["gate_user_fwd_pkts"], 5)
            self.assertEqual(c2.transport_delta["gate_user_fwd_pkts"], 2)
            await vr1.cleanup()
            await vr2.cleanup()

        asyncio.run(_run())

    def test_t_diag_07_revocation_cleans_state_and_emits_session_summary(self) -> None:
        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            self.assertTrue(await vr.authorize_user_async(55))
            ssrc_map[777] = 55
            for seq in range(1, 4):
                gate._on_socket_datagram(_make_rtp(seq, 777))
            vr.revoke_user(55)

            self.assertNotIn(55, gate._user_diag)
            self.assertNotIn(55, vr._sink._user_sink_diag)
            self.assertNotIn(55, vr._user_telemetry_sessions)
            self.assertIsNone(vr.pop_last_utterance_telemetry(55))
            self.assertTrue(flush_voice_telemetry(timeout=2.0))
            sess_events = self._handler.parsed_events("voice_session_telemetry")
            self.assertEqual(len(sess_events), 1)
            self.assertEqual(sess_events[0]["close_reason"], "revoked")
            self.assertTrue(sess_events[0]["transport"]["baseline_valid"])
            self.assertEqual(sess_events[0]["transport"]["gate_user_fwd_pkts"], 3)
            await vr.cleanup()

        asyncio.run(_run())

    def test_t_diag_08_late_callbacks_counted_as_defensive_drops(self) -> None:
        sink = DiscordAudioSink(
            allowed_users={1},
            endpointing_config=VOICE_COMMANDS_ENDPOINTING_CONFIG,
            diagnostics_enabled=True,
        )
        sink.revoke_user(1)
        sink.write(_DummyUser(1), _DummyPCMData(_make_pcm_frame(500)), now_ts=1.0)
        snap = sink.snapshot_diagnostics(1)
        self.assertEqual(snap.dropped_unauthorized, 1)
        sink.cleanup()
        sink.write(_DummyUser(1), _DummyPCMData(_make_pcm_frame(500)), now_ts=2.0)
        snap2 = sink.snapshot_diagnostics(1)
        self.assertEqual(snap2.dropped_cleaned_up, 1)
        self.assertEqual(len(sink._user_sink_diag), 0)

    def test_t_diag_09_pending_reset_failure_post_reset_drop(self) -> None:
        reader = _FakeReader()
        ssrc_map: dict[int, int] = {}
        # router_getter returns None -> _flush_dirty_reset returns False
        gate = ConsentTransportGate(
            reader,
            ssrc_to_id=ssrc_map,
            router_getter=lambda: None,
            diagnostics_enabled=True,
        )
        gate.begin_session_sync(1)
        gate.add_socket_listener(lambda _d: None)
        state, _gen, _ = gate.authorize_user(77)
        self.assertIs(state, BarrierState.COMMITTED)
        ssrc_map[888] = 77
        with gate._lock:
            gate._mark_dirty_locked(888, 77)
        prev = gate.snapshot_metrics(77)
        gate._on_socket_datagram(_make_rtp(1, 888))
        curr = gate.snapshot_metrics(77)
        delta = compute_transport_delta(prev, curr)
        self.assertEqual(delta["gate_reset_attempts"], 1)
        self.assertEqual(delta["gate_reset_completed"], 0)
        self.assertEqual(delta["gate_user_post_reset_drops"], 1)
        self.assertEqual(delta["gate_global_post_reset_drops"], 1)
        self.assertEqual(delta["gate_user_fwd_pkts"], 0)

    def test_t_diag_10_dtx_gap_inferred_and_onset_discarded(self) -> None:
        seg = AudioSegmenter(VOICE_COMMANDS_ENDPOINTING_CONFIG, diagnostics_enabled=True)
        # 2 voiced frames then a DTX gap (> 60 ms) discards incomplete onset
        seg.push_pcm(1, _make_pcm_frame(4000), now_ts=1.00)
        seg.push_pcm(1, _make_pcm_frame(4000), now_ts=1.02)
        # Jump by 200 ms -> inferred DTX gap
        ts = 1.22
        for _ in range(15):
            seg.push_pcm(1, _make_pcm_frame(4000), now_ts=ts)
            ts += 0.02
        emitted = seg.poll_timeouts(now_ts=ts + 1.0)
        self.assertEqual(len(emitted), 1)
        d = emitted[0].diagnostics
        self.assertIsNotNone(d)
        self.assertEqual(d.close_reason, "dtx_silence_timeout")
        self.assertEqual(d.temporal_gap_count, 1)
        self.assertEqual(d.dtx_inferred_gap_count, 1)
        self.assertFalse(d.dtx_observed_available)
        self.assertEqual(d.onset_discarded_dtx_frames, 2)
        self.assertGreaterEqual(d.max_temporal_gap_ms, 199.0)

    def test_t_diag_11_empty_vs_populated_preroll(self) -> None:
        seg = AudioSegmenter(VOICE_COMMANDS_ENDPOINTING_CONFIG, diagnostics_enabled=True)
        ts = 1.0
        for _ in range(16):
            seg.push_pcm(1, _make_pcm_frame(4000), now_ts=ts)
            ts += 0.02
        for _ in range(36):
            seg.push_pcm(1, _make_pcm_frame(0), now_ts=ts)
            ts += 0.02
        u1 = seg.pop_utterance(1)
        self.assertIsNotNone(u1)
        self.assertEqual(u1.diagnostics.pre_roll_frames_used, 0)
        self.assertEqual(u1.diagnostics.pre_roll_bytes_used, 0)

        # Second utterance preceded by 4 silent frames -> populated pre-roll
        ts += 0.1
        for _ in range(4):
            seg.push_pcm(1, _make_pcm_frame(0), now_ts=ts)
            ts += 0.02
        for _ in range(16):
            seg.push_pcm(1, _make_pcm_frame(4000), now_ts=ts)
            ts += 0.02
        for _ in range(36):
            seg.push_pcm(1, _make_pcm_frame(0), now_ts=ts)
            ts += 0.02
        u2 = seg.pop_utterance(1)
        self.assertIsNotNone(u2)
        self.assertGreater(u2.diagnostics.pre_roll_frames_used, 0)
        self.assertGreater(u2.diagnostics.pre_roll_bytes_used, 0)

    def test_t_diag_12_onset_preserved_and_noise_spike_moved_to_preroll(self) -> None:
        seg = AudioSegmenter(VOICE_COMMANDS_ENDPOINTING_CONFIG, diagnostics_enabled=True)
        ts = 1.0
        # 2 voiced frames followed by 1 silent frame -> moved to pre_roll (NOT discarded)
        seg.push_pcm(1, _make_pcm_frame(3000), now_ts=ts); ts += 0.02
        seg.push_pcm(1, _make_pcm_frame(3000), now_ts=ts); ts += 0.02
        seg.push_pcm(1, _make_pcm_frame(0), now_ts=ts); ts += 0.02
        # Confirm speech with 15 voiced frames (onset_min_frames=3 preserved in onset_buf)
        for _ in range(15):
            seg.push_pcm(1, _make_pcm_frame(4000), now_ts=ts); ts += 0.02
        for _ in range(36):
            seg.push_pcm(1, _make_pcm_frame(0), now_ts=ts); ts += 0.02

        u = seg.pop_utterance(1)
        self.assertIsNotNone(u)
        d = u.diagnostics
        self.assertEqual(d.onset_confirmed_frames, 3)
        self.assertEqual(d.onset_moved_to_preroll_frames, 2)
        self.assertEqual(d.onset_discarded_dtx_frames, 0)
        self.assertEqual(d.noise_spikes_rejected_delta, 1)
        self.assertEqual(d.pre_roll_frames_used, 3)
        # All 3 pre-roll frames + 15 voiced frames preserved = 18 * FRAME_BYTES
        self.assertEqual(len(u.pcm_data), 18 * FRAME_BYTES)

    def test_t_diag_13_cumulative_attribution_separation(self) -> None:
        reader = _FakeReader()
        ssrc_map: dict[int, int] = {9002: 20}  # unauthorized known user 20
        gate = ConsentTransportGate(reader, ssrc_to_id=ssrc_map, diagnostics_enabled=True)
        gate.begin_session_sync(1)
        gate.add_socket_listener(lambda _d: None)
        gate.authorize_user(10)
        ssrc_map[9001] = 10

        prev = gate.snapshot_metrics(10)
        gate._on_socket_datagram(_make_rtp(10, 9999))  # unknown SSRC
        gate._on_socket_datagram(_make_rtp(11, 9002))  # unauthorized known user
        gate._on_socket_datagram(_make_rtp(10, 9001))  # valid authorized user 10
        gate._on_socket_datagram(_make_rtp(10, 9001))  # duplicate policy drop for user 10
        curr = gate.snapshot_metrics(10)

        delta = compute_transport_delta(prev, curr)
        self.assertEqual(delta["gate_unattr_unknown_ssrc_drops"], 1)
        self.assertEqual(delta["gate_global_unauth_drops"], 1)
        self.assertEqual(delta["gate_user_fwd_pkts"], 1)
        self.assertEqual(delta["gate_user_policy_drops"].get("reject_duplicate"), 1)
        self.assertEqual(delta["gate_global_policy_drops"].get("reject_duplicate"), 1)

    def test_t_diag_14_sink_defensive_drops_and_rtp_pcm_diff(self) -> None:
        sink = DiscordAudioSink(
            allowed_users={5},
            endpointing_config=VOICE_COMMANDS_ENDPOINTING_CONFIG,
            diagnostics_enabled=True,
        )
        prev = sink.snapshot_diagnostics(5)
        sink.write(None, _DummyPCMData(_make_pcm_frame(100)), now_ts=1.0)
        sink.write(_DummyUser(5), _DummyPCMData(b""), now_ts=1.02)
        sink.write(_DummyUser(99), _DummyPCMData(_make_pcm_frame(100)), now_ts=1.04)
        sink.write(_DummyUser(5), _DummyPCMData(_make_pcm_frame(100)), now_ts=1.06)
        curr = sink.snapshot_diagnostics(5)
        sdelta = compute_sink_delta(prev, curr, gate_user_fwd_pkts=4)
        self.assertEqual(sdelta["sink_defensive_drops"]["no_user"], 1)
        self.assertEqual(sdelta["sink_defensive_drops"]["empty_pcm"], 1)
        self.assertEqual(sdelta["sink_defensive_drops"]["unauthorized"], 1)
        self.assertEqual(sdelta["sink_pcm_callbacks"], 1)
        self.assertEqual(sdelta["rtp_to_pcm_cb_diff"], 3)

    def test_t_diag_15_help_diagnostics_off_and_on(self) -> None:
        ip = IntentProcessor()
        cases = [
            ("Ayuda.", "help", "matched_help", True, "0"),
            ("No pauses la música.", "unknown", "negation_guard", False, "3_plus"),
            ("Pausa la música, olvídalo.", "unknown", "trailing_cancel_guard", False, "3_plus"),
            ("Volumen 150.", "unknown", "volume_invalid_level", False, "3_plus"),
            ("Ayúdame.", "unknown", "no_pattern_match", True, "1_2"),
            ('Reproduce "Olvídalo".', "play_song", "matched_quoted_play_song", False, "3_plus"),
        ]
        for text, exp_intent, exp_stage, exp_help_stem, exp_dist in cases:
            res, stage = ip.classify_with_diagnostics(text)
            self.assertEqual(res["intent"], exp_intent)
            self.assertEqual(stage, exp_stage)
            summary = build_help_diagnostic_summary(
                text=text,
                intent=res["intent"],
                parser_stage=stage,
                prompt_text=_VOICE_COMMANDS_PROMPT,
                avg_logprob=-0.4,
                no_speech_prob=0.1,
                compression_ratio=1.2,
            )
            self.assertEqual(summary["has_help_stem"], exp_help_stem)
            self.assertEqual(summary["help_edit_dist_bucket"], exp_dist)
            self.assertIn(summary["prompt_overlap_bucket"], ("none", "low", "medium", "high"))
            self.assertEqual(summary["avg_logprob"], -0.4)

        # Disabled by default -> no emission via voice_processor
        async def _run_off_on() -> None:
            backend = _FakeSTTBackend([
                STTBackendResponse(
                    text="Ayuda.",
                    language="es",
                    confidence=0.8,
                    avg_logprob=-0.3,
                    segments_count=1,
                    inference_s=0.01,
                    backend_name="fake_diag_backend",
                    segment_metadata=(SegmentMetadata(text_len=6, compression_ratio=1.0, no_speech_prob=0.02, avg_logprob=-0.3),),
                )
            ])
            mgr = STTQueueManager(backend=backend)
            audio = np.ones(8000, dtype=np.float32) * 0.1
            with patch("modules.voice_processor.stt_queue_manager", mgr), patch.object(
                config, "WHISPER_USE_API", False
            ), patch.object(config, "VOICE_HELP_DIAGNOSTICS_ENABLED", False):
                await process_audio_array(audio.copy(), 42)
            self.assertEqual(len(self._handler.parsed_events("voice_help_diagnostic")), 0)

            with patch("modules.voice_processor.stt_queue_manager", mgr), patch.object(
                config, "WHISPER_USE_API", False
            ), patch.object(config, "VOICE_HELP_DIAGNOSTICS_ENABLED", True):
                await process_audio_array(audio.copy(), 42)
            await mgr.shutdown()
            evs = self._handler.parsed_events("voice_help_diagnostic")
            self.assertEqual(len(evs), 1)
            self.assertEqual(evs[0]["parser_stage"], "matched_help")
            self.assertTrue(evs[0]["has_help_stem"])

        asyncio.run(_run_off_on())

    def test_t_diag_16_privacy_canary_sentinels(self) -> None:
        canary_phrase = "CENTINELA_SECRETO_UNICO_9911"
        canary_frag = "SECRETO_UNICO_9911"
        canary_url_secret = "CANARY_TOKEN_XYZ789"
        canary_host = "canary-private.invalid"
        user_id = 987654321012345678
        ssrc = 42424242
        full_text = f"Ayuda {canary_phrase} https://usr:{canary_url_secret}@{canary_host}/abc"
        text_hash_16 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]

        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            # 160 frames = 3.2 s (~29 chars/s < 45) so P1.22 passes with STTStatus.OK
            arr = await self._run_basic_capture(vr, gate, ssrc_map, user_id=user_id, ssrc=ssrc, voiced_frames=160)
            ctx = vr.pop_last_utterance_telemetry(user_id)

            backend = _FakeSTTBackend([
                STTBackendResponse(
                    text=full_text,
                    language="es",
                    confidence=0.8,
                    avg_logprob=-0.5,
                    segments_count=1,
                    inference_s=0.02,
                    backend_name="fake_diag_backend",
                    segment_metadata=(SegmentMetadata(text_len=len(full_text), compression_ratio=1.1, no_speech_prob=0.1, avg_logprob=-0.5),),
                )
            ])
            mgr = STTQueueManager(backend=backend)
            with patch("modules.voice_processor.stt_queue_manager", mgr), patch.object(
                config, "WHISPER_USE_API", False
            ), patch.object(config, "VOICE_HELP_DIAGNOSTICS_ENABLED", True):
                await process_audio_array(arr, user_id, telemetry_ctx=ctx)
            await mgr.shutdown()
            vr.revoke_user(user_id)
            await vr.cleanup()

        asyncio.run(_run())
        self.assertTrue(flush_voice_telemetry(timeout=2.0))
        help_events = self._handler.parsed_events("voice_help_diagnostic")
        self.assertEqual(len(help_events), 1)
        self.assertEqual(help_events[0]["stt_status"], "ok")
        self.assertEqual(help_events[0]["char_len"], len(full_text))
        self.assertGreaterEqual(len(self._handler.messages()), 3)
        joined = "\n".join(self._handler.messages())
        for forbidden in (
            canary_phrase,
            canary_frag,
            canary_url_secret,
            canary_host,
            str(user_id),
            str(ssrc),
            text_hash_16,
        ):
            self.assertNotIn(forbidden, joined)

    def test_t_diag_17_zero_functional_change_and_fault_isolation(self) -> None:
        # 1) AudioSegmenter bit-for-bit identical PCM OFF vs ON
        seg_off = AudioSegmenter(VOICE_COMMANDS_ENDPOINTING_CONFIG, diagnostics_enabled=False)
        seg_on = AudioSegmenter(VOICE_COMMANDS_ENDPOINTING_CONFIG, diagnostics_enabled=True)
        ts = 1.0
        for amp in [0, 0, 2000, 0, 4000, 4000, 4000, 4000, 4000, 4000, 4000, 4000, 4000, 4000, 4000, 4000, 4000, 4000] + [0] * 36:
            f = _make_pcm_frame(amp)
            seg_off.push_pcm(1, f, now_ts=ts)
            seg_on.push_pcm(1, f, now_ts=ts)
            ts += 0.02
        u_off = seg_off.pop_utterance(1)
        u_on = seg_on.pop_utterance(1)
        self.assertEqual(bytes(u_off.pcm_data), bytes(u_on.pcm_data))
        self.assertEqual(u_off.close_reason, u_on.close_reason)
        self.assertIsNone(u_off.diagnostics)
        self.assertIsNotNone(u_on.diagnostics)

        # 2) IntentProcessor identical results between process_text() and classify_with_diagnostics()
        ip = IntentProcessor()
        for phrase in ("Pausa la música", "Volumen 50", "No pauses", "Ayuda", "Reproduce Despacito"):
            r1 = asyncio.run(ip.process_text(phrase))
            r2, _st = ip.classify_with_diagnostics(phrase)
            self.assertEqual(r1, r2)

        # 3) Injected telemetry logger error never alters pipeline output
        with patch.object(telemetry_logger, "info", side_effect=RuntimeError("boom")):
            res = emit_help_diagnostic(
                text="Ayuda",
                intent="help",
                parser_stage="matched_help",
                prompt_text=_VOICE_COMMANDS_PROMPT,
            )
            self.assertIsNone(res)

    def test_t_diag_18_bounded_memory_under_churn(self) -> None:
        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            for i in range(1, 201):
                uid = 10_000 + i
                ssrc = 20_000 + i
                self.assertTrue(await vr.authorize_user_async(uid))
                ssrc_map[ssrc] = uid
                gate._on_socket_datagram(_make_rtp(1, ssrc))
                vr._sink.write(_DummyUser(uid), _DummyPCMData(_make_pcm_frame(1000)), now_ts=float(i))
                vr.revoke_user(uid)
            await vr.cleanup()
            self.assertEqual(len(gate._user_diag), 0)
            self.assertEqual(len(vr._user_telemetry_sessions), 0)
            self.assertEqual(len(vr._last_utterance_telemetry), 0)

        asyncio.run(_run())
        self.assertTrue(flush_voice_telemetry(timeout=2.0))

    def test_t_diag_19_p1_26_revocation_priority_under_blocked_logger(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def _blocking_info(*args, **kwargs) -> None:
            entered.set()
            release.wait(timeout=3.0)

        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            self.assertTrue(await vr.authorize_user_async(10))
            self.assertTrue(await vr.authorize_user_async(20))
            ssrc_map[1010] = 10
            ssrc_map[2020] = 20
            gate._on_socket_datagram(_make_rtp(1, 1010))
            gate._on_socket_datagram(_make_rtp(1, 2020))

            with patch.object(telemetry_logger, "info", side_effect=_blocking_info):
                # Revocación individual de usuario 10 NO debe esperar al logger bloqueado
                vr.revoke_user(10)
                self.assertTrue(entered.wait(timeout=2.0))
                # Mientras el logger está bloqueado, usuario 10 ya está neutralizado y 20 sigue activo
                self.assertNotIn(10, vr._allowed_users)
                self.assertFalse(gate.is_user_authorized_on_current_transport(10))
                self.assertNotIn(10, vr._sink.get_allowed_users())
                self.assertIn(20, vr._allowed_users)
                self.assertTrue(gate.is_user_authorized_on_current_transport(20))
                self.assertIn(20, vr._sink.get_allowed_users())
                release.set()
                self.assertTrue(flush_voice_telemetry(timeout=2.0))
            await vr.cleanup()
            self.assertTrue(flush_voice_telemetry(timeout=2.0))

        asyncio.run(_run())

    def test_t_diag_20_p1_26_reauth_handle_revoked_and_cleanup_under_blocked_and_failing_logger(self) -> None:
        async def _run() -> None:
            for mode in ("blocked", "raising"):
                entered = threading.Event()
                release = threading.Event()

                def _side_effect(*args, **kwargs):
                    entered.set()
                    if mode == "blocked":
                        release.wait(timeout=3.0)
                    else:
                        raise RuntimeError("logger_failure_mode")

                _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
                gate.add_socket_listener(lambda _d: None)
                vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
                await vr.setup_receiver()
                self.assertTrue(await vr.authorize_user_async(33))
                ssrc_map[3333] = 33
                gate._on_socket_datagram(_make_rtp(1, 3333))

                with patch.object(telemetry_logger, "info", side_effect=_side_effect):
                    # 1) Reautorización (cambio de destino textual)
                    self.assertTrue(await vr.authorize_user_async(33, text_channel_id=999))
                    self.assertTrue(vr.is_ready)
                    self.assertIn(33, vr._allowed_users)
                    # 2) _handle_revoked()
                    vr._handle_revoked()
                    self.assertFalse(vr.is_ready)
                    self.assertIsNone(vr._sink)
                    self.assertEqual(len(vr._user_telemetry_sessions), 0)
                    # 3) cleanup() en un receiver nuevo
                    vr2 = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
                    await vr2.setup_receiver()
                    self.assertTrue(await vr2.authorize_user_async(34))
                    await vr2.cleanup()
                    self.assertFalse(vr2.is_ready)
                    self.assertEqual(len(vr2._user_telemetry_sessions), 0)
                    self.assertFalse(gate.is_user_authorized_on_current_transport(34))
                    if mode == "blocked":
                        self.assertTrue(entered.wait(timeout=2.0))
                        release.set()
                    self.assertTrue(flush_voice_telemetry(timeout=2.0))

        asyncio.run(_run())

    def test_t_diag_21_p1_27_missing_baseline_exact_reproduction(self) -> None:
        curr = TransportMetricsSnapshot(
            captured_mono_s=10.0,
            transport_id=1,
            session_token=1,
            forwarded_packets=110,
            dropped_unknown_ssrc=22,
            user_present=True,
            user_consent_gen=1,
            user_forwarded_packets=3,
            user_forwarded_bytes=600,
        )
        delta = compute_transport_delta(None, curr)
        self.assertFalse(delta["baseline_valid"])
        self.assertEqual(delta["delta_status"], "missing_baseline")
        self.assertIsNone(delta["gate_user_fwd_pkts"])
        self.assertIsNone(delta["gate_other_auth_fwd_pkts"])
        self.assertIsNone(delta["gate_unattr_unknown_ssrc_drops"])
        self.assertIsNone(delta["gate_global_unauth_drops"])
        self.assertIsNone(delta["gate_user_policy_drops"])
        self.assertIsNone(delta["gate_global_policy_drops"])
        self.assertEqual(delta["cumulative_global_fwd_pkts"], 110)
        self.assertEqual(delta["cumulative_user_fwd_pkts"], 3)

    def test_t_diag_22_p1_27_generation_session_transport_sink_and_counter_resets(self) -> None:
        t_prev = TransportMetricsSnapshot(
            captured_mono_s=1.0,
            transport_id=1,
            session_token=1,
            forwarded_packets=10,
            dropped_policy_counts={"reject_duplicate": 2},
            user_present=True,
            user_consent_gen=1,
            user_forwarded_packets=5,
        )
        cases = [
            ("missing_current", None),
            ("generation_changed", TransportMetricsSnapshot(captured_mono_s=2.0, transport_id=1, session_token=1, forwarded_packets=12, user_present=True, user_consent_gen=2, user_forwarded_packets=1)),
            ("session_changed", TransportMetricsSnapshot(captured_mono_s=2.0, transport_id=1, session_token=2, forwarded_packets=12, user_present=True, user_consent_gen=1, user_forwarded_packets=6)),
            ("transport_changed", TransportMetricsSnapshot(captured_mono_s=2.0, transport_id=2, session_token=1, forwarded_packets=12, user_present=True, user_consent_gen=1, user_forwarded_packets=6)),
            ("counter_reset", TransportMetricsSnapshot(captured_mono_s=2.0, transport_id=1, session_token=1, forwarded_packets=9, user_present=True, user_consent_gen=1, user_forwarded_packets=5)),
            ("counter_reset", TransportMetricsSnapshot(captured_mono_s=2.0, transport_id=1, session_token=1, forwarded_packets=12, dropped_policy_counts={"reject_duplicate": 1}, user_present=True, user_consent_gen=1, user_forwarded_packets=6)),
        ]
        for expected_status, curr in cases:
            d = compute_transport_delta(t_prev, curr)
            self.assertFalse(d["baseline_valid"])
            self.assertEqual(d["delta_status"], expected_status)
            self.assertIsNone(d["gate_user_fwd_pkts"])
            self.assertIsNone(d["gate_other_auth_fwd_pkts"])

        # Sink delta invalidation + rtp_to_pcm_cb_diff must be None when transport baseline is invalid
        s_prev = SinkMetricsSnapshot(captured_mono_s=1.0, sink_instance_id=1, user_present=True, user_generation=0, user_pcm_callbacks=4, user_pcm_bytes=15360)
        s_curr = SinkMetricsSnapshot(captured_mono_s=2.0, sink_instance_id=1, user_present=True, user_generation=0, user_pcm_callbacks=6, user_pcm_bytes=23040)
        sd_invalid_t = compute_sink_delta(s_prev, s_curr, gate_user_fwd_pkts=2, transport_baseline_valid=False)
        self.assertTrue(sd_invalid_t["baseline_valid"])
        self.assertIsNone(sd_invalid_t["rtp_to_pcm_cb_diff"])

        for exp, sc in (
            ("missing_baseline", (None, s_curr)),
            ("sink_changed", (s_prev, SinkMetricsSnapshot(captured_mono_s=2.0, sink_instance_id=2, user_present=True, user_generation=0, user_pcm_callbacks=6))),
            ("generation_changed", (s_prev, SinkMetricsSnapshot(captured_mono_s=2.0, sink_instance_id=1, user_present=True, user_generation=1, user_pcm_callbacks=1))),
            ("counter_reset", (s_prev, SinkMetricsSnapshot(captured_mono_s=2.0, sink_instance_id=1, user_present=True, user_generation=0, user_pcm_callbacks=2))),
        ):
            sd = compute_sink_delta(sc[0], sc[1], gate_user_fwd_pkts=5, transport_baseline_valid=True)
            self.assertFalse(sd["baseline_valid"])
            self.assertEqual(sd["delta_status"], exp)
            self.assertIsNone(sd["sink_pcm_callbacks"])
            self.assertIsNone(sd["rtp_to_pcm_cb_diff"])

    def test_t_diag_23_p1_27_intermediate_snapshot_failure_and_recovery(self) -> None:
        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            self.assertTrue(await vr.authorize_user_async(61))
            ssrc_map[6161] = 61

            # Utterance 1: snapshot fails -> missing_current
            for seq in range(1, 4):
                gate._on_socket_datagram(_make_rtp(seq, 6161))
            t = _feed_utterance_pcm(vr._sink, 61, start_ts=1.0, voiced_frames=16)
            orig_snap = vr._snapshot_transport_safe
            with patch.object(vr, "_snapshot_transport_safe", return_value=None):
                self.assertIsNotNone(await vr.capture_utterance_audio(61, max_wait_s=1.0))
            c1 = vr.pop_last_utterance_telemetry(61)
            self.assertFalse(c1.transport_delta["baseline_valid"])
            self.assertEqual(c1.transport_delta["delta_status"], "missing_current")

            # Utterance 2: prev is None -> missing_baseline, re-anchors without dragging pkts 1..3
            for seq in range(4, 6):
                gate._on_socket_datagram(_make_rtp(seq, 6161))
            t = _feed_utterance_pcm(vr._sink, 61, start_ts=t + 0.5, voiced_frames=16)
            self.assertIsNotNone(await vr.capture_utterance_audio(61, max_wait_s=1.0))
            c2 = vr.pop_last_utterance_telemetry(61)
            self.assertFalse(c2.transport_delta["baseline_valid"])
            self.assertEqual(c2.transport_delta["delta_status"], "missing_baseline")
            self.assertIsNone(c2.transport_delta["gate_user_fwd_pkts"])
            self.assertEqual(c2.transport_delta["cumulative_user_fwd_pkts"], 5)

            # Utterance 3: recovered baseline -> ONLY its own 4 packets (6..9)
            for seq in range(6, 10):
                gate._on_socket_datagram(_make_rtp(seq, 6161))
            _feed_utterance_pcm(vr._sink, 61, start_ts=t + 0.5, voiced_frames=16)
            self.assertIsNotNone(await vr.capture_utterance_audio(61, max_wait_s=1.0))
            c3 = vr.pop_last_utterance_telemetry(61)
            self.assertTrue(c3.transport_delta["baseline_valid"])
            self.assertEqual(c3.transport_delta["delta_status"], "ok")
            self.assertEqual(c3.transport_delta["gate_user_fwd_pkts"], 4)
            await vr.cleanup()
            self.assertIsNotNone(orig_snap)

        asyncio.run(_run())

    def test_t_diag_24_p2_12_pre_dsp_snapshot_prevents_next_utterance_bleed(self) -> None:
        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            self.assertTrue(await vr.authorize_user_async(71))
            ssrc_map[7171] = 71

            # Utterance 1: 3 RTP packets
            for seq in range(1, 4):
                gate._on_socket_datagram(_make_rtp(seq, 7171))
            t = _feed_utterance_pcm(vr._sink, 71, start_ts=1.0, voiced_frames=16)

            dsp_entered = threading.Event()
            dsp_release = threading.Event()

            import modules.voice_receiver as vr_mod
            real_run_dsp = vr_mod.run_dsp_with_buffer_ownership

            async def _paused_dsp(buf, fn):
                if not dsp_entered.is_set():
                    dsp_entered.set()
                    await asyncio.to_thread(dsp_release.wait, 3.0)
                return await real_run_dsp(buf, fn)

            async def _inject_utt2() -> None:
                await asyncio.to_thread(dsp_entered.wait, 2.0)
                # While utterance 1 is blocked inside DSP, utterance 2 arrives (5 RTP + PCM)
                for seq in range(4, 9):
                    gate._on_socket_datagram(_make_rtp(seq, 7171))
                _feed_utterance_pcm(vr._sink, 71, start_ts=t + 0.5, voiced_frames=16)
                dsp_release.set()

            with patch.object(vr_mod, "run_dsp_with_buffer_ownership", side_effect=_paused_dsp):
                task_utt1 = asyncio.create_task(vr.capture_utterance_audio(71, max_wait_s=2.0))
                task_inj = asyncio.create_task(_inject_utt2())
                a1 = await task_utt1
                await task_inj
            self.assertIsNotNone(a1)
            c1 = vr.pop_last_utterance_telemetry(71)

            a2 = await vr.capture_utterance_audio(71, max_wait_s=1.0)
            self.assertIsNotNone(a2)
            c2 = vr.pop_last_utterance_telemetry(71)

            self.assertEqual(c1.measurement_window["snapshot_point"], "pre_dsp_post_extract")
            self.assertFalse(c1.measurement_window["exact_rtp_pcm_alignment"])
            self.assertEqual(c1.transport_delta["gate_user_fwd_pkts"], 3)
            self.assertEqual(c2.transport_delta["gate_user_fwd_pkts"], 5)
            await vr.cleanup()

        asyncio.run(_run())

    def test_t_diag_25_p2_12_interleaved_users_isolated_segmenter_totals(self) -> None:
        async def _run() -> None:
            _r, _rt, ssrc_map, gate, vsm, vc = self._make_gate_and_vsm(diagnostics_enabled=True)
            gate.add_socket_listener(lambda _d: None)
            vr = VoiceReceiver(voice_client=vc, guild_id=100, session_manager=vsm, diagnostics_enabled=True)
            await vr.setup_receiver()
            self.assertTrue(await vr.authorize_user_async(801))
            self.assertTrue(await vr.authorize_user_async(802))
            ssrc_map[8011] = 801
            ssrc_map[8022] = 802

            # User A: 1 clean utterance, 0 noise spikes
            _feed_utterance_pcm(vr._sink, 801, start_ts=1.0, voiced_frames=16)
            # User B: 2 noise spikes + 2 utterances
            vr._sink.write(_DummyUser(802), _DummyPCMData(_make_pcm_frame(3000)), now_ts=1.0)
            vr._sink.write(_DummyUser(802), _DummyPCMData(_make_pcm_frame(0)), now_ts=1.02)
            vr._sink.write(_DummyUser(802), _DummyPCMData(_make_pcm_frame(3000)), now_ts=1.04)
            vr._sink.write(_DummyUser(802), _DummyPCMData(_make_pcm_frame(0)), now_ts=1.06)
            t_b = _feed_utterance_pcm(vr._sink, 802, start_ts=1.10, voiced_frames=16)
            _feed_utterance_pcm(vr._sink, 802, start_ts=t_b + 0.5, voiced_frames=16)

            vr.revoke_user(801)
            vr.revoke_user(802)
            self.assertTrue(flush_voice_telemetry(timeout=2.0))

            sess_events = self._handler.parsed_events("voice_session_telemetry")
            self.assertEqual(len(sess_events), 2)
            by_slot = {ev["participant_slot"]: ev for ev in sess_events}
            ev_a = by_slot[1]
            ev_b = by_slot[2]
            self.assertEqual(ev_a["user_segmenter_totals"]["emitted_utterances"], 1)
            self.assertEqual(ev_a["user_segmenter_totals"]["noise_spikes_rejected"], 0)
            self.assertEqual(ev_b["user_segmenter_totals"]["emitted_utterances"], 2)
            self.assertEqual(ev_b["user_segmenter_totals"]["noise_spikes_rejected"], 2)
            self.assertIsNone(ev_a["global_segmenter_totals"])
            self.assertIsNone(ev_b["global_segmenter_totals"])
            await vr.cleanup()

        asyncio.run(_run())

    def test_t_diag_26_privacy_error_paths_no_exception_canary_leak(self) -> None:
        self.assertFalse(config.VOICE_TELEMETRY_ENABLED)
        self.assertFalse(config.VOICE_HELP_DIAGNOSTICS_ENABLED)
        exc_canary = "EXC_SECRET_CANARY_98765"

        debug_handler = _ListHandler()
        telemetry_logger.addHandler(debug_handler)
        prev_lvl = telemetry_logger.level
        telemetry_logger.setLevel(logging.DEBUG)
        try:
            with patch.object(telemetry_logger, "info", side_effect=ValueError(exc_canary)):
                self.assertIsNone(
                    emit_session_telemetry(
                        session_token=1,
                        participant_slot=1,
                        consent_gen=1,
                        utterance_count=0,
                        close_reason="revoked",
                    )
                )
                self.assertIsNone(
                    emit_help_diagnostic(
                        text="Ayuda",
                        intent="help",
                        parser_stage="matched_help",
                        prompt_text=_VOICE_COMMANDS_PROMPT,
                    )
                )
            joined = "\n".join(debug_handler.messages())
            self.assertNotIn(exc_canary, joined)
            self.assertIn("ValueError", joined)
        finally:
            telemetry_logger.removeHandler(debug_handler)
            telemetry_logger.setLevel(prev_lvl)


if __name__ == "__main__":
    unittest.main()
