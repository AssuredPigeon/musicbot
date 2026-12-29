"""Deterministic offline regression suite for P0.17 (T-P017-01..33 + U1).

Covers:
  - RTPSequenceTracker (64-bit RFC 3550 A.1, exact 65,536 partition, zero false restarts)
  - RTPAdmissionPolicy (decoupled from tracker, fail-closed on discontinuities/duplicates/pre-initial)
  - BarrierState / BarrierRequest / BarrierSocketReader (socketpair, t_cut EAGAIN, resolve-once,
    timeout compensation bound to req_id/gen/transport/session, async non-blocking API)
  - ConsentTransportGate (single RTP path, discover_ip control separation, early pre-DAVE/pre-Opus
    filtering, SSRC cap eviction, _dirty_decoder_ssrcs persistent reset, post-reset revalidation)
  - SewyVoiceConnectionState (stops original SocketReader safely against self._end.clear(),
    unbound-socket fail-closed, soft_disconnect/disconnect cleanup, closed socketpair FDs)
  - Integration with VoiceSessionManager, VoiceReceiver, MusicPlayer and TranslatorSession (P0.13)

Zero Discord connections, zero external network, zero human audio, zero skipped tests.
"""
from __future__ import annotations

import asyncio
from collections import deque
import socket
import struct
import threading
import time
import types
import unittest
from unittest.mock import patch

import discord.voice_state as vs
import tests.test_block_0a_regression as gate0a_mod  # ensures real modules / consistent env
from modules.voice_receiver import DiscordAudioSink, VoiceReceiver
from translator.audio_sink import TranslatorAudioSink
from translator.manager import TranslatorSession
from utils.audio_segmentation import VOICE_COMMANDS_ENDPOINTING_CONFIG
from utils.voice_session_manager import (
    VoiceReceiveUnavailableError,
    VoiceSessionManager,
)
from utils.voice_transport_gate import (
    BarrierRequest,
    BarrierSocketReader,
    BarrierState,
    ConsentTransportGate,
    MAX_BARRIER_DRAIN_PACKETS,
    MAX_DROPOUT,
    MAX_LATE_BACK,
    REPLAY_WINDOW,
    RTPAdmissionPolicy,
    RTPSequenceTracker,
    SewyVoiceConnectionState,
    reset_ssrc_decoder_safe,
    stop_original_socket_reader,
)


def make_rtp_packet(
    seq16: int,
    ssrc: int = 1001,
    timestamp: int | None = None,
    payload_type: int = 120,
    payload: bytes = b"\x01\x02\x03\x04",
) -> bytes:
    ts = (seq16 * 960) & 0xFFFFFFFF if timestamp is None else (timestamp & 0xFFFFFFFF)
    return struct.pack("!BBHII", 0x80, payload_type & 0x7F, seq16 & 0xFFFF, ts, ssrc & 0xFFFFFFFF) + payload


def make_ip_discovery_response(ip: str = "203.0.113.10", port: int = 51234, ssrc: int = 1001) -> bytes:
    pkt = bytearray(74)
    struct.pack_into("!HHI", pkt, 0, 0x0002, 70, ssrc & 0xFFFFFFFF)
    raw_ip = ip.encode("ascii")
    pkt[8 : 8 + len(raw_ip)] = raw_ip
    struct.pack_into("!H", pkt, 72, port & 0xFFFF)
    return bytes(pkt)


def parse_seq_ssrc(data: bytes) -> tuple[int, int]:
    _b0, _b1, seq16, _ts, ssrc = struct.unpack_from("!BBHII", data, 0)
    return seq16, ssrc


def make_connected_udp_pair() -> tuple[socket.socket, socket.socket]:
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender.bind(("127.0.0.1", 0))
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.connect(sender.getsockname())
    sender.connect(receiver.getsockname())
    sender.setblocking(False)
    receiver.setblocking(False)
    return sender, receiver


class _StubState:
    def __init__(self, sock) -> None:
        self.socket = sock


class _FakeDecoder:
    def __init__(self, cached_id: int | None = None) -> None:
        self._buffer = ["stale"]
        self._decoder = object()
        self._last_seq = 77
        self._last_ts = 73920
        self._dave_ok = {77}
        self._dave_bad = {76}
        self._cached_id = cached_id
        self.reset_calls = 0

    def reset(self) -> None:
        self._buffer.clear()
        self._decoder = object()
        self._last_seq = -1
        self._last_ts = -1
        self._dave_ok.clear()
        self._dave_bad.clear()
        self.reset_calls += 1

    def set_user_id(self, user_id: int | None) -> None:
        self._cached_id = user_id


class _FakeRouter:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.decoders: dict[int, _FakeDecoder] = {}
        self._dropped_ssrcs: deque[int] = deque(maxlen=16)

    def destroy_decoder(self, ssrc: int) -> None:
        with self._lock:
            dec = self.decoders.pop(ssrc, None)
            if dec is not None:
                self._dropped_ssrcs.append(ssrc)


def _start_connected_gate(
    ssrc_to_id: dict[int, int] | None = None,
    router_getter=None,
    *,
    max_barrier_drain_packets: int = MAX_BARRIER_DRAIN_PACKETS,
    max_tracked_ssrcs: int = 512,
    sock_wrapper=None,
):
    sender, recv_sock = make_connected_udp_pair()
    sock = sock_wrapper(recv_sock) if sock_wrapper is not None else recv_sock
    state = _StubState(sock)
    reader = BarrierSocketReader(
        state,
        start_paused=True,
        max_barrier_drain_packets=max_barrier_drain_packets,
    )
    gate = ConsentTransportGate(
        reader,
        ssrc_to_id=ssrc_to_id if ssrc_to_id is not None else {1001: 11},
        router_getter=router_getter,
        max_tracked_ssrcs=max_tracked_ssrcs,
    )
    gate.begin_session_sync(1)
    reader.start()
    reader.resume()
    return sender, recv_sock, state, reader, gate


def _stop_connected_gate(sender, recv_sock, reader) -> None:
    reader.stop()
    reader.join(timeout=1.0)
    sender.close()
    recv_sock.close()


class TestP017TransportIsolation(unittest.TestCase):
    # ── T-P017-01..04: Pre-auth, inter-session, immediate/delayed, select() race ──
    def test_T_P017_01_audio_before_first_auth_blocked(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        got: list[int] = []
        gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
        try:
            for seq in range(1, 29):
                sender.send(make_rtp_packet(seq, ssrc=1001))
            st, _g, _e = gate.authorize_user(11, 100, timeout=1.0)
            self.assertIs(st, BarrierState.COMMITTED)
            self.assertEqual(got, [])
            self.assertEqual(gate.forwarded_packets, 0)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_02_inter_session_stop_and_restart_10x(self):
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            got: list[int] = []
            gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
            try:
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
                for seq in range(1, 29):
                    sender.send(make_rtp_packet(seq, ssrc=1001))
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                self.assertEqual(got, [])
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_03_immediate_and_delayed_reactivation(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        got: list[int] = []
        gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
        try:
            for delay in (0.0, 0.21):
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
                if delay:
                    time.sleep(delay)
                base = 100 if delay else 1
                for seq in range(base, base + 15):
                    sender.send(make_rtp_packet(seq, ssrc=1001))
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                self.assertEqual(got, [])
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_04_pending_select_drained_on_revoke_and_reauth(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        got: list[int] = []
        gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
            for seq in range(1, 29):
                sender.send(make_rtp_packet(seq, ssrc=1001))
            self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            self.assertEqual(got, [])
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-05..07: Multiusuario, handoff y jitter/callbacks tardíos ──
    def test_T_P017_05_and_18_individual_revoke_A_keeps_B_active_zero_pre_sink_decode(self):
        router = _FakeRouter()
        router.decoders[1001] = _FakeDecoder(11)
        router.decoders[2002] = _FakeDecoder(22)
        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            {1001: 11, 2002: 22}, router_getter=lambda: router
        )
        seen_by_ssrc: dict[int, list[int]] = {}
        b_done = threading.Event()

        def cb(data: bytes) -> None:
            seq, ssrc = parse_seq_ssrc(data)
            seen_by_ssrc.setdefault(ssrc, []).append(seq)
            if len(seen_by_ssrc.get(2002, [])) >= 20:
                b_done.set()

        gate.add_socket_listener(cb)
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            self.assertIs(gate.authorize_user(22, 100)[0], BarrierState.COMMITTED)
            b_resets_before = router.decoders[2002].reset_calls
            self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
            for seq in range(1, 21):
                sender.send(make_rtp_packet(seq, ssrc=1001))
                sender.send(make_rtp_packet(seq, ssrc=2002))
            self.assertTrue(b_done.wait(timeout=2.0))
            self.assertIs(gate.revoke_user(22), BarrierState.COMMITTED)
            self.assertEqual(seen_by_ssrc.get(1001, []), [])
            self.assertEqual(len(seen_by_ssrc.get(2002, [])), 20)
            self.assertEqual(router.decoders[2002].reset_calls, b_resets_before + 1)  # only on B's own revoke
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_06_session_handoff_listen_to_translate_blocks_old_owner(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        old_owner_got: list[int] = []
        new_owner_got: list[int] = []
        got_new = threading.Event()

        gate.add_socket_listener(lambda d: old_owner_got.append(parse_seq_ssrc(d)[0]))
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            gate.deactivate_session_sync()
            sender.send(make_rtp_packet(10, ssrc=1001))
            gate.begin_session_sync(2)
            gate.add_socket_listener(
                lambda d: (new_owner_got.append(parse_seq_ssrc(d)[0]), got_new.set())
            )
            self.assertIs(gate.authorize_user(11, 200)[0], BarrierState.COMMITTED)
            sender.send(make_rtp_packet(11, ssrc=1001))
            self.assertTrue(got_new.wait(timeout=1.5))
            self.assertEqual(old_owner_got, [])
            self.assertEqual(new_owner_got, [11])
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_07_and_10_late_callbacks_and_zero_stt_writes(self):
        # Instrument real TranslatorSession pipeline (STT, DB, Discord send, TTS)
        stt_calls = 0
        db_calls = 0
        discord_msgs = 0
        tts_calls = 0

        async def _fake_send(*_a, **_kw):
            nonlocal discord_msgs
            discord_msgs += 1

        async def _fake_save(*_a, **_kw):
            nonlocal db_calls
            db_calls += 1

        def _fake_transcribe(*_a, **_kw):
            nonlocal stt_calls
            stt_calls += 1
            return "hola", "es", 0.9

        fake_ch = types.SimpleNamespace(send=_fake_send)
        fake_bot = types.SimpleNamespace(get_channel=lambda _cid: fake_ch, get_guild=lambda _gid: None)
        vsm = VoiceSessionManager()
        session = TranslatorSession(777, fake_bot, session_manager=vsm)
        session._listening_active = True
        session._session_token = 1
        session.add_user(11, text_channel_id=100)
        old_gen = session.get_user_consent_generation(11)
        session.remove_user(11)  # revoke old_gen
        session._enqueue_tts = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("TTS called"))

        voice_pcm = b"\x00\x20" * 1920
        sink = DiscordAudioSink(allowed_users={11}, endpointing_config=VOICE_COMMANDS_ENDPOINTING_CONFIG)
        sink.revoke_user(11)
        sink.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=voice_pcm), now_ts=1.0)
        self.assertEqual(sink.get_buffer_size(11), 0)
        sink.cleanup()

        with (
            patch("translator.manager.stt.transcribe", side_effect=_fake_transcribe),
            patch("translator.manager.save_translation", side_effect=_fake_save),
        ):
            asyncio.run(session._on_speech(11, voice_pcm, consent_gen=old_gen))

        self.assertEqual(stt_calls, 0)
        self.assertEqual(db_calls, 0)
        self.assertEqual(discord_msgs, 0)
        self.assertEqual(tts_calls, 0)

        # Stale watermark packets dropped before downstream callback
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        got: list[int] = []
        pkt50_done = threading.Event()
        gate.add_socket_listener(
            lambda d: (got.append(parse_seq_ssrc(d)[0]), pkt50_done.set() if parse_seq_ssrc(d)[0] == 50 else None)
        )
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            sender.send(make_rtp_packet(50, ssrc=1001))
            self.assertTrue(pkt50_done.wait(timeout=1.0))
            self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            sender.send(make_rtp_packet(49, ssrc=1001))
            sender.send(make_rtp_packet(50, ssrc=1001))
            self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
            self.assertEqual(got, [50])
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-08..09: Wrap-around & first legitimate command post-confirmation ──
    def test_T_P017_08_wrap_around_65535_to_0(self):
        tr = RTPSequenceTracker()
        self.assertEqual(tr.update(65534), (65534, "initial"))
        self.assertEqual(tr.update(65535), (65535, "in_order"))
        wm = tr.current_ext_seq
        self.assertFalse(RTPAdmissionPolicy.should_admit(65534, "duplicate", wm)[0])
        self.assertFalse(RTPAdmissionPolicy.should_admit(65535, "duplicate", wm)[0])
        ext0, cls0 = tr.update(0)
        self.assertEqual((ext0, cls0), (65536, "wrap"))
        self.assertTrue(RTPAdmissionPolicy.should_admit(ext0, cls0, wm)[0])
        ext1, cls1 = tr.update(1)
        self.assertEqual((ext1, cls1), (65537, "in_order"))
        self.assertTrue(RTPAdmissionPolicy.should_admit(ext1, cls1, wm)[0])

    def test_T_P017_09_first_legit_command_preserved_after_confirmed(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        sink = DiscordAudioSink(allowed_users={11}, endpointing_config=VOICE_COMMANDS_ENDPOINTING_CONFIG)
        active_pcm = b"\x00\x20" * 1920
        silence_pcm = b"\x00\x00" * 1920
        emitted_count = 0

        def cb(data: bytes) -> None:
            nonlocal emitted_count
            seq, _ssrc = parse_seq_ssrc(data)
            pcm = active_pcm if seq <= 28 else silence_pcm
            sink.write(types.SimpleNamespace(id=11), types.SimpleNamespace(pcm=pcm), now_ts=seq * 0.02)
            emitted_count += 1

        gate.add_socket_listener(cb)
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            for seq in range(1, 64):
                sender.send(make_rtp_packet(seq, ssrc=1001))
            deadline = time.monotonic() + 2.0
            while emitted_count < 63 and time.monotonic() < deadline:
                time.sleep(0.005)
            utt = sink.pop_utterance(11)
            self.assertIsNotNone(utt)
            self.assertAlmostEqual(utt.duration_s, 0.56, places=2)
            utt.wipe()
        finally:
            sink.cleanup()
            _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-11..13: DAVE guard, multi-guild isolation & defensive fail-closed ──
    def test_T_P017_11_12_13_dave_multiguild_and_defensive_fail_closed(self):
        # Multi-guild isolation: two independent gates/readers
        s1, r1, _st1, rd1, g1 = _start_connected_gate({1001: 11})
        s2, r2, _st2, rd2, g2 = _start_connected_gate({1001: 11})
        try:
            self.assertIs(g1.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            self.assertIs(g2.authorize_user(11, 200)[0], BarrierState.COMMITTED)
            self.assertIs(g1.revoke_user(11), BarrierState.COMMITTED)
            self.assertNotIn(11, g1._allowed_users)
            self.assertIn(11, g2._allowed_users)
        finally:
            _stop_connected_gate(s1, r1, rd1)
            _stop_connected_gate(s2, r2, rd2)

        # Defensive fail-closed: real VoiceConnectionState without _transport_gate rejected
        class _DummyVC:
            def is_connected(self) -> bool:
                return True

        bare_conn = vs.VoiceConnectionState(_DummyVC())
        try:
            stop_original_socket_reader(bare_conn._socket_reader, timeout=0.5)
            fake_vc = types.SimpleNamespace(_connection=bare_conn, is_connected=lambda: True)
            with self.assertRaises(VoiceReceiveUnavailableError):
                VoiceSessionManager._ensure_transport_isolation_ready(fake_vc)
        finally:
            stop_original_socket_reader(bare_conn._socket_reader, timeout=0.5)

    # ── T-P017-14..15: Pre-recv and post-recv/pre-cb deterministic barriers ──
    def _run_reader_suspend_case(self, mode: str) -> None:
        for _ in range(10):
            arm = threading.Event()
            hit = threading.Event()
            rel = threading.Event()
            pkt24_done = threading.Event()
            pkt26_done = threading.Event()
            got: list[int] = []

            def _wrap_hook(rs):
                orig_recv = rs.recv

                class _HookSock:
                    def __getattr__(self, name):
                        return getattr(rs, name)

                    def fileno(self) -> int:
                        return rs.fileno()

                    def recv(self, n: int) -> bytes:
                        if mode == "pre_recv" and arm.is_set():
                            arm.clear()
                            hit.set()
                            rel.wait(timeout=2.0)
                        return orig_recv(n)

                return _HookSock()

            sender, recv_sock, state, reader, gate = _start_connected_gate(
                {1001: 11}, sock_wrapper=_wrap_hook
            )
            real_cb = gate._on_socket_datagram

            def obs(data: bytes) -> None:
                seq, _ = parse_seq_ssrc(data)
                if mode == "post_recv_pre_cb" and seq == 25 and arm.is_set():
                    arm.clear()
                    hit.set()
                    rel.wait(timeout=2.0)
                real_cb(data)
                if seq == 24:
                    pkt24_done.set()

            reader._callbacks[0] = obs

            def ds(data: bytes) -> None:
                seq, _ = parse_seq_ssrc(data)
                got.append(seq)
                if seq == 26:
                    pkt26_done.set()

            gate.add_socket_listener(ds)
            try:
                for seq in range(1, 25):
                    sender.send(make_rtp_packet(seq, ssrc=1001))
                self.assertTrue(pkt24_done.wait(timeout=1.5))

                arm.set()
                sender.send(make_rtp_packet(25, ssrc=1001))
                self.assertTrue(hit.wait(timeout=1.5))

                res: list[BarrierState] = []
                t = threading.Thread(
                    target=lambda: res.append(gate.authorize_user(11, 100, timeout=2.0)[0]),
                    daemon=True,
                )
                t.start()
                deadline = time.monotonic() + 1.0
                while len(reader._pending_barriers) == 0 and time.monotonic() < deadline:
                    time.sleep(0.002)
                self.assertEqual(len(reader._pending_barriers), 1)
                rel.set()
                t.join(timeout=2.0)
                self.assertEqual(res, [BarrierState.COMMITTED])

                sender.send(make_rtp_packet(26, ssrc=1001))
                self.assertTrue(pkt26_done.wait(timeout=1.5))
                self.assertNotIn(25, got)
                self.assertIn(26, got)
            finally:
                rel.set()
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_14_pre_recv_barrier_10x(self):
        self._run_reader_suspend_case("pre_recv")

    def test_T_P017_15_post_recv_pre_callback_barrier_10x(self):
        self._run_reader_suspend_case("post_recv_pre_cb")

    # ── T-P017-16..17: Long 150k session, unknown SSRC, reassignment ──
    def test_T_P017_16_long_session_150k_packets(self):
        tr = RTPSequenceTracker()
        wm, _ = tr.update(100)
        prev = wm
        for i in range(1, 150_000):
            ext, cls = tr.update((100 + i) & 0xFFFF)
            self.assertGreater(ext, prev)
            prev = ext
            self.assertTrue(RTPAdmissionPolicy.should_admit(ext, cls, wm)[0])

    def test_T_P017_17_unknown_ssrc_and_reassignment(self):
        router = _FakeRouter()
        router.decoders[1001] = _FakeDecoder(11)
        ssrc_map = {1001: 11}
        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            ssrc_map, router_getter=lambda: router
        )
        got: list[tuple[int, int]] = []
        got_c = threading.Event()

        def cb(data: bytes) -> None:
            got.append(parse_seq_ssrc(data))
            if parse_seq_ssrc(data)[1] == 1001 and ssrc_map.get(1001) == 33:
                got_c.set()

        gate.add_socket_listener(cb)
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            for seq in range(1, 6):
                sender.send(make_rtp_packet(seq, ssrc=9999))
            self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
            self.assertGreaterEqual(gate.dropped_unknown_ssrc, 5)
            # Reassign 1001 -> C (33) BEFORE authorize_user(33)
            ssrc_map[1001] = 33
            self.assertIs(gate.authorize_user(33, 300)[0], BarrierState.COMMITTED)
            sender.send(make_rtp_packet(1, ssrc=1001))
            self.assertTrue(got_c.wait(timeout=1.5))
            self.assertEqual(router.decoders[1001]._cached_id, 33)
            self.assertIn((1, 1001), got)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-19..22: _dropped_ssrcs, deadlock, P0.13 idempotency, discover_ip ──
    def test_T_P017_19_safe_reset_avoids_dropped_ssrcs(self):
        r1 = _FakeRouter()
        r1.decoders[1001] = _FakeDecoder(11)
        r1.destroy_decoder(1001)
        self.assertIn(1001, r1._dropped_ssrcs)

        r2 = _FakeRouter()
        r2.decoders[1001] = _FakeDecoder(11)
        self.assertTrue(reset_ssrc_decoder_safe(r2, 1001, None))
        self.assertNotIn(1001, r2._dropped_ssrcs)
        self.assertIsNone(r2.decoders[1001]._cached_id)
        self.assertEqual(r2.decoders[1001]._last_seq, -1)

    def test_T_P017_20_concurrent_callback_stop_no_deadlock_20x(self):
        for _ in range(20):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            hit = threading.Event()

            def crashing_cb(_data: bytes) -> None:
                hit.set()
                gate.remove_socket_listener(crashing_cb)

            gate.add_socket_listener(crashing_cb)
            try:
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                sender.send(make_rtp_packet(1, ssrc=1001))
                self.assertTrue(hit.wait(timeout=1.0))
                done = threading.Event()
                t = threading.Thread(
                    target=lambda: (gate.revoke_user(11, timeout=1.0), done.set()),
                    daemon=True,
                )
                t.start()
                self.assertTrue(done.wait(timeout=2.0), "Deadlock detected in callback->stop vs revoke")
                t.join(timeout=1.0)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_21_p013_idempotent_reauth_vs_dest_change(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        try:
            st1, g1, em1 = gate.authorize_user(11, 100)
            self.assertEqual((st1, em1), (BarrierState.COMMITTED, True))
            st2, g2, em2 = gate.authorize_user(11, 100)
            self.assertEqual((st2, g2, em2), (BarrierState.COMMITTED, g1, False))
            st3, g3, em3 = gate.authorize_user(11, 200)
            self.assertEqual((st3, g3, em3), (BarrierState.COMMITTED, g1 + 1, True))
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_22_discover_ip_and_drain_overflow_fail_closed(self):
        arm = threading.Event()
        rel = threading.Event()

        def _wrap_hold(rs):
            orig_recv = rs.recv

            class _HoldSock:
                def __getattr__(self, name):
                    return getattr(rs, name)

                def fileno(self) -> int:
                    return rs.fileno()

                def recv(self, n: int) -> bytes:
                    if arm.is_set():
                        arm.clear()
                        rel.wait(timeout=1.0)
                    return orig_recv(n)

            return _HoldSock()

        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            {1001: 11}, max_barrier_drain_packets=2, sock_wrapper=_wrap_hold
        )
        ctrl_got = threading.Event()
        gate.add_socket_listener(lambda _d: ctrl_got.set(), is_control=True)
        gate.add_socket_listener(lambda _d: None, is_control=False)
        try:
            self.assertEqual(len(reader._callbacks), 1)
            sender.send(make_ip_discovery_response())
            self.assertTrue(ctrl_got.wait(timeout=1.0))
            self.assertEqual(gate.control_packets, 1)

            # Force drain overflow (> max_barrier_drain_packets=2) -> FAILED fail-closed
            arm.set()
            sender.send(make_rtp_packet(1, ssrc=1001))
            for seq in range(2, 10):
                sender.send(make_rtp_packet(seq, ssrc=1001))
            req = reader.enqueue_barrier(
                kind="authorize",
                user_id=11,
                expected_control_gen=0,
                expected_transport_id=gate._transport_id,
                expected_session_token=gate._session_token,
                apply_fn=lambda _r, _t: BarrierState.COMMITTED,
            )
            rel.set()
            self.assertIsNotNone(req)
            self.assertTrue(req.done_event.wait(timeout=1.5))
            self.assertIs(req.get_state(), BarrierState.FAILED)
        finally:
            rel.set()
            _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-23..30: EAGAIN t_cut, duplicates, pre-initial, _cached_id, state machine, batch ──
    def test_T_P017_23_eagain_cut_point_committed_and_revoked_10x(self):
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            got: list[int] = []
            pkt24 = threading.Event()
            pkt25 = threading.Event()
            orig_cb = gate._on_socket_datagram

            def obs(d):
                orig_cb(d)
                if parse_seq_ssrc(d)[0] == 24:
                    pkt24.set()

            reader._callbacks[0] = obs
            gate.add_socket_listener(
                lambda d: (got.append(parse_seq_ssrc(d)[0]), pkt25.set() if parse_seq_ssrc(d)[0] == 25 else None)
            )
            try:
                for seq in range(1, 25):
                    sender.send(make_rtp_packet(seq, ssrc=1001))
                self.assertTrue(pkt24.wait(timeout=1.0))
                once = threading.Event()
                reader._after_eagain_hook = lambda: (
                    None if once.is_set() else (once.set(), sender.send(make_rtp_packet(25, ssrc=1001)))
                )
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                self.assertTrue(pkt25.wait(timeout=1.0))
                self.assertNotIn(24, got)
                self.assertIn(25, got)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

        # Revoked between t_cut and apply_fn() -> zero leak
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            got: list[int] = []
            pkt24 = threading.Event()
            orig_cb = gate._on_socket_datagram

            def obs(d):
                orig_cb(d)
                if parse_seq_ssrc(d)[0] == 24:
                    pkt24.set()

            reader._callbacks[0] = obs
            gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
            try:
                for seq in range(1, 25):
                    sender.send(make_rtp_packet(seq, ssrc=1001))
                self.assertTrue(pkt24.wait(timeout=1.0))
                hit_cut = threading.Event()
                rel_cut = threading.Event()
                reader._after_eagain_hook = lambda: (
                    None
                    if hit_cut.is_set()
                    else (sender.send(make_rtp_packet(25, ssrc=1001)), hit_cut.set(), rel_cut.wait(timeout=1.0))
                )
                out: list[BarrierState] = []
                t = threading.Thread(
                    target=lambda: out.append(gate.authorize_user(11, 100, timeout=1.5)[0]),
                    daemon=True,
                )
                t.start()
                self.assertTrue(hit_cut.wait(timeout=1.0))
                gate.revoke_user_sync(11)
                rel_cut.set()
                t.join(timeout=1.5)
                self.assertEqual(out, [BarrierState.REVOKED])
                self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
                self.assertNotIn(25, got)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_24_duplicates_and_replay_window(self):
        tr = RTPSequenceTracker(replay_window=REPLAY_WINDOW)
        wm, _ = tr.update(24)
        e, c = tr.update(25)
        self.assertTrue(RTPAdmissionPolicy.should_admit(e, c, wm)[0])
        e, c = tr.update(25)
        self.assertEqual(c, "duplicate")
        self.assertFalse(RTPAdmissionPolicy.should_admit(e, c, wm)[0])
        e, c = tr.update(26)
        self.assertTrue(RTPAdmissionPolicy.should_admit(e, c, wm)[0])
        e, c = tr.update(25)
        self.assertEqual(c, "duplicate")
        self.assertFalse(RTPAdmissionPolicy.should_admit(e, c, wm)[0])

        tr2 = RTPSequenceTracker(replay_window=REPLAY_WINDOW)
        wm2, _ = tr2.update(24)
        self.assertTrue(RTPAdmissionPolicy.should_admit(*tr2.update(26), wm2)[0])
        e25, c25 = tr2.update(25)
        self.assertEqual(c25, "misordered_fresh")
        self.assertTrue(RTPAdmissionPolicy.should_admit(e25, c25, wm2)[0])
        e25d, c25d = tr2.update(25)
        self.assertEqual(c25d, "duplicate")
        self.assertFalse(RTPAdmissionPolicy.should_admit(e25d, c25d, wm2)[0])

    def test_T_P017_25_pre_initial_cycle_rejected(self):
        tr = RTPSequenceTracker()
        wm, _ = tr.update(1)
        for old_seq in (65535, 65534, 65500):
            ext, cls = tr.update(old_seq)
            self.assertLess(ext, 0)
            self.assertEqual(cls, "pre_initial_cycle")
            self.assertFalse(RTPAdmissionPolicy.should_admit(ext, cls, wm)[0])
        self.assertTrue(RTPAdmissionPolicy.should_admit(*tr.update(2), wm)[0])

    def test_T_P017_26_decoder_cached_id_updated(self):
        r = _FakeRouter()
        dec = _FakeDecoder(11)
        r.decoders[1001] = dec
        self.assertTrue(reset_ssrc_decoder_safe(r, 1001, 33))
        self.assertEqual(dec._cached_id, 33)
        self.assertEqual(dec._last_seq, -1)
        self.assertEqual(len(dec._dave_ok), 0)
        self.assertTrue(reset_ssrc_decoder_safe(r, 1001, None))
        self.assertIsNone(dec._cached_id)

    def test_T_P017_27_reassign_to_unauthorized_resets_even_on_early_drop(self):
        router_holder: list[_FakeRouter | None] = [None]
        ssrc_map = {1001: 11}
        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            ssrc_map, router_getter=lambda: router_holder[0]
        )
        r1 = _FakeRouter()
        d1 = _FakeDecoder(11)
        r1.decoders[1001] = d1
        router_holder[0] = r1
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            sender.send(make_rtp_packet(1, ssrc=1001))
            self.assertIs(gate.revoke_user(11), BarrierState.COMMITTED)
            d1.set_user_id(11)
            d1._last_seq = 99
            ssrc_map[1001] = 33  # unauthorized
            sender.send(make_rtp_packet(2, ssrc=1001))
            self.assertIs(gate.revoke_user(99), BarrierState.COMMITTED)
            self.assertEqual(d1._cached_id, 33)
            self.assertEqual(d1._last_seq, -1)

            # Router absent -> dirty entry persists until router ready
            router_holder[0] = None
            ssrc_map[1001] = 44  # unauthorized
            sender.send(make_rtp_packet(3, ssrc=1001))
            self.assertIs(gate.revoke_user(99), BarrierState.COMMITTED)
            self.assertIn(1001, gate._dirty_decoder_ssrcs)
            r2 = _FakeRouter()
            d2 = _FakeDecoder(33)
            r2.decoders[1001] = d2
            router_holder[0] = r2
            self.assertIs(gate.authorize_user(44, 100)[0], BarrierState.COMMITTED)
            self.assertEqual(d2._cached_id, 44)
            self.assertNotIn(1001, gate._dirty_decoder_ssrcs)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_28_concurrent_revoke_during_committing_10x(self):
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            try:
                in_comm = threading.Event()
                rel_comm = threading.Event()
                reader._before_apply_hook = lambda req: (
                    (in_comm.set(), rel_comm.wait(timeout=1.0))
                    if req.kind == "authorize" and req.user_id == 11
                    else None
                )
                out: list[BarrierState] = []
                t = threading.Thread(
                    target=lambda: out.append(gate.authorize_user(11, 100, timeout=1.5)[0]),
                    daemon=True,
                )
                t.start()
                self.assertTrue(in_comm.wait(timeout=1.0))
                gate.revoke_user_sync(11)
                rel_comm.set()
                t.join(timeout=1.5)
                self.assertEqual(out, [BarrierState.REVOKED])
                self.assertNotIn(11, gate._allowed_users)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_29_timeout_exception_pause_reconnect_close(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        try:
            st_exc, _g, _e = gate.authorize_user(11, 100, inject_exc=True)
            self.assertIs(st_exc, BarrierState.FAILED)
            self.assertNotIn(11, gate._allowed_users)

            # Hold reader inside a dummy barrier so req_r and req_p are deterministically PENDING
            blk_hit = threading.Event()
            blk_rel = threading.Event()
            reader._before_apply_hook = lambda req: (
                (blk_hit.set(), blk_rel.wait(timeout=1.5)) if req.kind == "drain_noop" else None
            )
            t_blk = threading.Thread(
                target=lambda: reader.submit_barrier(
                    kind="drain_noop", user_id=None, expected_control_gen=0,
                    expected_transport_id=gate._transport_id, expected_session_token=gate._session_token,
                    apply_fn=lambda _r, _t: BarrierState.COMMITTED,
                    timeout=2.0,
                ),
                daemon=True,
            )
            t_blk.start()
            self.assertTrue(blk_hit.wait(timeout=1.0))

            req_r = reader.enqueue_barrier(
                kind="authorize", user_id=11, expected_control_gen=0,
                expected_transport_id=gate._transport_id, expected_session_token=gate._session_token,
                apply_fn=lambda _r, _t: BarrierState.COMMITTED,
            )
            gate.bump_transport_epoch("reconnect")
            self.assertIs(req_r.get_state(), BarrierState.FAILED)
            self.assertEqual(req_r.resolve_count, 1)
            blk_rel.set()
            t_blk.join(timeout=1.0)

            blk_hit.clear()
            blk_rel.clear()
            t_blk2 = threading.Thread(
                target=lambda: reader.submit_barrier(
                    kind="drain_noop", user_id=None, expected_control_gen=0,
                    expected_transport_id=gate._transport_id, expected_session_token=gate._session_token,
                    apply_fn=lambda _r, _t: BarrierState.COMMITTED,
                    timeout=2.0,
                ),
                daemon=True,
            )
            t_blk2.start()
            self.assertTrue(blk_hit.wait(timeout=1.0))

            req_p = reader.enqueue_barrier(
                kind="authorize", user_id=11, expected_control_gen=0,
                expected_transport_id=gate._transport_id, expected_session_token=gate._session_token,
                apply_fn=lambda _r, _t: BarrierState.COMMITTED,
            )
            reader.pause()
            self.assertIs(req_p.get_state(), BarrierState.FAILED)
            self.assertEqual(req_p.resolve_count, 1)
            blk_rel.set()
            t_blk2.join(timeout=1.0)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_30_heterogeneous_batch_fifo(self):
        hit = threading.Event()
        rel = threading.Event()

        def _wrap_hold(rs):
            orig_recv = rs.recv

            class _HoldSock:
                def __getattr__(self, name):
                    return getattr(rs, name)

                def fileno(self) -> int:
                    return rs.fileno()

                def recv(self, n: int) -> bytes:
                    if not hit.is_set():
                        hit.set()
                        rel.wait(timeout=1.5)
                    return orig_recv(n)

            return _HoldSock()

        sender, recv_sock, state, reader, gate = _start_connected_gate(
            {1001: 11, 2002: 22, 3003: 33}, sock_wrapper=_wrap_hold
        )
        try:
            sender.send(make_rtp_packet(1, ssrc=1001))
            self.assertTrue(hit.wait(timeout=1.0))
            tid, stok = gate._transport_id, gate._session_token
            _k1, cgen_11, _t1, _s1 = gate.prepare_authorize(11, 100)
            _k2, cgen_22, _t2, _s2 = gate.prepare_authorize(22, 100)
            _k3, cgen_33, _t3, _s3 = gate.prepare_authorize(33, 100)
            gate.revoke_user_sync(33)
            # In global monotonic mode (P0.17-H), r_a1 will receive _control_gen_seq + 1.
            expected_cgen_after_a1 = gate._control_gen_seq + 1
            r_a1 = reader.enqueue_barrier(
                kind="authorize", user_id=11, expected_control_gen=cgen_11,
                expected_transport_id=tid, expected_session_token=stok,
                apply_fn=gate.make_authorize_apply_fn(11, 100, cgen_11, tid, stok),
            )
            r_b1 = reader.enqueue_barrier(
                kind="authorize", user_id=22, expected_control_gen=cgen_22,
                expected_transport_id=tid, expected_session_token=stok,
                apply_fn=gate.make_authorize_apply_fn(22, 100, cgen_22, tid, stok),
            )
            r_a2 = reader.enqueue_barrier(
                kind="change_dest", user_id=11, expected_control_gen=expected_cgen_after_a1,
                expected_transport_id=tid, expected_session_token=stok,
                apply_fn=gate.make_authorize_apply_fn(11, 200, expected_cgen_after_a1, tid, stok),
            )
            r_c1 = reader.enqueue_barrier(
                kind="authorize", user_id=33, expected_control_gen=cgen_33,
                expected_transport_id=tid, expected_session_token=stok,
                apply_fn=gate.make_authorize_apply_fn(33, 100, cgen_33, tid, stok),
            )
            rel.set()
            for r in (r_a1, r_b1, r_a2, r_c1):
                self.assertTrue(r.done_event.wait(timeout=1.5))
                self.assertEqual(r.resolve_count, 1)
            self.assertEqual(
                [r.get_state() for r in (r_a1, r_b1, r_a2, r_c1)],
                [BarrierState.COMMITTED, BarrierState.COMMITTED, BarrierState.COMMITTED, BarrierState.REVOKED],
            )
            self.assertEqual(gate._user_text_channel.get(11), 200)
            self.assertEqual(gate._user_text_channel.get(22), 100)
            self.assertNotIn(33, gate._allowed_users)
        finally:
            rel.set()
            _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-31 (Mandatory Fix 1): Exhaustive 65,536 partition & no false restarts ──
    def test_T_P017_31_no_false_restart_on_old_packets_and_full_65536_partition(self):
        tr = RTPSequenceTracker()
        for seq in range(0, 1001):
            ext, cls = tr.update(seq)
            if seq == 0:
                self.assertEqual((ext, cls), (0, "initial"))
        wm = tr.current_ext_seq
        self.assertEqual(wm, 1000)

        # Reviewer's exact repro: 800, 801, 802 MUST all be too_old_out_of_window and REJECTED
        for old_seq in (800, 801, 802):
            ext, cls = tr.update(old_seq)
            self.assertEqual(cls, "too_old_out_of_window", f"seq={old_seq}")
            self.assertFalse(RTPAdmissionPolicy.should_admit(ext, cls, wm)[0])
        self.assertEqual(tr.max_ext_seq, 1000)

        # Exhaustive classification across all 65,536 possible seq16 values (cycles=1 so no pre_initial_cycle)
        tr_c1 = RTPSequenceTracker()
        tr_c1.update(65530)
        tr_c1.update(1000)  # wraps cleanly -> cycles=65536, max_seq=1000
        # Populate the 127 preceding packets so seen_mask has bits 0..127 set
        for s in range(1001 - REPLAY_WINDOW, 1001):
            tr_c1.update(s)

        counts: dict[str, int] = {}
        for seq16 in range(65536):
            clone = RTPSequenceTracker()
            clone.initialized = tr_c1.initialized
            clone.base_seq = tr_c1.base_seq
            clone.max_seq = tr_c1.max_seq
            clone.cycles = tr_c1.cycles
            clone.max_ext_seq = tr_c1.max_ext_seq
            clone.seen_mask = tr_c1.seen_mask
            _ext, cls = clone.update(seq16)
            counts[cls] = counts.get(cls, 0) + 1

        self.assertEqual(sum(counts.values()), 65536)
        self.assertEqual(counts.get("duplicate", 0), REPLAY_WINDOW)  # 128
        self.assertEqual(counts.get("in_order", 0), MAX_DROPOUT - 1)  # 2,999
        self.assertEqual(counts.get("discontinuity_probation", 0), MAX_LATE_BACK - MAX_DROPOUT)  # 29,768
        self.assertEqual(counts.get("too_old_out_of_window", 0), MAX_LATE_BACK - REPLAY_WINDOW + 1)  # 32,641
        self.assertEqual(counts.get("restart_confirmed", 0), 0)

        # Forward jump of 4 consecutive packets only emits discontinuity_detected, STILL rejected by default
        tr_d = RTPSequenceTracker()
        wm_d, _ = tr_d.update(100)
        results = [tr_d.update(20000 + i)[1] for i in range(4)]
        self.assertEqual(
            results,
            ["discontinuity_probation", "discontinuity_probation", "discontinuity_probation", "discontinuity_detected"],
        )
        self.assertFalse(RTPAdmissionPolicy.should_admit(tr_d.max_ext_seq, "discontinuity_detected", wm_d)[0])

    # ── T-P017-32 (Mandatory Fix 2): Bound timeout compensation never revokes newer auth ──
    def test_T_P017_32_stale_timeout_compensation_never_revokes_newer_auth_10x(self):
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            try:
                # 1) Create req1 that reaches COMMITTING and pauses; let timeout fire cleanly.
                hit_comm = threading.Event()
                rel_comm = threading.Event()
                reader._before_apply_hook = lambda r: (
                    (hit_comm.set(), rel_comm.wait(timeout=1.5)) if r.req_id == 1 else None
                )
                req1_holder: list[BarrierRequest | None] = [None]
                req1_out: list[BarrierState] = []

                def run_req1() -> None:
                    resets: list = []
                    kind, cgen, tid, stok = gate.prepare_authorize(11, 100)
                    st, r = reader.submit_barrier(
                        kind=kind,
                        user_id=11,
                        expected_control_gen=cgen,
                        expected_transport_id=tid,
                        expected_session_token=stok,
                        apply_fn=gate.make_authorize_apply_fn(11, 100, cgen, tid, stok, resets_out=resets),
                        timeout=0.08,
                        on_timeout_compensate=gate._compensate_timeout,
                    )
                    req1_holder[0] = r
                    req1_out.append(st)

                t1 = threading.Thread(target=run_req1, daemon=True)
                t1.start()
                self.assertTrue(hit_comm.wait(timeout=1.0))
                t1.join(timeout=1.0)
                rel_comm.set()
                # Wait until req1 finishes as REVOKED (zero transient activation!)
                self.assertTrue(req1_holder[0].done_event.wait(timeout=1.0))
                self.assertIn(req1_holder[0].get_state(), {BarrierState.REVOKED, BarrierState.CANCELLED})
                self.assertNotIn(11, gate._allowed_users)

                # 2) New legitimate authorization req2 succeeds!
                reader._before_apply_hook = None
                st2, _g2, _e2 = gate.authorize_user(11, 200, timeout=1.0)
                self.assertIs(st2, BarrierState.COMMITTED)
                self.assertIn(11, gate._allowed_users)

                # 3) Replaying stale timeout compensation for req1 MUST be a strict NO-OP on req2!
                gate._compensate_timeout(req1_holder[0])
                self.assertIn(11, gate._allowed_users)
                self.assertEqual(gate._user_text_channel.get(11), 200)

                # 4) Even if req1 had ALREADY committed before timeout compensation ran,
                #    once req2 replaces it, compensating req1 MUST NOT revoke req2!
                fake_committed_old = BarrierRequest(
                    req_id=999,
                    kind="authorize",
                    user_id=11,
                    expected_control_gen=0,
                    expected_transport_id=gate._transport_id,
                    expected_session_token=gate._session_token,
                    apply_fn=lambda _r, _t: BarrierState.COMMITTED,
                    state=BarrierState.COMMITTED,
                    resolve_count=1,
                )
                gate._compensate_timeout(fake_committed_old)
                self.assertIn(11, gate._allowed_users)
                self.assertEqual(gate._user_text_channel.get(11), 200)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-33 (Mandatory Fix 3): Post-reset revalidation fails closed on failure or race ──
    def test_T_P017_33_post_reset_failure_or_concurrent_reassignment_drops_packet_10x(self):
        # Subcase A: reset fails (router returns None) -> packet dropped fail-closed!
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate(
                {1001: 11}, router_getter=lambda: None
            )
            got: list[int] = []
            gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
            try:
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                # Mark 1001 dirty; router_getter returns None so reset fails.
                with gate._lock:
                    gate._mark_dirty_locked(1001, 11)
                sender.send(make_rtp_packet(10, ssrc=1001))
                self.assertIs(gate.revoke_user(99), BarrierState.COMMITTED)
                self.assertEqual(got, [])
                self.assertGreaterEqual(gate.dropped_post_reset_revalidation, 1)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

        # Subcase B: concurrent revocation while _flush_dirty_reset() is outside lock -> packet dropped!
        for _ in range(10):
            router = _FakeRouter()
            router.decoders[1001] = _FakeDecoder(11)
            sender, recv_sock, _st, reader, gate = _start_connected_gate(
                {1001: 11}, router_getter=lambda: router
            )
            got: list[int] = []
            gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
            armed = threading.Event()
            in_reset = threading.Event()
            rel_reset = threading.Event()
            orig_flush = gate._flush_dirty_reset

            def slow_flush(ssrc, exp_uid, dseq):
                ok = orig_flush(ssrc, exp_uid, dseq)
                if armed.is_set() and exp_uid == 11 and not in_reset.is_set():
                    in_reset.set()
                    rel_reset.wait(timeout=1.5)
                return ok

            gate._flush_dirty_reset = slow_flush
            try:
                self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
                with gate._lock:
                    gate._mark_dirty_locked(1001, 11)
                armed.set()
                sender.send(make_rtp_packet(10, ssrc=1001))
                self.assertTrue(in_reset.wait(timeout=1.0))
                # Concurrent revoke during post-lock reset window!
                gate.revoke_user_sync(11)
                rel_reset.set()
                self.assertIs(gate.revoke_user(99), BarrierState.COMMITTED)
                self.assertEqual(got, [])
                self.assertGreaterEqual(gate.dropped_post_reset_revalidation, 1)
            finally:
                rel_reset.set()
                _stop_connected_gate(sender, recv_sock, reader)

    # ── U1: SewyVoiceConnectionState real lifecycle + bounded maps + async non-blocking ──
    def test_U1_sewy_voice_connection_state_lifecycle_and_async_barrier(self):
        class _FakeVC:
            def __init__(self):
                self._ssrc_to_id = {1001: 11}
                self._reader = vs.MISSING
                self.channel = None

            def stop(self) -> None:
                pass

            def cleanup(self) -> None:
                pass

        vcs = SewyVoiceConnectionState(_FakeVC())
        peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        peer.bind(("127.0.0.1", 0))
        try:
            self.assertFalse(vcs._orig_reader.is_alive())
            self.assertIsInstance(vcs._socket_reader, BarrierSocketReader)
            self.assertTrue(vcs._socket_reader.is_alive())
            self.assertEqual(len(vcs._socket_reader._callbacks), 1)

            vcs._create_socket()
            # Unbound socket fails closed cleanly
            st_unbound, _g, _e = vcs._transport_gate.authorize_user(11, 100, timeout=0.3)
            self.assertIs(st_unbound, BarrierState.FAILED)

            # Connect like gateway.py:299
            vcs.socket.connect(peer.getsockname())
            wake_r, wake_w = vcs._socket_reader._wake_r, vcs._socket_reader._wake_w

            async def _check_async_and_close() -> None:
                st, _g, _e = await vcs._transport_gate.authorize_user_async(11, 100, timeout=1.0)
                self.assertIs(st, BarrierState.COMMITTED)
                await vcs.soft_disconnect()
                self.assertNotIn(11, vcs._transport_gate._allowed_users)
                vcs._create_socket()
                vcs._disconnected.set()
                await vcs.disconnect(wait=True)

            asyncio.run(_check_async_and_close())
            self.assertFalse(vcs._socket_reader.is_alive())
            self.assertEqual(wake_r.fileno(), -1)
            self.assertEqual(wake_w.fileno(), -1)

            # Delayed _end.clear() race on original SocketReader
            delayed = vs.SocketReader(_StubState(None), start_paused=True)
            orig_run = delayed.run
            delayed.run = lambda: (time.sleep(0.03), orig_run())
            delayed.start()
            self.assertTrue(stop_original_socket_reader(delayed, timeout=1.0))
        finally:
            peer.close()

    def test_bounded_ssrc_eviction_preserves_authorized_users(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            {9000: 11}, max_tracked_ssrcs=20
        )
        try:
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            for ssrc in range(1, 50):
                gate._ssrc_to_id[ssrc] = 1000 + ssrc
                sender.send(make_rtp_packet(1, ssrc=ssrc))
            sender.send(make_rtp_packet(1, ssrc=9000))
            self.assertIs(gate.revoke_user(99), BarrierState.COMMITTED)
            self.assertLessEqual(len(gate._trackers), 20)
            self.assertGreater(gate.evicted_ssrcs, 0)
            self.assertIn(9000, gate._trackers)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_translator_session_add_user_async_preserves_p013(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})

        class _FakeConn:
            _transport_gate = gate

        fake_vc = types.SimpleNamespace(
            _connection=_FakeConn(),
            is_connected=lambda: True,
            channel=types.SimpleNamespace(id=555),
            is_playing=lambda: False,
            is_paused=lambda: False,
            listen=lambda _s: None,
            stop_listening=lambda: None,
            is_listening=lambda: False,
        )
        vsm = VoiceSessionManager()
        vsm.voice_clients[777] = fake_vc
        bot = types.SimpleNamespace()
        session = TranslatorSession(777, bot, session_manager=vsm)
        session.voice_client = fake_vc
        session._listening_active = True

        async def _run() -> None:
            ok1 = await session.add_user_async(11, text_channel_id=100)
            self.assertTrue(ok1)
            fences1 = gate.fences_submitted
            gen1 = session.get_user_consent_generation(11)
            # Same text_channel_id -> P0.13 no-op (no new fence, same gen)
            ok2 = await session.add_user_async(11, text_channel_id=100)
            self.assertTrue(ok2)
            self.assertEqual(gate.fences_submitted, fences1)
            self.assertEqual(session.get_user_consent_generation(11), gen1)
            # Different text_channel_id -> new barrier + gen bump
            ok3 = await session.add_user_async(11, text_channel_id=200)
            self.assertTrue(ok3)
            self.assertEqual(gate.fences_submitted, fences1 + 1)
            self.assertEqual(session.get_user_consent_generation(11), gen1 + 1)
            session.remove_user(11)
            self.assertNotIn(11, gate._allowed_users)

        try:
            asyncio.run(_run())
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    # ── T-P017-34..41: Ronda 2 correctiva (E/F/G, P1.23, P1.24, P1.25, STT/DB/TTS spy) ──
    def test_T_P017_34_wrapped_client_preserves_hook_speaking_and_receive(self):
        from utils.voice_transport_gate import build_sewy_voice_recv_client_cls

        events: list[tuple[int, int]] = []

        async def _fake_hook(ws_self, msg):
            if msg.get("op") == 5:
                d = msg["d"]
                vc_obj = ws_self._connection.voice_client
                uid, ssrc = int(d["user_id"]), d["ssrc"]
                vc_obj._add_ssrc(uid, ssrc)
                events.append((uid, ssrc))

        class _BaseFakeVRC:
            def __init__(self, client, channel):
                self.client = client
                self.channel = channel
                self._connection = self.create_connection_state()
                self._ssrc_to_id = {}
                self._id_to_ssrc = {}
                self._reader = vs.MISSING

            def create_connection_state(self):
                return vs.VoiceConnectionState(self, hook=_fake_hook)

            def _add_ssrc(self, user_id, ssrc):
                self._ssrc_to_id[ssrc] = user_id
                self._id_to_ssrc[user_id] = ssrc

            def _remove_ssrc(self, *, user_id):
                s = self._id_to_ssrc.pop(user_id, None)
                if s is not None:
                    self._ssrc_to_id.pop(s, None)

        wrapped_cls = build_sewy_voice_recv_client_cls(_BaseFakeVRC)
        vc = wrapped_cls(types.SimpleNamespace(), types.SimpleNamespace())
        sender, recv_sock = make_connected_udp_pair()
        try:
            self.assertIs(vc._connection.hook, _fake_hook)
            gate = vc._connection._transport_gate
            self.assertIs(gate._ssrc_to_id, vc._ssrc_to_id)
            vc._connection.socket = recv_sock
            vc._reader = types.SimpleNamespace(packet_router=_FakeRouter())
            vc._socket_reader = vc._connection._socket_reader
            vc._socket_reader.resume()
            gate.begin_session_sync(1)

            ws_stub = types.SimpleNamespace(_connection=vc._connection)
            asyncio.run(_fake_hook(ws_stub, {"op": 5, "d": {"user_id": "11", "ssrc": 1001, "speaking": 1}}))
            self.assertEqual(vc._ssrc_to_id, {1001: 11})
            self.assertEqual(events, [(11, 1001)])

            got: list[int] = []
            got_ev = threading.Event()
            gate.add_socket_listener(lambda d: (got.append(parse_seq_ssrc(d)[0]), got_ev.set()))
            self.assertIs(gate.authorize_user(11, 100)[0], BarrierState.COMMITTED)
            sender.send(make_rtp_packet(7, ssrc=1001))
            self.assertTrue(got_ev.wait(timeout=1.5))
            self.assertEqual(got, [7])
            self.assertEqual(gate.dropped_unknown_ssrc, 0)
        finally:
            vc._connection._socket_reader.stop()
            vc._connection._socket_reader.join(timeout=1.0)
            sender.close()
            recv_sock.close()

    def test_T_P017_35_timeout_after_apply_mutation_never_leaks_or_returns_committing_10x(self):
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            got: list[int] = []
            gate.add_socket_listener(lambda d: got.append(parse_seq_ssrc(d)[0]))
            try:
                # Hold reader inside COMMITTING right BEFORE apply_fn acquires gate._lock.
                in_comm = threading.Event()
                rel_comm = threading.Event()
                reader._before_apply_hook = lambda r: (
                    (in_comm.set(), rel_comm.wait(timeout=1.5)) if r.kind == "authorize" else None
                )
                out: list[BarrierState] = []

                def _run() -> None:
                    st, _g, _e = gate.authorize_user(11, 100, timeout=0.06)
                    out.append(st)

                t = threading.Thread(target=_run, daemon=True)
                t.start()
                self.assertTrue(in_comm.wait(timeout=1.0))
                t.join(timeout=1.0)
                rel_comm.set()

                # Must return terminal CANCELLED (NEVER COMMITTING or COMMITTED)!
                self.assertEqual(out, [BarrierState.CANCELLED])
                self.assertNotIn(11, gate._allowed_users)
                sender.send(make_rtp_packet(1, ssrc=1001))
                self.assertIs(gate.revoke_user(99), BarrierState.COMMITTED)
                self.assertEqual(got, [])
            finally:
                rel_comm.set()
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_36_timeout_around_committed_bound_compensation_10x(self):
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            try:
                # Case A: req1 actually finishes COMMITTED right as timeout fires ->
                # _compensate_timeout MUST revoke req1 and return CANCELLED (never COMMITTED!).
                kind, cgen, tid, stok = gate.prepare_authorize(11, 100)
                apply_fn = gate.make_authorize_apply_fn(11, 100, cgen, tid, stok)
                req1 = reader.enqueue_barrier(
                    kind=kind,
                    user_id=11,
                    expected_control_gen=cgen,
                    expected_transport_id=tid,
                    expected_session_token=stok,
                    apply_fn=apply_fn,
                )
                self.assertTrue(req1.done_event.wait(timeout=1.0))
                self.assertIs(req1.get_state(), BarrierState.COMMITTED)
                self.assertIn(11, gate._allowed_users)
                comp_state = gate._compensate_timeout(req1)
                self.assertIs(comp_state, BarrierState.CANCELLED)
                self.assertNotIn(11, gate._allowed_users)

                # Case B: req2 succeeds; replaying stale req1 compensation MUST NOT revoke req2!
                st2, _g2, _e2 = gate.authorize_user(11, 200)
                self.assertIs(st2, BarrierState.COMMITTED)
                self.assertIn(11, gate._allowed_users)
                gate._compensate_timeout(req1)
                self.assertIn(11, gate._allowed_users)
                self.assertEqual(gate._user_text_channel.get(11), 200)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_37_stale_reset_after_reassignment_never_restores_old_id_10x(self):
        for _ in range(10):
            router = _FakeRouter()
            dec = _FakeDecoder(11)
            router.decoders[1001] = dec
            ssrc_map = {1001: 11}
            sender, recv_sock, _st, reader, gate = _start_connected_gate(
                ssrc_map, router_getter=lambda: router
            )
            try:
                # 0) Establish initial mapping 1001 -> 11.
                gate.notify_ssrc_mapping(11, 1001)
                # 1) Create a stale reset ticket for old owner 11 (dirty_seq=1).
                with gate._lock:
                    old_dseq = gate._mark_dirty_locked(1001, 11)
                # 2) Reassign SSRC 1001 -> 33 and execute new reset (dirty_seq=2).
                gate.notify_ssrc_mapping(33, 1001)
                self.assertEqual(dec._cached_id, 33)
                self.assertEqual(gate._dirty_decoder_ssrcs, {})
                # 3) Late completion of old reset MUST be skipped without touching decoder!
                skips_before = gate.reset_skipped_stale
                ok_stale = gate._flush_dirty_reset(1001, 11, old_dseq)
                self.assertTrue(ok_stale)
                self.assertGreater(gate.reset_skipped_stale, skips_before)
                self.assertEqual(dec._cached_id, 33)
                self.assertEqual(gate._ssrc_to_id.get(1001), 33)
                self.assertEqual(gate._dirty_decoder_ssrcs, {})
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_38_remove_socket_listener_bound_methods(self):
        class _DummyReader:
            def callback(self, _data: bytes) -> None:
                pass

        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        try:
            r1 = _DummyReader()
            r2 = _DummyReader()
            # Separate bound method accesses are distinct Python objects (`is` is False).
            self.assertIsNot(r1.callback, r1.callback)
            gate.add_socket_listener(r1.callback)
            gate.remove_socket_listener(r1.callback)
            self.assertIsNone(gate._downstream_cb)

            # Late removal of r1.callback MUST NOT remove r2.callback.
            gate.add_socket_listener(r2.callback)
            gate.remove_socket_listener(r1.callback)
            self.assertIsNotNone(gate._downstream_cb)
            self.assertIs(gate._downstream_cb.__self__, r2)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_39_all_auxiliary_maps_bounded_and_active_saturation(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            {}, max_tracked_ssrcs=32
        )
        try:
            # 1) Register 1,000 inactive SSRCs via notify_ssrc_mapping().
            for i in range(1, 1001):
                gate.notify_ssrc_mapping(10_000 + i, i)
            self.assertLessEqual(len(gate._trackers), 32)
            self.assertLessEqual(len(gate._ssrc_last_seen_seq), 32)
            self.assertLessEqual(len(gate._last_mapped_user_by_ssrc), 32)
            self.assertLessEqual(len(gate._min_ext_seq_by_user_ssrc), 32)
            self.assertLessEqual(len(gate._dirty_decoder_ssrcs), 32)

            # 2) Saturate with 32 AUTHORIZED SSRCs -> active users MUST NOT be evicted!
            gate.bump_transport_epoch("reset_test")
            gate._ssrc_to_id.clear()
            for i in range(1, 33):
                gate._ssrc_to_id[i] = i
                gate.notify_ssrc_mapping(i, i)
                self.assertIs(gate.authorize_user(i, 100)[0], BarrierState.COMMITTED)
            # Send unauthorized 33rd SSRC -> rejected fail-closed without evicting 1..32.
            gate.notify_ssrc_mapping(9999, 9999)
            self.assertGreaterEqual(gate.dropped_ssrc_cap_saturated, 1)
            for i in range(1, 33):
                self.assertIn(i, gate._allowed_users)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_40_reconnect_desync_reconciled_in_listen_and_translate(self):
        from modules.music_player import MusicPlayer

        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        try:
            fake_vc = types.SimpleNamespace(
                _connection=types.SimpleNamespace(_transport_gate=gate),
                is_connected=lambda: True,
                channel=types.SimpleNamespace(id=555),
                is_playing=lambda: False,
                is_paused=lambda: False,
                listen=lambda _s: None,
                stop_listening=lambda: None,
                is_listening=lambda: False,
            )
            vsm = VoiceSessionManager()
            vsm.voice_clients[777] = fake_vc

            # Translator reconciliation
            bot = types.SimpleNamespace()
            session = TranslatorSession(777, bot, session_manager=vsm)
            session.voice_client = fake_vc
            session._listening_active = True

            async def _run() -> None:
                self.assertTrue(await session.add_user_async(11, text_channel_id=100))
                fences_before = gate.fences_submitted
                # Normal idempotent re-auth (no reconnect): no new barrier (P0.13).
                self.assertTrue(await session.add_user_async(11, text_channel_id=100))
                self.assertEqual(gate.fences_submitted, fences_before)

                # Reconnect clears gate authorizations (bump_transport_epoch).
                gate.bump_transport_epoch("reconnect")
                self.assertNotIn(11, gate._allowed_users)
                # Same-destination re-entry MUST detect desync and emit a new barrier!
                self.assertTrue(await session.add_user_async(11, text_channel_id=100))
                self.assertGreater(gate.fences_submitted, fences_before)
                self.assertIn(11, gate._allowed_users)

                # MusicPlayer _has_active_valid_listen_session also detects desync.
                mp = MusicPlayer(bot, session_manager=vsm)
                mp.voice_clients[777] = fake_vc
                vr = VoiceReceiver(voice_client=fake_vc, guild_id=777, session_manager=vsm)
                vr._sink = DiscordAudioSink(allowed_users={11})
                vr._state = "ACTIVE"
                vr._session_token = 1
                vr._allowed_users = {11}
                mp.voice_receivers[777] = vr
                mp.voice_command_mode[777] = {11: True}
                mp._voice_command_tasks[(777, 11)] = asyncio.create_task(asyncio.sleep(10))
                vsm._active_owners[777] = "voice_commands"
                vsm._active_tokens[777] = 1
                self.assertTrue(mp._has_active_valid_listen_session(777, 11, 555))
                gate.bump_transport_epoch("reconnect")
                self.assertFalse(mp._has_active_valid_listen_session(777, 11, 555))
                mp._voice_command_tasks[(777, 11)].cancel()
                vr._sink.cleanup()

            asyncio.run(_run())
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_41_instrumented_stt_db_discord_tts_zero_effects(self):
        stt_calls = 0
        db_calls = 0
        discord_msgs = 0
        tts_enqueued = 0
        vc_play_calls = 0

        async def _fake_send(*_a, **_kw):
            nonlocal discord_msgs
            discord_msgs += 1

        async def _fake_save(*_a, **_kw):
            nonlocal db_calls
            db_calls += 1

        def _fake_transcribe(*_a, **_kw):
            nonlocal stt_calls
            stt_calls += 1
            return "texto", "es", 0.99

        def _fake_enqueue(*_a, **_kw):
            nonlocal tts_enqueued
            tts_enqueued += 1

        def _fake_play(*_a, **_kw):
            nonlocal vc_play_calls
            vc_play_calls += 1

        fake_vc = types.SimpleNamespace(play=_fake_play, is_connected=lambda: True)
        fake_bot = types.SimpleNamespace(
            get_channel=lambda _cid: types.SimpleNamespace(send=_fake_send),
            get_guild=lambda _gid: None,
        )
        session = TranslatorSession(777, fake_bot, session_manager=VoiceSessionManager())
        session.voice_client = fake_vc
        session._listening_active = True
        session._session_token = 5
        session._enqueue_tts = _fake_enqueue
        session.add_user(11, text_channel_id=100)
        stale_gen = session.get_user_consent_generation(11)
        session.remove_user(11)
        session.add_user(11, text_channel_id=100)  # re-authorized on a NEW generation

        with (
            patch("translator.manager.stt.transcribe", side_effect=_fake_transcribe),
            patch("translator.manager.save_translation", side_effect=_fake_save),
        ):
            asyncio.run(session._on_speech(11, b"\x00\x20" * 1920, consent_gen=stale_gen))

        self.assertEqual(stt_calls, 0)
        self.assertEqual(db_calls, 0)
        self.assertEqual(discord_msgs, 0)
        self.assertEqual(tts_enqueued, 0)
        self.assertEqual(vc_play_calls, 0)

    def test_T_P017_42_monotonic_control_gen_prevents_aba_after_prune(self):
        # 1) 10x: revoke + prune 1,024 inactive users while stale pending request resumes -> always REVOKED
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate(
                {1001: 11}, max_tracked_ssrcs=32
            )
            gate._max_tracked_users = 32
            try:
                kind, stale_cgen, tid, stok = gate.prepare_authorize(11, 100)
                self.assertEqual(kind, "authorize")
                self.assertGreater(stale_cgen, 0)
                apply_fn = gate.make_authorize_apply_fn(11, 100, stale_cgen, tid, stok)
                gate.revoke_user_sync(11)
                for uid in range(10_000, 11_024):
                    gate.revoke_user_sync(uid)
                with gate._lock:
                    self.assertIsNone(gate._user_control_gen.get(11))
                    self.assertGreaterEqual(gate._pruned_control_gen_watermark, stale_cgen)
                req = BarrierRequest(
                    req_id=999,
                    kind=kind,
                    user_id=11,
                    expected_control_gen=stale_cgen,
                    expected_transport_id=tid,
                    expected_session_token=stok,
                    apply_fn=apply_fn,
                )
                req.try_begin_committing()
                st_res = apply_fn(req, time.monotonic_ns())
                self.assertIs(st_res, BarrierState.REVOKED)
                self.assertNotIn(11, gate._allowed_users)
                self.assertEqual(gate.forwarded_packets, 0)

                # Fresh re-authorization after prune gets a strictly larger control_gen and commits.
                kind2, new_cgen, _tid2, _stok2 = gate.prepare_authorize(11, 100)
                self.assertEqual(kind2, "authorize")
                self.assertGreater(new_cgen, gate._pruned_control_gen_watermark)
                st_fresh, _cg_fresh, _em_fresh = gate.authorize_user(11, 100)
                self.assertIs(st_fresh, BarrierState.COMMITTED)
                self.assertIn(11, gate._allowed_users)
                # Stale request still cannot match after user re-entered the table.
                req2 = BarrierRequest(
                    req_id=1000,
                    kind=kind,
                    user_id=11,
                    expected_control_gen=stale_cgen,
                    expected_transport_id=tid,
                    expected_session_token=stok,
                    apply_fn=apply_fn,
                )
                req2.try_begin_committing()
                self.assertIs(apply_fn(req2, time.monotonic_ns()), BarrierState.REVOKED)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

        # 2) User with an in-flight authorize_user request is NEVER pruned by inactive-user churn.
        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            {1001: 11}, max_tracked_ssrcs=32
        )
        gate._max_tracked_users = 32
        try:
            in_comm = threading.Event()
            rel_comm = threading.Event()
            reader._before_apply_hook = lambda req: (
                (in_comm.set(), rel_comm.wait(timeout=1.5))
                if req.kind == "authorize" and req.user_id == 11
                else None
            )
            res: list[BarrierState] = []
            t = threading.Thread(
                target=lambda: res.append(gate.authorize_user(11, 100, timeout=2.0)[0]),
                daemon=True,
            )
            t.start()
            self.assertTrue(in_comm.wait(timeout=1.0))
            for uid in range(20_000, 21_024):
                gate.revoke_user_sync(uid)
            with gate._lock:
                self.assertIn(11, gate._user_control_gen)
                self.assertIn(11, gate._pending_auth_users)
            rel_comm.set()
            t.join(timeout=2.0)
            self.assertEqual(res, [BarrierState.COMMITTED])
            self.assertIn(11, gate._allowed_users)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_43_translator_transport_epoch_isolation_and_positive_control(self):
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        try:
            async def _run() -> None:
                counters = {"stt": 0, "tr": 0, "db": 0, "discord": 0, "tts_synth": 0, "tts_enq": 0}
                vsm = VoiceSessionManager()
                fake_vc = types.SimpleNamespace(
                    _connection=types.SimpleNamespace(_transport_gate=gate, _socket_reader=reader),
                    is_connected=lambda: True,
                    is_playing=lambda: False,
                    is_paused=lambda: False,
                    channel=types.SimpleNamespace(id=555),
                    play=lambda *_a, **_kw: None,
                )
                vsm.voice_clients[777] = fake_vc

                async def _send(*_a, **_kw):
                    counters["discord"] += 1

                fake_channel = types.SimpleNamespace(send=_send)
                fake_guild = types.SimpleNamespace(get_channel=lambda cid: fake_channel if cid == 100 else None)
                fake_bot = types.SimpleNamespace(get_guild=lambda gid: fake_guild if gid == 777 else None)

                session = TranslatorSession(777, fake_bot, session_manager=vsm)
                session.voice_client = fake_vc
                session._listening_active = True
                session._session_token = 1
                session._text_channel_id = 100
                session._authorized_voice_channel_id = None
                session._enqueue_tts = lambda *_a, **_kw: counters.__setitem__(
                    "tts_enq", counters["tts_enq"] + 1
                )

                async def _fake_settings(_uid):
                    return {"target_lang": "en", "save_history": 1, "voice_name": "test"}

                async def _fake_prompt(_uid):
                    return ""

                async def _fake_transcribe(*_a, **_kw):
                    counters["stt"] += 1
                    return {"text": "hola", "language": "es", "confidence": 0.99}

                async def _fake_translate(**_kw):
                    counters["tr"] += 1
                    return {"translated": "hello"}

                async def _fake_synth(*_a, **_kw):
                    counters["tts_synth"] += 1
                    return "dummy.mp3"

                async def _fake_save(**_kw):
                    counters["db"] += 1

                with (
                    patch("translator.manager.get_user_settings", side_effect=_fake_settings),
                    patch("translator.manager.build_whisper_prompt", side_effect=_fake_prompt),
                    patch("translator.manager.stt.preprocess_audio", return_value=bytearray(16)),
                    patch("translator.manager.stt.transcribe", side_effect=_fake_transcribe),
                    patch("translator.manager.tr.translate_text", side_effect=_fake_translate),
                    patch("translator.manager.tts.synthesize", side_effect=_fake_synth),
                    patch("translator.manager.save_translation", side_effect=_fake_save),
                ):
                    # 1) Authorize on epoch 1 -> positive spy control fires every effect once.
                    self.assertTrue(await session.add_user_async(11, text_channel_id=100))
                    gen1 = session.get_user_consent_generation(11)
                    fences_after_auth = gate.fences_submitted

                    # P0.13 idempotency preserved when user + dest + transport unchanged.
                    self.assertTrue(await session.add_user_async(11, text_channel_id=100))
                    self.assertEqual(gate.fences_submitted, fences_after_auth)
                    self.assertEqual(session.get_user_consent_generation(11), gen1)

                    await session._on_speech(11, bytearray(3200), consent_gen=gen1)
                    self.assertEqual(
                        counters,
                        {"stt": 1, "tr": 1, "db": 1, "discord": 1, "tts_synth": 1, "tts_enq": 1},
                    )

                    # 2) bump_transport_epoch() blocks stale callback immediately (all effects 0).
                    counters.update({k: 0 for k in counters})
                    gate.bump_transport_epoch("reconnect")
                    await session._on_speech(11, bytearray(3200), consent_gen=gen1)
                    self.assertEqual(
                        counters,
                        {"stt": 0, "tr": 0, "db": 0, "discord": 0, "tts_synth": 0, "tts_enq": 0},
                    )

                    # 3) Re-auth same user & same dest on new epoch bumps consent_gen; stale gen1 still 0, gen2 -> 1.
                    self.assertTrue(await session.add_user_async(11, text_channel_id=100))
                    gen2 = session.get_user_consent_generation(11)
                    self.assertGreater(gen2, gen1)
                    await session._on_speech(11, bytearray(3200), consent_gen=gen1)
                    self.assertEqual(
                        counters,
                        {"stt": 0, "tr": 0, "db": 0, "discord": 0, "tts_synth": 0, "tts_enq": 0},
                    )
                    await session._on_speech(11, bytearray(3200), consent_gen=gen2)
                    self.assertEqual(
                        counters,
                        {"stt": 1, "tr": 1, "db": 1, "discord": 1, "tts_synth": 1, "tts_enq": 1},
                    )

            asyncio.run(_run())
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_44_listen_transport_epoch_isolation_and_positive_control(self):
        import numpy as np

        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        try:
            async def _run() -> None:
                vsm = VoiceSessionManager()
                fake_vc = types.SimpleNamespace(
                    _connection=types.SimpleNamespace(_transport_gate=gate, _socket_reader=reader),
                    is_connected=lambda: True,
                    channel=types.SimpleNamespace(id=555),
                    guild=types.SimpleNamespace(id=777),
                )
                vsm.voice_clients[777] = fake_vc

                vr = VoiceReceiver(voice_client=fake_vc, guild_id=777, session_manager=vsm)
                vr._sink = DiscordAudioSink(
                    allowed_users={11}, endpointing_config=VOICE_COMMANDS_ENDPOINTING_CONFIG
                )
                vr._state = "ACTIVE"
                vr._session_token = 1
                self.assertTrue(await vr.authorize_user_async(11))

                def _feed_frames(uid: int, amp: int, active_frames: int, silence_frames: int, t0: float) -> float:
                    active = struct.pack("<h", amp) * 1920  # 20ms stereo 48kHz int16 = 3,840 B
                    silence = b"\x00" * 3840
                    u = types.SimpleNamespace(id=uid)
                    ts = t0
                    for _ in range(active_frames):
                        vr._sink.write(u, types.SimpleNamespace(pcm=active), now_ts=ts)
                        ts += 0.02
                    for _ in range(silence_frames):
                        vr._sink.write(u, types.SimpleNamespace(pcm=silence), now_ts=ts)
                        ts += 0.02
                    return ts

                stt_calls = 0

                async def _capture_with_stt_spy() -> np.ndarray | None:
                    nonlocal stt_calls
                    arr = await vr.capture_utterance_audio(11, max_wait_s=0.08)
                    if arr is not None:
                        stt_calls += 1
                    return arr

                # 1) Feed old utterance (28 active frames 0x2000 + 45 silence) and leave queued.
                ts = _feed_frames(11, 0x2000, 28, 45, 1.0)
                old_bytes = vr._sink.get_buffer_size(11)
                old_gen = vr._sink.get_user_generation(11)
                self.assertGreaterEqual(old_bytes, 107_520)

                # 2) bump_transport_epoch() blocks pre-reauth capture and purges stale PCM.
                gate.bump_transport_epoch("reconnect")
                self.assertIsNone(await _capture_with_stt_spy())
                self.assertEqual(stt_calls, 0)
                self.assertEqual(vr._sink.get_buffer_size(11), 0)

                # 3) Reauthorize WITHOUT any new audio -> MUST return None, 0 bytes, bumped gen, 0 STT!
                self.assertTrue(await vr.authorize_user_async(11))
                self.assertEqual(vr._sink.get_buffer_size(11), 0)
                self.assertGreater(vr._sink.get_user_generation(11), old_gen)
                self.assertIsNone(await _capture_with_stt_spy())
                self.assertEqual(stt_calls, 0)

                # 4) Even when bump_transport_epoch() is followed IMMEDIATELY by reauth (skipping pre-reauth capture),
                #    authorize_user_async() itself MUST wipe stale utterance and bump gen!
                ts = _feed_frames(11, 0x2000, 28, 45, ts + 1.0)
                gen_before_direct = vr._sink.get_user_generation(11)
                self.assertGreaterEqual(vr._sink.get_buffer_size(11), 107_520)
                gate.bump_transport_epoch("reconnect_direct")
                self.assertTrue(await vr.authorize_user_async(11))
                self.assertEqual(vr._sink.get_buffer_size(11), 0)
                self.assertGreater(vr._sink.get_user_generation(11), gen_before_direct)
                self.assertIsNone(await _capture_with_stt_spy())
                self.assertEqual(stt_calls, 0)

                # 5) Now inject DISTINGUISHABLE new PCM (16 active frames 0x4000 + 45 silence) and verify ONLY new arrives.
                _feed_frames(11, 0x4000, 16, 45, ts + 2.0)
                arr_new = await _capture_with_stt_spy()
                self.assertIsInstance(arr_new, np.ndarray)
                self.assertEqual(stt_calls, 1)
                # Old 28-frame 0x2000 utterance would be ~8,960 samples @ ~0.25 abs mean;
                # New 16-frame 0x4000 utterance is ~5,120 samples @ ~0.50 abs mean!
                self.assertLess(arr_new.size, 7_000)
                self.assertGreater(arr_new.size, 4_000)
                self.assertGreater(float(np.mean(np.abs(arr_new))), 0.40)

                vr._sink.cleanup()

            asyncio.run(_run())
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_47_listen_partial_preroll_other_user_idempotency_and_music_player(self):
        import numpy as np
        from modules.music_player import MusicPlayer

        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11, 2002: 22})
        try:
            async def _run() -> None:
                vsm = VoiceSessionManager()
                fake_vc = types.SimpleNamespace(
                    _connection=types.SimpleNamespace(_transport_gate=gate, _socket_reader=reader),
                    is_connected=lambda: True,
                    is_playing=lambda: False,
                    is_paused=lambda: False,
                    listen=lambda _s: None,
                    stop_listening=lambda: None,
                    is_listening=lambda: False,
                    channel=types.SimpleNamespace(id=555),
                    guild=types.SimpleNamespace(id=777),
                )
                vsm.voice_clients[777] = fake_vc

                vr = VoiceReceiver(voice_client=fake_vc, guild_id=777, session_manager=vsm)
                vr._sink = DiscordAudioSink(
                    allowed_users={11, 22}, endpointing_config=VOICE_COMMANDS_ENDPOINTING_CONFIG
                )
                vr._state = "ACTIVE"
                vr._session_token = 1
                self.assertTrue(await vr.authorize_user_async(11))
                self.assertTrue(await vr.authorize_user_async(22))

                def _write_frames(uid: int, amp: int, count: int, t0: float) -> float:
                    pcm = struct.pack("<h", amp) * 1920
                    u = types.SimpleNamespace(id=uid)
                    ts = t0
                    for _ in range(count):
                        vr._sink.write(u, types.SimpleNamespace(pcm=pcm), now_ts=ts)
                        ts += 0.02
                    return ts

                # 1) Partial unclosed utterance + pre-roll for user 11 cleared on epoch change & reauth.
                ts = _write_frames(11, 0x2000, 10, 1.0)
                self.assertGreater(vr._sink.get_buffer_size(11), 0)
                gen11_before = vr._sink.get_user_generation(11)
                gate.bump_transport_epoch("reconnect_partial")
                self.assertTrue(await vr.authorize_user_async(11))
                self.assertEqual(vr._sink.get_buffer_size(11), 0)
                self.assertGreater(vr._sink.get_user_generation(11), gen11_before)
                self.assertIsNone(await vr.capture_utterance_audio(11, max_wait_s=0.05))

                # 2) Other authorized user 22 keeps its fresh buffers intact when 11 reauthorizes from stale epoch!
                self.assertTrue(await vr.authorize_user_async(22))
                ts = _write_frames(22, 0x3000, 20, ts + 1.0)
                ts = _write_frames(22, 0x0000, 45, ts)
                bytes22_before = vr._sink.get_buffer_size(22)
                self.assertGreater(bytes22_before, 0)
                # Force 11 out of sync on transport epoch without touching 22.
                vr._user_transport_epochs[11] = gate.get_transport_id() - 1
                self.assertTrue(await vr.authorize_user_async(11))
                self.assertEqual(vr._sink.get_buffer_size(22), bytes22_before)
                arr22 = await vr.capture_utterance_audio(22, max_wait_s=0.08)
                self.assertIsInstance(arr22, np.ndarray)
                self.assertGreater(arr22.size, 5_000)

                # 3) Idempotency without reconnect: 0 new barriers, same generation, buffered frames preserved.
                ts = _write_frames(11, 0x2000, 5, ts + 1.0)
                bytes11_keep = vr._sink.get_buffer_size(11)
                gen11_keep = vr._sink.get_user_generation(11)
                fences_keep = gate.fences_submitted
                self.assertTrue(await vr.authorize_user_async(11))
                self.assertEqual(gate.fences_submitted, fences_keep)
                self.assertEqual(vr._sink.get_user_generation(11), gen11_keep)
                self.assertEqual(vr._sink.get_buffer_size(11), bytes11_keep)

                # 4) Window between COMMITTED and logical update: second bump_transport_epoch or sink replacement fails closed.
                orig_auth = vsm.authorize_voice_user
                gate.bump_transport_epoch("setup_race_test")

                async def _auth_then_bump(*a, **kw):
                    st_res = await orig_auth(*a, **kw)
                    gate.bump_transport_epoch("race_after_committed")
                    return st_res

                with patch.object(vsm, "authorize_voice_user", side_effect=_auth_then_bump):
                    self.assertFalse(await vr.authorize_user_async(11))
                self.assertNotIn(11, vr._allowed_users)

                # Sink replacement race between COMMITTED and logical commit.
                orig_sink = vr._sink
                gate.bump_transport_epoch("setup_sink_swap_race")

                async def _auth_then_swap_sink(*a, **kw):
                    st_res = await orig_auth(*a, **kw)
                    vr._sink = None
                    return st_res

                with patch.object(vsm, "authorize_voice_user", side_effect=_auth_then_swap_sink):
                    self.assertFalse(await vr.authorize_user_async(11))
                self.assertFalse(gate.is_user_authorized_on_current_transport(11))
                vr._sink = orig_sink

                # 5) Mid-DSP reconnect zeroes output and discards cleanly (P1.18 compatible).
                self.assertTrue(await vr.authorize_user_async(11))
                ts = _write_frames(11, 0x4000, 16, ts + 1.0)
                ts = _write_frames(11, 0x0000, 45, ts)
                zeroed_ref: list[np.ndarray] = []

                async def _dsp_then_bump(buf, fn, **_kw):
                    out = fn(buf)
                    zeroed_ref.append(out)
                    gate.bump_transport_epoch("mid_dsp_bump")
                    return out

                with patch("modules.voice_receiver.run_dsp_with_buffer_ownership", side_effect=_dsp_then_bump):
                    self.assertIsNone(await vr.capture_utterance_audio(11, max_wait_s=0.08))
                self.assertEqual(len(zeroed_ref), 1)
                self.assertTrue(np.all(zeroed_ref[0] == 0.0))

                # 6) MusicPlayer lifecycle: _has_active_valid_listen_session detects epoch mismatch
                #    and start_voice_command_mode reuses existing VoiceReceiver cleanly with 0 stale PCM.
                fake_member = types.SimpleNamespace(id=11, voice=types.SimpleNamespace(channel=types.SimpleNamespace(id=555, guild=types.SimpleNamespace(id=777))))
                fake_guild = types.SimpleNamespace(id=777, get_member=lambda uid: fake_member if uid == 11 else None)
                bot = types.SimpleNamespace(get_guild=lambda gid: fake_guild if gid == 777 else None, guilds=[fake_guild])
                mp = MusicPlayer(bot, session_manager=vsm)
                mp.voice_clients[777] = fake_vc
                mp.voice_receivers[777] = vr
                vsm._active_owners[777] = "voice_commands"
                vsm._active_tokens[777] = 1
                self.assertTrue(await vr.authorize_user_async(11))
                mp.voice_command_mode[777] = {11: True}
                mp._voice_command_tasks[(777, 11)] = asyncio.create_task(asyncio.sleep(10))
                self.assertTrue(mp._has_active_valid_listen_session(777, 11, 555))
                ts = _write_frames(11, 0x2000, 24, ts + 1.0)
                ts = _write_frames(11, 0x0000, 45, ts)
                # Bump epoch -> session must be reported invalid and reauth via start_voice_command_mode clears old PCM.
                gate.bump_transport_epoch("mp_reconnect")
                self.assertFalse(mp._has_active_valid_listen_session(777, 11, 555))
                mp._voice_command_tasks[(777, 11)].cancel()
                with patch.object(mp, "join_voice_channel", return_value=True), patch(
                    "modules.music_player.capture_and_process_voice", return_value=None
                ):
                    msg = await mp.start_voice_command_mode(11, guild_id=777, voice_channel=fake_vc.channel)
                    self.assertIn("activado", msg)
                    self.assertEqual(vr._sink.get_buffer_size(11), 0)
                    old_loop_task = mp._voice_command_tasks.pop((777, 11), None)
                    if old_loop_task is not None:
                        old_loop_task.cancel()

                vr._sink.cleanup()

            asyncio.run(_run())
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_46_strict_ssrc_cap_under_authorized_user_churn_and_saturation(self):
        # 1) Single authorized user churning 600 SSRCs stays strictly bounded (<= max_tracked_ssrcs, in fact 1).
        ssrc_map: dict[int, int] = {}
        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            ssrc_map, max_tracked_ssrcs=32
        )
        try:
            st, _cg, _em = gate.authorize_user(11, 100)
            self.assertIs(st, BarrierState.COMMITTED)
            for s in range(1, 601):
                gate.notify_ssrc_mapping(11, s)
            with gate._lock:
                self.assertLessEqual(len(gate._trackers), 32)
                self.assertLessEqual(len(gate._ssrc_last_seen_seq), 32)
                self.assertLessEqual(len(gate._last_mapped_user_by_ssrc), 32)
                self.assertLessEqual(len(gate._min_ext_seq_by_user_ssrc), 32)
                self.assertLessEqual(len(gate._dirty_decoder_ssrcs), 32)
                self.assertLessEqual(len(gate._ssrc_to_id), 32)
                self.assertEqual(gate._ssrc_to_id, {600: 11})
                self.assertIn(11, gate._allowed_users)

            # User 11 still receives traffic on latest SSRC 600.
            got: list[int] = []
            got_ev = threading.Event()
            gate.add_socket_listener(lambda d: (got.append(parse_seq_ssrc(d)[1]), got_ev.set()))
            sender.send(make_rtp_packet(1, ssrc=600))
            self.assertTrue(got_ev.wait(timeout=1.0))
            self.assertEqual(got, [600])
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

        # 2) Saturation by 32 distinct active authorized users rejects 33rd overflow fail-closed.
        ssrc_map2: dict[int, int] = {}
        sender2, recv_sock2, _st2, reader2, gate2 = _start_connected_gate(
            ssrc_map2, max_tracked_ssrcs=32
        )
        try:
            for i in range(32):
                uid = 100 + i
                ssrc = 5000 + i
                gate2.notify_ssrc_mapping(uid, ssrc)
                st_u, _cg_u, _em_u = gate2.authorize_user(uid, 200)
                self.assertIs(st_u, BarrierState.COMMITTED)
            with gate2._lock:
                self.assertEqual(len(gate2._last_mapped_user_by_ssrc), 32)

            # 33rd unauthorized & 33rd authorized overflow SSRCs are rejected without evicting existing 32.
            gate2.notify_ssrc_mapping(999, 9999)
            st_33, _cg_33, _em_33 = gate2.authorize_user(200, 200)
            self.assertIs(st_33, BarrierState.COMMITTED)
            gate2.notify_ssrc_mapping(200, 9998)
            with gate2._lock:
                self.assertGreaterEqual(gate2.dropped_ssrc_cap_saturated, 2)
                self.assertEqual(len(gate2._last_mapped_user_by_ssrc), 32)
                self.assertEqual(len(gate2._ssrc_last_seen_seq), 32)
                self.assertNotIn(9999, gate2._ssrc_to_id)
                self.assertNotIn(9998, gate2._ssrc_to_id)
                for i in range(32):
                    self.assertEqual(gate2._ssrc_to_id.get(5000 + i), 100 + i)
        finally:
            _stop_connected_gate(sender2, recv_sock2, reader2)

    # ── T-P017-49..52: P2.13 (reclasificado a P1) ciclo de vida determinista de BarrierSocketReader ──
    def test_T_P017_49_delayed_run_start_resume_and_sewy_connection_state(self):
        # 1) BarrierSocketReader + ConsentTransportGate: register() con start_paused=True NO activa _running,
        #    y start() -> resume() antes de entrar en run() nunca se pierde.
        sender, recv_sock = make_connected_udp_pair()
        state = _StubState(recv_sock)
        entered = threading.Event()
        release = threading.Event()
        orig_run = BarrierSocketReader.run

        class _DelayedReader(BarrierSocketReader):
            def run(self_r):
                entered.set()
                release.wait(timeout=2.0)
                orig_run(self_r)

        reader = _DelayedReader(state, start_paused=True)
        gate = ConsentTransportGate(reader, ssrc_to_id={100: 11})
        try:
            self.assertFalse(reader._running.is_set())
            self.assertTrue(reader._explicitly_paused)
            self.assertFalse(reader._idle_paused)
            gate.begin_session_sync(1)
            reader.start()
            self.assertTrue(entered.wait(timeout=1.0))
            reader.resume()
            self.assertTrue(reader._running.is_set())

            auth_out: list[tuple[BarrierState, int, bool]] = []
            enqueued = threading.Event()
            orig_enq = reader.enqueue_barrier

            def _tracked_enq(*args, **kwargs):
                req = orig_enq(*args, **kwargs)
                if req is not None:
                    enqueued.set()
                return req

            reader.enqueue_barrier = _tracked_enq
            t_auth = threading.Thread(target=lambda: auth_out.append(gate.authorize_user(11, 100, timeout=1.5)))
            t_auth.start()
            self.assertTrue(enqueued.wait(timeout=1.0))
            release.set()
            t_auth.join(timeout=2.0)

            self.assertEqual(len(auth_out), 1)
            self.assertIs(auth_out[0][0], BarrierState.COMMITTED)
            self.assertTrue(reader._running.is_set())

            got: list[int] = []
            got_ev = threading.Event()
            gate.add_socket_listener(lambda d: (got.append(parse_seq_ssrc(d)[0]), got_ev.set()))
            sender.send(make_rtp_packet(42, ssrc=100))
            self.assertTrue(got_ev.wait(timeout=1.5))
            self.assertEqual(got, [42])
        finally:
            release.set()
            _stop_connected_gate(sender, recv_sock, reader)

        # 2) SewyVoiceConnectionState real con UDP loopback y entrada tardía en run().
        vcs_entered = threading.Event()
        vcs_release = threading.Event()

        def _delayed_vcs_run(self_r):
            vcs_entered.set()
            vcs_release.wait(timeout=2.0)
            orig_run(self_r)

        class _FakeVC:
            def __init__(self):
                self._ssrc_to_id = {1001: 11}
                self._reader = vs.MISSING
                self.channel = None

            def stop(self) -> None:
                pass

            def cleanup(self) -> None:
                pass

        peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        peer.bind(("127.0.0.1", 0))
        with patch.object(BarrierSocketReader, "run", _delayed_vcs_run):
            vcs = SewyVoiceConnectionState(_FakeVC())
            try:
                self.assertTrue(vcs_entered.wait(timeout=1.0))
                self.assertFalse(vcs._socket_reader._running.is_set())
                vcs._create_socket()
                vcs.socket.connect(peer.getsockname())
                wake_r, wake_w = vcs._socket_reader._wake_r, vcs._socket_reader._wake_w
                self.assertTrue(vcs._socket_reader._running.is_set())
                vcs_release.set()
                st, _g, _e = vcs._transport_gate.authorize_user(11, 100, timeout=1.5)
                self.assertIs(st, BarrierState.COMMITTED)
                self.assertTrue(vcs._socket_reader._running.is_set())
                vcs._disconnected.set()
                asyncio.run(vcs.disconnect(wait=True))
                self.assertFalse(vcs._socket_reader.is_alive())
                self.assertEqual(wake_r.fileno(), -1)
                self.assertEqual(wake_w.fileno(), -1)
            finally:
                vcs_release.set()
                vcs._socket_reader.stop()
                vcs._socket_reader.join(timeout=1.0)
                peer.close()

    def test_T_P017_50_delayed_run_stop_irreversible_and_no_orphan_threads(self):
        orig_run = BarrierSocketReader.run

        # 1) BarrierSocketReader: _started sigue siendo el threading.Event interno de Thread,
        #    y start() -> stop() antes de entrar en run() es terminal e irreversible.
        sender, recv_sock = make_connected_udp_pair()
        state = _StubState(recv_sock)
        entered = threading.Event()
        release = threading.Event()

        class _DelayedReader(BarrierSocketReader):
            def run(self_r):
                entered.set()
                release.wait(timeout=2.0)
                orig_run(self_r)

        reader = _DelayedReader(state, start_paused=True)
        gate = ConsentTransportGate(reader, ssrc_to_id={100: 11})
        self.assertIsInstance(reader._started, threading.Event)
        wake_r, wake_w = reader._wake_r, reader._wake_w
        try:
            gate.begin_session_sync(1)
            reader.start()
            self.assertTrue(entered.wait(timeout=1.0))
            reader.stop()
            self.assertTrue(reader._end.is_set())
            # Ninguna llamada posterior debe reactivar el lector ni registrar callbacks.
            reader.resume()
            reader.resume(force=True)
            reader.register(lambda _d: None)
            self.assertTrue(reader._end.is_set())
            self.assertIs(gate.authorize_user(11, 100, timeout=0.5)[0], BarrierState.FAILED)
            release.set()
            reader.join(timeout=2.0)
            self.assertFalse(reader.is_alive())
            self.assertTrue(reader._end.is_set())
            self.assertFalse(reader._running.is_set())
            self.assertEqual(reader._callbacks, [])
            self.assertEqual(wake_r.fileno(), -1)
            self.assertEqual(wake_w.fileno(), -1)
            # Llamadas tardías tras salida siguen manteniendo estado terminal limpio.
            reader.stop()
            reader.resume(force=True)
            self.assertFalse(reader._running.is_set())
            self.assertTrue(reader._end.is_set())
        finally:
            release.set()
            _stop_connected_gate(sender, recv_sock, reader)

        # 2) SewyVoiceConnectionState real: disconnect(wait=True) antes de entrar en run().
        vcs_entered = threading.Event()
        vcs_release = threading.Event()

        def _delayed_vcs_run(self_r):
            vcs_entered.set()
            vcs_release.wait(timeout=2.0)
            orig_run(self_r)

        class _FakeVC:
            def __init__(self):
                self._ssrc_to_id = {1001: 11}
                self._reader = vs.MISSING
                self.channel = None

            def stop(self) -> None:
                pass

            def cleanup(self) -> None:
                pass

        with patch.object(BarrierSocketReader, "run", _delayed_vcs_run):
            vcs = SewyVoiceConnectionState(_FakeVC())
            wake_r2, wake_w2 = vcs._socket_reader._wake_r, vcs._socket_reader._wake_w
            stop_seen = threading.Event()
            orig_stop = vcs._socket_reader.stop

            def _tracked_stop():
                orig_stop()
                stop_seen.set()

            vcs._socket_reader.stop = _tracked_stop
            try:
                self.assertTrue(vcs_entered.wait(timeout=1.0))
                vcs._disconnected.set()
                disc_thread = threading.Thread(target=lambda: asyncio.run(vcs.disconnect(wait=True)))
                disc_thread.start()
                self.assertTrue(stop_seen.wait(timeout=1.0))
                self.assertTrue(vcs._socket_reader._end.is_set())
                vcs._socket_reader.resume(force=True)
                vcs_release.set()
                disc_thread.join(timeout=2.0)
                self.assertFalse(disc_thread.is_alive())
                self.assertFalse(vcs._socket_reader.is_alive())
                self.assertTrue(vcs._socket_reader._end.is_set())
                self.assertFalse(vcs._socket_reader._running.is_set())
                self.assertEqual(wake_r2.fileno(), -1)
                self.assertEqual(wake_w2.fileno(), -1)
                orig_stop()
                self.assertFalse(vcs._socket_reader._running.is_set())
            finally:
                vcs_release.set()
                orig_stop()
                vcs._socket_reader.join(timeout=1.0)

    def test_T_P017_51_pre_run_resume_pause_ordering_and_register_unregister_audit(self):
        orig_run = BarrierSocketReader.run

        def _make_delayed():
            sender, recv_sock = make_connected_udp_pair()
            state = _StubState(recv_sock)
            entered = threading.Event()
            release = threading.Event()

            class _DelayedReader(BarrierSocketReader):
                def run(self_r):
                    entered.set()
                    release.wait(timeout=2.0)
                    orig_run(self_r)

            return sender, recv_sock, state, entered, release, _DelayedReader

        # Caso A: start() -> resume() -> pause() -> run() debe respetar la pausa explícita.
        sender, recv_sock, state, entered, release, _DelayedReader = _make_delayed()
        reader = _DelayedReader(state, start_paused=True)
        gate = ConsentTransportGate(reader, ssrc_to_id={100: 11})
        try:
            gate.begin_session_sync(1)
            reader.start()
            self.assertTrue(entered.wait(timeout=1.0))
            reader.resume()
            reader.pause()
            release.set()
            self.assertFalse(reader._running.is_set())
            self.assertIs(gate.authorize_user(11, 100, timeout=0.5)[0], BarrierState.FAILED)
            reader.resume()
            self.assertIs(gate.authorize_user(11, 100, timeout=1.0)[0], BarrierState.COMMITTED)
        finally:
            release.set()
            _stop_connected_gate(sender, recv_sock, reader)

        # Caso B: start() -> pause() -> resume() -> run() debe respetar el resume posterior.
        sender, recv_sock, state, entered, release, _DelayedReader = _make_delayed()
        reader = _DelayedReader(state, start_paused=True)
        gate = ConsentTransportGate(reader, ssrc_to_id={100: 11})
        try:
            gate.begin_session_sync(1)
            reader.start()
            self.assertTrue(entered.wait(timeout=1.0))
            reader.pause()
            reader.resume()
            release.set()
            self.assertIs(gate.authorize_user(11, 100, timeout=1.0)[0], BarrierState.COMMITTED)
        finally:
            release.set()
            _stop_connected_gate(sender, recv_sock, reader)

        # Caso C: Auditoría de register() y unregister() sobre _running e _idle_paused.
        sender, recv_sock = make_connected_udp_pair()
        state = _StubState(recv_sock)
        r_idle = BarrierSocketReader(state, start_paused=False)
        try:
            cb1 = lambda _d: None
            cb2 = lambda _d: None
            # start_paused=False sin callbacks -> idle paused hasta register()
            self.assertTrue(r_idle._idle_paused)
            self.assertFalse(r_idle._running.is_set())
            r_idle.start()
            r_idle.register(cb1)
            self.assertFalse(r_idle._idle_paused)
            self.assertTrue(r_idle._running.is_set())
            # unregister() del último callback pausa por inactividad y falla barreras pendientes.
            r_idle.unregister(cb1)
            self.assertTrue(r_idle._idle_paused)
            self.assertFalse(r_idle._running.is_set())
            self.assertIs(r_idle._can_accept_barrier()[1], "reader_paused")
            # Re-register reactiva desde idle paused.
            r_idle.register(cb2)
            self.assertFalse(r_idle._idle_paused)
            self.assertTrue(r_idle._running.is_set())
            # Pausa explícita + register() NO reactiva.
            r_idle.pause()
            r_idle.register(cb1)
            self.assertTrue(r_idle._explicitly_paused)
            self.assertFalse(r_idle._running.is_set())
            # Parada terminal + register()/unregister() nunca reactiva.
            r_idle.stop()
            r_idle.join(timeout=1.5)
            r_idle.register(cb1)
            r_idle.unregister(cb2)
            self.assertFalse(r_idle._running.is_set())
            self.assertTrue(r_idle._end.is_set())
            self.assertEqual(r_idle._callbacks, [])
        finally:
            _stop_connected_gate(sender, recv_sock, r_idle)

        # Caso D: resume(force=False) sin callbacks deja _idle_paused=True y activa en register().
        sender, recv_sock = make_connected_udp_pair()
        state = _StubState(recv_sock)
        r_force = BarrierSocketReader(state, start_paused=True)
        try:
            r_force.start()
            r_force.resume(force=False)
            self.assertTrue(r_force._idle_paused)
            self.assertFalse(r_force._running.is_set())
            r_force.register(lambda _d: None)
            self.assertFalse(r_force._idle_paused)
            self.assertTrue(r_force._running.is_set())
        finally:
            _stop_connected_gate(sender, recv_sock, r_force)

    def test_T_P017_52_startup_lifecycle_concurrency_stress_100x(self):
        import sys

        orig_sw = sys.getswitchinterval()
        sys.setswitchinterval(0.00005)
        try:
            for i in range(100):
                sender, recv_sock, _st, reader, gate = _start_connected_gate({100: 11})
                wake_r, wake_w = reader._wake_r, reader._wake_w
                try:
                    st, _cg, _em = gate.authorize_user(11, 100, timeout=1.0)
                    self.assertIs(st, BarrierState.COMMITTED, f"Iteration {i} failed with {st}")
                finally:
                    _stop_connected_gate(sender, recv_sock, reader)
                self.assertFalse(reader.is_alive(), f"Orphan thread on iteration {i}")
                self.assertEqual(wake_r.fileno(), -1, f"wake_r leak on iteration {i}")
                self.assertEqual(wake_w.fileno(), -1, f"wake_w leak on iteration {i}")
        finally:
            sys.setswitchinterval(orig_sw)

    # ── T-P017-53..55: Reporte #101 Residual A (barreras en vuelo) y Residual B (T-P017-30) ──
    def test_T_P017_53_inflight_batch_invalidated_by_stop_pause_and_pause_resume_10x(self):
        # 1) Invalidación en _after_eagain_hook (lote ya retirado de _pending_barriers, aún PENDING)
        for mode in ("stop", "pause", "pause_resume"):
            for i in range(10):
                sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
                req_holder: list[BarrierRequest] = []
                try:
                    orig_enq = reader.enqueue_barrier

                    def _capture_enq(*args, **kwargs):
                        r = orig_enq(*args, **kwargs)
                        if r is not None:
                            req_holder.append(r)
                        return r

                    reader.enqueue_barrier = _capture_enq

                    resumed_ev = threading.Event()

                    def _hook():
                        if mode == "stop":
                            reader.stop()
                        elif mode == "pause":
                            reader.pause()
                        else:
                            reader.pause()
                            reader.resume()
                            resumed_ev.set()

                    reader._after_eagain_hook = _hook
                    st, _g, _em = gate.authorize_user(11, 100, timeout=1.0)
                    self.assertIs(st, BarrierState.FAILED, f"{mode} iter {i}: got {st}")
                    self.assertNotIn(11, gate._allowed_users)
                    self.assertFalse(gate._capture_active)
                    self.assertEqual(len(req_holder), 1)
                    self.assertEqual(req_holder[0].resolve_count, 1)

                    if mode == "pause_resume":
                        self.assertTrue(resumed_ev.wait(timeout=1.0))
                        reader._after_eagain_hook = None
                        st_new, _g2, _em2 = gate.authorize_user(11, 100, timeout=1.0)
                        self.assertIs(st_new, BarrierState.COMMITTED)
                        self.assertIn(11, gate._allowed_users)
                finally:
                    _stop_connected_gate(sender, recv_sock, reader)

        # 2) Invalidación en _before_apply_hook (ya en COMMITTING)
        for mode in ("stop", "pause", "pause_resume"):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            req_holder = []
            try:
                orig_enq = reader.enqueue_barrier

                def _capture_enq2(*args, **kwargs):
                    r = orig_enq(*args, **kwargs)
                    if r is not None:
                        req_holder.append(r)
                    return r

                reader.enqueue_barrier = _capture_enq2

                def _pre_hook(_req):
                    if mode == "stop":
                        reader.stop()
                    elif mode == "pause":
                        reader.pause()
                    else:
                        reader.pause()
                        reader.resume()

                reader._before_apply_hook = _pre_hook
                st, _g, _em = gate.authorize_user(11, 100, timeout=1.0)
                self.assertIs(st, BarrierState.FAILED, f"committing {mode}: got {st}")
                self.assertNotIn(11, gate._allowed_users)
                self.assertFalse(gate._capture_active)
                self.assertEqual(len(req_holder), 1)
                self.assertEqual(req_holder[0].resolve_count, 1)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_54_inflight_heterogeneous_batch_stop_pause_and_normal_disconnect(self):
        # 1) Lote heterogéneo invalidado completo durante _after_eagain_hook
        for mode in ("stop", "pause_resume"):
            hit = threading.Event()
            rel = threading.Event()

            def _wrap_hold(rs):
                orig_recv = rs.recv

                class _HoldSock:
                    def __getattr__(self, name):
                        return getattr(rs, name)

                    def fileno(self) -> int:
                        return rs.fileno()

                    def recv(self, n: int) -> bytes:
                        if not hit.is_set():
                            hit.set()
                            rel.wait(timeout=1.5)
                        return orig_recv(n)

                return _HoldSock()

            sender, recv_sock, _st, reader, gate = _start_connected_gate(
                {1001: 11, 2002: 22, 3003: 33}, sock_wrapper=_wrap_hold
            )
            try:
                sender.send(make_rtp_packet(1, ssrc=1001))
                self.assertTrue(hit.wait(timeout=1.0))
                tid, stok = gate._transport_id, gate._session_token
                _k1, cgen_11, _t1, _s1 = gate.prepare_authorize(11, 100)
                _k2, cgen_22, _t2, _s2 = gate.prepare_authorize(22, 100)
                cgen_33, tid_33, stok_33 = gate.revoke_user_sync(33)
                expected_cgen_after_a1 = gate._control_gen_seq + 1
                reqs = [
                    reader.enqueue_barrier(
                        kind="authorize", user_id=11, expected_control_gen=cgen_11,
                        expected_transport_id=tid, expected_session_token=stok,
                        apply_fn=gate.make_authorize_apply_fn(11, 100, cgen_11, tid, stok),
                    ),
                    reader.enqueue_barrier(
                        kind="authorize", user_id=22, expected_control_gen=cgen_22,
                        expected_transport_id=tid, expected_session_token=stok,
                        apply_fn=gate.make_authorize_apply_fn(22, 100, cgen_22, tid, stok),
                    ),
                    reader.enqueue_barrier(
                        kind="change_dest", user_id=11, expected_control_gen=expected_cgen_after_a1,
                        expected_transport_id=tid, expected_session_token=stok,
                        apply_fn=gate.make_authorize_apply_fn(11, 200, expected_cgen_after_a1, tid, stok),
                    ),
                    reader.enqueue_barrier(
                        kind="revoke", user_id=33, expected_control_gen=cgen_33,
                        expected_transport_id=tid_33, expected_session_token=stok_33,
                        apply_fn=lambda _r, _t: BarrierState.COMMITTED,
                    ),
                ]
                reader._after_eagain_hook = (
                    (lambda: reader.stop())
                    if mode == "stop"
                    else (lambda: (reader.pause(), reader.resume()))
                )
                rel.set()
                for r in reqs:
                    self.assertTrue(r.done_event.wait(timeout=1.5))
                    self.assertEqual(r.resolve_count, 1)
                    self.assertIs(r.get_state(), BarrierState.FAILED)
                self.assertEqual(gate._allowed_users, set())
                self.assertFalse(gate._capture_active)
            finally:
                rel.set()
                _stop_connected_gate(sender, recv_sock, reader)

        # 2) Interrupción a mitad de lote: ítem 1 confirma, pausa en _before_apply_hook de ítem 2.
        hit2 = threading.Event()
        rel2 = threading.Event()

        def _wrap_hold2(rs):
            orig_recv = rs.recv

            class _HoldSock2:
                def __getattr__(self, name):
                    return getattr(rs, name)

                def fileno(self) -> int:
                    return rs.fileno()

                def recv(self, n: int) -> bytes:
                    if not hit2.is_set():
                        hit2.set()
                        rel2.wait(timeout=1.5)
                    return orig_recv(n)

            return _HoldSock2()

        sender, recv_sock, _st, reader, gate = _start_connected_gate(
            {1001: 11, 2002: 22}, sock_wrapper=_wrap_hold2
        )
        try:
            sender.send(make_rtp_packet(1, ssrc=1001))
            self.assertTrue(hit2.wait(timeout=1.0))
            tid, stok = gate._transport_id, gate._session_token
            _k1, cgen_11, _t1, _s1 = gate.prepare_authorize(11, 100)
            _k2, cgen_22, _t2, _s2 = gate.prepare_authorize(22, 100)
            r1 = reader.enqueue_barrier(
                kind="authorize", user_id=11, expected_control_gen=cgen_11,
                expected_transport_id=tid, expected_session_token=stok,
                apply_fn=gate.make_authorize_apply_fn(11, 100, cgen_11, tid, stok),
            )
            r2 = reader.enqueue_barrier(
                kind="authorize", user_id=22, expected_control_gen=cgen_22,
                expected_transport_id=tid, expected_session_token=stok,
                apply_fn=gate.make_authorize_apply_fn(22, 100, cgen_22, tid, stok),
            )
            reader._before_apply_hook = lambda req: reader.pause() if req.user_id == 22 else None
            rel2.set()
            self.assertTrue(r1.done_event.wait(timeout=1.5))
            self.assertTrue(r2.done_event.wait(timeout=1.5))
            self.assertIs(r1.get_state(), BarrierState.COMMITTED)
            self.assertIs(r2.get_state(), BarrierState.FAILED)
            self.assertEqual(r1.resolve_count, 1)
            self.assertEqual(r2.resolve_count, 1)
            self.assertIn(11, gate._allowed_users)
            self.assertNotIn(22, gate._allowed_users)
        finally:
            rel2.set()
            _stop_connected_gate(sender, recv_sock, reader)

        # 3) 10x invalidación de época + stop() en _after_eagain_hook -> FAILED ("disconnect")
        for _ in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            req_holder = []
            try:
                orig_enq = reader.enqueue_barrier
                reader.enqueue_barrier = lambda *a, **kw: (
                    req_holder.append(r := orig_enq(*a, **kw)) or r
                )
                reader._after_eagain_hook = lambda: (
                    gate.bump_transport_epoch("disconnect"),
                    reader.stop(),
                )
                st, _g, _em = gate.authorize_user(11, 100, timeout=1.0)
                self.assertIs(st, BarrierState.FAILED)
                self.assertEqual(len(req_holder), 1)
                self.assertEqual(req_holder[0].error_type, "disconnect")
                self.assertEqual(req_holder[0].resolve_count, 1)
                self.assertNotIn(11, gate._allowed_users)
                self.assertFalse(gate._capture_active)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

        # 4) bump_transport_epoch("reconnect") durante _before_apply_hook -> REVOKED ("stale_generation")
        sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
        req_holder = []
        try:
            orig_enq = reader.enqueue_barrier
            reader.enqueue_barrier = lambda *a, **kw: (
                req_holder.append(r := orig_enq(*a, **kw)) or r
            )
            reader._before_apply_hook = lambda _req: gate.bump_transport_epoch("reconnect")
            st, _g, _em = gate.authorize_user(11, 100, timeout=1.0)
            self.assertIs(st, BarrierState.REVOKED)
            self.assertEqual(len(req_holder), 1)
            self.assertEqual(req_holder[0].error_type, "stale_generation")
            self.assertEqual(req_holder[0].resolve_count, 1)
            self.assertNotIn(11, gate._allowed_users)
        finally:
            _stop_connected_gate(sender, recv_sock, reader)

        # 5) SewyVoiceConnectionState.disconnect(wait=True) real con UDP loopback en _after_eagain_hook
        class _FakeVC:
            def __init__(self):
                self._ssrc_to_id = {1001: 11}
                self._reader = vs.MISSING
                self.channel = None

            def stop(self) -> None:
                pass

            def cleanup(self) -> None:
                pass

        peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        peer.bind(("127.0.0.1", 0))
        vcs = SewyVoiceConnectionState(_FakeVC())
        try:
            vcs._create_socket()
            vcs.socket.connect(peer.getsockname())
            wake_r, wake_w = vcs._socket_reader._wake_r, vcs._socket_reader._wake_w
            hit_eagain = threading.Event()
            rel_eagain = threading.Event()

            def _eagain_hook():
                if not hit_eagain.is_set():
                    hit_eagain.set()
                    rel_eagain.wait(timeout=2.0)

            vcs._socket_reader._after_eagain_hook = _eagain_hook
            auth_out: list[BarrierState] = []
            t_auth = threading.Thread(
                target=lambda: auth_out.append(vcs._transport_gate.authorize_user(11, 100, timeout=2.0)[0])
            )
            t_auth.start()
            self.assertTrue(hit_eagain.wait(timeout=1.0))
            stop_seen = threading.Event()
            orig_stop = vcs._socket_reader.stop

            def _tracked_stop():
                orig_stop()
                stop_seen.set()

            vcs._socket_reader.stop = _tracked_stop
            vcs._disconnected.set()
            disc_thread = threading.Thread(target=lambda: asyncio.run(vcs.disconnect(wait=True)))
            disc_thread.start()
            self.assertTrue(stop_seen.wait(timeout=1.0))
            self.assertTrue(vcs._socket_reader._end.is_set())
            rel_eagain.set()
            t_auth.join(timeout=2.0)
            disc_thread.join(timeout=2.0)
            self.assertEqual(auth_out, [BarrierState.FAILED])
            self.assertNotIn(11, vcs._transport_gate._allowed_users)
            self.assertFalse(vcs._transport_gate._capture_active)
            self.assertFalse(vcs._socket_reader.is_alive())
            self.assertEqual(wake_r.fileno(), -1)
            self.assertEqual(wake_w.fileno(), -1)
        finally:
            vcs._socket_reader.stop()
            vcs._socket_reader.join(timeout=1.0)
            peer.close()

    def test_T_P017_55_inflight_timeout_compensation_and_t_p017_30_deterministic_50x(self):
        import sys

        # 1) Compensación de timeout concurrente con stop()/pause() sobre barrera en vuelo.
        for mode in ("stop", "pause"):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            req_holder: list[BarrierRequest] = []
            in_hook = threading.Event()
            rel_hook = threading.Event()
            try:
                orig_enq = reader.enqueue_barrier
                reader.enqueue_barrier = lambda *a, **kw: (
                    req_holder.append(r := orig_enq(*a, **kw)) or r
                )

                def _eagain_hold():
                    in_hook.set()
                    rel_hook.wait(timeout=1.5)
                    if mode == "stop":
                        reader.stop()
                    else:
                        reader.pause()

                reader._after_eagain_hook = _eagain_hold
                out: list[BarrierState] = []
                t = threading.Thread(
                    target=lambda: out.append(gate.authorize_user(11, 100, timeout=0.06)[0])
                )
                t.start()
                self.assertTrue(in_hook.wait(timeout=1.0))
                t.join(timeout=1.0)
                rel_hook.set()
                reader.stop()
                reader.join(timeout=1.0)
                self.assertEqual(len(out), 1)
                self.assertIn(out[0], (BarrierState.CANCELLED, BarrierState.FAILED))
                self.assertNotIn(11, gate._allowed_users)
                self.assertFalse(gate._capture_active)
                self.assertEqual(req_holder[0].resolve_count, 1)
            finally:
                rel_hook.set()
                _stop_connected_gate(sender, recv_sock, reader)

        # 2) 50 repeticiones consecutivas de T-P017-30 bajo switchinterval de 50 µs.
        orig_sw = sys.getswitchinterval()
        sys.setswitchinterval(0.00005)
        try:
            for _ in range(50):
                self.test_T_P017_30_heterogeneous_batch_fifo()
        finally:
            sys.setswitchinterval(orig_sw)

    # ── T-P017-56..57: Reporte #102 Residual A (commit atómico) y Residual B (invalidación selectiva) ──
    def test_T_P017_56_atomic_commit_excludes_lifecycle_transitions_10x(self):
        # 1) 10x por modo: interrupción inmediatamente antes de acquire_for_commit() dentro de _apply().
        for mode in ("stop", "pause", "pause_resume"):
            for i in range(10):
                sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
                req_holder: list[BarrierRequest] = []
                try:
                    orig_enq = reader.enqueue_barrier
                    reader.enqueue_barrier = lambda *a, **kw: (
                        req_holder.append(r := orig_enq(*a, **kw)) or r
                    )
                    orig_acquire = reader.acquire_for_commit
                    once = threading.Event()

                    def _wrap_acquire(exp_gen):
                        if not once.is_set():
                            once.set()
                            if mode == "stop":
                                reader.stop()
                            elif mode == "pause":
                                reader.pause()
                            else:
                                reader.pause()
                                reader.resume()
                        return orig_acquire(exp_gen)

                    reader.acquire_for_commit = _wrap_acquire
                    st, _g, _em = gate.authorize_user(11, 100, timeout=1.0)
                    self.assertIs(st, BarrierState.FAILED, f"{mode} iter {i}: got {st}")
                    self.assertNotIn(11, gate._allowed_users)
                    self.assertFalse(gate._capture_active)
                    self.assertEqual(len(req_holder), 1)
                    self.assertEqual(req_holder[0].resolve_count, 1)
                finally:
                    _stop_connected_gate(sender, recv_sock, reader)

        # 2) Exclusión mutua real durante mutación en _bump_user_control_gen_locked (stop y pause):
        #    _lifecycle_lock está tomado, cero notificaciones aún, y la transición concurrente
        #    espera sin deadlock hasta que _apply libera _lifecycle_lock.
        for mode in ("stop", "pause"):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            req_holder = []
            try:
                req_holder = []
                # Capturar `req` en el propio hilo del lector (antes de _apply) para evitar carrera con append() del hilo principal.
                reader._before_apply_hook = lambda r: req_holder.append(r)
                orig_bump = gate._bump_user_control_gen_locked
                expected_gen = reader._reader_gen
                t_started = threading.Event()
                t_done = threading.Event()
                t_holder: list[threading.Thread] = []
                checked = threading.Event()

                def _do_transition():
                    t_started.set()
                    if mode == "stop":
                        reader.stop()
                    else:
                        reader.pause()
                    t_done.set()

                def _wrap_bump(uid):
                    if not checked.is_set() and req_holder:
                        checked.set()
                        self.assertTrue(reader._lifecycle_lock.locked())
                        self.assertFalse(req_holder[0].done_event.is_set())
                        self.assertEqual(req_holder[0].resolve_count, 0)
                        t = threading.Thread(target=_do_transition, daemon=True)
                        t_holder.append(t)
                        t.start()
                        self.assertTrue(t_started.wait(timeout=1.0))
                        # Mientras _lifecycle_lock siga tomado por acquire_for_commit(),
                        # la transición no puede haber alterado estado ni terminado.
                        self.assertFalse(t_done.is_set())
                        self.assertFalse(reader._stop_requested)
                        self.assertEqual(reader._reader_gen, expected_gen)
                    return orig_bump(uid)

                gate._bump_user_control_gen_locked = _wrap_bump
                st, _g, _em = gate.authorize_user(11, 100, timeout=1.5)
                self.assertTrue(checked.is_set())
                self.assertIs(st, BarrierState.COMMITTED)
                self.assertEqual(req_holder[0].resolve_count, 1)
                self.assertTrue(t_holder)
                t_holder[0].join(timeout=1.5)
                self.assertFalse(t_holder[0].is_alive())
                self.assertTrue(t_done.is_set())
                if mode == "stop":
                    # stop() incrementa _reader_gen y el finally: de run() puede volver a incrementarlo.
                    self.assertGreaterEqual(reader._reader_gen, expected_gen + 1)
                    self.assertTrue(reader._stop_requested)
                else:
                    self.assertEqual(reader._reader_gen, expected_gen + 1)
                    self.assertTrue(reader._explicitly_paused)
            finally:
                _stop_connected_gate(sender, recv_sock, reader)

    def test_T_P017_57_selective_generation_invalidation_pause_and_unregister_10x(self):
        # 1) 10x pause() -> resume() -> nueva autorización mientras pause() resuelve fuera de lock:
        #    req_old (gen 0) falla por reader_paused; req_new (gen 1) confirma COMMITTED.
        for i in range(10):
            sender, recv_sock, _st, reader, gate = _start_connected_gate({1001: 11})
            at_resolve = threading.Event()
            allow_resolve = threading.Event()
            blk_hit = threading.Event()
            blk_rel = threading.Event()
            try:
                orig_resolve = reader._resolve_stolen_pending

                def _paused_resolve(reqs, reason, error_type=None):
                    if error_type == "reader_paused" and not at_resolve.is_set():
                        at_resolve.set()
                        allow_resolve.wait(timeout=1.5)
                    return orig_resolve(reqs, reason, error_type=error_type)

                reader._resolve_stolen_pending = _paused_resolve
                reader._before_apply_hook = lambda r: (
                    (blk_hit.set(), blk_rel.wait(timeout=1.5)) if r.kind == "drain_noop" else None
                )
                t_blk = threading.Thread(
                    target=lambda: reader.submit_barrier(
                        kind="drain_noop", user_id=None, expected_control_gen=0,
                        expected_transport_id=gate._transport_id, expected_session_token=gate._session_token,
                        apply_fn=lambda _r, _t: BarrierState.COMMITTED, timeout=2.0,
                    ),
                    daemon=True,
                )
                t_blk.start()
                self.assertTrue(blk_hit.wait(timeout=1.0))

                tid, stok = gate._transport_id, gate._session_token
                _k, cgen, _t, _s = gate.prepare_authorize(11, 100)
                req_old = reader.enqueue_barrier(
                    kind="authorize", user_id=11, expected_control_gen=cgen,
                    expected_transport_id=tid, expected_session_token=stok,
                    apply_fn=gate.make_authorize_apply_fn(11, 100, cgen, tid, stok),
                )
                self.assertIsNotNone(req_old)

                t_p = threading.Thread(target=reader.pause, daemon=True)
                t_p.start()
                self.assertTrue(at_resolve.wait(timeout=1.0))

                # Nueva reanudación y solicitud bajo generación nueva antes de que pause() resuelva.
                reader.resume()
                req_new = reader.enqueue_barrier(
                    kind="authorize", user_id=11, expected_control_gen=cgen,
                    expected_transport_id=tid, expected_session_token=stok,
                    apply_fn=gate.make_authorize_apply_fn(11, 100, cgen, tid, stok),
                )
                self.assertIsNotNone(req_new)
                self.assertGreater(req_new.expected_reader_gen, req_old.expected_reader_gen)

                allow_resolve.set()
                t_p.join(timeout=1.5)
                blk_rel.set()
                t_blk.join(timeout=1.5)

                self.assertTrue(req_old.done_event.wait(timeout=1.5))
                self.assertTrue(req_new.done_event.wait(timeout=1.5))
                self.assertIs(req_old.get_state(), BarrierState.FAILED, f"pause iter {i}")
                self.assertEqual(req_old.error_type, "reader_paused")
                self.assertEqual(req_old.resolve_count, 1)
                self.assertIs(req_new.get_state(), BarrierState.COMMITTED, f"pause iter {i}")
                self.assertEqual(req_new.resolve_count, 1)
                self.assertIn(11, gate._allowed_users)
            finally:
                allow_resolve.set()
                blk_rel.set()
                _stop_connected_gate(sender, recv_sock, reader)

        # 2) 10x unregister() del último callback -> register() -> nueva autorización.
        for i in range(10):
            sender, recv_sock = make_connected_udp_pair()
            state = _StubState(recv_sock)
            reader = BarrierSocketReader(state, start_paused=False)
            gate = ConsentTransportGate(reader, ssrc_to_id={1001: 11})
            gate.begin_session_sync(1)
            reader.start()

            at_resolve = threading.Event()
            allow_resolve = threading.Event()
            blk_hit = threading.Event()
            blk_rel = threading.Event()
            try:
                orig_resolve = reader._resolve_stolen_pending

                def _paused_resolve2(reqs, reason, error_type=None):
                    if error_type == "reader_paused" and not at_resolve.is_set():
                        at_resolve.set()
                        allow_resolve.wait(timeout=1.5)
                    return orig_resolve(reqs, reason, error_type=error_type)

                reader._resolve_stolen_pending = _paused_resolve2
                reader._before_apply_hook = lambda r: (
                    (blk_hit.set(), blk_rel.wait(timeout=1.5)) if r.kind == "drain_noop" else None
                )
                t_blk = threading.Thread(
                    target=lambda: reader.submit_barrier(
                        kind="drain_noop", user_id=None, expected_control_gen=0,
                        expected_transport_id=gate._transport_id, expected_session_token=gate._session_token,
                        apply_fn=lambda _r, _t: BarrierState.COMMITTED, timeout=2.0,
                    ),
                    daemon=True,
                )
                t_blk.start()
                self.assertTrue(blk_hit.wait(timeout=1.0))

                tid, stok = gate._transport_id, gate._session_token
                _k, cgen, _t, _s = gate.prepare_authorize(11, 100)
                req_old = reader.enqueue_barrier(
                    kind="authorize", user_id=11, expected_control_gen=cgen,
                    expected_transport_id=tid, expected_session_token=stok,
                    apply_fn=gate.make_authorize_apply_fn(11, 100, cgen, tid, stok),
                )
                self.assertIsNotNone(req_old)

                t_u = threading.Thread(
                    target=lambda: reader.unregister(gate._on_socket_datagram), daemon=True
                )
                t_u.start()
                self.assertTrue(at_resolve.wait(timeout=1.0))

                reader.register(gate._on_socket_datagram)
                req_new = reader.enqueue_barrier(
                    kind="authorize", user_id=11, expected_control_gen=cgen,
                    expected_transport_id=tid, expected_session_token=stok,
                    apply_fn=gate.make_authorize_apply_fn(11, 100, cgen, tid, stok),
                )
                self.assertIsNotNone(req_new)
                self.assertGreater(req_new.expected_reader_gen, req_old.expected_reader_gen)

                allow_resolve.set()
                t_u.join(timeout=1.5)
                blk_rel.set()
                t_blk.join(timeout=1.5)

                self.assertTrue(req_old.done_event.wait(timeout=1.5))
                self.assertTrue(req_new.done_event.wait(timeout=1.5))
                self.assertIs(req_old.get_state(), BarrierState.FAILED, f"unregister iter {i}")
                self.assertEqual(req_old.error_type, "reader_paused")
                self.assertEqual(req_old.resolve_count, 1)
                self.assertIs(req_new.get_state(), BarrierState.COMMITTED, f"unregister iter {i}")
                self.assertEqual(req_new.resolve_count, 1)
                self.assertIn(11, gate._allowed_users)
            finally:
                allow_resolve.set()
                blk_rel.set()
                _stop_connected_gate(sender, recv_sock, reader)


if __name__ == "__main__":
    unittest.main(verbosity=2)
