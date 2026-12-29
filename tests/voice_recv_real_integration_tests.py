"""Pruebas offline de integración contra la dependencia real discord-ext-voice-recv (PR #65).

Se ejecuta en la modalidad CI `regression-voice-recv-real` con:
  - discord.py[voice]==2.7.1
  - davey==0.1.7
  - discord-ext-voice-recv @ 4da8413355893ed93798be9b4f3a07bc083875f6
Sin credenciales, sin tokens ni conexiones reales a Discord.
"""

from __future__ import annotations

import inspect
import types
import unittest

import davey  # type: ignore
from discord.ext import voice_recv  # type: ignore
from discord.ext.voice_recv import opus as vr_opus  # type: ignore

from utils.dave_guard import VoiceReceiveCapability, install_dave_fail_closed_guard
import utils.voice_session_manager as vsm


class _UnencryptedErr(Exception):
    pass


_UnencryptedErr.__name__ = "UnencryptedWhenPassthroughDisabled"


class _OtherDaveErr(Exception):
    pass


_OtherDaveErr.__name__ = "NoValidCryptorFound"


class _FakePacket:
    def __init__(self, payload: bytes, *, silence: bool = False, seq: int = 1):
        self.decrypted_data = payload
        self.sequence = seq
        self.timestamp = seq * 960
        self._silence = silence

    def is_silence(self) -> bool:
        return self._silence

    def __bool__(self) -> bool:
        return True


class _FakeSession:
    def __init__(self, ready: bool = True, decrypt_fn=None):
        self.ready = ready
        self.epoch = 1
        self._decrypt_fn = decrypt_fn
        self.calls = 0

    def decrypt(self, user_id: int, media_type, data: bytes) -> bytes:
        self.calls += 1
        if self._decrypt_fn is not None:
            return self._decrypt_fn(user_id, media_type, data)
        return b"decrypted:" + data


class _SpyOpusDecoder:
    def __init__(self):
        self.calls = 0

    def decode(self, data, *, fec: bool = False) -> bytes:
        self.calls += 1
        return b"pcm:" + (data or b"")


class TestRealVoiceRecvPR65Integration(unittest.TestCase):
    def test_extension_and_decoder_are_real_site_packages(self):
        vr_file = inspect.getfile(voice_recv)
        opus_file = inspect.getfile(vr_opus.PacketDecoder)
        self.assertIn("site-packages", vr_file.replace("\\", "/"))
        self.assertIn("site-packages", opus_file.replace("\\", "/"))
        self.assertIs(vr_opus.davey, davey)
        self.assertTrue(vsm.HAS_VOICE_RECV)
        self.assertEqual(vsm.VOICE_RECV_STATUS, VoiceReceiveCapability.AVAILABLE)
        self.assertTrue(
            getattr(vr_opus.PacketDecoder._dave_decrypt_inner, "_musicbot_dave_fail_closed_patched", False)
        )
        # Idempotencia sobre PacketDecoder real
        patched = vr_opus.PacketDecoder._dave_decrypt_inner
        self.assertTrue(install_dave_fail_closed_guard())
        self.assertIs(vr_opus.PacketDecoder._dave_decrypt_inner, patched)

    def _make_decoder(self, session, *, proto: int = 1, ssrc_map=None):
        vc = types.SimpleNamespace(
            _connection=types.SimpleNamespace(
                dave_protocol_version=proto,
                can_encrypt=bool(proto >= 1 and session is not None and session.ready),
                dave_session=session,
            ),
            _get_id_from_ssrc=lambda ssrc: (ssrc_map if ssrc_map is not None else {77: 42}).get(ssrc),
        )
        sink = types.SimpleNamespace(voice_client=vc, wants_opus=lambda: True)
        router = types.SimpleNamespace(sink=sink)
        dec = vr_opus.PacketDecoder(router, 77)
        sink.wants_opus = lambda: False
        spy = _SpyOpusDecoder()
        dec._decoder = spy
        dec._get_cached_member = lambda: types.SimpleNamespace(id=42)
        return dec, spy

    def test_real_packet_decoder_fail_closed_and_valid_paths(self):
        # 1. UnencryptedWhenPassthroughDisabled -> bloqueado antes de Opus
        sess = _FakeSession(
            ready=True,
            decrypt_fn=lambda _u, _m, _d: (_ for _ in ()).throw(
                _UnencryptedErr("UnencryptedWhenPassthroughDisabled")
            ),
        )
        dec, spy = self._make_decoder(sess)
        self.assertIsNone(dec._process_packet(_FakePacket(b"unenc", seq=1)))
        self.assertEqual(spy.calls, 0)
        self.assertEqual(dec._dave_drops, 1)
        self.assertEqual(dec._dave_unencrypted_drops, 1)

        # 2. Silencio -> permitido sin decrypt
        calls_before = sess.calls
        res_sil = dec._process_packet(_FakePacket(b"\xf8\xff\xfe", silence=True, seq=2))
        self.assertIsNotNone(res_sil)
        self.assertEqual(sess.calls, calls_before)
        self.assertEqual(dec._dave_drops, 1)
        self.assertEqual(spy.calls, 1)

        # 3. Paquete válido descifrado -> llega a Opus con payload descifrado
        sess._decrypt_fn = lambda _u, mt, d: (
            b"ok:" + d if mt == davey.MediaType.audio else (_ for _ in ()).throw(ValueError("bad media type"))
        )
        res_ok = dec._process_packet(_FakePacket(b"cipher", seq=3))
        self.assertIsNotNone(res_ok)
        self.assertEqual(res_ok.pcm, b"pcm:ok:cipher")
        self.assertEqual(spy.calls, 2)

        # 4. Otro error DAVE -> bloqueado, incrementa _dave_drops pero no _dave_unencrypted_drops
        sess._decrypt_fn = lambda _u, _m, _d: (_ for _ in ()).throw(_OtherDaveErr("no cryptor"))
        self.assertIsNone(dec._process_packet(_FakePacket(b"cipher2", seq=4)))
        self.assertEqual(spy.calls, 2)
        self.assertEqual(dec._dave_drops, 2)
        self.assertEqual(dec._dave_unencrypted_drops, 1)

        # 5. Sesión no lista -> bloqueado
        sess.ready = False
        self.assertIsNone(dec._process_packet(_FakePacket(b"cipher3", seq=5)))
        self.assertEqual(spy.calls, 2)
        self.assertEqual(dec._dave_drops, 3)

        # 6. SSRC sin mapear -> bloqueado
        sess.ready = True
        dec_unmapped, spy_unmapped = self._make_decoder(sess, ssrc_map={})
        self.assertIsNone(dec_unmapped._process_packet(_FakePacket(b"cipher4", seq=6)))
        self.assertEqual(spy_unmapped.calls, 0)
        self.assertEqual(dec_unmapped._dave_drops, 1)

        # 7. Protocolo 0 (sin E2EE) -> permitido
        dec_p0, spy_p0 = self._make_decoder(None, proto=0)
        self.assertIsNotNone(dec_p0._process_packet(_FakePacket(b"plain0", seq=7)))
        self.assertEqual(spy_p0.calls, 1)

    def test_audio_sinks_are_real_voice_recv_subclasses_with_segmenter(self):
        import asyncio
        from modules.voice_receiver import DiscordAudioSink
        from translator.audio_sink import TranslatorAudioSink
        from utils.audio_segmentation import VOICE_COMMANDS_ENDPOINTING_CONFIG

        self.assertTrue(issubclass(DiscordAudioSink, voice_recv.AudioSink))
        self.assertTrue(issubclass(TranslatorAudioSink, voice_recv.AudioSink))

        d_sink = DiscordAudioSink(
            allowed_users={1},
            endpointing_config=VOICE_COMMANDS_ENDPOINTING_CONFIG,
        )
        self.assertFalse(d_sink.wants_opus())
        voice_pcm = b"\x00\x20" * 1920  # 20ms stereo 48kHz int16
        d_sink.write(types.SimpleNamespace(id=1), types.SimpleNamespace(pcm=voice_pcm), now_ts=1.0)
        self.assertEqual(d_sink.get_buffer_size(1), len(voice_pcm))
        d_sink.cleanup()
        self.assertEqual(d_sink.get_buffer_size(1), 0)

        loop = asyncio.new_event_loop()
        try:
            t_sink = TranslatorAudioSink(
                on_speech=lambda _u, _p: asyncio.sleep(0),
                active_users={2},
                loop=loop,
            )
            self.assertFalse(t_sink.wants_opus())
            t_sink.write(types.SimpleNamespace(id=2), types.SimpleNamespace(pcm=voice_pcm), now_ts=1.0)
            self.assertEqual(t_sink._buffer_bytes.get(2, 0), len(voice_pcm))
            t_sink.cleanup()
            self.assertEqual(t_sink._buffer_bytes, {})
        finally:
            loop.close()

    def test_p017_real_voice_recv_router_and_decoder_reset_semantics(self):
        from discord.ext.voice_recv import router as vr_router
        from utils.voice_transport_gate import (
            BarrierSocketReader,
            ConsentTransportGate,
            SewyVoiceConnectionState,
            reset_ssrc_decoder_safe,
            stop_original_socket_reader,
        )

        # VoiceRecvClientCls must be wrapped with SewyVoiceRecvClient while subclassing real VoiceRecvClient
        self.assertTrue(issubclass(vsm.VoiceRecvClientCls, voice_recv.VoiceRecvClient))
        self.assertEqual(vsm.VoiceRecvClientCls.__name__, "SewyVoiceRecvClient")

        # Real PacketRouter.destroy_decoder() blackholes ssrc; reset_ssrc_decoder_safe() does not & updates _cached_id
        class _Sink:
            def wants_opus(self) -> bool:
                return True

            def write(self, _u, _d) -> None:
                pass

            def cleanup(self) -> None:
                pass

        class _Reader:
            error = None

            def _get_id_from_ssrc(self, _ssrc: int):
                return None

        r_pitfall = vr_router.PacketRouter(_Sink(), _Reader())
        dec_pitfall = vr_opus.PacketDecoder(r_pitfall, 777)
        r_pitfall.decoders[777] = dec_pitfall
        r_pitfall.destroy_decoder(777)
        self.assertIn(777, r_pitfall._dropped_ssrcs)

        r_safe = vr_router.PacketRouter(_Sink(), _Reader())
        dec_safe = vr_opus.PacketDecoder(r_safe, 777)
        dec_safe.set_user_id(11)
        dec_safe._last_seq = 55
        dec_safe._last_ts = 52800
        dec_safe._dave_ok.add(55)
        dec_safe._dave_bad.add(54)
        r_safe.decoders[777] = dec_safe
        # Prove upstream reset() leaves _cached_id untouched
        dec_safe.reset()
        self.assertEqual(dec_safe._cached_id, 11)
        # Prove reset_ssrc_decoder_safe() updates _cached_id and avoids _dropped_ssrcs
        self.assertTrue(reset_ssrc_decoder_safe(r_safe, 777, 33))
        self.assertEqual(dec_safe._cached_id, 33)
        self.assertNotIn(777, r_safe._dropped_ssrcs)
        self.assertEqual(dec_safe._last_seq, -1)
        self.assertEqual(dec_safe._dave_ok, set())
        self.assertEqual(dec_safe._dave_bad, set())

        # Real SewyVoiceConnectionState stops original SocketReader and installs BarrierSocketReader + Gate
        fake_vc = types.SimpleNamespace(_ssrc_to_id={}, _reader=None)
        conn = SewyVoiceConnectionState(fake_vc)
        try:
            self.assertFalse(conn._orig_reader.is_alive())
            self.assertIsInstance(conn._socket_reader, BarrierSocketReader)
            self.assertIsInstance(conn._transport_gate, ConsentTransportGate)
            self.assertEqual(len(conn._socket_reader._callbacks), 1)
        finally:
            conn._socket_reader.stop()
            conn._socket_reader.join(timeout=1.0)
            stop_original_socket_reader(conn._orig_reader, timeout=0.5)

    def test_T_P017_34_real_wrapped_voice_recv_client_preserves_hook_speaking_and_receive(self):
        import asyncio
        import socket
        import struct
        import threading
        from discord.ext.voice_recv import voice_client as vr_vc
        from utils.voice_transport_gate import BarrierState

        # Instantiate real wrapped VoiceRecvClient subclass with real discord.py 2.7.1 + voice_recv@4da84133
        fake_guild = types.SimpleNamespace(get_member=lambda uid: types.SimpleNamespace(id=uid))
        fake_channel = types.SimpleNamespace(guild=fake_guild)
        fake_loop = asyncio.new_event_loop()
        fake_client = types.SimpleNamespace(
            _connection=types.SimpleNamespace(loop=fake_loop),
            dispatch=lambda *_a, **_kw: None,
        )
        vc = vsm.VoiceRecvClientCls(fake_client, fake_channel)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sender.bind(("127.0.0.1", 0))
        recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_sock.bind(("127.0.0.1", 0))
        recv_sock.connect(sender.getsockname())
        sender.connect(recv_sock.getsockname())
        sender.setblocking(False)
        recv_sock.setblocking(False)
        try:
            # 1) Hook MUST be the exact real voice_recv hook (NOT None!)
            self.assertIs(vc._connection.hook, vr_vc.hook)
            # 2) Gate MUST share the live vc._ssrc_to_id dict
            gate = vc._connection._transport_gate
            self.assertIs(gate._ssrc_to_id, vc._ssrc_to_id)

            # 3) Simulate Discord WebSocket SPEAKING event through the REAL hook
            ws_stub = types.SimpleNamespace(_connection=vc._connection, SPEAKING=5, READY=2, SESSION_DESCRIPTION=4)
            fake_loop.run_until_complete(
                vc._connection.hook(ws_stub, {"op": 5, "d": {"user_id": "11", "ssrc": 1001, "speaking": 1}})
            )
            self.assertEqual(vc._ssrc_to_id, {1001: 11})

            # 4) Attach real PacketRouter, authorize user 11, and confirm RTP packet reaches downstream listener
            from discord.ext.voice_recv import router as vr_router

            class _NoopSink:
                def wants_opus(self) -> bool:
                    return True

                def write(self, _u, _d) -> None:
                    pass

                def cleanup(self) -> None:
                    pass

            class _NoopReader:
                error = None

                def _get_id_from_ssrc(self, ssrc: int):
                    return vc._ssrc_to_id.get(ssrc)

            real_router = vr_router.PacketRouter(_NoopSink(), _NoopReader())
            vc._reader = types.SimpleNamespace(packet_router=real_router)
            vc._connection.socket = recv_sock
            vc._connection._socket_reader.resume()
            gate.begin_session_sync(1)
            got = []
            got_ev = threading.Event()
            gate.add_socket_listener(lambda d: (got.append(struct.unpack_from("!H", d, 2)[0]), got_ev.set()))
            st, _g, _e = gate.authorize_user(11, 100, timeout=1.0)
            self.assertIs(st, BarrierState.COMMITTED)
            pkt = struct.pack("!BBHII", 0x80, 120, 42, 42 * 960, 1001) + b"\x01\x02\x03\x04"
            sender.send(pkt)
            self.assertTrue(got_ev.wait(timeout=1.5))
            self.assertEqual(got, [42])
            self.assertEqual(gate.dropped_unknown_ssrc, 0)
        finally:
            vc._connection._socket_reader.stop()
            vc._connection._socket_reader.join(timeout=1.0)
            sender.close()
            recv_sock.close()
            fake_loop.close()

    def test_T_P017_45_client_disconnect_without_reader_reentry_and_reassignment(self):
        import asyncio
        from discord.ext.voice_recv import voice_client as vr_vc
        from discord.utils import MISSING

        fake_guild = types.SimpleNamespace(get_member=lambda uid: types.SimpleNamespace(id=uid))
        fake_channel = types.SimpleNamespace(guild=fake_guild)
        fake_loop = asyncio.new_event_loop()
        fake_client = types.SimpleNamespace(
            _connection=types.SimpleNamespace(loop=fake_loop),
            dispatch=lambda *_a, **_kw: None,
        )
        vc = vsm.VoiceRecvClientCls(fake_client, fake_channel)
        try:
            self.assertIs(vc._connection.hook, vr_vc.hook)
            self.assertIs(vc._reader, MISSING)
            ws_stub = types.SimpleNamespace(
                _connection=vc._connection,
                SPEAKING=5,
                READY=2,
                SESSION_DESCRIPTION=4,
                CLIENT_DISCONNECT=13,
            )

            # 1) SPEAKING(11, 1001) + SPEAKING(22, 2002) -> CLIENT_DISCONNECT(11) without AudioReader.
            fake_loop.run_until_complete(
                vc._connection.hook(ws_stub, {"op": 5, "d": {"user_id": "11", "ssrc": 1001, "speaking": 1}})
            )
            fake_loop.run_until_complete(
                vc._connection.hook(ws_stub, {"op": 5, "d": {"user_id": "22", "ssrc": 2002, "speaking": 1}})
            )
            fake_loop.run_until_complete(
                vc._connection.hook(ws_stub, {"op": 13, "d": {"user_id": "11"}})
            )
            self.assertEqual(vc._id_to_ssrc, {22: 2002})
            self.assertEqual(vc._ssrc_to_id, {2002: 22})

            # 2) Re-entry SPEAKING(11, 1002) leaves zero stale 1001 mapping.
            fake_loop.run_until_complete(
                vc._connection.hook(ws_stub, {"op": 5, "d": {"user_id": "11", "ssrc": 1002, "speaking": 1}})
            )
            self.assertEqual(vc._id_to_ssrc, {22: 2002, 11: 1002})
            self.assertEqual(vc._ssrc_to_id, {2002: 22, 1002: 11})

            # 3) Reassignment of 1002 to user 33 followed by late disconnect of 11 preserves 33.
            fake_loop.run_until_complete(
                vc._connection.hook(ws_stub, {"op": 5, "d": {"user_id": "33", "ssrc": 1002, "speaking": 1}})
            )
            fake_loop.run_until_complete(
                vc._connection.hook(ws_stub, {"op": 13, "d": {"user_id": "11"}})
            )
            self.assertEqual(vc._ssrc_to_id.get(1002), 33)
            self.assertEqual(vc._id_to_ssrc.get(33), 1002)
            self.assertEqual(vc._ssrc_to_id.get(2002), 22)

            # 4) With active speaking_timer, drop_ssrc is called only for disconnected user's own SSRC.
            dropped: list[int] = []

            class _FakeSpeakingTimer:
                def drop_ssrc(self, ssrc: int) -> None:
                    dropped.append(ssrc)

            class _FakePacketRouter:
                _lock = __import__("threading").RLock()
                decoders = {}

                def set_user_id(self, _ssrc: int, _uid: int) -> None:
                    pass

            vc._reader = types.SimpleNamespace(
                speaking_timer=_FakeSpeakingTimer(),
                packet_router=_FakePacketRouter(),
            )
            vc._remove_ssrc(user_id=22)
            self.assertEqual(dropped, [2002])
            self.assertEqual(vc._ssrc_to_id, {1002: 33})
            self.assertEqual(vc._id_to_ssrc, {33: 1002})
        finally:
            vc._connection._socket_reader.stop()
            vc._connection._socket_reader.join(timeout=1.0)
            fake_loop.close()

    def test_T_P017_48_global_ssrc_cap_and_dirty_reset_bounds_on_real_wrapper(self):
        import asyncio
        import threading
        from discord.ext.voice_recv import voice_client as vr_vc
        from discord.utils import MISSING
        from utils.voice_transport_gate import BarrierState

        def _make_vc(max_ssrcs: int, *, with_udp: bool = False):
            import socket

            fake_guild = types.SimpleNamespace(get_member=lambda uid: types.SimpleNamespace(id=uid))
            fake_channel = types.SimpleNamespace(guild=fake_guild)
            fake_loop = asyncio.new_event_loop()
            fake_client = types.SimpleNamespace(
                _connection=types.SimpleNamespace(loop=fake_loop),
                dispatch=lambda *_a, **_kw: None,
            )
            vc = vsm.VoiceRecvClientCls(fake_client, fake_channel)
            gate = vc._connection._transport_gate
            gate._max_tracked_ssrcs = max_ssrcs
            socks: list[socket.socket] = []
            if with_udp:
                sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sender.bind(("127.0.0.1", 0))
                recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                recv_sock.bind(("127.0.0.1", 0))
                recv_sock.connect(sender.getsockname())
                sender.connect(recv_sock.getsockname())
                sender.setblocking(False)
                recv_sock.setblocking(False)
                vc._connection.socket = recv_sock
                vc._connection._socket_reader.resume()
                socks = [sender, recv_sock]
            ws_stub = types.SimpleNamespace(
                _connection=vc._connection,
                SPEAKING=5,
                READY=2,
                SESSION_DESCRIPTION=4,
                CLIENT_DISCONNECT=13,
            )
            return vc, gate, ws_stub, fake_loop, socks

        # 1) 601 distinct unauthorized users via real hook without AudioReader (cap=512).
        vc, gate, ws_stub, fake_loop, _s1 = _make_vc(512)
        try:
            self.assertIs(vc._connection.hook, vr_vc.hook)
            self.assertIs(vc._reader, MISSING)
            for i in range(1, 602):
                fake_loop.run_until_complete(
                    vc._connection.hook(
                        ws_stub, {"op": 5, "d": {"user_id": str(10_000 + i), "ssrc": i, "speaking": 1}}
                    )
                )
            with gate._lock:
                self.assertEqual(len(gate._allowed_users), 0)
                self.assertLessEqual(len(gate._last_mapped_user_by_ssrc), 512)
                self.assertLessEqual(len(gate._trackers), 512)
                self.assertLessEqual(len(gate._ssrc_last_seen_seq), 512)
                self.assertLessEqual(len(gate._dirty_decoder_ssrcs), 512)
                self.assertLessEqual(len(vc._ssrc_to_id), 512)
                self.assertLessEqual(len(vc._id_to_ssrc), 512)
                self.assertEqual({v: k for k, v in vc._ssrc_to_id.items()}, vc._id_to_ssrc)

            # 600 CLIENT_DISCONNECT without PacketRouter -> zero pending _dirty_decoder_ssrcs!
            for i in range(1, 601):
                fake_loop.run_until_complete(
                    vc._connection.hook(ws_stub, {"op": 13, "d": {"user_id": str(10_000 + i)}})
                )
            with gate._lock:
                self.assertEqual(len(gate._dirty_decoder_ssrcs), 0)
                self.assertEqual(len(vc._ssrc_to_id), 1)
                self.assertEqual(len(vc._id_to_ssrc), 1)
                self.assertEqual({v: k for k, v in vc._ssrc_to_id.items()}, vc._id_to_ssrc)
        finally:
            vc._connection._socket_reader.stop()
            vc._connection._socket_reader.join(timeout=1.0)
            fake_loop.close()

        # 2) 10 active authorized users survive 600 unauthorized SPEAKING + disconnects.
        vc2, gate2, ws_stub2, fake_loop2, socks2 = _make_vc(512, with_udp=True)
        try:
            gate2.begin_session_sync(1)
            for u in range(1, 11):
                fake_loop2.run_until_complete(
                    vc2._connection.hook(ws_stub2, {"op": 5, "d": {"user_id": str(u), "ssrc": u, "speaking": 1}})
                )
                self.assertIs(gate2.authorize_user(u, 100)[0], BarrierState.COMMITTED)
            for i in range(100, 700):
                fake_loop2.run_until_complete(
                    vc2._connection.hook(
                        ws_stub2, {"op": 5, "d": {"user_id": str(20_000 + i), "ssrc": i, "speaking": 1}}
                    )
                )
            with gate2._lock:
                self.assertLessEqual(len(vc2._ssrc_to_id), 512)
                self.assertLessEqual(len(vc2._id_to_ssrc), 512)
                self.assertEqual({v: k for k, v in vc2._ssrc_to_id.items()}, vc2._id_to_ssrc)
                for u in range(1, 11):
                    self.assertIn(u, gate2._allowed_users)
                    self.assertEqual(vc2._ssrc_to_id.get(u), u)
                    self.assertEqual(vc2._id_to_ssrc.get(u), u)
        finally:
            vc2._connection._socket_reader.stop()
            vc2._connection._socket_reader.join(timeout=1.0)
            for s in socks2:
                s.close()
            fake_loop2.close()

        # 3) Saturation: 32 distinct active authorized users (cap=32); 33rd rejected fail-closed.
        vc3, gate3, ws_stub3, fake_loop3, socks3 = _make_vc(32, with_udp=True)
        try:
            gate3.begin_session_sync(1)
            for i in range(1, 33):
                fake_loop3.run_until_complete(
                    vc3._connection.hook(
                        ws_stub3, {"op": 5, "d": {"user_id": str(100 + i), "ssrc": 500 + i, "speaking": 1}}
                    )
                )
                self.assertIs(gate3.authorize_user(100 + i, 200)[0], BarrierState.COMMITTED)
            fake_loop3.run_until_complete(
                vc3._connection.hook(ws_stub3, {"op": 5, "d": {"user_id": "999", "ssrc": 999, "speaking": 1}})
            )
            with gate3._lock:
                self.assertGreaterEqual(gate3.dropped_ssrc_cap_saturated, 1)
                self.assertEqual(len(vc3._ssrc_to_id), 32)
                self.assertEqual(len(vc3._id_to_ssrc), 32)
                self.assertNotIn(999, vc3._ssrc_to_id)
                self.assertNotIn(999, vc3._id_to_ssrc)
                self.assertEqual({v: k for k, v in vc3._ssrc_to_id.items()}, vc3._id_to_ssrc)
        finally:
            vc3._connection._socket_reader.stop()
            vc3._connection._socket_reader.join(timeout=1.0)
            for s in socks3:
                s.close()
            fake_loop3.close()

        # 4) With live PacketRouter: hook destroys decoder & clears _dirty_decoder_ssrcs;
        #    direct _remove_ssrc on a live decoder resets it and clears _cached_id.
        vc4, gate4, ws_stub4, fake_loop4, _s4 = _make_vc(32)
        try:
            resets: list[int] = []
            destroyed: list[int] = []

            class _FakeDec:
                def __init__(self, ssrc: int, uid: int) -> None:
                    self.ssrc = ssrc
                    self._cached_id = uid

                def reset(self) -> None:
                    resets.append(self.ssrc)

                def set_user_id(self, uid: int | None) -> None:
                    self._cached_id = uid

            dec = _FakeDec(777, 55)
            dec2 = _FakeDec(778, 56)

            class _FakeRouter:
                _lock = threading.RLock()
                decoders = {777: dec, 778: dec2}

                def set_user_id(self, _ssrc: int, _uid: int) -> None:
                    pass

                def destroy_decoder(self, ssrc: int) -> None:
                    destroyed.append(ssrc)
                    self.decoders.pop(ssrc, None)

            class _FakeTimer:
                def drop_ssrc(self, _ssrc: int) -> None:
                    pass

            vc4._reader = types.SimpleNamespace(
                packet_router=_FakeRouter(),
                speaking_timer=_FakeTimer(),
                event_router=types.SimpleNamespace(dispatch=lambda *_a, **_kw: None),
            )
            fake_loop4.run_until_complete(
                vc4._connection.hook(ws_stub4, {"op": 5, "d": {"user_id": "55", "ssrc": 777, "speaking": 1}})
            )
            fake_loop4.run_until_complete(
                vc4._connection.hook(ws_stub4, {"op": 13, "d": {"user_id": "55"}})
            )
            self.assertEqual(destroyed, [777])
            self.assertEqual(gate4._dirty_decoder_ssrcs, {})
            self.assertEqual(vc4._ssrc_to_id, {})
            self.assertEqual(vc4._id_to_ssrc, {})

            # Direct _remove_ssrc while decoder still exists in router resets it and clears _cached_id.
            fake_loop4.run_until_complete(
                vc4._connection.hook(ws_stub4, {"op": 5, "d": {"user_id": "56", "ssrc": 778, "speaking": 1}})
            )
            vc4._remove_ssrc(user_id=56)
            self.assertEqual(resets, [778])
            self.assertIsNone(dec2._cached_id)
            self.assertEqual(gate4._dirty_decoder_ssrcs, {})
            self.assertEqual(vc4._ssrc_to_id, {})
            self.assertEqual(vc4._id_to_ssrc, {})
        finally:
            vc4._connection._socket_reader.stop()
            vc4._connection._socket_reader.join(timeout=1.0)
            fake_loop4.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
