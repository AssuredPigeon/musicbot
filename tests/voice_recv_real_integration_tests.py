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


if __name__ == "__main__":
    unittest.main(verbosity=2)
