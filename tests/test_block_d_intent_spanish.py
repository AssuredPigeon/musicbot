"""Bloque D — Regresiones públicas independientes para IntentProcessor en español (Rondas 1 y 2).

Cubre:
  1. Normalización Unicode NFC/NFD preservando estrictamente la letra ñ y Ñ (P1.16).
  2. Comandos musicales positivos con/sin tildes, cortesía opcional y ejemplos del README.
  3. Conversión y validación estricta de números en español (0–100) sin fallthrough (P1.13).
  4. Validación defensiva en VoiceCommandHandler, MusicPlayer._process_basic_voice_command() y /transcription.
  5. Protección contra negaciones iniciales, cortesía y cancelaciones finales explícitas (P1.14).
  6. Preservación de títulos musicales, artistas, paréntesis, tildes, ñ y 'de' inicial (P1.15).
  7. Reducción conservadora de ambigüedad en queue y toca/tocar (P2.2).
  8. Logs sanitizados ante excepciones internas.
"""

from __future__ import annotations

import logging
import threading
import unicodedata
import unittest
from unittest.mock import AsyncMock, patch

# Reutilizar harness de stubs ligeros solo para dependencias ausentes (discord, tortoise, etc.)
import tests.test_block_0a_regression as base_reg  # noqa: F401

from modules import transcription_server
from modules.intent_processor import (
    IntentProcessor,
    normalize_spanish_text,
    parse_spanish_number,
)
from modules.music_player import MusicPlayer
from modules.voice_commands import VoiceCommandHandler


class TestBlockDSpanishNormalizationAndNumbers(unittest.TestCase):
    def test_normalize_spanish_preserves_enye_nfc_and_nfd(self):
        self.assertEqual(normalize_spanish_text("¡Continúa la Música!"), "continua la musica")
        self.assertEqual(normalize_spanish_text("Niña Bonita"), "niña bonita")
        self.assertEqual(normalize_spanish_text("¿Año Nuevo en España?"), "año nuevo en españa")
        self.assertEqual(normalize_spanish_text("SUEÑO,  ESPAÑOL..."), "sueño español")
        self.assertEqual(normalize_spanish_text(""), "")
        self.assertEqual(normalize_spanish_text("   ¡¿...?!   "), "")

        nfc = unicodedata.normalize("NFC", "Niña Año Sueño")
        nfd = unicodedata.normalize("NFD", "Niña Año Sueño")
        self.assertNotEqual(nfc, nfd)
        self.assertEqual(normalize_spanish_text(nfc), "niña año sueño")
        self.assertEqual(normalize_spanish_text(nfd), "niña año sueño")

    def test_parse_spanish_numbers_0_to_100_and_invalid_rejected(self):
        valid_cases = [
            ("0", 0),
            ("0%", 0),
            ("cero", 0),
            ("50", 50),
            ("50%", 50),
            ("cincuenta", 50),
            ("setenta y cinco", 75),
            ("100", 100),
            ("100%", 100),
            ("cien", 100),
            ("cien por ciento", 100),
            ("dieciséis", 16),
            ("diez y siete", 17),
            ("veinte", 20),
            ("veintiuno", 21),
            ("veintiún", 21),
            ("veintidós", 22),
            ("veintidos", 22),
            ("veinte y tres", 23),
            ("treinta y uno", 31),
            ("noventa y nueve", 99),
        ]
        for raw, expected in valid_cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_spanish_number(raw), expected)

        invalid_cases = [
            "",
            "-0",
            "-5",
            "101",
            "999",
            "12.5",
            "12,5",
            ".99",
            ",5",
            ".75",
            "50.",
            "50,",
            "ciento veinte",
            "al máximo",
            "alto",
            "música",
            "más fuerte",
            "treinta y nada",
        ]
        for invalid in invalid_cases:
            with self.subTest(invalid=invalid):
                self.assertIsNone(parse_spanish_number(invalid))


class TestBlockDIntentClassification(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.ip = IntentProcessor()

    async def test_positive_control_commands_with_and_without_accents(self):
        cases = [
            ("pausa", "pause"),
            ("Pausa la música", "pause"),
            ("¡Pausa la canción, por favor!", "pause"),
            ("haz una pausa", "pause"),
            ("continúa", "resume"),
            ("continua la musica", "resume"),
            ("Oye, continúa la música", "resume"),
            ("reanuda la reproducción", "resume"),
            ("vuelve a reproducir", "resume"),
            ("salta", "skip"),
            ("siguiente canción", "skip"),
            ("cambia de canción", "skip"),
            ("pasa a la siguiente", "skip"),
            ("detén la música", "stop"),
            ("detener", "stop"),
            ("termina la reproducción", "stop"),
            ("apaga la música", "stop"),
            ("para todo", "stop"),
            ("muestra la cola", "queue"),
            ("enseña la cola", "queue"),
            (unicodedata.normalize("NFD", "Enseña la cola"), "queue"),
            ("¿Qué hay en la cola?", "queue"),
            ("qué canciones hay en la cola", "queue"),
            ("cola", "queue"),
            ("ayuda", "help"),
            ("¿cómo funciona el bot?", "help"),
            ("Sewy, pausa la música por favor", "pause"),
        ]
        for text, expected_intent in cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], expected_intent)
                self.assertEqual(res["entities"], [])

    async def test_readme_voice_command_examples(self):
        readme_cases = [
            ("reproduce Niña Bonita", "play_song", [{"type": "song", "value": "niña bonita"}]),
            ("pon la de no me dejes", "play_song", [{"type": "song", "value": "la de no me dejes"}]),
            ("pausa", "pause", []),
            ("pausa la música, por favor", "pause", []),
            ("continúa la música", "resume", []),
            ("reanuda", "resume", []),
            ("salta", "skip", []),
            ("siguiente canción", "skip", []),
            ("detén la música", "stop", []),
            ("apaga la música", "stop", []),
            ("volumen 70", "volume", [{"type": "volume_level", "value": 70}]),
            ("pon el volumen a setenta y cinco", "volume", [{"type": "volume_level", "value": 75}]),
            ("sube el volumen al cien por ciento", "volume", [{"type": "volume_level", "value": 100}]),
            ("muestra la cola", "queue", []),
            ("ayuda", "help", []),
        ]
        for text, expected_intent, expected_entities in readme_cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], expected_intent)
                self.assertEqual(res["entities"], expected_entities)

    async def test_volume_bounds_and_no_fallthrough_to_play_song_or_max(self):
        valid_cases = [
            ("volumen 0", 0),
            ("pon el volumen a 0%", 0),
            ("baja el volumen a cero", 0),
            ("volumen 50", 50),
            ("volumen cincuenta", 50),
            ("pon el volumen a 50", 50),
            ("pon el volumen a setenta y cinco", 75),
            ("sube el volumen al cien por ciento", 100),
            ("pon el volumen a 100%", 100),
            ("volumen veintidos", 22),
            ("ajusta el volumen a dieciséis", 16),
            ("cambia el volumen a treinta por favor", 30),
        ]
        for text, expected_level in valid_cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "volume")
                self.assertEqual(res["entities"], [{"type": "volume_level", "value": expected_level}])

        res_bare = await self.ip.process_text("sube el volumen")
        self.assertEqual(res_bare["intent"], "volume")
        self.assertEqual(res_bare["entities"], [])

        # P1.13: volúmenes inválidos JAMÁS deben disparar set_volume(1.0) ni play_song
        mp = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp)
        invalid_volume_phrases = [
            "volumen 999",
            "pon el volumen a 101",
            "pon el volumen a -5",
            "pon el volumen a ciento veinte",
            "pon el volumen a 12.5",
            "pon el volumen a 12,5",
            "pon el volumen al máximo",
            "volumen está muy raro hoy",
        ]
        for phrase in invalid_volume_phrases:
            with self.subTest(invalid_phrase=phrase):
                res = await self.ip.process_text(phrase)
                self.assertEqual(res["intent"], "unknown")
                self.assertEqual(res["entities"], [])
                await handler.handle_voice_command(1, 10, res["intent"], res["entities"], phrase)
        self.assertEqual(mp.set_volume.await_count, 0)
        self.assertEqual(mp.play_song.await_count, 0)

        # Extremos válidos llegan exactamente a 0.0 y 1.0
        for phrase, expected_float in (("baja el volumen a cero", 0.0), ("pon el volumen a 100%", 1.0)):
            res = await self.ip.process_text(phrase)
            await handler.handle_voice_command(1, 10, res["intent"], res["entities"], phrase)
        self.assertEqual([c.args[0] for c in mp.set_volume.await_args_list], [0.0, 1.0])

        # Validación defensiva directa en VoiceCommandHandler y MusicPlayer._process_basic_voice_command
        mp_def = AsyncMock()
        handler_def = VoiceCommandHandler(bot=None, music_player=mp_def)
        fake_player = MusicPlayer.__new__(MusicPlayer)
        fake_player.set_volume = AsyncMock(return_value="ok")
        fake_player._notify_user = AsyncMock()
        for bad_val in (999, 101, -5, True, False, "50", 12.5, None):
            with self.subTest(bad_val=bad_val):
                reply = await handler_def.handle_voice_command(
                    1, 10, "volume", [{"type": "volume_level", "value": bad_val}], "volumen"
                )
                self.assertIn("0 al 100", reply)
                await fake_player._process_basic_voice_command(
                    10, 1, "volume", [{"type": "volume_level", "value": bad_val}]
                )
        self.assertEqual(mp_def.set_volume.await_count, 0)
        self.assertEqual(fake_player.set_volume.await_count, 0)

    async def test_negations_courtesy_and_trailing_cancellations(self):
        mp = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp)
        cases = [
            "no reproduzcas nada",
            "por favor no pongas música",
            "nunca pauses la canción",
            "no quiero escuchar nada",
            "tampoco subas el volumen",
            "jamás detengas la música",
            "mejor no",
            "no pongas nada",
            "pon nada por favor",
            "reproduce nada, por favor",
            "pon ninguna canción, por favor",
            "pon música, mejor no",
            "pon música y no reproduzcas nada",
            "pon rock, olvídalo",
            "reproduce jazz, déjalo así",
            "reproduce nada",
            "pon nada",
            "reproduce",
            "pon",
        ]
        for text in cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "unknown")
                self.assertEqual(res["entities"], [])
                await handler.handle_voice_command(1, 10, res["intent"], res["entities"], text)
        self.assertEqual(mp.play_song.await_count, 0)
        self.assertEqual(mp.set_volume.await_count, 0)

    async def test_conversational_and_ambiguous_inputs_return_unknown(self):
        mp = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp)
        cases = [
            "hola, ¿cómo estás?",
            "me gusta mucho esta música",
            "qué buena canción",
            "¿qué pasa?",
            "¿Qué hay?",
            "Toca trabajar mañana",
            "Toca esperar a que termine",
            "para qué sirve esto",
            "quiero dormir",
            "japon musica anime",
            "oye",
            "hola",
            "",
            "   ",
            "...",
            "¡¿?!",
        ]
        for text in cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "unknown")
                self.assertEqual(res["entities"], [])
                await handler.handle_voice_command(1, 10, res["intent"], res["entities"], text)
        self.assertEqual(mp.play_song.await_count, 0)
        self.assertEqual(mp.get_queue.await_count, 0)

    async def test_song_titles_artists_parentheses_and_embedded_negations_preserved(self):
        cases = [
            ("Pon De Música Ligera", "de música ligera"),
            ("Pon De Música Ligera de Soda Stereo", "de música ligera de soda stereo"),
            ("Pon la canción De Música Ligera", "de música ligera"),
            ("Pon la canción de Soda Stereo", "de soda stereo"),
            ("Reproduce Sweet Dreams (Are Made of This)", "sweet dreams (are made of this)"),
            ("Reproduce Despacito, por favor", "despacito"),
            ("pon la de no me dejes", "la de no me dejes"),
            ("reproduce No Woman No Cry", "no woman no cry"),
            ("pon No me olvides", "no me olvides"),
            ("pon No Te Apartes De Mí", "no te apartes de mí"),
            ("reproduce Shape of You", "shape of you"),
            ("pon música de japon", "música de japon"),
            ("reproduce Niña Bonita de Chino y Nacho", "niña bonita de chino y nacho"),
            (unicodedata.normalize("NFD", "Reproduce Niña Bonita"), "niña bonita"),
            ("pon Canción de Otoño - Silvio Rodríguez", "canción de otoño - silvio rodríguez"),
            ("reproduce Don't Stop Me Now", "don't stop me now"),
            ("reprodúceme Sueño de Año Nuevo", "sueño de año nuevo"),
            ("Reproduce la canción Volumen 50", "volumen 50"),
            ("Pon la canción Volumen 50", "volumen 50"),
            ("Toca la canción Despacito", "despacito"),
        ]
        for text, expected_song in cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "play_song")
                self.assertEqual(res["entities"], [{"type": "song", "value": expected_song}])

    async def test_volume_60_case_matrix_and_leading_decimals_across_consumers(self):
        prefixes = [
            "Pon el volumen",
            "Ponme el volumen",
            "¿Puedes poner el volumen",
            "¿Podrías poner el volumen",
        ]
        separators = [" a ", ": ", ", a "]
        values = ["50", "101", "-5", "12.5", ".75"]

        mp_handler = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp_handler)
        mp_srv = AsyncMock()
        srv_handler = VoiceCommandHandler(bot=None, music_player=mp_srv)
        fake_player = MusicPlayer.__new__(MusicPlayer)
        fake_player.set_volume = AsyncMock(return_value="ok")
        fake_player._notify_user = AsyncMock()

        valid_count = 0
        invalid_count = 0

        with (
            patch.object(transcription_server, "intent_processor", self.ip),
            patch.object(transcription_server, "voice_command_handler", srv_handler),
        ):
            for prefix in prefixes:
                suffix = "?" if prefix.startswith("¿") else ""
                for sep in separators:
                    for val in values:
                        phrase = f"{prefix}{sep}{val}{suffix}"
                        with self.subTest(phrase=phrase):
                            res = await self.ip.process_text(phrase)
                            srv_res = await transcription_server._process_and_handle(
                                1, 10, phrase, threading.Event(), threading.Lock(), {}
                            )
                            await handler.handle_voice_command(
                                1, 10, res["intent"], res["entities"], phrase
                            )
                            await fake_player._process_basic_voice_command(
                                10, 1, res["intent"], res["entities"]
                            )
                            if val == "50":
                                valid_count += 1
                                self.assertEqual(res["intent"], "volume")
                                self.assertEqual(res["entities"], [{"type": "volume_level", "value": 50}])
                                self.assertEqual(srv_res["status"], "executed")
                                self.assertEqual(srv_res["intent"], "volume")
                            else:
                                invalid_count += 1
                                self.assertEqual(res["intent"], "unknown")
                                self.assertEqual(res["entities"], [])
                                self.assertEqual(srv_res["status"], "rejected_intent")
                                self.assertEqual(srv_res["intent"], "unknown")

            self.assertEqual(valid_count, 12)
            self.assertEqual(invalid_count, 48)
            self.assertEqual(mp_handler.set_volume.await_count, 12)
            self.assertEqual(mp_srv.set_volume.await_count, 12)
            self.assertEqual(fake_player.set_volume.await_count, 12)
            self.assertTrue(all(c.args[0] == 0.5 for c in mp_handler.set_volume.await_args_list))
            self.assertTrue(all(c.args[0] == 0.5 for c in mp_srv.set_volume.await_args_list))
            self.assertTrue(all(c.args[0] == 0.5 for c in fake_player.set_volume.await_args_list))
            self.assertEqual(mp_handler.play_song.await_count, 0)
            self.assertEqual(mp_srv.play_song.await_count, 0)

            for leading_decimal_phrase in (
                "Pon el volumen a .99",
                "Pon el volumen a ,5",
                "Pon el volumen: ,5",
            ):
                with self.subTest(phrase=leading_decimal_phrase):
                    res = await self.ip.process_text(leading_decimal_phrase)
                    self.assertEqual(res["intent"], "unknown")
                    self.assertEqual(res["entities"], [])
                    srv_res = await transcription_server._process_and_handle(
                        1, 10, leading_decimal_phrase, threading.Event(), threading.Lock(), {}
                    )
                    self.assertEqual(srv_res["status"], "rejected_intent")
                    await handler.handle_voice_command(
                        1, 10, res["intent"], res["entities"], leading_decimal_phrase
                    )

            self.assertEqual(mp_handler.set_volume.await_count, 12)
            self.assertEqual(mp_srv.set_volume.await_count, 12)
            self.assertEqual(mp_handler.play_song.await_count, 0)
            self.assertEqual(mp_srv.play_song.await_count, 0)

    async def test_delimited_titles_and_incomplete_structural_targets(self):
        positive_quoted = [
            ('Reproduce "Olvídalo"', "olvídalo"),
            ('Reproduce "Mejor No"', "mejor no"),
            ("Reproduce «Olvídalo»", "olvídalo"),
            ("Reproduce «Mejor No»", "mejor no"),
            ('Reproduce "Olvídalo", por favor', "olvídalo"),
            ('Quiero escuchar "La Canción"', "la canción"),
            ('Pon la canción "De Música Ligera"', "de música ligera"),
            ('Pon la canción de "De Música Ligera"', "de música ligera"),
        ]
        for text, expected_song in positive_quoted:
            with self.subTest(positive=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "play_song")
                self.assertEqual(res["entities"], [{"type": "song", "value": expected_song}])

        rejected = [
            'No reproduzcas "Olvídalo"',
            'Reproduce "   "',
            'Reproduce ""',
            'Reproduce "Olvídalo" y mejor no',
            "Pon la canción, por favor",
            "Pon la canción Por Favor",
            "Pon la canción de",
            "quiero escuchar La Canción",
            "Pon la música",
            "Pon la pista",
        ]
        mp = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp)
        for text in rejected:
            with self.subTest(rejected=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "unknown")
                self.assertEqual(res["entities"], [])
                await handler.handle_voice_command(1, 10, res["intent"], res["entities"], text)
        self.assertEqual(mp.play_song.await_count, 0)

    async def test_r4_leading_decimal_comma_toca_consistency_and_empty_guillemets(self):
        mp_handler = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp_handler)
        mp_srv = AsyncMock()
        srv_handler = VoiceCommandHandler(bot=None, music_player=mp_srv)
        fake_player = MusicPlayer.__new__(MusicPlayer)
        fake_player.set_volume = AsyncMock(return_value="ok")
        fake_player.play_song = AsyncMock(return_value="ok")
        fake_player._notify_user = AsyncMock()

        with (
            patch.object(transcription_server, "intent_processor", self.ip),
            patch.object(transcription_server, "voice_command_handler", srv_handler),
        ):
            # P1.13 residual: coma decimal inicial o ambigua rechazada en los 4 consumidores
            rejected_volume_phrases = [
                "Pon el volumen ,5",
                "Volumen ,99",
                "Pon el volumen ,100",
                "Pon el volumen,5",
                "Volumen,99",
                "Pon el volumen,100",
                "Pon el volumen, ,5",
                "Pon el volumen , 50",
            ]
            for phrase in rejected_volume_phrases:
                with self.subTest(rejected_vol=phrase):
                    res = await self.ip.process_text(phrase)
                    self.assertEqual(res["intent"], "unknown")
                    self.assertEqual(res["entities"], [])
                    srv_res = await transcription_server._process_and_handle(
                        1, 10, phrase, threading.Event(), threading.Lock(), {}
                    )
                    self.assertEqual(srv_res["status"], "rejected_intent")
                    await handler.handle_voice_command(
                        1, 10, res["intent"], res["entities"], phrase
                    )
                    await fake_player._process_basic_voice_command(
                        10, 1, res["intent"], res["entities"]
                    )
            self.assertEqual(mp_handler.set_volume.await_count, 0)
            self.assertEqual(mp_srv.set_volume.await_count, 0)
            self.assertEqual(fake_player.set_volume.await_count, 0)
            self.assertEqual(mp_handler.play_song.await_count, 0)
            self.assertEqual(mp_srv.play_song.await_count, 0)

            # Puntuación separadora natural preservada
            valid_volume_phrases = [
                "volumen, 50",
                "pon el volumen, 50",
                "pon el volumen, 50%",
                "pon el volumen, a 50",
                "pon el volumen, cincuenta",
            ]
            for phrase in valid_volume_phrases:
                with self.subTest(valid_vol=phrase):
                    res = await self.ip.process_text(phrase)
                    self.assertEqual(res["intent"], "volume")
                    self.assertEqual(res["entities"], [{"type": "volume_level", "value": 50}])
                    srv_res = await transcription_server._process_and_handle(
                        1, 10, phrase, threading.Event(), threading.Lock(), {}
                    )
                    self.assertEqual(srv_res["status"], "executed")
                    self.assertEqual(srv_res["intent"], "volume")
                    await handler.handle_voice_command(
                        1, 10, res["intent"], res["entities"], phrase
                    )
                    await fake_player._process_basic_voice_command(
                        10, 1, res["intent"], res["entities"]
                    )
            self.assertEqual(mp_handler.set_volume.await_count, len(valid_volume_phrases))
            self.assertEqual(mp_srv.set_volume.await_count, len(valid_volume_phrases))
            self.assertEqual(fake_player.set_volume.await_count, len(valid_volume_phrases))
            self.assertTrue(all(c.args[0] == 0.5 for c in mp_handler.set_volume.await_args_list))
            self.assertTrue(all(c.args[0] == 0.5 for c in mp_srv.set_volume.await_args_list))
            self.assertTrue(all(c.args[0] == 0.5 for c in fake_player.set_volume.await_args_list))
            self.assertEqual(mp_handler.play_song.await_count, 0)
            self.assertEqual(mp_srv.play_song.await_count, 0)

            # P2.3: consistencia en preservación de "de" tras "la canción" entre pon/reproduce/toca
            consistent_de_phrases = [
                "Pon la canción De Música Ligera",
                "Reproduce la canción De Música Ligera",
                "Toca la canción De Música Ligera",
            ]
            for phrase in consistent_de_phrases:
                with self.subTest(toca_de=phrase):
                    res = await self.ip.process_text(phrase)
                    self.assertEqual(res["intent"], "play_song")
                    self.assertEqual(res["entities"], [{"type": "song", "value": "de música ligera"}])
                    srv_res = await transcription_server._process_and_handle(
                        1, 10, phrase, threading.Event(), threading.Lock(), {}
                    )
                    self.assertEqual(srv_res["status"], "executed")
                    await handler.handle_voice_command(
                        1, 10, res["intent"], res["entities"], phrase
                    )
                    await fake_player._process_basic_voice_command(
                        10, 1, res["intent"], res["entities"]
                    )
            self.assertEqual(mp_handler.play_song.await_count, 3)
            self.assertEqual(mp_srv.play_song.await_count, 3)
            self.assertEqual(fake_player.play_song.await_count, 3)
            self.assertTrue(all(c.args[0] == "de música ligera" for c in mp_handler.play_song.await_args_list))
            self.assertTrue(all(c.args[0] == "de música ligera" for c in mp_srv.play_song.await_args_list))
            self.assertTrue(all(c.args[0] == "de música ligera" for c in fake_player.play_song.await_args_list))

            mp_handler.play_song.reset_mock()
            mp_srv.play_song.reset_mock()
            fake_player.play_song.reset_mock()

            # P2.3 negativos + P2.4: delimitadores vacíos o de solo espacios rechazados sin play_song
            rejected_play_phrases = [
                "Toca la canción de",
                "Toca trabajar mañana",
                "Reproduce «»",
                "Reproduce «   »",
                "Pon «»",
                "Toca la canción «»",
                'Reproduce ""',
                'Reproduce "   "',
                "Reproduce ««»»",
            ]
            for phrase in rejected_play_phrases:
                with self.subTest(rejected_play=phrase):
                    res = await self.ip.process_text(phrase)
                    self.assertEqual(res["intent"], "unknown")
                    self.assertEqual(res["entities"], [])
                    srv_res = await transcription_server._process_and_handle(
                        1, 10, phrase, threading.Event(), threading.Lock(), {}
                    )
                    self.assertEqual(srv_res["status"], "rejected_intent")
                    await handler.handle_voice_command(
                        1, 10, res["intent"], res["entities"], phrase
                    )
                    await fake_player._process_basic_voice_command(
                        10, 1, res["intent"], res["entities"]
                    )
            self.assertEqual(mp_handler.play_song.await_count, 0)
            self.assertEqual(mp_srv.play_song.await_count, 0)
            self.assertEqual(fake_player.play_song.await_count, 0)

            res_guillemet_ok = await self.ip.process_text("Reproduce «Olvídalo»")
            self.assertEqual(res_guillemet_ok["intent"], "play_song")
            self.assertEqual(res_guillemet_ok["entities"], [{"type": "song", "value": "olvídalo"}])

    async def test_consumer_compatibility_and_sanitized_error_log(self):
        mp = AsyncMock()
        mp.play_song = AsyncMock(return_value="ok_play")
        mp.set_volume = AsyncMock(return_value="ok_vol")
        mp.pause = AsyncMock(return_value="ok_pause")
        mp.resume = AsyncMock(return_value="ok_resume")
        handler = VoiceCommandHandler(bot=None, music_player=mp)

        for phrase, expected_reply in (
            ("reproduce Niña Bonita", "ok_play"),
            ("pon el volumen a cincuenta", "ok_vol"),
            ("pausa la música", "ok_pause"),
            ("continúa la música", "ok_resume"),
        ):
            parsed = await self.ip.process_text(phrase)
            self.assertIn(parsed["intent"], transcription_server.ALLOWED_HTTP_INTENTS)
            reply = await handler.handle_voice_command(
                user_id=1,
                guild_id=10,
                intent=parsed["intent"],
                entities=parsed["entities"],
                transcription=phrase,
            )
            self.assertEqual(reply, expected_reply)

        mp.play_song.assert_awaited_once_with("niña bonita", 1, guild_id=10)
        mp.set_volume.assert_awaited_once_with(0.5, 10)

        sentinel = "FRASE_PRIVADA_INTENT_CENTINELA_99"
        captured: list[str] = []

        class _Cap(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured.append(self.format(record))

        h = _Cap(level=logging.DEBUG)
        lg = logging.getLogger("musicbot.intent")
        lg.addHandler(h)
        try:
            with patch("modules.intent_processor.normalize_spanish_text", side_effect=RuntimeError(sentinel)):
                res = await self.ip.process_text(sentinel)
        finally:
            lg.removeHandler(h)

        self.assertEqual(res["intent"], "error")
        self.assertNotIn(sentinel, "\n".join(captured))


class TestBlockDEjeANaturalSpanishAndSafety(unittest.IsolatedAsyncioTestCase):
    """Regresiones públicas del Eje A: variantes naturales de help/queue y protecciones."""

    def setUp(self) -> None:
        self.ip = IntentProcessor()

    async def test_eje_a_natural_help_variants_and_unicode(self):
        cases = [
            "Ayuda",
            "Ayúdame",
            unicodedata.normalize("NFD", "Ayúdame"),
            "comando",
            "comandos",
            "Comandos del bot",
            "Instrucciones",
            "Necesito ayuda",
            "Quiero ayuda del bot",
            "Dame los comandos",
            "Muéstrame los comandos",
            unicodedata.normalize("NFD", "Muéstrame los comandos"),
            "Enséñame la ayuda",
            unicodedata.normalize("NFD", "Enséñame la ayuda"),
            "¿Qué comandos tienes?",
            "¿Qué comando hay?",
            "¿Qué comandos puedo usar?",
            "¿Qué puedo decir?",
            "¿Qué puedo pedir por voz?",
            "¿Qué puedo hacer aquí?",
            "¿Qué puedes hacer?",
            "¿Cómo usar el bot?",
            "¿Cómo te uso?",
            "Oye, ayúdame por favor",
        ]
        for phrase in cases:
            with self.subTest(phrase=phrase):
                res, stage = self.ip.classify_with_diagnostics(phrase)
                self.assertEqual(res["intent"], "help")
                self.assertEqual(res["entities"], [])
                self.assertEqual(stage, "matched_help")

    async def test_eje_a_natural_queue_variants_and_unicode(self):
        cases = [
            "Muestra la cola",
            "Muéstrame la cola",
            unicodedata.normalize("NFD", "Muéstrame la cola"),
            "Enséñame la lista",
            unicodedata.normalize("NFD", "Enséñame la lista"),
            "Muéstrame la lista de reproducción",
            "Ver la cola",
            "Dame la cola",
            "¿Qué canciones siguen?",
            "¿Qué canciones hay pendientes?",
            "¿Qué canciones tenemos?",
            "¿Qué canciones hay?",
            "¿Cuáles pistas quedan pendientes?",
            "¿Qué temas vienen después?",
        ]
        for phrase in cases:
            with self.subTest(phrase=phrase):
                res, stage = self.ip.classify_with_diagnostics(phrase)
                self.assertEqual(res["intent"], "queue")
                self.assertEqual(res["entities"], [])
                self.assertEqual(stage, "matched_queue")

    async def test_eje_a_next_song_query_strictly_separated_from_skip(self):
        query_cases = [
            "¿Cuál es la siguiente canción?",
            "Cuál es la siguiente pista",
            "¿Qué canción sigue?",
            "¿Qué pista viene después?",
        ]
        skip_cases = [
            "Siguiente canción",
            "Salta",
            "Cambia de canción",
            "Pasa a la siguiente",
        ]
        mp_handler = AsyncMock()
        mp_srv = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp_handler)
        srv_handler = VoiceCommandHandler(bot=None, music_player=mp_srv)
        fake_player = MusicPlayer.__new__(MusicPlayer)
        fake_player.skip = AsyncMock(return_value="skipped")
        fake_player.get_queue = AsyncMock(return_value="queue_ok")
        fake_player._notify_user = AsyncMock()

        with (
            patch.object(transcription_server, "intent_processor", self.ip),
            patch.object(transcription_server, "voice_command_handler", srv_handler),
        ):
            for phrase in query_cases:
                with self.subTest(query=phrase):
                    res, stage = self.ip.classify_with_diagnostics(phrase)
                    self.assertEqual(res["intent"], "queue")
                    self.assertEqual(res["entities"], [])
                    self.assertEqual(stage, "matched_queue")
                    srv_res = await transcription_server._process_and_handle(
                        1, 10, phrase, threading.Event(), threading.Lock(), {}
                    )
                    self.assertEqual(srv_res["status"], "executed")
                    self.assertEqual(srv_res["intent"], "queue")
                    await handler.handle_voice_command(
                        1, 10, res["intent"], res["entities"], phrase
                    )
                    await fake_player._process_basic_voice_command(
                        10, 1, res["intent"], res["entities"]
                    )
            self.assertEqual(mp_handler.skip.await_count, 0)
            self.assertEqual(mp_srv.skip.await_count, 0)
            self.assertEqual(fake_player.skip.await_count, 0)
            self.assertEqual(fake_player.get_queue.await_count, len(query_cases))

            for phrase in skip_cases:
                with self.subTest(skip=phrase):
                    res, stage = self.ip.classify_with_diagnostics(phrase)
                    self.assertEqual(res["intent"], "skip")
                    self.assertEqual(res["entities"], [])
                    self.assertEqual(stage, "matched_skip")

    async def test_eje_a_ambiguous_and_conversational_exclusions(self):
        excluded_cases = [
            "Qué sigue",
            "¿Qué sigue?",
            "Qué tenemos para escuchar",
            "¿Qué hay?",
            "¿Qué tenemos?",
            "¿Qué puedo hacer?",
            "¿Qué hora es?",
            "Hola, ¿cómo estás?",
            "Qué buen día hace hoy",
        ]
        for phrase in excluded_cases:
            with self.subTest(excluded=phrase):
                res, stage = self.ip.classify_with_diagnostics(phrase)
                self.assertEqual(res["intent"], "unknown")
                self.assertEqual(res["entities"], [])
                self.assertEqual(stage, "no_pattern_match")

    async def test_eje_a_expanded_negation_guards_for_queue_and_help(self):
        negation_cases = [
            ("No me enseñes la lista", "negation_guard"),
            ("No muestres la cola", "negation_guard"),
            ("No muestres los comandos", "negation_guard"),
            ("No quiero ayuda", "negation_guard"),
            ("No necesito ayuda", "negation_guard"),
            ("No me digas la cola", "negation_guard"),
            ("Pausa la música, mejor no", "trailing_cancel_guard"),
            ("No pauses la música", "negation_guard"),
        ]
        mp = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp)
        for phrase, expected_stage in negation_cases:
            with self.subTest(phrase=phrase):
                res, stage = self.ip.classify_with_diagnostics(phrase)
                self.assertEqual(res["intent"], "unknown")
                self.assertEqual(res["entities"], [])
                self.assertEqual(stage, expected_stage)
                await handler.handle_voice_command(1, 10, res["intent"], res["entities"], phrase)
        self.assertEqual(mp.play_song.await_count, 0)
        self.assertEqual(mp.pause.await_count, 0)
        self.assertEqual(mp.skip.await_count, 0)
        self.assertEqual(mp.skip_song.await_count, 0)

    async def test_eje_a_protected_music_titles_and_exact_entities(self):
        title_cases = [
            ("Pon la canción Enséñame", "enséñame"),
            ("Pon la canción de la lista", "de la lista"),
            ("Pon la canción Ayúdame", "ayúdame"),
            ("Reproduce Comandos", "comandos"),
            ("Pon la canción La Cola", "la cola"),
            ("Reproduce Siguiente Canción", "siguiente canción"),
            ("Pon la canción No Me Olvides", "no me olvides"),
            ("Reproduce Qué Sigue", "qué sigue"),
        ]
        mp_handler = AsyncMock()
        mp_srv = AsyncMock()
        handler = VoiceCommandHandler(bot=None, music_player=mp_handler)
        srv_handler = VoiceCommandHandler(bot=None, music_player=mp_srv)
        fake_player = MusicPlayer.__new__(MusicPlayer)
        fake_player.play_song = AsyncMock(return_value="playing")
        fake_player._notify_user = AsyncMock()

        with (
            patch.object(transcription_server, "intent_processor", self.ip),
            patch.object(transcription_server, "voice_command_handler", srv_handler),
        ):
            for phrase, expected_song in title_cases:
                with self.subTest(phrase=phrase):
                    res, stage = self.ip.classify_with_diagnostics(phrase)
                    self.assertEqual(res["intent"], "play_song")
                    self.assertEqual(res["entities"], [{"type": "song", "value": expected_song}])
                    self.assertEqual(stage, "matched_play_song")
                    srv_res = await transcription_server._process_and_handle(
                        1, 10, phrase, threading.Event(), threading.Lock(), {}
                    )
                    self.assertEqual(srv_res["status"], "executed")
                    self.assertEqual(srv_res["intent"], "play_song")
                    await handler.handle_voice_command(
                        1, 10, res["intent"], res["entities"], phrase
                    )
                    await fake_player._process_basic_voice_command(
                        10, 1, res["intent"], res["entities"]
                    )

        self.assertEqual(
            [c.args[0] for c in mp_handler.play_song.await_args_list],
            [s for _, s in title_cases],
        )
        self.assertEqual(
            [c.args[0] for c in mp_srv.play_song.await_args_list],
            [s for _, s in title_cases],
        )
        self.assertEqual(
            [c.args[0] for c in fake_player.play_song.await_args_list],
            [s for _, s in title_cases],
        )
