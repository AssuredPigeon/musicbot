"""Bloque D — Regresiones públicas independientes para IntentProcessor en español.

Cubre:
  1. Normalización Unicode, puntuación y preservación estricta de la letra ñ.
  2. Comandos musicales positivos con/sin tildes y cortesía opcional.
  3. Conversión de números en español (0–100) y prioridad de volume sobre play_song.
  4. Protección contra negaciones y reducción de falsos play_song.
  5. Entradas conversacionales y ambiguas -> unknown.
  6. Preservación de títulos musicales, artistas y negaciones dentro de títulos.
  7. Compatibilidad con VoiceCommandHandler, ALLOWED_HTTP_INTENTS y logs sanitizados.
"""

from __future__ import annotations

import logging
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
from modules.voice_commands import VoiceCommandHandler


class TestBlockDSpanishNormalizationAndNumbers(unittest.TestCase):
    def test_normalize_spanish_preserves_enye_and_strips_accents(self):
        self.assertEqual(normalize_spanish_text("¡Continúa la Música!"), "continua la musica")
        self.assertEqual(normalize_spanish_text("Niña Bonita"), "niña bonita")
        self.assertEqual(normalize_spanish_text("¿Año Nuevo en España?"), "año nuevo en españa")
        self.assertEqual(normalize_spanish_text("SUEÑO,  ESPAÑOL..."), "sueño español")
        self.assertEqual(normalize_spanish_text(""), "")
        self.assertEqual(normalize_spanish_text("   ¡¿...?!   "), "")

    def test_parse_spanish_numbers_0_to_100(self):
        cases = [
            ("0", 0),
            ("cero", 0),
            ("50", 50),
            ("50%", 50),
            ("cincuenta", 50),
            ("setenta y cinco", 75),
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
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_spanish_number(raw), expected)

        for non_numeric in ("", "alto", "música", "más fuerte", "treinta y nada"):
            with self.subTest(non_numeric=non_numeric):
                self.assertIsNone(parse_spanish_number(non_numeric))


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

    async def test_volume_commands_and_priority_over_play_song(self):
        cases = [
            ("volumen 50", 50),
            ("volumen cincuenta", 50),
            ("pon el volumen a 50", 50),
            ("pon el volumen a setenta y cinco", 75),
            ("sube el volumen al cien por ciento", 100),
            ("baja el volumen a cero", 0),
            ("volumen veintidos", 22),
            ("ajusta el volumen a dieciséis", 16),
            ("cambia el volumen a treinta por favor", 30),
        ]
        for text, expected_level in cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "volume")
                self.assertEqual(res["entities"], [{"type": "volume_level", "value": expected_level}])

        res_bare = await self.ip.process_text("sube el volumen")
        self.assertEqual(res_bare["intent"], "volume")
        self.assertEqual(res_bare["entities"], [])

        # Complemento conversacional no numérico no debe forzar volume
        res_chat = await self.ip.process_text("volumen está muy raro hoy")
        self.assertEqual(res_chat["intent"], "unknown")

    async def test_negations_and_empty_targets_avoid_false_actions(self):
        cases = [
            "no reproduzcas nada",
            "por favor no pongas música",
            "nunca pauses la canción",
            "no quiero escuchar nada",
            "tampoco subas el volumen",
            "jamás detengas la música",
            "mejor no",
            "no pongas nada",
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

    async def test_conversational_and_ambiguous_inputs_return_unknown(self):
        cases = [
            "hola, ¿cómo estás?",
            "me gusta mucho esta música",
            "qué buena canción",
            "¿qué pasa?",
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

    async def test_song_titles_artists_and_embedded_negations_preserved(self):
        cases = [
            ("pon la de no me dejes", "la de no me dejes"),
            ("reproduce No Woman No Cry", "no woman no cry"),
            ("reproduce Shape of You", "shape of you"),
            ("pon música de japon", "música de japon"),
            ("reproduce Niña Bonita de Chino y Nacho", "niña bonita de chino y nacho"),
            ("pon Canción de Otoño - Silvio Rodríguez", "canción de otoño - silvio rodríguez"),
            ("reproduce Don't Stop Me Now", "don't stop me now"),
            ("reprodúceme Sueño de Año Nuevo", "sueño de año nuevo"),
            ("quiero escuchar La Canción", "la canción"),
        ]
        for text, expected_song in cases:
            with self.subTest(text=text):
                res = await self.ip.process_text(text)
                self.assertEqual(res["intent"], "play_song")
                self.assertEqual(res["entities"], [{"type": "song", "value": expected_song}])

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

        # Excepción interna con centinela no debe filtrarse en logs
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
