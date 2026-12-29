# modules/voice_commands.py
#
# Ejecuta acciones del MusicPlayer a partir de las intenciones
# detectadas por IntentProcessor.
#
# Intents soportados (deben coincidir con intent_processor.py):
#   play_song, pause, resume, skip, stop, volume, queue, help, unknown

import logging

from utils.transcript_guard import evaluate_music_query

logger = logging.getLogger('musicbot.voice_commands')


class VoiceCommandHandler:
    def __init__(self, bot, music_player):
        self.bot = bot
        self.music_player = music_player

    async def handle_voice_command(
        self,
        user_id: int,
        guild_id: int,
        intent: str,
        entities: list,
        transcription: str,
        *,
        source: str = "voice",
    ) -> str:
        """
        Ejecuta la acción correspondiente al intent detectado.

        Args:
            user_id:       ID del usuario que habló
            guild_id:      ID del servidor
            intent:        nombre del intent (de IntentProcessor)
            entities:      lista de dicts {"type": ..., "value": ...}
            transcription: texto original transcrito (para logs y fallbacks)

        Returns:
            Mensaje de respuesta para enviar al canal de texto.
        """
        try:
            if getattr(self.music_player, "_closing", False) is True:
                logger.info(
                    "Comando de voz rechazado por apagado en curso (code=voice_command_rejected_closing, guild=%s, user=%s).",
                    guild_id,
                    user_id,
                )
                return "⚠️ El bot está en proceso de apagado."

            logger.info(
                "[Guild %s | Usuario %s] Comando: %s (len=%d)",
                guild_id,
                user_id,
                intent,
                len(transcription or ""),
            )

            # ── Reproducir canción ─────────────────────────────
            if intent == "play_song":
                song_entity = next((e for e in entities if isinstance(e, dict) and e.get("type") == "song"), None)
                raw_query = song_entity.get("value") if song_entity is not None else None
                query = raw_query.strip() if isinstance(raw_query, str) else ""
                if not query:
                    return "🎵 ¿Qué canción quieres reproducir?"
                q_dec = evaluate_music_query(query, source=source)
                if not q_dec.allowed:
                    logger.warning(
                        "Consulta musical rechazada por guarda P1.22 (code=music_query_rejected, "
                        "source=%s, reason=%s, text_len=%d).",
                        q_dec.profile,
                        q_dec.reason,
                        q_dec.metrics.get("text_len", 0),
                    )
                    return "⚠️ No pude procesar esa búsqueda musical. Intenta con un título o artista más corto y claro."
                if source == "voice":
                    return await self.music_player.play_song(query, user_id, guild_id=guild_id)
                return await self.music_player.play_song(query, user_id, guild_id=guild_id, source=source)

            # ── Pausa ──────────────────────────────────────────
            elif intent == "pause":
                return await self.music_player.pause(guild_id)

            # ── Reanudar ───────────────────────────────────────
            elif intent == "resume":
                return await self.music_player.resume(guild_id)

            # ── Saltar ─────────────────────────────────────────
            elif intent == "skip":
                return await self.music_player.skip(guild_id)

            # ── Detener ────────────────────────────────────────
            elif intent == "stop":
                return await self.music_player.stop(guild_id)

            # ── Volumen ────────────────────────────────────────
            elif intent == "volume":
                vol_entity = next((e for e in entities if e.get("type") == "volume_level"), None)
                if vol_entity is not None:
                    raw_val = vol_entity.get("value")
                    if isinstance(raw_val, int) and not isinstance(raw_val, bool) and 0 <= raw_val <= 100:
                        level = raw_val / 100.0
                        return await self.music_player.set_volume(level, guild_id)
                return "🔊 Di un nivel de volumen del 0 al 100, por ejemplo: *'volumen 70'*"

            # ── Cola ───────────────────────────────────────────
            elif intent == "queue":
                return await self.music_player.get_queue(guild_id)

            # ── Ayuda ──────────────────────────────────────────
            elif intent == "help":
                return (
                    "🎙️ **Comandos de voz disponibles:**\n"
                    "• *reproduce [canción]* — Busca y reproduce\n"
                    "• *pausa* — Pausa la música\n"
                    "• *continúa* — Reanuda la música\n"
                    "• *salta* — Siguiente canción\n"
                    "• *detén la música* — Para todo\n"
                    "• *volumen [0-100]* — Ajusta el volumen\n"
                    "• *muestra la cola* — Lista de canciones\n"
                    "• *detén escucha* — Desactiva este modo"
                )

            # ── Sin intent reconocido ──────────────────────────
            elif intent == "unknown":
                logger.debug("[Guild %s | Usuario %s] Intent desconocido (len=%d)", guild_id, user_id, len(transcription or ""))
                return f"🤔 No entendí ese comando. Di *'ayuda'* para ver lo que puedo hacer."

            else:
                logger.warning(f"Intent no manejado: {intent}")
                return f"⚠️ Comando '{intent}' no implementado aún."

        except Exception as e:
            logger.error(
                "Error manejando comando de voz (code=voice_command_error, guild=%s, user=%s, intent=%s, exc=%s).",
                guild_id,
                user_id,
                intent,
                type(e).__name__,
            )
            return "❌ Ocurrió un error procesando tu comando de voz."
