# translator/commands.py
#
# Cog de Discord con todos los comandos del modulo de traduccion.
# Se carga en bot_client.py:
#   await bot.load_extension("translator.commands")
#
# Comandos disponibles:
#   /translate join              - Entrar al canal en modo traduccion
#   /translate leave             - Salir del modo traduccion
#   /translate lang [codigo]     - Configurar tu idioma destino
#   /translate voice [nombre]    - Elegir voz TTS
#   /translate status            - Ver quien esta traduciendo y en que idioma
#   /translate history           - Ver tus ultimas traducciones
#   /translate glossary add      - Agregar correccion personal
#   /translate glossary remove   - Eliminar correccion
#   /translate glossary list     - Ver tu glosario

import asyncio
import logging
import discord
from discord.ext import commands
from discord import app_commands

from translator import manager
from utils.dave_guard import DaveNotReadyError
from utils.voice_session_manager import (
    SinkAcquisitionCancelledError,
    VoiceClientUnavailableError,
    VoiceClientUpgradeBlockedError,
    VoiceReceiveUnavailableError,
)
from translator.profile import (
    SUPPORTED_LANGUAGES,
    get_lang_name,
    get_voice_for_lang,
    is_valid_lang,
)
from translator.database import (
    get_user_settings,
    save_user_settings,
    add_glossary_entry,
    remove_glossary_entry,
    get_glossary,
    get_translation_history,
    init_db,
)
from translator.tts import list_voices_for_lang

logger = logging.getLogger("musicbot.translator.commands")


class TranslatorCog(commands.Cog, name="Translator"):
    """Modulo de traduccion en tiempo real por voz."""

    def __init__(self, bot: discord.Client):
        self.bot = bot

    translate_group = app_commands.Group(
        name="translate",
        description="Comandos de traduccion en tiempo real por voz",
    )

    # ── /translate join ───────────────────────────────────────

    @translate_group.command(name="join", description="Inicia la traduccion en tu canal de voz")
    async def translate_join(self, interaction: discord.Interaction):
        if not interaction.user.voice or not interaction.user.voice.channel:
            await interaction.response.send_message(
                "Necesitas estar en un canal de voz primero.", ephemeral=True
            )
            return

        guild_id = interaction.guild_id
        if guild_id is None:
            await interaction.response.send_message(
                "Este comando solo funciona dentro de un servidor.", ephemeral=True
            )
            return

        voice_channel = interaction.user.voice.channel
        vc_guild = getattr(voice_channel, "guild", None)
        if vc_guild is not None and vc_guild.id != guild_id:
            await interaction.response.send_message(
                "Tu canal de voz no pertenece a este servidor.", ephemeral=True
            )
            return

        ticket = manager.begin_translate_join_request(
            guild_id, interaction.user.id, voice_channel.id
        )
        cancelled_msg = "Solicitud de traduccion cancelada antes de activarse."
        session: manager.TranslatorSession | None = None
        joined_ok = False
        try:
            await interaction.response.defer(thinking=True)
            if not manager.is_translate_join_valid(ticket):
                await interaction.followup.send(cancelled_msg, ephemeral=True)
                return

            try:
                session = await manager.get_or_create_session(
                    guild_id, self.bot, join_ticket=ticket
                )
            except SinkAcquisitionCancelledError:
                await interaction.followup.send(cancelled_msg, ephemeral=True)
                return
            if not manager.is_translate_join_valid(ticket):
                await interaction.followup.send(cancelled_msg, ephemeral=True)
                return

            settings = await get_user_settings(interaction.user.id)
            if not manager.is_translate_join_valid(ticket):
                await interaction.followup.send(cancelled_msg, ephemeral=True)
                return

            cur_voice = getattr(interaction.user, "voice", None)
            cur_ch = getattr(cur_voice, "channel", None) if cur_voice is not None else None
            if cur_ch is None or getattr(cur_ch, "id", None) != voice_channel.id:
                await interaction.followup.send(cancelled_msg, ephemeral=True)
                return

            target_lang = settings.get("target_lang", "es")
            try:
                await session.start(
                    voice_channel=voice_channel,
                    text_channel_id=interaction.channel_id,
                    join_ticket=ticket,
                    user_id=interaction.user.id,
                )
            except SinkAcquisitionCancelledError:
                await interaction.followup.send(cancelled_msg, ephemeral=True)
                return
            except (
                VoiceReceiveUnavailableError,
                VoiceClientUpgradeBlockedError,
                VoiceClientUnavailableError,
                DaveNotReadyError,
            ) as e:
                await interaction.followup.send(f"❌ {e}", ephemeral=True)
                return

            joined_ok = True
            lang_name = get_lang_name(target_lang)
            await interaction.followup.send(
                f"Escuchando y traduciendo a **{lang_name}**.\n"
                f"Habla normalmente — detecto el idioma automaticamente.\n"
                f"Usa `/translate leave` para salir."
            )
        finally:
            manager.release_pending_translate_join(ticket)
            if not joined_ok:
                try:
                    await asyncio.shield(
                        manager.reconcile_empty_session(
                            guild_id, expected_session=session
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Error reconciliando sesion vacia de traduccion (guild=%s): %s",
                        guild_id,
                        exc,
                    )

    # ── /translate leave ──────────────────────────────────────

    @translate_group.command(name="leave", description="Desactiva la traduccion en tiempo real")
    async def translate_leave(self, interaction: discord.Interaction):
        guild_id = interaction.guild_id
        user_id = interaction.user.id
        had_session, stop_gen = manager.mark_translate_leave_request(guild_id, user_id)
        cleanup_done = False
        try:
            await interaction.response.defer(thinking=True)
            if not had_session:
                cleanup_done = True
                await interaction.followup.send(
                    "No hay ninguna sesion de traduccion activa.", ephemeral=True
                )
                return

            destroyed = await manager.finalize_translate_leave(
                guild_id, user_id, stop_gen=stop_gen
            )
            cleanup_done = True
            if destroyed:
                await interaction.followup.send("Sesion de traduccion finalizada.")
            else:
                await interaction.followup.send("Dejaste el modo de traduccion.")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("Error en /translate leave (guild=%s): %s", guild_id, e)
            if interaction.response.is_done():
                try:
                    await interaction.followup.send(
                        "Ocurrio un error al salir de la traduccion.", ephemeral=True
                    )
                except Exception:
                    pass
        finally:
            if had_session and not cleanup_done:
                await asyncio.shield(
                    manager.finalize_translate_leave(guild_id, user_id, stop_gen=stop_gen)
                )

    # ── /translate lang ───────────────────────────────────────

    @translate_group.command(name="lang", description="Configura el idioma al que quieres escuchar")
    @app_commands.describe(language="Codigo de idioma: es, en, fr, de, it, pt, ja, ko, zh, ru...")
    async def translate_lang(self, interaction: discord.Interaction, language: str):
        lang = language.lower().strip()
        if not is_valid_lang(lang):
            supported = ", ".join(f"`{k}` ({v})" for k, v in list(SUPPORTED_LANGUAGES.items())[:8])
            await interaction.response.send_message(
                f"Idioma no reconocido. Idiomas soportados:\n{supported}\n... y mas.",
                ephemeral=True,
            )
            return

        await save_user_settings(
            interaction.user.id,
            target_lang=lang,
            voice_name=get_voice_for_lang(lang),
        )

        await interaction.response.send_message(
            f"Tu idioma destino ahora es **{get_lang_name(lang)}** (`{lang}`).\n"
            f"Voz TTS: `{get_voice_for_lang(lang)}`"
        )

    # ── /translate voice ──────────────────────────────────────

    @translate_group.command(name="voice", description="Elige la voz TTS para las traducciones")
    @app_commands.describe(voice="Nombre de voz edge-tts (ej: es-MX-JorgeNeural)")
    async def translate_voice(self, interaction: discord.Interaction, voice: str):
        await save_user_settings(interaction.user.id, voice_name=voice)
        await interaction.response.send_message(
            f"Voz TTS configurada: `{voice}`", ephemeral=True
        )

    @translate_group.command(name="voices", description="Lista voces TTS disponibles para un idioma")
    @app_commands.describe(language="Codigo de idioma (ej: es, en, fr)")
    async def translate_voices(self, interaction: discord.Interaction, language: str):
        await interaction.response.defer(thinking=True, ephemeral=True)
        voices = await list_voices_for_lang(language.lower())
        if not voices:
            await interaction.followup.send(f"No encontre voces para `{language}`.", ephemeral=True)
            return

        lines = [f"`{v['ShortName']}` — {v.get('Gender', '?')}" for v in voices[:15]]
        await interaction.followup.send(
            f"**Voces disponibles para `{language}`:**\n" + "\n".join(lines),
            ephemeral=True,
        )

    # ── /translate status ─────────────────────────────────────

    @translate_group.command(name="status", description="Ver el estado actual de la traduccion")
    async def translate_status(self, interaction: discord.Interaction):
        session = await manager.get_session(interaction.guild_id)
        if not session or not session.is_active:
            await interaction.response.send_message("No hay sesion de traduccion activa.", ephemeral=True)
            return

        embed = discord.Embed(title="Translator — Estado", color=discord.Color.blurple())

        if session._active_users:
            lines = []
            for uid in session._active_users:
                s = await get_user_settings(uid)
                lang = get_lang_name(s.get("target_lang", "es"))
                lines.append(f"<@{uid}> → **{lang}**")
            embed.add_field(name="Usuarios activos", value="\n".join(lines), inline=False)
        else:
            embed.description = "Sesion activa pero sin usuarios configurados."

        await interaction.response.send_message(embed=embed, ephemeral=True)

    # ── /translate history ────────────────────────────────────

    @translate_group.command(name="history", description="Ver tus ultimas traducciones")
    async def translate_history(self, interaction: discord.Interaction):
        await interaction.response.defer(thinking=True, ephemeral=True)
        settings = await get_user_settings(interaction.user.id)
        if not bool(settings.get("save_history", 0)):
            await interaction.followup.send(
                "El guardado del historial de traducciones está desactivado por defecto.\n"
                "Si deseas conservarlo, actívalo explícitamente con `/translate history_optin enabled:True`.",
                ephemeral=True,
            )
            return

        history = await get_translation_history(interaction.user.id, limit=8)
        if not history:
            await interaction.followup.send("No tienes historial de traducciones.", ephemeral=True)
            return

        embed = discord.Embed(title="Tus ultimas traducciones", color=discord.Color.blurple())
        for entry in history[:5]:
            embed.add_field(
                name=f"{entry['detected_lang'].upper()} -> {entry['target_lang'].upper()}",
                value=f"*{entry['original'][:60]}*\n**{entry['translated'][:60]}**",
                inline=False,
            )
        await interaction.followup.send(embed=embed, ephemeral=True)

    @translate_group.command(
        name="history_optin",
        description="Activa o desactiva el guardado explícito de tu historial de traducciones",
    )
    @app_commands.describe(enabled="True para permitir guardar tu historial; False para desactivarlo")
    async def translate_history_optin(self, interaction: discord.Interaction, enabled: bool):
        await save_user_settings(interaction.user.id, save_history=1 if enabled else 0)
        if enabled:
            msg = "Guardado de historial de traducciones **activado**."
        else:
            msg = "Guardado de historial de traducciones **desactivado** y tu historial previo ha sido eliminado."
        await interaction.response.send_message(msg, ephemeral=True)

    # ── /translate glossary add ───────────────────────────────

    @translate_group.command(name="glossary_add", description="Agrega una correccion personal de traduccion")
    @app_commands.describe(
        original="Palabra o frase original (como la dices tu)",
        corrected="Como debe traducirse esa palabra/frase",
    )
    async def translate_glossary_add(
        self, interaction: discord.Interaction, original: str, corrected: str
    ):
        settings = await get_user_settings(interaction.user.id)
        tgt_lang = settings.get("target_lang", "es")

        await add_glossary_entry(
            user_id=interaction.user.id,
            original=original,
            translation=corrected,
            tgt_lang=tgt_lang,
        )
        await interaction.response.send_message(
            f"Correccion guardada: `{original}` -> `{corrected}` (para `{tgt_lang}`)\n"
            f"El bot aplicara esta correccion automaticamente en tus traducciones.",
            ephemeral=True,
        )

    @translate_group.command(name="glossary_remove", description="Elimina una correccion de tu glosario")
    @app_commands.describe(original="Palabra o frase a eliminar del glosario")
    async def translate_glossary_remove(self, interaction: discord.Interaction, original: str):
        settings = await get_user_settings(interaction.user.id)
        tgt_lang = settings.get("target_lang", "es")
        await remove_glossary_entry(interaction.user.id, original, tgt_lang)
        await interaction.response.send_message(
            f"Entrada `{original}` eliminada del glosario.", ephemeral=True
        )

    @translate_group.command(name="glossary_list", description="Muestra tu glosario personal de traducciones")
    async def translate_glossary_list(self, interaction: discord.Interaction):
        settings = await get_user_settings(interaction.user.id)
        tgt_lang = settings.get("target_lang", "es")
        glossary = await get_glossary(interaction.user.id, tgt_lang)

        if not glossary:
            await interaction.response.send_message(
                "No tienes entradas en tu glosario.", ephemeral=True
            )
            return

        lines = [
            f"`{e['original']}` -> `{e['translation']}` (usado {e['usage_count']}x)"
            for e in glossary[:15]
        ]
        embed = discord.Embed(
            title=f"Tu glosario ({tgt_lang})",
            description="\n".join(lines),
            color=discord.Color.blurple(),
        )
        await interaction.response.send_message(embed=embed, ephemeral=True)


async def setup(bot: discord.Client):
    """Punto de entrada para bot.load_extension()."""
    await init_db()
    cog = TranslatorCog(bot)
    await bot.add_cog(cog)
    bot.tree.add_command(cog.translate_group)
    logger.info("TranslatorCog cargado.")
