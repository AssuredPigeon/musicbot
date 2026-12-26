# modules/voice_receiver.py
#
# Captura de audio real desde Discord usando AudioSink nativo de discord.py.
# Reemplaza la simulación anterior (numpy random) con paquetes Opus reales.
#
# Flujo:
#   1. Bot se une al canal de voz
#   2. Se instala un DiscordAudioSink en el VoiceClient
#   3. Discord.py entrega paquetes de audio por usuario (PCM 48kHz stereo)
#   4. smart_record_audio acumula y detecta actividad de voz con VAD simple
#   5. El audio final se guarda como WAV mono 16kHz listo para Whisper

import os
import wave
import struct
import asyncio
import tempfile
import threading
import logging
from typing import Callable, Literal
import numpy as np
import discord

from utils.audio_utils import detect_voice_activity, save_audio_to_file
from utils.voice_session_manager import (
    AudioSinkBase,
    HAS_VOICE_RECV,
    SinkAcquisitionCancelledError,
    VoiceClientUnavailableError,
    VoiceDataType,
    VoiceReceiveUnavailableError,
    VoiceSessionManager,
    voice_session_manager,
)

logger = logging.getLogger('musicbot.voice_receiver')

# PCM 48 kHz * 2 canales * 2 bytes (int16) = 192,000 bytes/s -> máx ~16s por usuario (~3 MB)
DEFAULT_MAX_BUFFER_BYTES = 48_000 * 2 * 2 * 16

# ──────────────────────────────────────────────────────────────
# AudioSink: recibe los paquetes PCM de Discord por usuario
# ──────────────────────────────────────────────────────────────

class DiscordAudioSink(AudioSinkBase):
    """
    Sink que acumula paquetes PCM 48 kHz / stereo / int16 por user_id
    exclusivamente para usuarios autorizados y con tope acotado en bytes.
    discord-ext-voice-recv llama a write() cada vez que llega un paquete de voz.
    """

    def __init__(
        self,
        allowed_users: set[int] | None = None,
        max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
    ):
        super().__init__()
        self._buffers: dict[int, bytearray] = {}  # {user_id: raw_pcm_bytes}
        self._allowed_users: set[int] = set(allowed_users) if allowed_users is not None else set()
        self.max_buffer_bytes: int = max(4, int(max_buffer_bytes))
        self.dropped_bytes: int = 0
        self._lock = threading.Lock()
        self._cleaned_up = False

    def authorize_user(self, user_id: int) -> None:
        with self._lock:
            if not self._cleaned_up:
                self._allowed_users.add(user_id)

    def revoke_user(self, user_id: int) -> None:
        with self._lock:
            self._allowed_users.discard(user_id)
            self._buffers.pop(user_id, None)

    def set_allowed_users(self, user_ids: set[int]) -> None:
        new_allowed = set(user_ids)
        with self._lock:
            self._allowed_users = new_allowed
            for uid in list(self._buffers.keys()):
                if uid not in new_allowed:
                    self._buffers.pop(uid, None)

    def get_allowed_users(self) -> set[int]:
        with self._lock:
            return set(self._allowed_users)

    def get_buffer_size(self, user_id: int) -> int:
        with self._lock:
            buf = self._buffers.get(user_id)
            return len(buf) if buf is not None else 0

    def write(self, user: discord.User | None, data: VoiceDataType) -> None:
        if user is None or self._cleaned_up:
            return
        pcm = getattr(data, "pcm", None)
        if pcm is None:
            pcm = getattr(data, "data", None)
        if not pcm:
            return
        uid = user.id
        with self._lock:
            if self._cleaned_up or uid not in self._allowed_users:
                return
            buf = self._buffers.get(uid)
            if buf is None:
                buf = bytearray()
                self._buffers[uid] = buf
            buf.extend(pcm)
            if len(buf) > self.max_buffer_bytes:
                keep = self.max_buffer_bytes - (self.max_buffer_bytes % 4)
                if keep <= 0:
                    keep = self.max_buffer_bytes
                overflow = len(buf) - keep
                if overflow > 0:
                    del buf[:overflow]
                    self.dropped_bytes += overflow

    def wants_opus(self) -> bool:
        # Queremos PCM decodificado, no Opus crudo
        return False

    def cleanup(self) -> None:
        with self._lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            self._allowed_users.clear()
            self._buffers.clear()

    async def get_audio(self, user_id: int) -> bytes | None:
        """Retorna y limpia el buffer acumulado de un usuario."""
        with self._lock:
            data = self._buffers.pop(user_id, None)
            return bytes(data) if data else None


# ──────────────────────────────────────────────────────────────
# VoiceReceiver: interfaz principal para el MusicPlayer
# ──────────────────────────────────────────────────────────────

class VoiceReceiver:
    """
    Gestiona la captura de voz de Discord para uno o varios usuarios.

    Uso típico:
        receiver = VoiceReceiver(voice_client, sample_rate=48000)
        await receiver.setup_receiver()          # instala el sink
        path = await receiver.smart_record_audio(user_id)
        await receiver.cleanup()
    """

    # Discord entrega PCM 48 kHz, stereo, int16
    DISCORD_SAMPLE_RATE = 48_000
    DISCORD_CHANNELS = 2
    BYTES_PER_SAMPLE = 2  # int16

    def __init__(
        self,
        voice_client: discord.VoiceClient | None = None,
        sample_rate: int = 48_000,
        guild_id: int | None = None,
        on_revoked=None,
        allowed_users: set[int] | None = None,
        max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
        session_manager: VoiceSessionManager | None = None,
    ):
        self.voice_client = voice_client
        self.guild_id = guild_id or getattr(getattr(voice_client, "guild", None), "id", None)
        self.sample_rate = sample_rate          # tasa de entrada de Discord
        self.whisper_sample_rate = 16_000       # Whisper espera 16 kHz
        self.temp_dir = tempfile.gettempdir()
        self._sink: DiscordAudioSink | None = None
        self._session_token: int | None = None
        self._state: Literal["IDLE", "INITIALIZING", "ACTIVE", "CANCELLED", "FAILED"] = "IDLE"
        self._on_revoked = on_revoked
        self._allowed_users: set[int] = set(allowed_users) if allowed_users is not None else set()
        self._max_buffer_bytes: int = max(4, int(max_buffer_bytes))
        self._vsm: VoiceSessionManager = session_manager or voice_session_manager

    @property
    def is_ready(self) -> bool:
        """True únicamente cuando el sink está instalado y activo."""
        return (
            self._state == "ACTIVE"
            and self._sink is not None
            and self._session_token is not None
        )

    # ── Ciclo de vida ──────────────────────────────────────────

    def authorize_user(self, user_id: int) -> None:
        self._allowed_users.add(user_id)
        if self.is_ready and self._sink is not None:
            self._sink.authorize_user(user_id)

    def revoke_user(self, user_id: int) -> None:
        self._allowed_users.discard(user_id)
        if self._sink is not None:
            self._sink.revoke_user(user_id)

    async def setup_receiver(
        self,
        *,
        is_request_valid: Callable[[], bool] | None = None,
    ):
        """Instala el AudioSink en el VoiceRecvClient activo via VoiceSessionManager.

        No publica self._sink ni self._session_token hasta confirmar que
        acquire_sink() completó y que el receptor no fue cancelado/revocado
        durante la espera. Propaga is_request_valid a acquire_sink() para no
        revocar al propietario previo si la solicitud queda invalidada (P0.5).
        """
        if self.is_ready:
            return
        if not HAS_VOICE_RECV:
            self._state = "FAILED"
            raise VoiceReceiveUnavailableError(
                "discord-ext-voice-recv no está disponible; recepción de audio deshabilitada."
            )
        if self.voice_client is None:
            logger.warning("setup_receiver: no hay VoiceClient disponible todavía.")
            return

        guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
        if guild_id is None:
            self._state = "FAILED"
            raise VoiceClientUnavailableError(
                "No se puede instalar AudioSink sin un guild_id válido."
            )

        self._state = "INITIALIZING"
        if is_request_valid is not None and not bool(is_request_valid()):
            self._state = "CANCELLED"
            raise SinkAcquisitionCancelledError(
                "Solicitud de VoiceReceiver invalidada antes de adquirir AudioSink."
            )

        def _valid() -> bool:
            return self._state == "INITIALIZING" and (
                is_request_valid is None or bool(is_request_valid())
            )

        candidate_sink = DiscordAudioSink(
            allowed_users=set(self._allowed_users),
            max_buffer_bytes=self._max_buffer_bytes,
        )
        try:
            token = await self._vsm.acquire_sink(
                guild_id=guild_id,
                voice_client=self.voice_client,
                owner_mode="voice_commands",
                sink=candidate_sink,
                on_revoked=self._handle_revoked,
                is_request_valid=_valid,
            )
        except SinkAcquisitionCancelledError:
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            self._state = "CANCELLED"
            raise
        except asyncio.CancelledError:
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            self._state = "CANCELLED"
            raise
        except Exception as e:
            logger.error(f"No se pudo instalar el AudioSink: {e}")
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            self._state = "FAILED"
            raise

        if self._state != "INITIALIZING":
            try:
                self._vsm.release_sink(guild_id, token, self.voice_client)
            except Exception:
                pass
            candidate_sink.cleanup()
            self._sink = None
            self._session_token = None
            raise asyncio.CancelledError("VoiceReceiver cancelado durante la inicialización.")

        candidate_sink.set_allowed_users(self._allowed_users)
        self._sink = candidate_sink
        self._session_token = token
        self._state = "ACTIVE"
        logger.info("AudioSink instalado correctamente en el VoiceClient.")

    def _handle_revoked(self):
        """Llamado por VoiceSessionManager si otra sesión (ej. /translate) toma el sink."""
        self._state = "CANCELLED"
        self._session_token = None
        if self._sink:
            self._sink.cleanup()
            self._sink = None
        if callable(self._on_revoked):
            self._on_revoked()

    async def cleanup(self):
        """Detiene la captura y libera recursos de forma aislada e idempotente."""
        self._state = "CANCELLED"
        self._allowed_users.clear()
        guild_id = self.guild_id or getattr(getattr(self.voice_client, "guild", None), "id", None)
        if guild_id is not None and self._session_token is not None:
            token = self._session_token
            self._session_token = None
            self._vsm.release_sink(guild_id, token, self.voice_client)
        elif self._sink:
            if self.voice_client and getattr(self.voice_client, "is_listening", lambda: False)():
                self.voice_client.stop_listening()
            self._sink.cleanup()
        self._sink = None

    # Alias requeridos por el resto del código
    async def start_recording(self, user_id: int):
        """Autoriza captura PCM para el usuario en el sink activo."""
        self.authorize_user(user_id)

    async def stop_recording(self, user_id: int):
        """Revoca captura PCM y descarta cualquier buffer residual del usuario."""
        self.revoke_user(user_id)

    # ── Captura inteligente ────────────────────────────────────

    async def smart_record_audio(
        self,
        user_id: int,
        max_record_time: float = 15.0,
        silence_threshold: float = 0.01,
        min_speech_duration: float = 0.3,
        chunk_seconds: float = 0.5,
    ) -> str | None:
        """
        Acumula audio del usuario hasta detectar silencio o alcanzar max_record_time.

        Returns:
            Ruta al archivo WAV mono 16 kHz listo para Whisper, o None si no hubo voz.
        """
        if self._sink is None:
            logger.warning(f"smart_record_audio: sink no disponible para usuario {user_id}. "
                           "¿Se llamó setup_receiver()?")
            return None

        logger.info(f"Iniciando grabación dinámica para usuario {user_id}")

        audio_collected: list[np.ndarray] = []
        total_time = 0.0
        chunk_samples = int(self.DISCORD_SAMPLE_RATE * chunk_seconds) * self.DISCORD_CHANNELS

        while total_time < max_record_time:
            await asyncio.sleep(chunk_seconds)
            total_time += chunk_seconds

            raw = await self._sink.get_audio(user_id)
            if not raw:
                # Sin datos: silencio o usuario mudo
                if audio_collected:
                    logger.info(f"Silencio detectado tras voz para {user_id}. Finalizando.")
                    break
                continue

            # Convertir bytes → int16 numpy alineado a frames estéreo
            frame_bytes = self.BYTES_PER_SAMPLE * self.DISCORD_CHANNELS
            usable_bytes = (len(raw) // frame_bytes) * frame_bytes
            if usable_bytes == 0:
                continue
            block = np.frombuffer(raw[:usable_bytes], dtype=np.int16)

            # Pasar a mono
            block_mono = block.reshape(-1, self.DISCORD_CHANNELS).mean(axis=1).astype(np.int16)

            # VAD simple
            has_voice = await asyncio.to_thread(
                detect_voice_activity,
                block_mono,
                threshold=silence_threshold,
                min_speech_duration=min_speech_duration,
            )

            if has_voice:
                logger.debug(f"Voz detectada en chunk para {user_id}.")
                audio_collected.append(block_mono)
            elif audio_collected:
                logger.info(f"Silencio post-voz para {user_id}. Finalizando.")
                break

        if not audio_collected:
            logger.info(f"No se detectó voz para usuario {user_id}.")
            return None

        # Concatenar y remuestrear a 16 kHz para Whisper
        audio_48k = np.concatenate(audio_collected)
        audio_16k = self._resample(audio_48k, self.DISCORD_SAMPLE_RATE, self.whisper_sample_rate)

        tmp_file = tempfile.NamedTemporaryFile(
            prefix=f"user_{user_id}_",
            suffix=".wav",
            dir=self.temp_dir,
            delete=False,
        )
        audio_path = tmp_file.name
        tmp_file.close()

        try:
            save_audio_to_file(audio_16k, sample_rate=self.whisper_sample_rate, file_path=audio_path)
        except BaseException:
            if os.path.exists(audio_path):
                try:
                    os.unlink(audio_path)
                except OSError:
                    pass
            raise

        logger.info(
            "Audio temporal guardado (%s muestras, %.1fs, 16kHz mono)",
            len(audio_16k),
            len(audio_16k) / self.whisper_sample_rate,
        )
        return audio_path

    # ── Utilidades internas ────────────────────────────────────

    @staticmethod
    def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        Remuestreo simple por interpolación lineal.
        Para producción se puede cambiar por librosa.resample o scipy.signal.resample.
        """
        if orig_sr == target_sr:
            return audio
        ratio = target_sr / orig_sr
        n_samples_out = int(len(audio) * ratio)
        indices = np.linspace(0, len(audio) - 1, n_samples_out)
        audio_resampled = np.interp(indices, np.arange(len(audio)), audio).astype(np.int16)
        return audio_resampled
