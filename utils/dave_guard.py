# utils/dave_guard.py
#
# Compatibilidad, verificación de estado y parche fail-closed para DAVE (E2EE de
# voz en Discord) cuando se utiliza discord-ext-voice-recv junto con
# discord.py >= 2.7.1 y davey == 0.1.7.
#
# Garantías:
#   1. Idempotente: puede llamarse múltiples veces sin re-envolver métodos.
#   2. Fail-closed: paquetes no descifrables o rechazados por DAVE
#      (UnencryptedWhenPassthroughDisabled) se descartan sin pasar a Opus.
#   3. Privacidad: nunca expone el valor literal de voice_privacy_code en repr
#      ni en logs.
#   4. Degradación elegante: si voice_recv falta o es incompatible, reporta
#      compatible=False para que la reproducción musical estándar siga operando.

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("musicbot.dave_guard")

_PATCH_MARKER_ATTR = "_musicbot_dave_fail_closed_patched"


class DaveNotReadyError(RuntimeError):
    """Se lanza cuando se intenta capturar audio antes de que DAVE esté listo."""


@dataclass(frozen=True)
class VoiceRecvCompatibility:
    available: bool
    compatible: bool
    reason: str
    version: str | None = None


@dataclass(frozen=True)
class DaveState:
    connected: bool
    dave_protocol_version: int
    has_session: bool
    ready: bool
    can_encrypt: bool
    epoch: int | None
    privacy_code_present: bool
    has_dave_transport: bool
    # Reservado solo para diagnóstico interno sin filtrar el código literal
    _privacy_code_redacted: str = field(default="<redacted>", repr=False)


def _probe_connected(vc: Any) -> bool:
    if vc is None:
        return False
    try:
        fn = getattr(vc, "is_connected", None)
        res = fn() if callable(fn) else fn
    except Exception:
        return False
    return res is True


def check_voice_recv_compatibility(
    voice_recv_mod: Any = None,
    opus_mod: Any = None,
    discord_mod: Any = None,
) -> VoiceRecvCompatibility:
    """Verifica si discord-ext-voice-recv está disponible y es compatible con DAVE."""
    if voice_recv_mod is None:
        try:
            from discord.ext import voice_recv as _vr  # type: ignore

            voice_recv_mod = _vr
        except Exception as exc:
            return VoiceRecvCompatibility(
                available=False,
                compatible=False,
                reason=f"discord-ext-voice-recv no disponible: {type(exc).__name__}",
                version=None,
            )

    ver = getattr(voice_recv_mod, "__version__", None)
    for req_attr in ("AudioSink", "VoiceData", "VoiceRecvClient"):
        if not hasattr(voice_recv_mod, req_attr):
            return VoiceRecvCompatibility(
                available=True,
                compatible=False,
                reason=f"discord-ext-voice-recv incompatible: falta '{req_attr}'",
                version=ver,
            )

    if discord_mod is None:
        try:
            import discord as _discord  # type: ignore

            discord_mod = _discord
        except Exception:
            discord_mod = None

    discord_ver = str(getattr(discord_mod, "__version__", "") or "")
    requires_dave_hook = False
    if discord_ver:
        parts = discord_ver.split(".")
        try:
            major = int(parts[0])
            minor = int(parts[1]) if len(parts) > 1 else 0
            if (major, minor) >= (2, 7):
                requires_dave_hook = True
        except ValueError:
            pass

    if opus_mod is None:
        try:
            from discord.ext.voice_recv import opus as _opus  # type: ignore

            opus_mod = _opus
        except Exception as exc:
            if requires_dave_hook:
                return VoiceRecvCompatibility(
                    available=True,
                    compatible=False,
                    reason=f"No se pudo importar voice_recv.opus para verificar soporte DAVE: {type(exc).__name__}",
                    version=ver,
                )
            opus_mod = None

    if requires_dave_hook:
        decoder_cls = getattr(opus_mod, "PacketDecoder", None) if opus_mod is not None else None
        if decoder_cls is None or not callable(getattr(decoder_cls, "_dave_decrypt_inner", None)):
            return VoiceRecvCompatibility(
                available=True,
                compatible=False,
                reason=(
                    f"discord-ext-voice-recv ({ver or 'desconocida'}) no expone "
                    "PacketDecoder._dave_decrypt_inner requerido para DAVE en discord.py >= 2.7"
                ),
                version=ver,
            )

    return VoiceRecvCompatibility(
        available=True,
        compatible=True,
        reason="compatible",
        version=ver,
    )


def install_dave_fail_closed_guard(opus_mod: Any = None) -> bool:
    """Instala de forma idempotente un wrapper fail-closed sobre PacketDecoder._dave_decrypt_inner.

    Cuando davey lanza UnencryptedWhenPassthroughDisabled (o cualquier error de
    descifrado DAVE en paquetes que no son silencio), descarta el paquete
    retornando False y actualiza contadores en el decodificador.
    """
    if opus_mod is None:
        try:
            from discord.ext.voice_recv import opus as _opus  # type: ignore

            opus_mod = _opus
        except Exception:
            return False

    decoder_cls = getattr(opus_mod, "PacketDecoder", None)
    if decoder_cls is None:
        return False

    orig = getattr(decoder_cls, "_dave_decrypt_inner", None)
    if not callable(orig):
        return False

    if getattr(orig, _PATCH_MARKER_ATTR, False):
        return True

    def _fail_closed_dave_decrypt_inner(self: Any, packet: Any) -> bool:
        try:
            is_sil = packet.is_silence()
        except Exception:
            is_sil = False
        if is_sil:
            return True

        try:
            result = orig(self, packet)
            return bool(result)
        except Exception as exc:
            exc_name = type(exc).__name__
            self._dave_drops = int(getattr(self, "_dave_drops", 0) or 0) + 1
            if "UnencryptedWhenPassthroughDisabled" in exc_name or "passthrough" in str(exc).lower():
                self._dave_unencrypted_drops = (
                    int(getattr(self, "_dave_unencrypted_drops", 0) or 0) + 1
                )
            logger.debug(
                "DAVE fail-closed drop: %s (dave_drops=%d, unenc_drops=%d)",
                exc_name,
                self._dave_drops,
                int(getattr(self, "_dave_unencrypted_drops", 0) or 0),
            )
            return False

    setattr(_fail_closed_dave_decrypt_inner, _PATCH_MARKER_ATTR, True)
    decoder_cls._dave_decrypt_inner = _fail_closed_dave_decrypt_inner
    logger.info("DAVE fail-closed guard instalado en PacketDecoder._dave_decrypt_inner.")
    return True


def inspect_dave_state(vc: Any) -> DaveState:
    """Inspecciona defensivamente el estado DAVE de un VoiceClient sin exponer secretos."""
    connected = _probe_connected(vc)
    conn = getattr(vc, "_connection", None) if vc is not None else None
    has_transport = conn is not None and (
        hasattr(conn, "dave_protocol_version")
        or hasattr(conn, "dave_session")
        or hasattr(conn, "can_encrypt")
    )

    proto_raw = getattr(conn, "dave_protocol_version", 0) if conn is not None else 0
    try:
        proto = int(proto_raw or 0)
    except (TypeError, ValueError):
        proto = 0

    session = getattr(conn, "dave_session", None) if conn is not None else None
    has_session = session is not None
    ready = bool(getattr(session, "ready", False)) if has_session else False
    epoch_raw = getattr(session, "epoch", None) if has_session else None
    epoch = epoch_raw if isinstance(epoch_raw, int) and not isinstance(epoch_raw, bool) else None
    can_encrypt = bool(getattr(conn, "can_encrypt", False)) if conn is not None else False
    privacy_code_present = bool(getattr(vc, "voice_privacy_code", None)) if vc is not None else False

    return DaveState(
        connected=connected,
        dave_protocol_version=proto,
        has_session=has_session,
        ready=ready,
        can_encrypt=can_encrypt,
        epoch=epoch,
        privacy_code_present=privacy_code_present,
        has_dave_transport=has_transport,
    )


def is_dave_ready(vc: Any, *, require_transport: bool = False) -> bool:
    """Retorna True solo si el cliente está conectado y DAVE listo cuando aplica."""
    st = inspect_dave_state(vc)
    if not st.connected:
        return False
    if not st.has_dave_transport and not require_transport:
        return True
    return (
        st.dave_protocol_version >= 1
        and st.has_session is True
        and st.ready is True
        and st.can_encrypt is True
    )


async def ensure_dave_ready_for_receive(
    vc: Any,
    *,
    timeout_s: float = 5.0,
    poll_interval_s: float = 0.1,
    require_transport: bool = False,
) -> DaveState:
    """Espera de forma acotada a que DAVE esté listo antes de instalar un AudioSink.

    Lanza DaveNotReadyError (fail-closed) si el cliente se desconecta o si el
    handshake/renegociación DAVE no finaliza antes del timeout.
    """
    if vc is None:
        raise DaveNotReadyError("No hay VoiceClient activo para captura de audio.")

    st = inspect_dave_state(vc)
    if not st.connected:
        raise DaveNotReadyError("La conexión de voz no está activa (connected=False).")

    if not st.has_dave_transport and not require_transport:
        return st

    if (
        st.dave_protocol_version >= 1
        and st.has_session
        and st.ready
        and st.can_encrypt
    ):
        return st

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    interval = max(0.01, float(poll_interval_s))
    while time.monotonic() < deadline:
        await asyncio.sleep(interval)
        st = inspect_dave_state(vc)
        if not st.connected:
            raise DaveNotReadyError("La conexión de voz se perdió durante la negociación DAVE.")
        if (
            st.dave_protocol_version >= 1
            and st.has_session
            and st.ready
            and st.can_encrypt
        ):
            return st

    raise DaveNotReadyError(
        f"Sesión DAVE no lista para captura tras {timeout_s:.1f}s "
        f"(proto={st.dave_protocol_version}, has_session={st.has_session}, "
        f"ready={st.ready}, can_encrypt={st.can_encrypt}, epoch={st.epoch})."
    )
