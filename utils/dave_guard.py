# utils/dave_guard.py
#
# Compatibilidad, verificación de estado y parche estricto fail-closed para DAVE
# (E2EE de voz en Discord) cuando se utiliza discord-ext-voice-recv junto con
# discord.py >= 2.7.1 y davey == 0.1.7.
#
# Garantías:
#   1. Idempotente: puede llamarse múltiples veces sin re-envolver métodos.
#   2. Fail-closed real (sin delegar en el orig() de PR #65): el método original
#      de discord-ext-voice-recv@4da8413355893ed93798be9b4f3a07bc083875f6
#      (opus.py:231-242) captura UnencryptedWhenPassthroughDisabled internamente
#      y devuelve True. Este guard reemplaza en memoria PacketDecoder._dave_decrypt_inner
#      para invocar session.decrypt() directamente y descartar todo paquete rechazado
#      sin que alcance Opus ni modificar site-packages.
#   3. Transporte obligatorio por defecto: is_dave_ready() y
#      ensure_dave_ready_for_receive() exigen require_transport=True por defecto.
#   4. Privacidad: nunca expone el valor literal de voice_privacy_code en repr
#      ni en logs.
#   5. Degradación elegante: distingue extensión ausente, incompatible, guard no
#      instalado, DAVE no listo y disponible.

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger("musicbot.dave_guard")

_PATCH_MARKER_ATTR = "_musicbot_dave_fail_closed_patched"
_ORIG_METHOD_ATTR = "_musicbot_orig_dave_decrypt_inner"


class VoiceReceiveCapability(str, Enum):
    AVAILABLE = "available"
    EXTENSION_MISSING = "extension_missing"
    EXTENSION_INCOMPATIBLE = "extension_incompatible"
    GUARD_NOT_INSTALLED = "guard_not_installed"
    DAVE_NOT_READY = "dave_not_ready"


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


def _safe_getattr(obj: Any, attr: str, default: Any = None) -> tuple[bool, Any]:
    """Lee un atributo sin propagar excepciones; devuelve (ok, valor)."""
    if obj is None:
        return False, default
    try:
        return True, getattr(obj, attr)
    except Exception:
        return False, default


def _safe_hasattr(obj: Any, attr: str) -> bool:
    if obj is None:
        return False
    try:
        getattr(obj, attr)
        return True
    except AttributeError:
        return False
    except Exception:
        return False


def _record_dave_drop(decoder: Any, reason: str) -> None:
    log_drop = getattr(decoder, "_dave_log_drop", None)
    if callable(log_drop):
        try:
            log_drop(reason)
            return
        except Exception:
            pass
    try:
        decoder._dave_drops = int(getattr(decoder, "_dave_drops", 0) or 0) + 1
    except Exception:
        pass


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
                    reason=(
                        "No se pudo importar voice_recv.opus para verificar soporte DAVE: "
                        f"{type(exc).__name__}"
                    ),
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


def _resolve_davey_ref(opus_mod: Any, davey_mod: Any) -> Any:
    if davey_mod is not None:
        return davey_mod
    opus_davey = getattr(opus_mod, "davey", None) if opus_mod is not None else None
    if opus_davey is not None:
        return opus_davey
    try:
        import davey as _davey  # type: ignore

        return _davey
    except Exception:
        return None


def install_dave_fail_closed_guard(
    opus_mod: Any = None,
    *,
    davey_mod: Any = None,
) -> bool:
    """Reemplaza de forma idempotente PacketDecoder._dave_decrypt_inner con política fail-closed estricta.

    No delega en el método original del PR #65 porque dicho método captura
    UnencryptedWhenPassthroughDisabled internamente y retorna True, entregando
    paquetes rechazados a Opus.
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

    davey_ref = _resolve_davey_ref(opus_mod, davey_mod)
    media_type_audio = getattr(getattr(davey_ref, "MediaType", None), "audio", None)
    if media_type_audio is None:
        logger.warning(
            "DAVE fail-closed guard no instalado: davey.MediaType.audio no disponible."
        )
        return False

    if not hasattr(decoder_cls, _ORIG_METHOD_ATTR):
        setattr(decoder_cls, _ORIG_METHOD_ATTR, orig)

    def _strict_fail_closed_dave_decrypt_inner(self: Any, packet: Any) -> bool:
        try:
            if packet.is_silence():
                return True
        except Exception:
            _record_dave_drop(self, "packet.is_silence failed")
            return False

        vc = getattr(getattr(self, "sink", None), "voice_client", None)
        state = getattr(vc, "_connection", None) if vc is not None else None
        if vc is None or state is None:
            _record_dave_drop(self, "voice connection state unavailable")
            return False

        proto_ok, proto_raw = _safe_getattr(state, "dave_protocol_version", 0)
        if not proto_ok:
            _record_dave_drop(self, "dave_protocol_version unreadable")
            return False
        try:
            proto = int(proto_raw or 0)
        except (TypeError, ValueError):
            _record_dave_drop(self, "dave_protocol_version invalid")
            return False
        if proto == 0:
            return True

        sess_ok, session = _safe_getattr(state, "dave_session", None)
        if not sess_ok or session is None:
            _record_dave_drop(self, "session not ready")
            return False
        ready_ok, sess_ready = _safe_getattr(session, "ready", False)
        if not ready_ok or sess_ready is not True:
            _record_dave_drop(self, "session not ready")
            return False

        user_id = getattr(self, "_cached_id", None)
        if user_id is None:
            mapper = getattr(vc, "_get_id_from_ssrc", None)
            if callable(mapper):
                try:
                    user_id = mapper(getattr(self, "ssrc", None))
                    if user_id is not None:
                        self._cached_id = user_id
                except Exception:
                    user_id = None
        if user_id is None:
            _record_dave_drop(self, "ssrc not mapped to a user yet")
            return False

        active_davey = davey_ref
        if active_davey is None:
            active_davey = getattr(opus_mod, "davey", None)
        media_audio = getattr(getattr(active_davey, "MediaType", None), "audio", None)
        if media_audio is None:
            _record_dave_drop(self, "davey MediaType.audio unavailable")
            return False

        try:
            packet.decrypted_data = session.decrypt(
                int(user_id), media_audio, bytes(packet.decrypted_data)
            )
            return True
        except BaseException as exc:  # davey/pyo3 panics pueden ser BaseException
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            exc_name = type(exc).__name__
            exc_text = str(exc) or repr(exc) or exc_name
            if (
                "UnencryptedWhenPassthroughDisabled" in exc_name
                or "UnencryptedWhenPassthroughDisabled" in exc_text
            ):
                self._dave_unencrypted_drops = (
                    int(getattr(self, "_dave_unencrypted_drops", 0) or 0) + 1
                )
                _record_dave_drop(self, "UnencryptedWhenPassthroughDisabled")
                logger.debug(
                    "DAVE fail-closed unencrypted drop (drops=%s, unenc_drops=%s)",
                    getattr(self, "_dave_drops", 0),
                    self._dave_unencrypted_drops,
                )
                return False
            _record_dave_drop(self, exc_text)
            logger.debug(
                "DAVE fail-closed decrypt drop: %s (drops=%s)",
                exc_name,
                getattr(self, "_dave_drops", 0),
            )
            return False

    setattr(_strict_fail_closed_dave_decrypt_inner, _PATCH_MARKER_ATTR, True)
    decoder_cls._dave_decrypt_inner = _strict_fail_closed_dave_decrypt_inner
    logger.info(
        "DAVE fail-closed guard estricto instalado en PacketDecoder._dave_decrypt_inner."
    )
    return True


def inspect_dave_state(vc: Any) -> DaveState:
    """Inspecciona defensivamente el estado DAVE de un VoiceClient sin exponer secretos."""
    connected = _probe_connected(vc)
    conn_ok, conn = _safe_getattr(vc, "_connection", None)
    if not conn_ok or conn is None:
        return DaveState(
            connected=connected,
            dave_protocol_version=0,
            has_session=False,
            ready=False,
            can_encrypt=False,
            epoch=None,
            privacy_code_present=False,
            has_dave_transport=False,
        )

    has_proto = _safe_hasattr(conn, "dave_protocol_version")
    has_sess_attr = _safe_hasattr(conn, "dave_session")
    has_enc_attr = _safe_hasattr(conn, "can_encrypt")
    has_transport = has_proto or has_sess_attr or has_enc_attr

    proto_ok, proto_raw = _safe_getattr(conn, "dave_protocol_version", 0)
    if not proto_ok:
        has_transport = False
        proto = 0
    else:
        try:
            proto = int(proto_raw or 0)
        except (TypeError, ValueError):
            has_transport = False
            proto = 0

    sess_ok, session = _safe_getattr(conn, "dave_session", None)
    if not sess_ok:
        has_transport = False
        session = None
    has_session = session is not None

    ready = False
    epoch: int | None = None
    if has_session:
        ready_ok, ready_raw = _safe_getattr(session, "ready", False)
        ready = ready_raw is True if ready_ok else False
        epoch_ok, epoch_raw = _safe_getattr(session, "epoch", None)
        if epoch_ok and isinstance(epoch_raw, int) and not isinstance(epoch_raw, bool):
            epoch = epoch_raw

    enc_ok, enc_raw = _safe_getattr(conn, "can_encrypt", False)
    if not enc_ok:
        has_transport = False
        can_encrypt = False
    else:
        can_encrypt = enc_raw is True

    priv_ok, priv_raw = _safe_getattr(vc, "voice_privacy_code", None)
    privacy_code_present = bool(priv_raw) if priv_ok else False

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


def is_dave_ready(vc: Any, *, require_transport: bool = True) -> bool:
    """Retorna True solo si el cliente está conectado y DAVE está disponible y listo."""
    st = inspect_dave_state(vc)
    if not st.connected:
        return False
    if not st.has_dave_transport:
        return not require_transport
    return (
        st.dave_protocol_version >= 1
        and st.has_session is True
        and st.ready is True
        and st.can_encrypt is True
    )


def _state_satisfies_receive(st: DaveState, *, require_transport: bool) -> bool:
    if not st.connected:
        return False
    if not st.has_dave_transport:
        return not require_transport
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
    require_transport: bool = True,
    should_continue: Callable[[], bool] | None = None,
) -> DaveState:
    """Espera de forma acotada a que DAVE esté listo antes de instalar un AudioSink.

    Por defecto exige un transporte DAVE presente y preparado (require_transport=True).
    Si should_continue devuelve False antes o durante la espera, retorna de inmediato
    para que acquire_sink() cancele sin efectos secundarios ni consumir el timeout.
    Lanza DaveNotReadyError (fail-closed) si el cliente se desconecta, carece de
    transporte DAVE o no completa el handshake/renegociación antes del timeout.
    """
    if vc is None:
        raise DaveNotReadyError("No hay VoiceClient activo para captura de audio.")

    st = inspect_dave_state(vc)
    if should_continue is not None and not bool(should_continue()):
        return st
    if not st.connected:
        raise DaveNotReadyError("La conexión de voz no está activa (connected=False).")

    if _state_satisfies_receive(st, require_transport=require_transport):
        return st

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    interval = max(0.01, float(poll_interval_s))
    while time.monotonic() < deadline:
        if should_continue is not None and not bool(should_continue()):
            return st
        await asyncio.sleep(interval)
        st = inspect_dave_state(vc)
        if should_continue is not None and not bool(should_continue()):
            return st
        if not st.connected:
            raise DaveNotReadyError("La conexión de voz se perdió durante la negociación DAVE.")
        if _state_satisfies_receive(st, require_transport=require_transport):
            return st

    if require_transport and not st.has_dave_transport:
        raise DaveNotReadyError(
            "Transporte DAVE ausente o incompatible en VoiceClient "
            f"(has_dave_transport=False) tras {timeout_s:.1f}s."
        )

    raise DaveNotReadyError(
        f"Sesión DAVE no lista para captura tras {timeout_s:.1f}s "
        f"(has_dave_transport={st.has_dave_transport}, proto={st.dave_protocol_version}, "
        f"has_session={st.has_session}, ready={st.ready}, "
        f"can_encrypt={st.can_encrypt}, epoch={st.epoch})."
    )
