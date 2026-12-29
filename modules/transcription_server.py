# modules/transcription_server.py
#
# Endpoint HTTP interno para procesar transcripciones de voz hacia comandos del bot.
#
# Seguridad y robustez (Bloque 0A v3.1):
#   - Enlazado exclusivamente a loopback (127.0.0.1:5050).
#   - Autenticación fail-closed mediante TRANSCRIPTION_API_TOKEN (X-Transcription-Token).
#   - Límite de payload HTTP (16 KB) y de texto (300 chars), validación estricta de tipos.
#   - Pasa por IntentProcessor y aplica lista blanca ALLOWED_HTTP_INTENTS.
#   - Comunicación thread-safe con bot.loop via asyncio.run_coroutine_threadsafe(timeout=8.0).
#   - Idempotencia por request_id + compuerta atómica de cancelación para evitar duplicados tras timeout.

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import hmac
import inspect
import logging
import os
import threading
import time
from flask import Flask, g, jsonify, request
from werkzeug.serving import make_server

import config
from modules.intent_processor import IntentProcessor
from modules.voice_commands import VoiceCommandHandler
from utils.transcript_guard import evaluate_music_query, evaluate_transcript

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # 16 KB máx.

logger = logging.getLogger("musicbot.transcription_server")

bot = None
music_player = None
voice_command_handler = None
intent_processor = IntentProcessor()

ALLOWED_HTTP_INTENTS = frozenset({
    "play_song",
    "pause",
    "resume",
    "skip",
    "stop",
    "volume",
    "queue",
    "help",
})

MAX_TRANSCRIPTION_LEN = 300
REQUEST_TIMEOUT_S = 8.0
LEDGER_TTL_S = 300.0
LEDGER_MAX_ENTRIES = 500

_ledger_lock = threading.Lock()
_request_ledger: dict[str, dict] = {}

_REAL_THREAD_TYPE = threading.Thread

_server_lock = threading.Lock()
_server = None
_server_thread: threading.Thread | None = None
_server_port: int | None = None
_shutting_down: bool = False
_inflight_count: int = 0
_inflight_zero = threading.Event()
_inflight_zero.set()
_active_dispatches: dict[concurrent.futures.Future, tuple[threading.Event, threading.Lock]] = {}
_before_dispatch_register_hook = None


def is_shutting_down() -> bool:
    with _server_lock:
        return _shutting_down


def get_inflight_count() -> int:
    with _server_lock:
        return _inflight_count


def get_server_port() -> int | None:
    with _server_lock:
        return _server_port


def begin_transcription_shutdown() -> None:
    """Cierra la compuerta de admisión HTTP (las nuevas peticiones reciben 503)."""
    global _shutting_down
    with _server_lock:
        _shutting_down = True


def cancel_inflight_dispatches() -> int:
    """Señaliza cancelación en los despachos HTTP en vuelo hacia bot.loop."""
    with _server_lock:
        items = list(_active_dispatches.items())
    cancelled = 0
    for fut, (cancel_ev, gate_lk) in items:
        with gate_lk:
            cancel_ev.set()
        if not fut.done():
            fut.cancel()
            cancelled += 1
    return cancelled


def reset_shutdown_state() -> None:
    """Restaura el estado de apagado HTTP (útil para aislamiento en tests)."""
    global _server, _server_thread, _server_port, _shutting_down, _inflight_count, _before_dispatch_register_hook
    with _server_lock:
        _server = None
        _server_thread = None
        _server_port = None
        _shutting_down = False
        _inflight_count = 0
        _active_dispatches.clear()
        _before_dispatch_register_hook = None
        _inflight_zero.set()


@app.before_request
def _shutdown_gate_and_track():
    global _inflight_count
    with _server_lock:
        if _shutting_down:
            return jsonify({"error": "Servidor en proceso de apagado.", "status": "shutting_down"}), 503
        _inflight_count += 1
        _inflight_zero.clear()
    g._p121_tracked = True
    return None


@app.teardown_request
def _release_inflight_tracking(_exc):
    global _inflight_count
    if getattr(g, "_p121_tracked", False):
        g._p121_tracked = False
        with _server_lock:
            _inflight_count = max(0, _inflight_count - 1)
            if _inflight_count == 0:
                _inflight_zero.set()


def _get_configured_token() -> str:
    cfg_tok = getattr(config, "TRANSCRIPTION_API_TOKEN", "") or ""
    env_tok = os.getenv("TRANSCRIPTION_API_TOKEN", "") or ""
    return (cfg_tok or env_tok).strip()


def _prune_ledger(now: float) -> None:
    expired = [k for k, v in _request_ledger.items() if (now - v["updated_at"]) > LEDGER_TTL_S]
    for k in expired:
        _request_ledger.pop(k, None)
    if len(_request_ledger) > LEDGER_MAX_ENTRIES:
        oldest = sorted(_request_ledger.items(), key=lambda kv: kv[1]["updated_at"])
        for k, _ in oldest[: len(_request_ledger) - LEDGER_MAX_ENTRIES]:
            _request_ledger.pop(k, None)


def reset_request_ledger() -> None:
    """Limpia el registro de idempotencia (útil para tests)."""
    with _ledger_lock:
        _request_ledger.clear()


def _handler_accepts_source(handler_fn) -> bool:
    """Comprueba si el handler acepta el argumento keyword `source` (compatibilidad con stubs legados)."""
    if getattr(handler_fn, "_spec_class", None) is None and (
        hasattr(handler_fn, "assert_awaited") or hasattr(handler_fn, "assert_called")
    ):
        return True
    try:
        params = inspect.signature(handler_fn).parameters
    except (TypeError, ValueError, RuntimeError):
        return True
    return "source" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _process_and_handle(
    user_id: int,
    guild_id: int,
    transcription: str,
    cancel_event: threading.Event,
    gate_lock: threading.Lock,
    exec_state: dict,
) -> dict:
    intent_result = await intent_processor.process_text(transcription)
    intent = intent_result.get("intent", "unknown")
    entities = intent_result.get("entities", [])

    if intent not in ALLOWED_HTTP_INTENTS:
        return {
            "accepted": False,
            "status": "rejected_intent",
            "intent": intent,
            "message": f"Intención no permitida o no reconocida: {intent}",
        }

    # Guarda de segunda capa (R7) ANTES de marcar started_execution o invocar el handler.
    if intent == "play_song":
        song_entity = next(
            (e for e in entities if isinstance(e, dict) and e.get("type") == "song"), None
        )
        raw_query = song_entity.get("value") if song_entity is not None else None
        query = raw_query.strip() if isinstance(raw_query, str) else ""
        if not query:
            return {
                "accepted": False,
                "status": "rejected_anomalous_query",
                "intent": intent,
                "reason": "empty_query",
            }
        q_dec = evaluate_music_query(query, source="http")
        if not q_dec.allowed:
            logger.warning(
                "Consulta HTTP /transcription rechazada por guarda P1.22 "
                "(code=music_query_rejected, source=http, reason=%s, text_len=%d).",
                q_dec.reason,
                q_dec.metrics.get("text_len", 0),
            )
            return {
                "accepted": False,
                "status": "rejected_anomalous_query",
                "intent": intent,
                "reason": q_dec.reason,
            }

    # Compuerta atómica: si el endpoint ya expiró o inició apagado antes de entrar, abortar sin ejecutar acción
    with gate_lock:
        if cancel_event.is_set() or is_shutting_down():
            exec_state["aborted_before_execution"] = True
            return {
                "accepted": False,
                "status": "shutting_down" if is_shutting_down() else "aborted_before_execution",
                "intent": intent,
            }
        exec_state["started_execution"] = True

    handler_fn = voice_command_handler.handle_voice_command
    if _handler_accepts_source(handler_fn):
        reply = await handler_fn(
            user_id, guild_id, intent, entities, transcription, source="http"
        )
    else:
        reply = await handler_fn(
            user_id, guild_id, intent, entities, transcription
        )
    return {
        "accepted": True,
        "status": "executed",
        "intent": intent,
        "reply": reply,
    }


@app.errorhandler(413)
def _payload_too_large(_error):
    return jsonify({"error": "Payload excede el límite permitido (16 KB)."}), 413


@app.route("/transcription", methods=["POST"])
def handle_transcription():
    expected_token = _get_configured_token()
    if not expected_token:
        return jsonify({"error": "Endpoint deshabilitado: TRANSCRIPTION_API_TOKEN no configurado."}), 503

    provided_token = request.headers.get("X-Transcription-Token", "")
    if not isinstance(provided_token, str) or not provided_token:
        return jsonify({"error": "No autorizado."}), 401
    try:
        provided_token_bytes = provided_token.encode("utf-8")
        expected_token_bytes = expected_token.encode("utf-8")
    except (UnicodeError, TypeError):
        return jsonify({"error": "No autorizado."}), 401
    if not hmac.compare_digest(provided_token_bytes, expected_token_bytes):
        return jsonify({"error": "No autorizado."}), 401

    if not request.is_json:
        return jsonify({"error": "Content-Type debe ser application/json."}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "JSON inválido."}), 400

    user_id = data.get("user_id")
    guild_id = data.get("guild_id")
    transcription = data.get("transcription")

    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        return jsonify({"error": "user_id debe ser un entero positivo."}), 400
    if isinstance(guild_id, bool) or not isinstance(guild_id, int) or guild_id <= 0:
        return jsonify({"error": "guild_id debe ser un entero positivo."}), 400
    if not isinstance(transcription, str) or not transcription.strip():
        return jsonify({"error": "transcription debe ser texto no vacío."}), 400

    transcription_clean = transcription.strip()
    if len(transcription_clean) > MAX_TRANSCRIPTION_LEN:
        return jsonify({"error": f"transcription excede {MAX_TRANSCRIPTION_LEN} caracteres."}), 400

    req_id = request.headers.get("X-Request-ID")
    if req_id is None:
        req_id = data.get("request_id")
    if not isinstance(req_id, str) or not req_id.strip() or len(req_id.strip()) > 128:
        return jsonify({
            "error": (
                "request_id es obligatorio (header X-Request-ID o campo JSON request_id, "
                "cadena no vacía de hasta 128 caracteres)."
            )
        }), 400
    req_id = req_id.strip()

    payload_hash = hashlib.sha256(
        f"{user_id}:{guild_id}:{transcription_clean}".encode("utf-8")
    ).hexdigest()

    now = time.monotonic()
    with _ledger_lock:
        _prune_ledger(now)
        existing = _request_ledger.get(req_id)
        if existing is not None:
            if existing.get("payload_hash") != payload_hash:
                return jsonify({
                    "error": "request_id ya fue utilizado con un contenido diferente.",
                    "request_id": req_id,
                    "status": "payload_mismatch",
                }), 409
            st = existing["state"]
            if st == "COMPLETED":
                resp = dict(existing["payload"])
                resp["deduplicated"] = True
                return jsonify(resp), existing["http_code"]
            if st == "IN_PROGRESS":
                return jsonify({
                    "error": "Solicitud ya en progreso.",
                    "request_id": req_id,
                    "status": "in_progress",
                }), 409
            if st == "TIMED_OUT_UNCERTAIN":
                return jsonify({
                    "error": "Timeout previo con estado incierto; no se re-ejecuta para evitar duplicados.",
                    "request_id": req_id,
                    "status": "timeout_uncertain",
                }), 409
            if st == "ABORTED":
                return jsonify({
                    "error": "Solicitud previa abortada por timeout antes de ejecutar.",
                    "request_id": req_id,
                    "status": "timeout_aborted",
                }), 409
        _request_ledger[req_id] = {
            "state": "IN_PROGRESS",
            "updated_at": now,
            "payload_hash": payload_hash,
        }

    # Guarda de primera capa (perfil HTTP, sin inventar audio_duration_s).
    # Se registra en _request_ledger como COMPLETED (400) para preservar idempotencia por request_id.
    t_dec = evaluate_transcript(transcription_clean, profile="http", duration_s=None)
    if not t_dec.allowed:
        logger.warning(
            "Transcripción HTTP /transcription rechazada por guarda P1.22 "
            "(code=stt_anomalous_transcript_dropped, profile=http, reason=%s, text_len=%d).",
            t_dec.reason,
            t_dec.metrics.get("text_len", 0),
        )
        payload = {
            "accepted": False,
            "status": "rejected_anomalous_transcript",
            "reason": t_dec.reason,
            "request_id": req_id,
        }
        with _ledger_lock:
            _request_ledger[req_id] = {
                "state": "COMPLETED",
                "updated_at": time.monotonic(),
                "payload": payload,
                "http_code": 400,
                "payload_hash": payload_hash,
            }
        return jsonify(payload), 400

    cancel_event = threading.Event()
    gate_lock = threading.Lock()
    exec_state = {"started_execution": False, "aborted_before_execution": False}

    if _before_dispatch_register_hook is not None:
        _before_dispatch_register_hook()

    future = None
    try:
        with _server_lock:
            if _shutting_down:
                with _ledger_lock:
                    _request_ledger.pop(req_id, None)
                return jsonify({
                    "error": "Servidor en proceso de apagado.",
                    "status": "shutting_down",
                    "request_id": req_id,
                }), 503
            if (
                bot is None
                or voice_command_handler is None
                or getattr(bot, "loop", None) is None
                or not bot.loop.is_running()
            ):
                with _ledger_lock:
                    _request_ledger.pop(req_id, None)
                return jsonify({"error": "Bot no disponible o event loop inactivo."}), 503
            future = asyncio.run_coroutine_threadsafe(
                _process_and_handle(
                    user_id, guild_id, transcription_clean, cancel_event, gate_lock, exec_state
                ),
                bot.loop,
            )
            _active_dispatches[future] = (cancel_event, gate_lock)
        outcome = future.result(timeout=REQUEST_TIMEOUT_S)
    except concurrent.futures.CancelledError:
        with gate_lock:
            cancel_event.set()
            started = exec_state["started_execution"]
        with _ledger_lock:
            if started:
                _request_ledger[req_id] = {
                    "state": "TIMED_OUT_UNCERTAIN",
                    "updated_at": time.monotonic(),
                    "payload": {
                        "error": "Servidor en proceso de apagado durante la ejecución.",
                        "status": "timeout_uncertain",
                        "request_id": req_id,
                    },
                    "http_code": 503,
                    "payload_hash": payload_hash,
                }
            else:
                _request_ledger.pop(req_id, None)
        return jsonify({
            "error": "Servidor en proceso de apagado.",
            "status": "shutting_down",
            "request_id": req_id,
        }), 503
    except concurrent.futures.TimeoutError:
        with gate_lock:
            cancel_event.set()
            started = exec_state["started_execution"]
        if future is not None:
            future.cancel()

        ledger_state = "TIMED_OUT_UNCERTAIN" if started else "ABORTED"
        status_label = "timeout_uncertain" if started else "timeout_aborted"
        payload = {
            "error": (
                "Timeout alcanzado durante la ejecución; el resultado es incierto."
                if started
                else "Timeout alcanzado; comando abortado antes de ejecutarse."
            ),
            "status": status_label,
            "request_id": req_id,
        }
        with _ledger_lock:
            _request_ledger[req_id] = {
                "state": ledger_state,
                "updated_at": time.monotonic(),
                "payload": payload,
                "http_code": 504,
                "payload_hash": payload_hash,
            }
        return jsonify(payload), 504
    except Exception as e:
        logger.error(
            "Error procesando petición en /transcription (code=transcription_http_error, exc=%s).",
            type(e).__name__,
        )
        with _ledger_lock:
            _request_ledger.pop(req_id, None)
        return jsonify({"error": "Error interno procesando transcripción."}), 500
    finally:
        if future is not None:
            with _server_lock:
                _active_dispatches.pop(future, None)

    if outcome.get("status") == "shutting_down" and not exec_state["started_execution"]:
        with _ledger_lock:
            _request_ledger.pop(req_id, None)
        return jsonify({
            "error": "Servidor en proceso de apagado.",
            "status": "shutting_down",
            "request_id": req_id,
        }), 503

    http_code = 200 if outcome.get("accepted") else 400
    payload = dict(outcome)
    payload["request_id"] = req_id
    with _ledger_lock:
        _request_ledger[req_id] = {
            "state": "COMPLETED",
            "updated_at": time.monotonic(),
            "payload": payload,
            "http_code": http_code,
            "payload_hash": payload_hash,
        }
    return jsonify(payload), http_code


def _run_werkzeug_server(
    host: str,
    port: int,
    poll_interval: float,
    ready_event: threading.Event,
    abort_startup: threading.Event,
    startup_error: list[str | None],
) -> None:
    global _server, _server_port
    srv = None
    try:
        srv = make_server(host, port, app, threaded=True)
        with _server_lock:
            if abort_startup.is_set() or _shutting_down:
                try:
                    srv.server_close()
                except Exception:
                    pass
                srv = None
                return
            _server = srv
            _server_port = srv.server_port
        ready_event.set()
        srv.serve_forever(poll_interval=poll_interval)
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.__context__ is not None:
            err_label = f"SystemExit:{type(exc.__context__).__name__}"
        else:
            err_label = type(exc).__name__
        startup_error[0] = err_label
        logger.error(
            "Error iniciando servidor HTTP interno (code=transcription_server_start_error, exc=%s).",
            err_label,
        )
    finally:
        ready_event.set()
        if srv is not None:
            try:
                srv.server_close()
            except Exception:
                pass
        with _server_lock:
            if _server is srv:
                _server = None
                _server_port = None


def run_server(host: str = "127.0.0.1", port: int = 5050, poll_interval: float = 0.1) -> None:
    ready_event = threading.Event()
    abort_startup = threading.Event()
    startup_error: list[str | None] = [None]
    _run_werkzeug_server(host, port, poll_interval, ready_event, abort_startup, startup_error)


def start_transcription_server(
    bot_ref,
    music_player_ref,
    voice_command_handler_ref=None,
    *,
    host: str = "127.0.0.1",
    port: int = 5050,
    poll_interval: float = 0.1,
    wait_ready_timeout: float = 2.0,
):
    global bot, music_player, voice_command_handler, _server, _server_thread, _server_port, _shutting_down
    bot = bot_ref
    music_player = music_player_ref
    handler = (
        voice_command_handler_ref
        or getattr(music_player_ref, "voice_command_handler", None)
        or voice_command_handler
        or VoiceCommandHandler(bot, music_player)
    )
    if (
        music_player_ref is not None
        and getattr(music_player_ref, "voice_command_handler", None) is None
        and hasattr(music_player_ref, "register_voice_command_handler")
    ):
        music_player_ref.register_voice_command_handler(handler)
    voice_command_handler = handler

    with _server_lock:
        _shutting_down = False

    ready_event = threading.Event()
    abort_startup = threading.Event()
    startup_error: list[str | None] = [None]
    thread = threading.Thread(
        target=_run_werkzeug_server,
        args=(host, port, poll_interval, ready_event, abort_startup, startup_error),
        name="transcription-http",
        daemon=True,
    )
    with _server_lock:
        _server_thread = thread
    thread.start()
    if isinstance(thread, _REAL_THREAD_TYPE):
        signaled = ready_event.wait(timeout=max(0.05, float(wait_ready_timeout)))
        if not signaled:
            abort_startup.set()
            late_srv = None
            with _server_lock:
                if _server_thread is thread:
                    late_srv = _server
                    _server = None
                    _server_thread = None
                    _server_port = None
            if late_srv is not None:
                try:
                    late_srv.shutdown()
                except Exception:
                    pass
                try:
                    late_srv.server_close()
                except Exception:
                    pass
            raise RuntimeError("transcription_server_start_timeout")
        if startup_error[0] is not None:
            with _server_lock:
                if _server_thread is thread:
                    _server_thread = None
            raise RuntimeError(f"transcription_server_start_error:{startup_error[0]}")
        if not thread.is_alive() or get_server_port() is None:
            with _server_lock:
                if _server_thread is thread:
                    _server_thread = None
            raise RuntimeError("transcription_server_not_running")
    return thread


def stop_transcription_server(*, drain_timeout: float = 0.5, stop_timeout: float = 0.5) -> dict:
    """
    Apagado ordenado e idempotente del servidor HTTP interno (Werkzeug).
    No debe ejecutarse directamente en el hilo del event loop si se requiere
    evitar bloquearlo; usar ``stop_transcription_server_async()`` desde asyncio.
    """
    global _server, _server_thread, _server_port
    t0 = time.monotonic()
    begin_transcription_shutdown()

    if drain_timeout > 0:
        _inflight_zero.wait(timeout=float(drain_timeout))
    if get_inflight_count() > 0:
        cancel_inflight_dispatches()
        _inflight_zero.wait(timeout=min(0.2, max(0.05, float(stop_timeout) * 0.4)))

    with _server_lock:
        srv = _server
        thread = _server_thread
        _server = None
        _server_thread = None
        _server_port = None

    if srv is not None:
        try:
            srv.shutdown()
        except Exception as exc:
            logger.warning(
                "Error deteniendo servidor Werkzeug (code=transcription_server_stop_error, exc=%s).",
                type(exc).__name__,
            )
        try:
            srv.server_close()
        except Exception:
            pass

    if thread is not None and isinstance(thread, _REAL_THREAD_TYPE) and thread.is_alive():
        thread.join(timeout=max(0.05, float(stop_timeout)))

    if get_inflight_count() > 0:
        _inflight_zero.wait(timeout=min(0.15, max(0.05, float(stop_timeout) * 0.3)))

    thread_alive = bool(
        thread is not None and isinstance(thread, _REAL_THREAD_TYPE) and thread.is_alive()
    )
    inflight_remaining = get_inflight_count()
    return {
        "stopped": (not thread_alive and inflight_remaining == 0),
        "inflight_remaining": inflight_remaining,
        "thread_alive": thread_alive,
        "server_thread_alive": thread_alive,
        "shutdown_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


async def stop_transcription_server_async(
    *,
    drain_timeout: float = 0.5,
    stop_timeout: float = 0.5,
) -> dict:
    """
    Ejecuta ``stop_transcription_server()`` en un hilo auxiliar dedicado (sin depender
    del default executor y sin bloquear el event loop).
    """
    loop = asyncio.get_running_loop()
    done_ev = asyncio.Event()
    holder: dict[str, dict] = {}

    def _worker() -> None:
        try:
            holder["result"] = stop_transcription_server(
                drain_timeout=drain_timeout,
                stop_timeout=stop_timeout,
            )
        finally:
            try:
                loop.call_soon_threadsafe(done_ev.set)
            except RuntimeError:
                pass

    stopper = threading.Thread(target=_worker, name="transcription-http-stopper", daemon=True)
    stopper.start()
    await done_ev.wait()
    return holder.get(
        "result",
        {"stopped": False, "inflight_remaining": get_inflight_count(), "thread_alive": True, "shutdown_ms": 0.0},
    )
