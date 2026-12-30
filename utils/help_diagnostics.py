# utils/help_diagnostics.py
#
# Diagnóstico estructural independiente y opcional para investigar el reconocimiento
# de comandos 'ayuda' (help) sin persistir ni registrar texto literal, audio ni PII.
#
# Principios:
#   1. Desactivado por defecto (VOICE_HELP_DIAGNOSTICS_ENABLED=false).
#   2. Solo señales booleanas, numéricas o agrupadas (buckets) de vocabulario cerrado.
#   3. Cero texto literal, fragmentos, consultas, URLs, audio, hashes de texto,
#      identificadores de usuario (user_id) ni SSRC.
#   4. Sin estado ni persistencia: las cadenas normalizadas existen solo en variables
#      locales efímeras durante el cálculo y nunca se almacenan ni registran.
#   5. Fail-safe: un fallo jamás altera el comportamiento funcional.

from __future__ import annotations

import json
import math
from typing import Any

from modules.intent_processor import normalize_spanish_text
from utils.voice_telemetry import telemetry_logger

_HELP_STEMS: tuple[str, ...] = (
    "ayud",
    "comand",
    "help",
    "instruc",
    "asist",
    "auxil",
    "soport",
)
_BOT_TOKENS: frozenset[str] = frozenset({"bot", "sewy"})
_MUSIC_STEMS: tuple[str, ...] = (
    "paus",
    "reproduc",
    "deten",
    "continu",
    "reanud",
    "salt",
    "volum",
    "cola",
    "music",
    "canci",
    "siguient",
    "pon",
    "toc",
    "par",
)
_NEGATION_TOKENS: frozenset[str] = frozenset(
    {"no", "nunca", "jamas", "tampoco", "cancel", "cancela", "olvid", "olvidalo"}
)
_HELP_CANONICAL_VOCAB: tuple[str, ...] = (
    "ayuda",
    "ayudar",
    "help",
    "comandos",
    "instrucciones",
    "ayuda del bot",
    "comandos del bot",
)


def is_help_diagnostics_enabled() -> bool:
    """Lee VOICE_HELP_DIAGNOSTICS_ENABLED de config de forma fail-safe (default False)."""
    try:
        import config  # local import avoids import-cycle issues

        return bool(getattr(config, "VOICE_HELP_DIAGNOSTICS_ENABLED", False))
    except Exception:
        return False


def _safe_round(val: float | None, ndigits: int = 4) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return round(f, ndigits) if math.isfinite(f) else None
    except Exception:
        return None


def _levenshtein(a: str, b: str, *, max_cap: int = 4) -> int:
    """Distancia de edición acotada (O(min(len(a), len(b))) memoria)."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) >= max_cap:
        return max_cap
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for i, cb in enumerate(b, start=1):
        curr = [i] + [0] * len(a)
        row_min = i
        for j, ca in enumerate(a, start=1):
            cost = 0 if ca == cb else 1
            v = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min >= max_cap:
            return max_cap
        prev = curr
    return min(prev[-1], max_cap)


def _bucket_prompt_overlap(tokens: list[str], prompt_text: str) -> str:
    if not tokens or not prompt_text:
        return "none"
    prompt_norm = normalize_spanish_text(prompt_text)
    prompt_tokens = set(prompt_norm.split())
    if not prompt_tokens:
        return "none"
    hits = sum(1 for tok in tokens if tok in prompt_tokens)
    ratio = hits / float(len(tokens))
    if ratio <= 0.0:
        return "none"
    if ratio < 0.34:
        return "low"
    if ratio < 0.67:
        return "medium"
    return "high"


def _bucket_help_edit_distance(norm_text: str) -> str:
    if not norm_text:
        return "na"
    # Evitar trabajo innecesario en entradas largas que nunca pueden estar a dist <= 2
    best = 4
    for ref in _HELP_CANONICAL_VOCAB:
        d = _levenshtein(norm_text, ref, max_cap=4)
        if d < best:
            best = d
        if best == 0:
            return "0"
    if best <= 2:
        return "1_2"
    return "3_plus"


def build_help_diagnostic_summary(
    *,
    text: str | None,
    intent: str,
    parser_stage: str,
    prompt_text: str,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    compression_ratio: float | None = None,
    stt_status: str = "ok",
    session_token: int | None = None,
    participant_slot: int | None = None,
    utterance_idx: int | None = None,
) -> dict[str, Any]:
    """Construye un resumen estructural libre de texto, hashes, audio y PII."""
    raw = text.strip() if isinstance(text, str) else ""
    char_len = len(raw)
    norm = normalize_spanish_text(raw) if raw else ""
    tokens = norm.split() if norm else []

    has_help_stem = any(tok.startswith(_HELP_STEMS) for tok in tokens)
    has_bot_token = any(tok in _BOT_TOKENS for tok in tokens)
    has_music_stem = any(tok.startswith(_MUSIC_STEMS) for tok in tokens)
    has_negation_token = any(tok in _NEGATION_TOKENS for tok in tokens)

    prompt_overlap_bucket = _bucket_prompt_overlap(tokens, prompt_text)
    help_edit_dist_bucket = _bucket_help_edit_distance(norm)

    return {
        "event": "voice_help_diagnostic",
        "session_token": int(session_token) if session_token is not None else None,
        "participant_slot": int(participant_slot) if participant_slot is not None else None,
        "utterance_idx": int(utterance_idx) if utterance_idx is not None else None,
        "stt_status": str(stt_status),
        "intent": str(intent),
        "parser_stage": str(parser_stage),
        "char_len": int(char_len),
        "token_count": int(len(tokens)),
        "avg_logprob": _safe_round(avg_logprob),
        "no_speech_prob": _safe_round(no_speech_prob),
        "compression_ratio": _safe_round(compression_ratio),
        "has_help_stem": bool(has_help_stem),
        "has_bot_token": bool(has_bot_token),
        "has_music_stem": bool(has_music_stem),
        "has_negation_token": bool(has_negation_token),
        "prompt_overlap_bucket": prompt_overlap_bucket,
        "help_edit_dist_bucket": help_edit_dist_bucket,
    }


def emit_help_diagnostic(
    *,
    text: str | None,
    intent: str,
    parser_stage: str,
    prompt_text: str,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    compression_ratio: float | None = None,
    stt_status: str = "ok",
    session_token: int | None = None,
    participant_slot: int | None = None,
    utterance_idx: int | None = None,
) -> dict[str, Any] | None:
    """Emite una línea JSON estructural transitoria para diagnóstico de 'ayuda' (fail-safe)."""
    try:
        summary = build_help_diagnostic_summary(
            text=text,
            intent=intent,
            parser_stage=parser_stage,
            prompt_text=prompt_text,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            compression_ratio=compression_ratio,
            stt_status=stt_status,
            session_token=session_token,
            participant_slot=participant_slot,
            utterance_idx=utterance_idx,
        )
        telemetry_logger.info(
            "event=voice_help_diagnostic %s",
            json.dumps(summary, ensure_ascii=True, separators=(",", ":"), sort_keys=True),
        )
        return summary
    except Exception as exc:
        telemetry_logger.debug(
            "Fallo emitiendo diagnóstico estructural de ayuda (%s).",
            type(exc).__name__,
        )
        return None
