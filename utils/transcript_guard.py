# utils/transcript_guard.py
#
# Política pura y agnóstica de Discord/STT/DB para contención de transcripciones
# y consultas musicales anómalas (P1.22).
#
# Principios:
#   1. Sin dependencias de Discord, proveedores STT, HTTP ni bases de datos.
#   2. Separación estricta entre evaluación de transcripciones (`evaluate_transcript`)
#      y evaluación de consultas musicales (`evaluate_music_query`).
#   3. Resultados estructurados (`GuardDecision`) sin almacenar texto literal ni consultas.
#   4. Perfiles explícitos (`voice`, `translate`, `http`, `written`); cualquier perfil
#      desconocido cae al modo conservador (`voice`).
#   5. Metadatos de decodificador (R6) evaluados conjuntamente por segmento y siempre
#      opcionales/complementarios (su ausencia nunca desactiva las demás reglas).

from __future__ import annotations

import math
import re
import unicodedata
import zlib
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import parse_qsl, unquote, urlsplit

# ── Umbrales públicos confirmados (P1.22) ──────────────────────

MAX_TRANSCRIPT_CHARS_VOICE = 300
MAX_TRANSCRIPT_CHARS_TRANSLATE = 500
MAX_TRANSCRIPT_CHARS_HTTP = 300

MIN_CHARS_FOR_DENSITY = 40
MAX_CHARS_PER_SEC_VOICE = 45.0
MAX_CHARS_PER_SEC_TRANSLATE = 55.0
DENSITY_DURATION_FLOOR_S = 0.5

MIN_TOKENS_TTR_TRANSCRIPT = 16
MIN_TTR_TRANSCRIPT = 0.28

MIN_BYTES_ZLIB = 80
MAX_ZLIB_RATIO_VOICE = 2.8
MAX_ZLIB_RATIO_TRANSLATE = 3.2
MAX_ZLIB_RATIO_HTTP = 2.8

# Bucles cortos (P1.22 ajuste de revisión independiente)
SINGLE_TOKEN_MIN_LEN = 2
SINGLE_TOKEN_MAX_REPEAT_VOICE = 6
SINGLE_TOKEN_MAX_REPEAT_TRANSLATE = 7
SINGLE_TOKEN_MIN_SHARE_TRANSLATE = 0.55

SHORT_CYCLE_MIN_REPEAT_VOICE = 4
SHORT_CYCLE_MIN_SHARE_VOICE = 0.60
SHORT_CYCLE_MIN_REPEAT_TRANSLATE = 5
SHORT_CYCLE_MIN_SHARE_TRANSLATE = 0.50

NGRAM_MIN_TOKENS_TRANSCRIPT = 12
NGRAM_MIN_REPEAT_VOICE = 4
NGRAM_MIN_REPEAT_TRANSLATE = 5
NGRAM_MIN_SHARE_TRANSLATE = 0.45

# Metadatos complementarios por segmento (R6)
META_MAX_COMPRESSION_RATIO = 2.4
META_COMPRESSION_MIN_CHARS = 60
META_NO_SPEECH_PROB_THRESHOLD = 0.85
META_LOW_AVG_LOGPROB = -1.0
META_COMP_CHAR_SHARE_THRESHOLD = 0.50
META_NO_SPEECH_CHAR_SHARE_THRESHOLD = 0.80

# Guarda independiente de consultas musicales (R7)
MAX_MUSIC_QUERY_CHARS_VOICE = 180
MAX_MUSIC_QUERY_CHARS_HTTP = 180
MAX_MUSIC_QUERY_CHARS_WRITTEN = 220
MAX_MUSIC_QUERY_WORDS = 24
MAX_MUSIC_URL_CHARS = 512
MIN_TOKENS_NGRAM_MUSIC = 10
MIN_TOKENS_TTR_MUSIC = 14
MIN_TTR_MUSIC = 0.35
MAX_ZLIB_RATIO_MUSIC = 2.8

ALLOWED_MUSIC_URL_HOSTS: frozenset[str] = frozenset({
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "open.spotify.com",
    "soundcloud.com",
    "m.soundcloud.com",
})

VALID_TRANSCRIPT_PROFILES: frozenset[str] = frozenset({"voice", "translate", "http"})
VALID_MUSIC_SOURCES: frozenset[str] = frozenset({"voice", "http", "written"})

_ENYE_PLACEHOLDER = "\ue000"
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_URL_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_CONTROL_OR_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_URL_DISALLOWED_CHARS_RE = re.compile(r"[\s\x00-\x1f\x7f<>\"'`«»{}\\|]")
_ANY_SCHEME_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://")
_MALFORMED_SCHEME_RE = re.compile(
    r"(?:^|[\s<(\[\{\"'\x60«,:;*_~|])"
    r"(?:"
    r"(?:https?|ftp|ftps|ws|wss|file)\s*:(?:/|\\|[^\s]*\.[a-zA-Z]{2,}|//)"
    r"|(?:javascript|mailto):\S"
    r"|data:[\w/+.-]+[,;]"
    r")",
    re.IGNORECASE,
)
_PROTOCOL_RELATIVE_RE = re.compile(
    r"(?:^|[\s<(\[\{\"'\x60«*_~|=&#?])//(?:[^\s/@]+@)?"
    r"(?:[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+|localhost|\[\S+\])"
    r"(?::\d+)?(?:[/\?#][^\s<>)\]\}\"'\x60»*|]*)?(?=$|[\s>)\]\}\"'\x60»*_~|])"
)
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(\s*([^)\s]+)\s*\)")
_BARE_WWW_RE = re.compile(
    r"(?:^|[\s<(\[\{\"'\x60«*_~|])www\.[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+"
    r"(?::\d+)?(?:/[^\s<>)\]\}\"'\x60»*|]*)?(?=$|[\s>)\]\}\"'\x60»*_~|])",
    re.IGNORECASE,
)
_BARE_PROVIDER_URL_RE = re.compile(
    r"(?:^|[\s<(\[\{\"'\x60«*_~|])"
    r"(?:(?:www\.|m\.|music\.)?youtube\.com|youtu\.be|open\.spotify\.com|(?:m\.)?soundcloud\.com)"
    r"/[^\s<>)\]\}\"'\x60»*|]+",
    re.IGNORECASE,
)
_HOST_AT_START_RE = re.compile(
    r"^(?:[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+|localhost)(?::\d{1,5})?"
    r"(?=$|[/?#]|[\s>)\]\}\"'\x60»*_~|.,;!])"
)
_HOST_PORT_ONLY_RE = re.compile(
    r"^(?:[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+|localhost):\d{1,5}$"
)
_NON_CRED_SCHEME_PREFIX_RE = re.compile(r"^(?:mailto|javascript|data):", re.IGNORECASE)
_OUTER_WRAPPERS: tuple[tuple[str, str], ...] = (
    ("||", "||"),
    ("***", "***"),
    ("**", "**"),
    ("__", "__"),
    ("~~", "~~"),
    ("<", ">"),
    ("(", ")"),
    ("[", "]"),
    ("{", "}"),
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
    ("«", "»"),
    ("*", "*"),
    ("_", "_"),
)
_LEADING_OUTER_DELIMS: tuple[str, ...] = (
    "||",
    "***",
    "**",
    "__",
    "~~",
    "<",
    "(",
    "[",
    "{",
    '"',
    "'",
    "`",
    "«",
    "*",
    "_",
)
_TRAILING_OUTER_DELIMS: tuple[str, ...] = (
    "||",
    "***",
    "**",
    "__",
    "~~",
    ">",
    ")",
    "]",
    "}",
    '"',
    "'",
    "`",
    "»",
    "*",
    "_",
    ",",
    ".",
    ";",
)
_UNSUPPORTED_INLINE_SCHEME_RE = re.compile(
    r"(?:^|[\s<(\[\{\"'\x60«,:;*_~|])(?:javascript|mailto|data):",
    re.IGNORECASE,
)
_CHAR_RUN_RE = re.compile(r"(.)\1{11,}", re.UNICODE)
_REPEAT_SHORT_SUBSTR_RE = re.compile(r"(.{2,6})\1{5,}", re.UNICODE)


# ── Estructuras de entrada y salida (sin texto literal) ────────

@dataclass(frozen=True)
class SegmentMetadata:
    """Metadatos numéricos por segmento emitidos opcionalmente por el backend STT."""

    text_len: int
    compression_ratio: float | None = None
    no_speech_prob: float | None = None
    avg_logprob: float | None = None


@dataclass(frozen=True)
class GuardDecision:
    """Decisión estructurada y libre de contenido textual/privado."""

    allowed: bool
    reason: str
    profile: str
    metrics: dict[str, int | float | bool | None]


# ── Utilidades puras ───────────────────────────────────────────

def safe_finite_float(value: Any) -> float | None:
    """Devuelve float finito o None (rechaza bool, NaN, inf y tipos no numéricos)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def tokenize_unicode_nfc(text: str) -> list[str]:
    """Tokenizador Unicode NFC-first que preserva 'ñ' y omite puntuación/diacríticos."""
    if not text:
        return []
    nfc = unicodedata.normalize("NFC", text).lower()
    protected = nfc.replace("ñ", _ENYE_PLACEHOLDER)
    decomposed = unicodedata.normalize("NFD", protected)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    restored = stripped.replace(_ENYE_PLACEHOLDER, "ñ")
    return _TOKEN_RE.findall(restored)


def compute_repetition_stats(
    tokens: list[str], *, max_n: int = 4
) -> dict[str, int | float]:
    """Calcula estadísticas de repetición consecutiva (1-grama, ciclos 2–3 y 1..max_n)."""
    total = len(tokens)
    if total == 0:
        return {
            "max_single_rep": 0,
            "single_share": 0.0,
            "max_short_cycle_rep": 0,
            "short_cycle_share": 0.0,
            "max_ngram_rep": 0,
            "ngram_span_share": 0.0,
        }
    if total == 1:
        return {
            "max_single_rep": 1,
            "single_share": 1.0,
            "max_short_cycle_rep": 1,
            "short_cycle_share": 1.0,
            "max_ngram_rep": 1,
            "ngram_span_share": 1.0,
        }

    max_single_rep = 1
    max_single_span = 0
    max_short_cycle_rep = 1
    max_short_cycle_span = 0
    max_ngram_rep = 1
    max_ngram_span = 0

    upper_n = min(max_n, total // 2)
    for n in range(1, upper_n + 1):
        i = 0
        while i + n <= total:
            ng = tuple(tokens[i : i + n])
            count = 1
            j = i + n
            while j + n <= total and tuple(tokens[j : j + n]) == ng:
                count += 1
                j += n
            span = count * n
            if n == 1:
                if len(ng[0]) >= SINGLE_TOKEN_MIN_LEN:
                    if count > max_single_rep or (count == max_single_rep and span > max_single_span):
                        max_single_rep = count
                        max_single_span = span
            elif n in (2, 3):
                if count > max_short_cycle_rep or (
                    count == max_short_cycle_rep and span > max_short_cycle_span
                ):
                    max_short_cycle_rep = count
                    max_short_cycle_span = span
            if count > max_ngram_rep or (count == max_ngram_rep and span > max_ngram_span):
                max_ngram_rep = count
                max_ngram_span = span
            i += 1

    return {
        "max_single_rep": max_single_rep,
        "single_share": max_single_span / total,
        "max_short_cycle_rep": max_short_cycle_rep,
        "short_cycle_share": max_short_cycle_span / total,
        "max_ngram_rep": max_ngram_rep,
        "ngram_span_share": max_ngram_span / total,
    }


def compute_lexical_ttr(tokens: list[str]) -> float:
    if not tokens:
        return 1.0
    return len(set(tokens)) / len(tokens)


def compute_zlib_ratio(text: str) -> tuple[int, float]:
    raw = text.encode("utf-8", errors="ignore")
    byte_len = len(raw)
    if byte_len == 0:
        return 0, 1.0
    comp = zlib.compress(raw, level=6)
    return byte_len, byte_len / max(len(comp), 1)


def has_char_or_short_loop(text: str) -> bool:
    return bool(_CHAR_RUN_RE.search(text) or _REPEAT_SHORT_SUBSTR_RE.search(text))


def _unquote_twice(value: str) -> list[str]:
    """Devuelve variantes raw, decodificada 1x y decodificada 2x sin duplicados."""
    out: list[str] = []
    cur = value
    for _ in range(3):
        if cur and cur not in out:
            out.append(cur)
        nxt = unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    return out


def validate_music_url(text: str, *, max_len: int = MAX_MUSIC_URL_CHARS) -> tuple[bool, str]:
    """Valida estructuralmente una URL musical usando urlsplit() sin regex permisivas."""
    raw = text.strip()
    if not raw:
        return False, "empty_query"
    if len(raw) > max_len:
        return False, "url_too_long"
    if _URL_DISALLOWED_CHARS_RE.search(raw):
        return False, "url_malformed"
    try:
        parts = urlsplit(raw)
    except ValueError:
        return False, "url_malformed"

    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False, "url_scheme_unsupported"
    if parts.username is not None or parts.password is not None:
        return False, "url_credentials_disallowed"
    if _raw_authority_has_credentials(raw):
        return False, "url_credentials_disallowed"
    if not parts.netloc:
        return False, "url_malformed"

    hostname = (parts.hostname or "").lower().rstrip(".")
    if not hostname or hostname not in ALLOWED_MUSIC_URL_HOSTS:
        return False, "url_host_unsupported"

    # Validar puerto explícito si existe (ValueError si está corrupto).
    try:
        port = parts.port
    except ValueError:
        return False, "url_malformed"
    if port is not None and not (1 <= port <= 65535):
        return False, "url_malformed"

    path = parts.path or ""
    if not path or path == "/":
        return False, "url_missing_resource"

    # Inspeccionar path, query, valores de query y fragment (incl. percent-encoding 1x/2x)
    # para impedir URLs anidadas o credenciales incrustadas dentro de una URL musical válida.
    nested_seeds: list[str] = [path]
    if parts.query:
        for chunk in parts.query.split("&"):
            if chunk:
                nested_seeds.append(chunk)
        for k, v in parse_qsl(parts.query, keep_blank_values=True):
            if k:
                nested_seeds.append(k)
            if v:
                nested_seeds.append(v)
    if parts.fragment:
        nested_seeds.append(parts.fragment)

    nested_candidates: list[str] = []
    for seed in nested_seeds:
        for variant in _unquote_twice(seed):
            if variant not in nested_candidates:
                nested_candidates.append(variant)

    for seg in nested_candidates:
        if _candidate_has_credentials(seg):
            return False, "url_credentials_disallowed"
    for seg in nested_candidates:
        if _ANY_SCHEME_URL_RE.search(seg) or _PROTOCOL_RELATIVE_RE.search(seg):
            return False, "url_embedded_disallowed"

    return True, "ok_url"


def _evaluate_segment_metadata(
    metadata: Sequence[SegmentMetadata] | None,
) -> tuple[str | None, dict[str, int | float | bool | None]]:
    """Evalúa reglas conjuntas por segmento evitando mezclar máximos y promedios distintos."""
    if not metadata:
        return None, {
            "meta_segments": 0,
            "meta_comp_bad_share": 0.0,
            "meta_nsp_bad_share": 0.0,
        }

    total_chars = 0
    comp_bad_chars = 0
    nsp_bad_chars = 0
    valid_segments = 0

    for seg in metadata:
        if not isinstance(seg, SegmentMetadata):
            continue
        seg_len = seg.text_len if (isinstance(seg.text_len, int) and not isinstance(seg.text_len, bool) and seg.text_len > 0) else 0
        if seg_len <= 0:
            continue
        valid_segments += 1
        total_chars += seg_len

        comp = safe_finite_float(seg.compression_ratio)
        nsp = safe_finite_float(seg.no_speech_prob)
        alp = safe_finite_float(seg.avg_logprob)

        if comp is not None and comp > META_MAX_COMPRESSION_RATIO:
            if seg_len >= META_COMPRESSION_MIN_CHARS or (alp is not None and alp < META_LOW_AVG_LOGPROB):
                comp_bad_chars += seg_len

        if nsp is not None and nsp > META_NO_SPEECH_PROB_THRESHOLD and alp is not None and alp < META_LOW_AVG_LOGPROB:
            nsp_bad_chars += seg_len

    if total_chars <= 0 or valid_segments <= 0:
        return None, {
            "meta_segments": valid_segments,
            "meta_comp_bad_share": 0.0,
            "meta_nsp_bad_share": 0.0,
        }

    comp_share = comp_bad_chars / total_chars
    nsp_share = nsp_bad_chars / total_chars
    metrics: dict[str, int | float | bool | None] = {
        "meta_segments": valid_segments,
        "meta_comp_bad_share": round(comp_share, 4),
        "meta_nsp_bad_share": round(nsp_share, 4),
    }

    if comp_share >= META_COMP_CHAR_SHARE_THRESHOLD:
        return "decoder_compression_ratio", metrics
    if nsp_share >= META_NO_SPEECH_CHAR_SHARE_THRESHOLD:
        return "decoder_no_speech", metrics
    return None, metrics


def _has_unbalanced_trailing_delim(raw: str) -> bool:
    if raw.endswith(")") and raw.count(")") > raw.count("("):
        return True
    if raw.endswith("]") and raw.count("]") > raw.count("["):
        return True
    return False


def _extract_markdown_link_target(cur: str) -> str | None:
    """Extrae el destino de `[etiqueta](destino)` admitiendo paréntesis internos balanceados."""
    if cur.startswith("[") and "](" in cur and cur.endswith(")"):
        sep = cur.find("](")
        if sep >= 1:
            target = cur[sep + 2 : -1].strip()
            if target and not _CONTROL_OR_SPACE_RE.search(target):
                return target
    md_match = _MARKDOWN_LINK_RE.fullmatch(cur)
    if md_match is not None:
        candidate = md_match.group(1).strip()
        if candidate and not _CONTROL_OR_SPACE_RE.search(candidate):
            return candidate
    return None


def _peel_outer_token(token: str) -> str:
    """Pela iterativamente delimitadores externos emparejados y enlaces Markdown."""
    cur = token.strip()
    for _ in range(8):
        target = _extract_markdown_link_target(cur)
        if target is not None:
            cur = target
            continue
        matched = False
        for left, right in _OUTER_WRAPPERS:
            min_len = len(left) + len(right) + 1
            if len(cur) >= min_len and cur.startswith(left) and cur.endswith(right):
                inner = cur[len(left) : len(cur) - len(right)].strip()
                if inner:
                    cur = inner
                    matched = True
                    break
        if not matched:
            break
    return cur


def _peel_leading_delims(text: str) -> str:
    """Pela delimitadores externos de apertura sin alterar el contenido interno."""
    cur = text
    while cur:
        stripped = False
        for d in _LEADING_OUTER_DELIMS:
            if cur.startswith(d) and len(cur) > len(d):
                cur = cur[len(d) :]
                stripped = True
                break
        if not stripped:
            break
    return cur


def _trim_unbalanced_trailing_delims(text: str) -> str:
    """Recorta delimitadores de cierre externos sin romper pares internos balanceados."""
    cur = text
    while cur:
        trimmed = False
        for d in ("||", "***", "**", "__", "~~"):
            if cur.endswith(d) and len(cur) > len(d) and cur.count(d) % 2 == 1:
                cur = cur[: -len(d)]
                trimmed = True
                break
        if trimmed:
            continue
        for left, right in (("(", ")"), ("[", "]"), ("{", "}"), ("<", ">"), ("«", "»")):
            if cur.endswith(right) and len(cur) > 1 and cur.count(right) > cur.count(left):
                cur = cur[:-1]
                trimmed = True
                break
        if trimmed:
            continue
        for ch in ('"', "'", "`", "*", "_"):
            if cur.endswith(ch) and len(cur) > 1 and cur.count(ch) % 2 == 1:
                cur = cur[:-1]
                trimmed = True
                break
        if trimmed:
            continue
        if cur.endswith((",", ".", ";")) and len(cur) > 1:
            cur = cur[:-1]
            continue
        break
    return cur


def _extract_single_wrapped_url(raw: str) -> str | None:
    cur = raw.strip()
    unwrapped = False
    for _ in range(8):
        target = _extract_markdown_link_target(cur)
        if target is not None:
            cur = target
            unwrapped = True
            continue
        matched_wrapper = False
        for left, right in _OUTER_WRAPPERS:
            min_len = len(left) + len(right) + 1
            if len(cur) >= min_len and cur.startswith(left) and cur.endswith(right):
                inner = cur[len(left) : len(cur) - len(right)].strip()
                if inner and not _CONTROL_OR_SPACE_RE.search(inner):
                    cur = inner
                    unwrapped = True
                    matched_wrapper = True
                    break
        if not matched_wrapper:
            break
    return cur if unwrapped else None


def _authority_or_bare_has_credentials(cand: str) -> bool:
    """Detecta estructuralmente `usuario:clave@host` separando wrappers externos de chars internos."""
    norm = _peel_leading_delims(_peel_outer_token(cand))
    if not norm or "@" not in norm:
        return False
    if _NON_CRED_SCHEME_PREFIX_RE.match(norm):
        return False

    pos = -1
    while True:
        pos = norm.find("@", pos + 1)
        if pos == -1:
            break
        left = norm[:pos]
        right = norm[pos + 1 :]
        if not left or not right:
            continue
        if _HOST_AT_START_RE.match(right) is None:
            continue
        # Frontera estructural RFC 3986: '/' separa ruta de autoridad.
        sub_left = left.rsplit("/", 1)[1] if "/" in left else left
        sub_left = _peel_leading_delims(sub_left)
        if not sub_left or _NON_CRED_SCHEME_PREFIX_RE.match(sub_left):
            continue
        if ":" not in sub_left:
            continue
        user, password = sub_left.split(":", 1)
        if user and password:
            return True
    return False


def _raw_authority_has_credentials(url_str: str) -> bool:
    """Detecta credenciales en la autoridad cruda cuando `#`/`?` rompen urlsplit()."""
    m = _ANY_SCHEME_URL_RE.match(url_str)
    if m is None:
        return False
    after_scheme = url_str[m.end() :]
    raw_authority = after_scheme.split("/", 1)[0]
    pre_qf = re.split(r"[?#]", raw_authority, maxsplit=1)[0]
    if ":" not in pre_qf:
        return False
    if _HOST_PORT_ONLY_RE.fullmatch(pre_qf):
        return False
    return _authority_or_bare_has_credentials(raw_authority)


def _scheme_url_has_credentials(url_token: str, *, _depth: int = 0) -> bool:
    """Inspecciona URLs con esquema, autoridad cruda (p. ej. `#`/`?`/comillas) y parámetros anidados."""
    if _depth > 3:
        return False
    for m in _ANY_SCHEME_URL_RE.finditer(url_token):
        sub = _trim_unbalanced_trailing_delims(url_token[m.start() :])
        parts = None
        try:
            parts = urlsplit(sub)
        except ValueError:
            parts = None
        if parts is not None and (parts.username is not None or parts.password is not None):
            return True

        # Inspección de autoridad cruda antes del primer '/' para detectar `#`/`?`/`'`/`"` en userinfo.
        if _raw_authority_has_credentials(sub):
            return True

        if parts is not None:
            nested_seeds: list[str] = []
            if parts.path:
                nested_seeds.append(parts.path)
            if parts.query:
                for chunk in parts.query.split("&"):
                    if chunk:
                        nested_seeds.append(chunk)
                for k, v in parse_qsl(parts.query, keep_blank_values=True):
                    if k:
                        nested_seeds.append(k)
                    if v:
                        nested_seeds.append(v)
            if parts.fragment:
                nested_seeds.append(parts.fragment)

            seen: set[str] = set()
            for seed in nested_seeds:
                for variant in _unquote_twice(seed):
                    if variant and variant not in seen:
                        seen.add(variant)
                        if _candidate_has_credentials(variant, _depth=_depth + 1):
                            return True
    return False


def _candidate_has_credentials(text: str, *, _depth: int = 0) -> bool:
    """Detecta credenciales en URLs completas, bare, envueltas, Markdown o anidadas."""
    if _depth > 3 or not text or ("@" not in text and "%" not in text):
        return False
    for tok in text.split():
        candidates: list[str] = [tok]
        peeled = _peel_outer_token(tok)
        if peeled and peeled not in candidates:
            candidates.append(peeled)
        md_target = _extract_markdown_link_target(tok)
        if md_target and md_target not in candidates:
            candidates.append(md_target)

        for c in candidates:
            if _ANY_SCHEME_URL_RE.search(c):
                if _scheme_url_has_credentials(c, _depth=_depth):
                    return True
                continue
            stripped = _peel_leading_delims(c)
            if stripped.startswith("//") and _authority_or_bare_has_credentials(stripped[2:]):
                return True
            if _authority_or_bare_has_credentials(c):
                return True
    return False


def _inspect_url_query(
    raw: str, *, eff_source: str, base_metrics: dict[str, int | float | bool | None]
) -> GuardDecision | None:
    """Detecta URLs completas, envueltas, incrustadas o malformadas (P1.22-A)."""
    # Caso 1: URL completa independiente sin delimitadores externos ni espacios/control.
    if (
        _URL_PREFIX_RE.match(raw)
        and not _URL_DISALLOWED_CHARS_RE.search(raw)
        and not _has_unbalanced_trailing_delim(raw)
    ):
        metrics = dict(base_metrics)
        metrics["is_url"] = True
        if eff_source != "written":
            return GuardDecision(
                allowed=False,
                reason="url_not_allowed_for_source",
                profile=eff_source,
                metrics=metrics,
            )
        url_ok, url_reason = validate_music_url(raw, max_len=MAX_MUSIC_URL_CHARS)
        return GuardDecision(
            allowed=url_ok, reason=url_reason, profile=eff_source, metrics=metrics
        )

    # Detección de formas envueltas, incrustadas, relativas de protocolo, Markdown, www/proveedor o malformadas.
    md_match = _MARKDOWN_LINK_RE.search(raw)
    has_any_scheme = _ANY_SCHEME_URL_RE.search(raw) is not None
    has_malformed_scheme = _MALFORMED_SCHEME_RE.search(raw) is not None
    has_proto_rel = _PROTOCOL_RELATIVE_RE.search(raw) is not None
    has_bare_www = _BARE_WWW_RE.search(raw) is not None
    has_bare_provider = _BARE_PROVIDER_URL_RE.search(raw) is not None
    has_creds = _candidate_has_credentials(raw)

    if not (
        has_any_scheme
        or has_malformed_scheme
        or has_proto_rel
        or has_bare_www
        or has_bare_provider
        or has_creds
        or md_match is not None
    ):
        return None

    metrics = dict(base_metrics)
    metrics["is_url"] = True
    if eff_source != "written":
        return GuardDecision(
            allowed=False,
            reason="url_not_allowed_for_source",
            profile=eff_source,
            metrics=metrics,
        )

    # Política explícita para `written`: solo URLs independientes sin delimitadores exteriores.
    if has_creds:
        return GuardDecision(
            allowed=False,
            reason="url_credentials_disallowed",
            profile=eff_source,
            metrics=metrics,
        )

    wrapped_inner = _extract_single_wrapped_url(raw)
    if wrapped_inner is not None:
        if _URL_PREFIX_RE.match(wrapped_inner):
            inner_ok, inner_reason = validate_music_url(wrapped_inner, max_len=MAX_MUSIC_URL_CHARS)
            if not inner_ok:
                return GuardDecision(
                    allowed=False, reason=inner_reason, profile=eff_source, metrics=metrics
                )
            return GuardDecision(
                allowed=False,
                reason="url_wrapped_disallowed",
                profile=eff_source,
                metrics=metrics,
            )
        if _UNSUPPORTED_INLINE_SCHEME_RE.match(wrapped_inner):
            return GuardDecision(
                allowed=False,
                reason="url_scheme_unsupported",
                profile=eff_source,
                metrics=metrics,
            )
        if _MALFORMED_SCHEME_RE.match(wrapped_inner):
            return GuardDecision(
                allowed=False,
                reason="url_malformed",
                profile=eff_source,
                metrics=metrics,
            )
        return GuardDecision(
            allowed=False,
            reason="url_scheme_unsupported",
            profile=eff_source,
            metrics=metrics,
        )

    if _URL_PREFIX_RE.match(raw) and _has_unbalanced_trailing_delim(raw):
        return GuardDecision(
            allowed=False, reason="url_malformed", profile=eff_source, metrics=metrics
        )

    if has_malformed_scheme and not has_any_scheme:
        if _UNSUPPORTED_INLINE_SCHEME_RE.search(raw):
            return GuardDecision(
                allowed=False,
                reason="url_scheme_unsupported",
                profile=eff_source,
                metrics=metrics,
            )
        return GuardDecision(
            allowed=False, reason="url_malformed", profile=eff_source, metrics=metrics
        )

    if (
        (has_proto_rel and _PROTOCOL_RELATIVE_RE.fullmatch(raw) is not None)
        or (has_bare_www and _BARE_WWW_RE.fullmatch(raw) is not None)
        or (has_bare_provider and _BARE_PROVIDER_URL_RE.fullmatch(raw) is not None)
    ):
        return GuardDecision(
            allowed=False,
            reason="url_scheme_unsupported",
            profile=eff_source,
            metrics=metrics,
        )

    return GuardDecision(
        allowed=False,
        reason="url_embedded_disallowed",
        profile=eff_source,
        metrics=metrics,
    )


# ── API pública ────────────────────────────────────────────────

def evaluate_transcript(
    text: str,
    *,
    profile: str = "voice",
    duration_s: float | None = None,
    metadata: Sequence[SegmentMetadata] | None = None,
) -> GuardDecision:
    """Evalúa una transcripción según perfil (`voice` | `translate` | `http`) en forma NFC."""
    eff_profile = profile if profile in VALID_TRANSCRIPT_PROFILES else "voice"
    raw = text.strip() if isinstance(text, str) else ""
    normalized = unicodedata.normalize("NFC", raw) if raw else ""
    text_len = len(normalized)
    dur_val = safe_finite_float(duration_s)
    if dur_val is not None and dur_val <= 0.0:
        dur_val = None

    metrics: dict[str, int | float | bool | None] = {
        "text_len": text_len,
        "duration_s": round(dur_val, 3) if dur_val is not None else None,
        "chars_per_s": None,
        "token_count": 0,
        "ttr": None,
        "max_single_rep": 0,
        "max_short_cycle_rep": 0,
        "max_ngram_rep": 0,
        "zlib_ratio": None,
    }

    if not normalized:
        return GuardDecision(allowed=False, reason="empty_transcript", profile=eff_profile, metrics=metrics)

    # R1: Límite absoluto de longitud (sobre NFC).
    max_chars = (
        MAX_TRANSCRIPT_CHARS_TRANSLATE if eff_profile == "translate" else MAX_TRANSCRIPT_CHARS_VOICE
    )
    if text_len > max_chars:
        return GuardDecision(allowed=False, reason="max_chars", profile=eff_profile, metrics=metrics)

    # R2: Densidad (solo cuando duration_s es conocida y perfil la soporta; jamás inventa en HTTP).
    if eff_profile in ("voice", "translate") and dur_val is not None and text_len >= MIN_CHARS_FOR_DENSITY:
        cps = text_len / max(dur_val, DENSITY_DURATION_FLOOR_S)
        metrics["chars_per_s"] = round(cps, 2)
        max_cps = (
            MAX_CHARS_PER_SEC_TRANSLATE if eff_profile == "translate" else MAX_CHARS_PER_SEC_VOICE
        )
        if cps > max_cps:
            return GuardDecision(allowed=False, reason="density", profile=eff_profile, metrics=metrics)

    # R3: Repeticiones consecutivas (1-grama corto, ciclos cortos 2–3 palabras y n-gramas 1..4).
    tokens = tokenize_unicode_nfc(normalized)
    tok_count = len(tokens)
    metrics["token_count"] = tok_count
    rep = compute_repetition_stats(tokens, max_n=4)
    metrics["max_single_rep"] = int(rep["max_single_rep"])
    metrics["max_short_cycle_rep"] = int(rep["max_short_cycle_rep"])
    metrics["max_ngram_rep"] = int(rep["max_ngram_rep"])

    if eff_profile == "translate":
        if (
            rep["max_single_rep"] >= SINGLE_TOKEN_MAX_REPEAT_TRANSLATE
            and rep["single_share"] >= SINGLE_TOKEN_MIN_SHARE_TRANSLATE
        ):
            return GuardDecision(
                allowed=False, reason="single_token_repeat", profile=eff_profile, metrics=metrics
            )
        if (
            rep["max_short_cycle_rep"] >= SHORT_CYCLE_MIN_REPEAT_TRANSLATE
            and rep["short_cycle_share"] >= SHORT_CYCLE_MIN_SHARE_TRANSLATE
        ):
            return GuardDecision(
                allowed=False, reason="short_cycle_repeat", profile=eff_profile, metrics=metrics
            )
        if (
            tok_count >= NGRAM_MIN_TOKENS_TRANSCRIPT
            and rep["max_ngram_rep"] >= NGRAM_MIN_REPEAT_TRANSLATE
            and rep["ngram_span_share"] >= NGRAM_MIN_SHARE_TRANSLATE
        ):
            return GuardDecision(
                allowed=False, reason="ngram_repeat", profile=eff_profile, metrics=metrics
            )
    else:
        if rep["max_single_rep"] >= SINGLE_TOKEN_MAX_REPEAT_VOICE:
            return GuardDecision(
                allowed=False, reason="single_token_repeat", profile=eff_profile, metrics=metrics
            )
        if (
            rep["max_short_cycle_rep"] >= SHORT_CYCLE_MIN_REPEAT_VOICE
            and rep["short_cycle_share"] >= SHORT_CYCLE_MIN_SHARE_VOICE
        ):
            return GuardDecision(
                allowed=False, reason="short_cycle_repeat", profile=eff_profile, metrics=metrics
            )
        if tok_count >= NGRAM_MIN_TOKENS_TRANSCRIPT and rep["max_ngram_rep"] >= NGRAM_MIN_REPEAT_VOICE:
            return GuardDecision(
                allowed=False, reason="ngram_repeat", profile=eff_profile, metrics=metrics
            )

    # R4: Diversidad léxica (TTR).
    if tok_count >= MIN_TOKENS_TTR_TRANSCRIPT:
        ttr = compute_lexical_ttr(tokens)
        metrics["ttr"] = round(ttr, 4)
        if ttr < MIN_TTR_TRANSCRIPT:
            return GuardDecision(allowed=False, reason="low_ttr", profile=eff_profile, metrics=metrics)

    # R5: Bucles de caracteres/subcadenas cortas y ratio de compresión zlib (sobre NFC).
    if has_char_or_short_loop(normalized):
        return GuardDecision(allowed=False, reason="char_loop", profile=eff_profile, metrics=metrics)

    byte_len, zlib_ratio = compute_zlib_ratio(normalized)
    if byte_len >= MIN_BYTES_ZLIB:
        metrics["zlib_ratio"] = round(zlib_ratio, 3)
        max_zlib = MAX_ZLIB_RATIO_TRANSLATE if eff_profile == "translate" else MAX_ZLIB_RATIO_VOICE
        if zlib_ratio > max_zlib:
            return GuardDecision(allowed=False, reason="zlib_ratio", profile=eff_profile, metrics=metrics)

    # R6: Metadatos complementarios opcionales por segmento (evaluados conjuntamente).
    meta_reason, meta_metrics = _evaluate_segment_metadata(metadata)
    metrics.update(meta_metrics)
    if meta_reason is not None:
        return GuardDecision(allowed=False, reason=meta_reason, profile=eff_profile, metrics=metrics)

    return GuardDecision(allowed=True, reason="ok", profile=eff_profile, metrics=metrics)


def evaluate_music_query(query: str, *, source: str = "voice") -> GuardDecision:
    """Evalúa una consulta musical (R7) antes de join_voice_channel() o llamadas externas."""
    eff_source = source if source in VALID_MUSIC_SOURCES else "voice"
    raw = query.strip() if isinstance(query, str) else ""
    metrics: dict[str, int | float | bool | None] = {
        "text_len": len(raw),
        "token_count": 0,
        "ttr": None,
        "max_single_rep": 0,
        "max_short_cycle_rep": 0,
        "max_ngram_rep": 0,
        "zlib_ratio": None,
        "is_url": False,
    }

    if not raw:
        return GuardDecision(allowed=False, reason="empty_query", profile=eff_source, metrics=metrics)

    # Validación estructurada de URLs sobre la cadena cruda (antes de NFC).
    url_decision = _inspect_url_query(raw, eff_source=eff_source, base_metrics=metrics)
    if url_decision is not None:
        return url_decision

    # Consultas textuales no-URL: única representación NFC para todas las métricas y límites.
    normalized = unicodedata.normalize("NFC", raw)
    text_len = len(normalized)
    metrics["text_len"] = text_len

    max_chars = MAX_MUSIC_QUERY_CHARS_WRITTEN if eff_source == "written" else MAX_MUSIC_QUERY_CHARS_VOICE
    if text_len > max_chars:
        return GuardDecision(allowed=False, reason="query_max_chars", profile=eff_source, metrics=metrics)

    tokens = tokenize_unicode_nfc(normalized)
    tok_count = len(tokens)
    metrics["token_count"] = tok_count
    if tok_count > MAX_MUSIC_QUERY_WORDS:
        return GuardDecision(allowed=False, reason="query_max_words", profile=eff_source, metrics=metrics)

    rep = compute_repetition_stats(tokens, max_n=4)
    metrics["max_single_rep"] = int(rep["max_single_rep"])
    metrics["max_short_cycle_rep"] = int(rep["max_short_cycle_rep"])
    metrics["max_ngram_rep"] = int(rep["max_ngram_rep"])

    if rep["max_single_rep"] >= SINGLE_TOKEN_MAX_REPEAT_VOICE:
        return GuardDecision(
            allowed=False, reason="query_single_token_repeat", profile=eff_source, metrics=metrics
        )
    if (
        rep["max_short_cycle_rep"] >= SHORT_CYCLE_MIN_REPEAT_VOICE
        and rep["short_cycle_share"] >= SHORT_CYCLE_MIN_SHARE_VOICE
    ):
        return GuardDecision(
            allowed=False, reason="query_ngram_repeat", profile=eff_source, metrics=metrics
        )
    if tok_count >= MIN_TOKENS_NGRAM_MUSIC and rep["max_ngram_rep"] >= NGRAM_MIN_REPEAT_VOICE:
        return GuardDecision(
            allowed=False, reason="query_ngram_repeat", profile=eff_source, metrics=metrics
        )

    if tok_count >= MIN_TOKENS_TTR_MUSIC:
        ttr = compute_lexical_ttr(tokens)
        metrics["ttr"] = round(ttr, 4)
        if ttr < MIN_TTR_MUSIC:
            return GuardDecision(allowed=False, reason="query_low_ttr", profile=eff_source, metrics=metrics)

    if has_char_or_short_loop(normalized):
        return GuardDecision(allowed=False, reason="query_char_loop", profile=eff_source, metrics=metrics)

    byte_len, zlib_ratio = compute_zlib_ratio(normalized)
    if byte_len >= MIN_BYTES_ZLIB:
        metrics["zlib_ratio"] = round(zlib_ratio, 3)
        if zlib_ratio > MAX_ZLIB_RATIO_MUSIC:
            return GuardDecision(
                allowed=False, reason="query_zlib_ratio", profile=eff_source, metrics=metrics
            )

    return GuardDecision(allowed=True, reason="ok", profile=eff_source, metrics=metrics)
