# Procesador público de intenciones para comandos de voz en español
#
# Intenciones soportadas (coinciden con VoiceCommandHandler y ALLOWED_HTTP_INTENTS):
#   play_song, pause, resume, skip, stop, volume, queue, help, unknown

from __future__ import annotations

import logging
import re
import unicodedata

logger = logging.getLogger("musicbot.intent")

_ENYE_PLACEHOLDER = "\ue000"

_UNITS: dict[str, int] = {
    "cero": 0,
    "un": 1,
    "uno": 1,
    "una": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
}

_TEENS: dict[str, int] = {
    "diez": 10,
    "once": 11,
    "doce": 12,
    "trece": 13,
    "catorce": 14,
    "quince": 15,
    "dieciseis": 16,
    "diecisiete": 17,
    "dieciocho": 18,
    "diecinueve": 19,
}

_TWENTIES: dict[str, int] = {
    "veinte": 20,
    "veintiun": 21,
    "veintiuno": 21,
    "veintiuna": 21,
    "veintidos": 22,
    "veintitres": 23,
    "veinticuatro": 24,
    "veinticinco": 25,
    "veintiseis": 26,
    "veintisiete": 27,
    "veintiocho": 28,
    "veintinueve": 29,
}

_TENS: dict[str, int] = {
    "treinta": 30,
    "cuarenta": 40,
    "cincuenta": 50,
    "sesenta": 60,
    "setenta": 70,
    "ochenta": 80,
    "noventa": 90,
}

_EMPTY_OR_NEGATIVE_TARGETS = {
    "",
    "nada",
    "ninguna",
    "ninguno",
    "ninguna cancion",
    "ninguna musica",
    "algo",
}

_EDGE_PUNCT_RE = re.compile(r"^[\s¡!¿?.,;:\"'()\[\]{}]+|[\s¡!¿?.,;:\"'()\[\]{}]+$")
_NOISE_PUNCT_RE = re.compile(r"[¡!¿?.,;:\"'()\[\]{}]")
_SPACES_RE = re.compile(r"\s+")
_COURTESY_PREFIX_RE = re.compile(
    r"^(?:(?:oye|hey|hola|sewy|por\s+favor|disculpa|perd[oó]n)(?:[,:\s]+|$))+",
    re.IGNORECASE,
)
_COURTESY_SUFFIX_RE = re.compile(r"(?:[,\s]+por\s+favor)+$", re.IGNORECASE)


def normalize_spanish_text(text: str) -> str:
    """
    Normaliza texto en español para comparación de comandos:
      - Convierte a minúsculas.
      - Elimina tildes/diacríticos (NFD) preservando estrictamente la letra 'ñ'.
      - Retira puntuación de ruido y colapsa espacios múltiples.
    """
    if not text:
        return ""
    lowered = text.lower().replace("ñ", _ENYE_PLACEHOLDER)
    decomposed = unicodedata.normalize("NFD", lowered)
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    restored = without_accents.replace(_ENYE_PLACEHOLDER, "ñ")
    cleaned = _NOISE_PUNCT_RE.sub(" ", restored)
    return _SPACES_RE.sub(" ", cleaned).strip()


def _clean_display_text(text: str) -> str:
    """Limpia puntuación externa y espacios preservando tildes, ñ, guiones y apóstrofos."""
    if not text:
        return ""
    collapsed = _SPACES_RE.sub(" ", text.strip().lower())
    return _EDGE_PUNCT_RE.sub("", collapsed).strip()


def parse_spanish_number(phrase: str) -> int | None:
    """
    Convierte un número en dígitos o palabras en español (rango 0–100) a entero.
    Acepta sufijo opcional '%' o 'por ciento'. Devuelve None si no es numérico.
    """
    norm = normalize_spanish_text(phrase.replace("%", " "))
    if not norm:
        return None
    norm = re.sub(r"\s+por\s+ciento$", "", norm).strip()
    if not norm:
        return None

    if re.fullmatch(r"\d+", norm):
        return int(norm)

    if norm in _UNITS:
        return _UNITS[norm]
    if norm in _TEENS:
        return _TEENS[norm]
    if norm in _TWENTIES:
        return _TWENTIES[norm]
    if norm in _TENS:
        return _TENS[norm]
    if norm in ("cien", "ciento"):
        return 100

    tokens = norm.split()
    if len(tokens) == 3 and tokens[1] == "y":
        first, _, last = tokens
        if first == "diez" and last in _UNITS and 6 <= _UNITS[last] <= 9:
            return 10 + _UNITS[last]
        if first == "veinte" and last in _UNITS and 1 <= _UNITS[last] <= 9:
            return 20 + _UNITS[last]
        if first in _TENS and last in _UNITS and 1 <= _UNITS[last] <= 9:
            return _TENS[first] + _UNITS[last]

    return None


class IntentProcessor:
    """
    Procesa texto transcrito en español/inglés básico para detectar intenciones y entidades.
    """

    def __init__(self) -> None:
        # Los patrones de control se evalúan sobre texto normalizado (sin tildes, ñ preservada)
        # y ANTES de play_song para evitar falsos play_song en comandos como "pon el volumen a 50".
        self._control_intents: list[tuple[str, list[re.Pattern[str]]]] = [
            (
                "volume",
                [
                    re.compile(
                        r"^(?:(?:sube|baja|ajusta|cambia|pon|poner|fija|establece)\s+(?:el\s+)?)?"
                        r"volumen(?:\s+(?:a|al|en))?(?:\s+(.+))?$"
                    ),
                ],
            ),
            (
                "pause",
                [
                    re.compile(r"^(?:pausa|pausar|pause|para|parar)(?:\s+(?:la\s+)?(?:cancion|musica|pista|reproduccion))?$"),
                    re.compile(r"^(?:haz|haga)\s+una\s+pausa$"),
                ],
            ),
            (
                "resume",
                [
                    re.compile(
                        r"^(?:continua|continuar|reanuda|reanudar|sigue|seguir|resume|resumir|continue)"
                        r"(?:\s+(?:con\s+)?(?:la\s+)?(?:cancion|musica|pista|reproduccion))?$"
                    ),
                    re.compile(r"^(?:vuelve|volver)\s+a\s+(?:reproducir|poner|tocar)(?:\s+(?:la\s+)?(?:cancion|musica|pista))?$"),
                ],
            ),
            (
                "skip",
                [
                    re.compile(
                        r"^(?:salta|saltar|skip|next|siguiente)"
                        r"(?:\s+(?:a\s+)?(?:esta|la|de)?\s*(?:siguiente\s+)?(?:cancion|musica|pista))?$"
                    ),
                    re.compile(
                        r"^(?:cambia|cambiar|pasa|pasar)\s+"
                        r"(?:a\s+la\s+siguiente(?:\s+(?:cancion|pista))?|(?:de|esta|la)\s+(?:cancion|musica|pista))$"
                    ),
                ],
            ),
            (
                "stop",
                [
                    re.compile(
                        r"^(?:deten|detener|termina|terminar|finaliza|finalizar|stop|apaga|apagar)"
                        r"(?:\s+(?:la\s+)?(?:reproduccion|musica|cancion|todo))?$"
                    ),
                    re.compile(r"^(?:para|parar)\s+(?:todo|la\s+reproduccion)$"),
                ],
            ),
            (
                "queue",
                [
                    re.compile(
                        r"^(?:(?:muestra|mostrar|ver|lista|listar|ensena|ensenar|dime)\s+(?:la\s+)?)?"
                        r"(?:cola|queue|lista)(?:\s+de\s+reproduccion)?$"
                    ),
                    re.compile(r"^(?:que|cuales)(?:\s+canciones)?\s+(?:hay|estan)(?:\s+en\s+la\s+cola)?$"),
                ],
            ),
            (
                "help",
                [
                    re.compile(r"^(?:ayuda|ayudar|help|comandos|instrucciones)(?:\s+del\s+bot)?$"),
                    re.compile(r"^como\s+(?:funciona|usar|utilizar)(?:\s+el\s+bot)?$"),
                ],
            ),
        ]

        # Patrones de play_song evaluados sobre texto en minúsculas con tildes y ñ preservadas
        # para conservar intactos títulos musicales y nombres de artistas.
        self._play_song_patterns: list[re.Pattern[str]] = [
            re.compile(
                r"^(?:reproduce|reproducir|play|pon|poner|ponme|reprod[uú]ceme|toca|tocar)"
                r"(?:\s+la\s+canci[oó]n)?(?:\s+de)?\s+(.+)$",
                re.IGNORECASE,
            ),
            re.compile(
                r"^(?:quiero|me\s+gustar[ií]a|podr[ií]as?|puedes)\s+"
                r"(?:escuchar|o[ií]r|poner|reproducir)(?:\s+la\s+canci[oó]n)?(?:\s+de)?\s+(.+)$",
                re.IGNORECASE,
            ),
        ]

        # Guarda contra negaciones explícitas al inicio (sobre texto normalizado sin tildes).
        # No bloquea títulos negados que aparecen después de un verbo de reproducción explícito.
        self._negation_guard = re.compile(
            r"^(?:no|nunca|jamas|tampoco|mejor\s+no)\b"
            r"(?:(?:\s+\w+){0,3}\s+"
            r"(?:reproduc\w*|pong\w*|pon|play|escuch\w*|toc\w*|paus\w*|salt\w*|skip|"
            r"cambi\w*|termin\w*|deten\w*|par\w*|sub\w*|baj\w*|ajust\w*|reanud\w*|"
            r"continu\w*|sig\w*|apag\w*|nada|ningun\w*)\b|\s*$)"
        )

    @staticmethod
    def _strip_courtesy(text: str) -> str:
        without_prefix = _COURTESY_PREFIX_RE.sub("", text).strip()
        candidate = without_prefix if without_prefix else text
        return _EDGE_PUNCT_RE.sub("", candidate).strip()

    async def process_text(self, text: str) -> dict:
        """
        Procesa el texto para detectar intenciones y entidades.

        Returns:
            dict: {"intent": str, "entities": list[dict]}
        """
        try:
            if not isinstance(text, str):
                return {"intent": "unknown", "entities": []}

            display_text = _clean_display_text(text)
            if not display_text:
                return {"intent": "unknown", "entities": []}

            display_cmd = self._strip_courtesy(display_text)
            norm_cmd = normalize_spanish_text(display_cmd)
            if not norm_cmd:
                return {"intent": "unknown", "entities": []}

            if self._negation_guard.search(norm_cmd):
                logger.debug("Frase negada ignorada por guarda inicial (len=%d)", len(norm_cmd))
                return {"intent": "unknown", "entities": []}

            # Retirar sufijo opcional "por favor" solo para evaluar comandos de control
            norm_control = _COURTESY_SUFFIX_RE.sub("", norm_cmd).strip()
            for intent_name, patterns in self._control_intents:
                for pattern in patterns:
                    match = pattern.match(norm_control)
                    if not match:
                        continue

                    if intent_name == "volume":
                        raw_level = match.group(1)
                        if raw_level is None:
                            return {"intent": "volume", "entities": []}
                        parsed_level = parse_spanish_number(raw_level)
                        if parsed_level is None:
                            # Si el complemento no es numérico, evitar disparar volumen erróneamente
                            continue
                        return {
                            "intent": "volume",
                            "entities": [{"type": "volume_level", "value": parsed_level}],
                        }

                    logger.debug("Intención detectada: %s", intent_name)
                    return {"intent": intent_name, "entities": []}

            # Evaluar play_song preservando tildes, ñ y puntuación interna del título/artista
            for pattern in self._play_song_patterns:
                match = pattern.match(display_cmd)
                if not match:
                    continue
                song_raw = _EDGE_PUNCT_RE.sub("", match.group(1)).strip()
                song_norm = normalize_spanish_text(song_raw)
                if song_norm in _EMPTY_OR_NEGATIVE_TARGETS:
                    return {"intent": "unknown", "entities": []}
                return {
                    "intent": "play_song",
                    "entities": [{"type": "song", "value": song_raw}],
                }

            return {"intent": "unknown", "entities": []}

        except Exception as e:
            logger.error("Error procesando texto para detección de intenciones (%s).", type(e).__name__)
            return {"intent": "error", "entities": []}
