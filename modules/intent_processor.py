# Procesador público de intenciones para comandos de voz en español
#
# Intenciones soportadas (coinciden con VoiceCommandHandler y ALLOWED_HTTP_INTENTS):
#   play_song, pause, resume, skip, stop, volume, queue, help, unknown
#
# Alcance público conservador:
#   - Normalización Unicode NFC-first preservando estrictamente la letra 'ñ'.
#   - Rango estricto de volumen 0–100 (sin fallthrough hacia play_song ante errores).
#   - Protección ante negaciones iniciales y cancelaciones finales explícitas.
#   - Preservación de títulos musicales, artistas, apóstrofos, guiones, paréntesis, tildes y ñ.
#   - Frases coloquiales ambiguas con "pon" libre (p. ej. "pon atención", "pon la mesa")
#     quedan documentadas como limitación conocida de un parser basado en reglas.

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
    "la cancion",
    "cancion",
    "esta cancion",
    "la musica",
    "musica",
    "la pista",
    "pista",
    "de",
    "la",
    "el",
    "un",
    "una",
    "la cancion de",
    "musica de",
}

# Solo recorta delimitadores de oración al borde; preserva comillas, (), [], guiones y apóstrofos.
_OUTER_SENTENCE_PUNCT_RE = re.compile(r"^[\s¡!¿?.,;:]+|[\s¡!¿?.,;:]+$")
_EDGE_PUNCT_RE = re.compile(r'^[\s¡!¿?.,;:"«»]+|[\s¡!¿?.,;:"«»]+$')
_NOISE_PUNCT_RE = re.compile(r'[¡!¿?.,;:"«»()\[\]{}]')
_SPACES_RE = re.compile(r"\s+")
_DECIMAL_NUMBER_RE = re.compile(r"[.,]\d|\d[.,]")
_COURTESY_PREFIX_RE = re.compile(
    r"^(?:(?:oye|hey|hola|sewy|por\s+favor|disculpa|perd[oó]n)(?:[,:\s]+|$))+",
    re.IGNORECASE,
)
_COURTESY_SUFFIX_RE = re.compile(r"(?:[,\s]+por\s+favor)+$", re.IGNORECASE)


def _strip_accents_preserve_enye(text: str) -> str:
    """Normaliza a NFC primero para preservar ñ/Ñ precompuestas y descompuestas (NFD)."""
    if not text:
        return ""
    nfc_lower = unicodedata.normalize("NFC", text).lower()
    protected = nfc_lower.replace("ñ", _ENYE_PLACEHOLDER)
    decomposed = unicodedata.normalize("NFD", protected)
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return without_accents.replace(_ENYE_PLACEHOLDER, "ñ")


def normalize_spanish_text(text: str) -> str:
    """
    Normaliza texto en español para comparación de comandos:
      - Normaliza a NFC y convierte a minúsculas.
      - Elimina tildes/diacríticos preservando estrictamente 'ñ' (NFC y NFD).
      - Retira puntuación de ruido y colapsa espacios múltiples.
    """
    if not text:
        return ""
    restored = _strip_accents_preserve_enye(text)
    cleaned = _NOISE_PUNCT_RE.sub(" ", restored)
    return _SPACES_RE.sub(" ", cleaned).strip()


def _clean_display_text(text: str) -> str:
    """Normaliza a NFC, colapsa espacios y recorta delimitadores externos preservando comillas."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text)
    collapsed = _SPACES_RE.sub(" ", nfc.strip().lower())
    return _OUTER_SENTENCE_PUNCT_RE.sub("", collapsed).strip()


def parse_spanish_number(phrase: str) -> int | None:
    """
    Convierte un número en dígitos o palabras en español al rango cerrado [0, 100].
    Rechaza negativos (-5), decimales (12.5 / 12,5), valores > 100 y texto no numérico.
    """
    if not phrase:
        return None
    raw = unicodedata.normalize("NFC", phrase).strip()
    if not raw:
        return None
    if "-" in raw or raw.startswith((".", ",")) or _DECIMAL_NUMBER_RE.search(raw):
        return None

    norm = normalize_spanish_text(raw.replace("%", " "))
    if not norm:
        return None
    norm = re.sub(r"\s+por\s+ciento$", "", norm).strip()
    if not norm:
        return None

    if re.fullmatch(r"\d+", norm):
        value = int(norm)
        return value if 0 <= value <= 100 else None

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
        # Evaluado sobre texto sin tildes pero preservando '-', '.', ',', ':', ';' y '%' (P1.13)
        self._volume_pattern = re.compile(
            r"^(?:"
            r"(?:(?:quiero|me\s+gustaria|podrias?|puedes)\s+)?"
            r"(?:sube|subir|baja|bajar|ajusta|ajustar|cambia|cambiar|pon|poner|ponme|fija|fijar|establece|establecer)"
            r"(?:\s+el)?"
            r"\s+)?"
            r"volumen"
            r"(?:(?:\s*[:,;]?\s*(?:a|al|en)\s+|\s*[:;]\s*|,\s+|\s+|(?=[.,]))(.+))?$"
        )

        # Controles distintos de volume (evaluados sobre texto normalizado con ñ preservada)
        self._control_intents: list[tuple[str, list[re.Pattern[str]]]] = [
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
                    # Clásicas + formas enclíticas naturales (muéstrame, enséñame, dame) + lista de reproducción
                    re.compile(
                        r"^(?:(?:muestra|mostrar|muestrame|ver|lista|listar|enseña|enseñar|enseñame|"
                        r"ensena|ensenar|ensename|dime|dame)\s+(?:la\s+)?)?"
                        r"(?:cola|queue|lista(?:\s+de\s+reproduccion)?)$"
                    ),
                    # Exigir referencia explícita a cola/lista para evitar falsos queue en "¿Qué hay?" (P2.2)
                    re.compile(
                        r"^(?:que|cuales)(?:\s+(?:canciones|temas|pistas))?\s+(?:hay|estan)\s+en\s+(?:la\s+)?(?:cola|lista)$"
                    ),
                    # Consultas naturales ancladas a sustantivo musical explícito (canciones/temas/pistas).
                    # Expresiones ambiguas sin ancla ("qué tenemos para escuchar", "qué sigue") quedan excluidas.
                    re.compile(
                        r"^(?:que|cuales)\s+(?:canciones|temas|pistas)\s+"
                        r"(?:hay|estan|siguen|vienen|tenemos|quedan)"
                        r"(?:\s+(?:pendientes?|en\s+(?:la\s+)?(?:cola|lista)|para\s+escuchar|despues|luego|a\s+continuacion))?$"
                    ),
                    # Consulta explícita de solo lectura sobre la siguiente canción (-> queue, NUNCA skip).
                    re.compile(
                        r"^(?:cual\s+es\s+la\s+siguiente\s+(?:cancion|pista)|"
                        r"que\s+(?:cancion|pista)\s+(?:sigue|viene)(?:\s+despues)?)$"
                    ),
                ],
            ),
            (
                "help",
                [
                    # Singular y plural (comando/comandos), ayuda, ayúdame, instrucciones
                    re.compile(r"^(?:ayuda|ayudame|ayudar|help|comandos?|instrucciones)(?:\s+del\s+bot)?$"),
                    # Solicitud explícita de ayuda, comandos o instrucciones
                    re.compile(
                        r"^(?:necesito|quiero|dame|muestrame|muestra|dime|ver|"
                        r"enseñame|enseña|ensename|ensena)\s+(?:la\s+|los\s+|las\s+)?"
                        r"(?:ayuda|comandos?|instrucciones)(?:\s+del\s+bot)?$"
                    ),
                    # Preguntas naturales de capacidades / comandos del bot
                    re.compile(r"^que\s+comandos?\s+(?:tienes|hay|puedo\s+usar|existen)$"),
                    re.compile(r"^que\s+puedo\s+(?:decir|pedir)(?:\s+(?:aqui|por\s+voz))?$"),
                    re.compile(r"^que\s+puedo\s+hacer\s+(?:aqui|por\s+voz|con\s+el\s+bot)$"),
                    re.compile(r"^que\s+puedes\s+hacer(?:\s+(?:tu|el\s+bot))?$"),
                    re.compile(r"^como\s+(?:funciona|usar|utilizar|te\s+uso)(?:\s+(?:el\s+bot|esto))?$"),
                ],
            ),
        ]

        # Títulos explícitamente delimitados con "..." o «...» (P1.15).
        # Evaluado tras _negation_guard y antes de _trailing_cancel_guard / _volume_pattern / controles.
        self._quoted_play_song_pattern = re.compile(
            r"^(?:(?:reproduce|reproducir|play|pon|poner|ponme|reprod[uú]ceme)"
            r"(?:\s+la\s+canci[oó]n(?:\s+de)?)?|"
            r"(?:toca|tocar)\s+(?:la\s+canci[oó]n(?:\s+de)?|m[uú]sica(?:\s+de)?)|"
            r"(?:quiero|me\s+gustar[ií]a|podr[ií]as?|puedes)\s+"
            r"(?:escuchar|o[ií]r|poner|reproducir)(?:\s+la\s+canci[oó]n(?:\s+de)?)?)"
            r'\s+(?:"([^"]*)"|«([^»]*)»)$',
            re.IGNORECASE,
        )

        # Patrones de play_song sin comillas preservando tildes, ñ, (), ', '-' y "de" tras "la canción" (P1.15).
        # Para "toca/tocar" se exige marcador musical explícito para evitar "toca trabajar mañana" (P2.2).
        self._play_song_patterns: list[re.Pattern[str]] = [
            re.compile(
                r"^(?:reproduce|reproducir|play|pon|poner|ponme|reprod[uú]ceme)"
                r"(?:\s+la\s+canci[oó]n)?\s+(.+)$",
                re.IGNORECASE,
            ),
            re.compile(
                r"^(?:toca|tocar)\s+(?:la\s+canci[oó]n|m[uú]sica(?:\s+de)?)\s+(.+)$",
                re.IGNORECASE,
            ),
            re.compile(
                r"^(?:quiero|me\s+gustar[ií]a|podr[ií]as?|puedes)\s+"
                r"(?:escuchar|o[ií]r|poner|reproducir)(?:\s+la\s+canci[oó]n)?\s+(.+)$",
                re.IGNORECASE,
            ),
        ]

        # Guarda contra negaciones explícitas al inicio (sobre texto normalizado sin tildes).
        self._negation_guard = re.compile(
            r"^(?:no|nunca|jamas|tampoco|mejor\s+no)\b"
            r"(?:(?:\s+\w+){0,3}\s+"
            r"(?:reproduc\w*|reproduz\w*|pong\w*|pon|play|escuch\w*|toc\w*|paus\w*|salt\w*|skip|"
            r"cambi\w*|termin\w*|deten\w*|par\w*|sub\w*|baj\w*|ajust\w*|reanud\w*|"
            r"continu\w*|sig\w*|apag\w*|nada|ningun\w*|"
            r"enseñ\w*|ensen\w*|muestr\w*|mostr\w*|quier\w*|necesit\w*|digas?|dime|ayud\w*)\b|\s*$)"
        )

        # Guarda conservadora contra cancelaciones explícitas al final (P1.14).
        # No bloquea títulos con negación embebida ("no woman no cry", "no me dejes", "no me olvides").
        self._trailing_cancel_guard = re.compile(
            r"(?:^|\s)(?:mejor\s+no|olvidalo|dejalo(?:\s+asi)?|cancela(?:\s+eso)?|"
            r"(?:(?:y|pero)\s+)?no\s+(?:reproduc\w*|reproduz\w*|pong\w*|hagas|ejecut\w*|paus\w*|salt\w*|sub\w*|baj\w*)"
            r"(?:\s+\w+){0,2})$"
        )

    @staticmethod
    def _strip_courtesy_prefix(text: str) -> str:
        without_prefix = _COURTESY_PREFIX_RE.sub("", text).strip()
        candidate = without_prefix if without_prefix else text
        return _OUTER_SENTENCE_PUNCT_RE.sub("", candidate).strip()

    @staticmethod
    def _strip_courtesy_suffix(text: str) -> str:
        without_suffix = _COURTESY_SUFFIX_RE.sub("", text).strip()
        candidate = without_suffix if without_suffix else text
        return _OUTER_SENTENCE_PUNCT_RE.sub("", candidate).strip()

    def _evaluate_text_with_stage(self, text: str) -> tuple[dict, str]:
        """Evalúa intención/entidades devolviendo también la etapa exacta del parser."""
        try:
            if not isinstance(text, str):
                return {"intent": "unknown", "entities": []}, "empty_input"

            display_text = _clean_display_text(text)
            if not display_text:
                return {"intent": "unknown", "entities": []}, "empty_input"

            display_cmd = self._strip_courtesy_prefix(display_text)
            display_cmd = self._strip_courtesy_suffix(display_cmd)
            norm_cmd = normalize_spanish_text(display_cmd)
            if not norm_cmd:
                return {"intent": "unknown", "entities": []}, "empty_after_normalize"

            if self._negation_guard.search(norm_cmd):
                logger.debug("Frase negada ignorada por guarda (len=%d)", len(norm_cmd))
                return {"intent": "unknown", "entities": []}, "negation_guard"

            # 0. Títulos explícitamente delimitados con "..." o «...» tras guarda de negación (P1.15).
            quoted_match = self._quoted_play_song_pattern.match(display_cmd)
            if quoted_match:
                quoted_raw = quoted_match.group(1) if quoted_match.group(1) is not None else quoted_match.group(2)
                song_raw = quoted_raw.strip()
                if not song_raw or not normalize_spanish_text(song_raw):
                    return {"intent": "unknown", "entities": []}, "quoted_play_song_empty"
                return {
                    "intent": "play_song",
                    "entities": [{"type": "song", "value": song_raw}],
                }, "matched_quoted_play_song"

            if self._trailing_cancel_guard.search(norm_cmd):
                logger.debug("Frase cancelada ignorada por guarda (len=%d)", len(norm_cmd))
                return {"intent": "unknown", "entities": []}, "trailing_cancel_guard"

            # 1. Volumen: cualquier coincidencia estructural falla cerrado si el nivel es inválido (P1.13).
            vol_input = _SPACES_RE.sub(" ", _strip_accents_preserve_enye(display_cmd)).strip()
            vol_match = self._volume_pattern.match(vol_input)
            if vol_match:
                raw_level = vol_match.group(1)
                if raw_level is None:
                    return {"intent": "volume", "entities": []}, "volume_missing_level"
                parsed_level = parse_spanish_number(raw_level)
                if parsed_level is None:
                    return {"intent": "unknown", "entities": []}, "volume_invalid_level"
                return {
                    "intent": "volume",
                    "entities": [{"type": "volume_level", "value": parsed_level}],
                }, "matched_volume"

            # 2. Resto de comandos de control (pause, resume, skip, stop, queue, help)
            for intent_name, patterns in self._control_intents:
                for pattern in patterns:
                    if pattern.match(norm_cmd):
                        logger.debug("Intención detectada: %s", intent_name)
                        return {"intent": intent_name, "entities": []}, f"matched_{intent_name}"

            # 3. Reproducción musical preservando título/artista y negaciones embebidas (P1.15)
            for pattern in self._play_song_patterns:
                match = pattern.match(display_cmd)
                if not match:
                    continue
                song_raw = _EDGE_PUNCT_RE.sub("", match.group(1)).strip()
                song_norm = normalize_spanish_text(song_raw)
                if song_norm in _EMPTY_OR_NEGATIVE_TARGETS:
                    return {"intent": "unknown", "entities": []}, "play_song_empty_target"
                return {
                    "intent": "play_song",
                    "entities": [{"type": "song", "value": song_raw}],
                }, "matched_play_song"

            return {"intent": "unknown", "entities": []}, "no_pattern_match"

        except Exception as e:
            logger.error("Error procesando texto para detección de intenciones (%s).", type(e).__name__)
            return {"intent": "error", "entities": []}, "error"

    def classify_with_diagnostics(self, text: str) -> tuple[dict, str]:
        """Clasificación síncrona con etapa controlada del parser (sin texto literal)."""
        return self._evaluate_text_with_stage(text)

    async def process_text(self, text: str) -> dict:
        """
        Procesa el texto para detectar intenciones y entidades.

        Returns:
            dict: {"intent": str, "entities": list[dict]}
        """
        result, _stage = self._evaluate_text_with_stage(text)
        return result
