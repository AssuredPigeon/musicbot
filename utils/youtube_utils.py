# Funciones para interactuar con YouTube
import asyncio
import re
import logging
import yt_dlp
import config

logger = logging.getLogger('musicbot.youtube')


class _SilentYDLLogger:
    """Suprime salida cruda de yt-dlp (URLs, queries y errores externos en stdout/stderr)."""

    def debug(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


SILENT_YDL_LOGGER = _SilentYDLLogger()


def build_safe_ydl_options(base_options: dict | None = None) -> dict:
    """Devuelve copia de opciones yt-dlp con quiet/no_warnings/noprogress y logger silencioso."""
    opts = dict(base_options) if base_options else {}
    opts["quiet"] = True
    opts["no_warnings"] = True
    opts["noprogress"] = True
    opts["logger"] = SILENT_YDL_LOGGER
    return opts

def _is_cancelled(should_cancel) -> bool:
    if should_cancel is None:
        return False
    is_set_fn = getattr(should_cancel, "is_set", None)
    if callable(is_set_fn):
        return bool(is_set_fn())
    if callable(should_cancel):
        return bool(should_cancel())
    return bool(should_cancel)


async def search_youtube(query, max_results=1, *, should_cancel=None):
    """
    Busca una canción en YouTube.

    Args:
        query: Consulta de búsqueda
        max_results: Número máximo de resultados
        should_cancel: Señal opcional thread-safe (callable o Event con is_set())
            revalidada antes de encolar y dentro del worker antes de yt-dlp.

    Returns:
        Diccionario con información de la canción o None si hay error/cancelación
    """
    try:
        if _is_cancelled(should_cancel):
            return None

        # Opciones para YoutubeDL
        ydl_opts = build_safe_ydl_options({
            'format': 'bestaudio',
            'default_search': 'ytsearch', 
            'extract_flat': True,
            'max_downloads': max_results,
            'skip_download': True,
            'cookiefile': config.COOKIES_PATH
        })

        # Worker síncrono con revalidación thread-safe antes de instanciar/ejecutar yt-dlp (R2.3)
        def _search_sync():
            if _is_cancelled(should_cancel):
                return None
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                if _is_cancelled(should_cancel):
                    return None
                result = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)
                if not result or 'entries' not in result:
                    return None
                return result['entries'][:max_results]

        # Ejecutar búsqueda con timeout
        try:
            search_results = await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(None, _search_sync),
                timeout=config.SEARCH_TIMEOUT
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Timeout en búsqueda de YouTube (code=youtube_search_timeout, query_len=%d).",
                len(query or ""),
            )
            return None

        if _is_cancelled(should_cancel) or not search_results:
            return None
            
        # Procesar el primer resultado
        first_result = search_results[0]
        
        # Si no tenemos suficiente información, obtener detalles completos
        if 'id' not in first_result or 'title' not in first_result:
            return None
            
        # Extraer información básica
        video_id = first_result['id']
        title = first_result['title']
        
        # Intentar extraer el artista del título (patrón común: "Título - Artista")
        artist = None
        title_parts = title.split(' - ')
        if len(title_parts) > 1:
            artist = title_parts[1].strip()
            title = title_parts[0].strip()
        
        # Construir URL
        url = f"https://www.youtube.com/watch?v={video_id}"
        
        return {
            'url': url,
            'id': video_id,
            'title': title,
            'artist': artist
        }
        
    except Exception as e:
        logger.error(
            "Error buscando en YouTube (code=youtube_search_error, query_len=%d, exc=%s).",
            len(query or ""),
            type(e).__name__,
        )
        return None

async def extract_youtube_info(url, *, should_cancel=None):
    """
    Extrae información detallada de un video de YouTube.

    Args:
        url: URL del video
        should_cancel: Señal opcional thread-safe (callable o Event con is_set()).

    Returns:
        Diccionario con información o None si hay error/cancelación
    """
    try:
        if _is_cancelled(should_cancel):
            return None

        ydl_opts = build_safe_ydl_options({
            'format': 'bestaudio',
            'skip_download': True,
            'cookiefile': config.COOKIES_PATH
        })

        def _extract_sync():
            if _is_cancelled(should_cancel):
                return None
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                if _is_cancelled(should_cancel):
                    return None
                return ydl.extract_info(url, download=False)

        info = await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(None, _extract_sync),
            timeout=config.SEARCH_TIMEOUT
        )

        if _is_cancelled(should_cancel) or not info:
            return None
            
        # Extraer datos relevantes
        result = {
            'id': info.get('id'),
            'title': info.get('title'),
            'url': info.get('webpage_url', url),
            'duration': info.get('duration'),
            'thumbnail': info.get('thumbnail'),
        }
        
        # Intentar extraer el artista
        artist = None
        if 'artist' in info:
            artist = info['artist']
        elif 'uploader' in info:
            artist = info['uploader']
        elif 'title' in info:
            # Intentar extraer del título
            title_parts = info['title'].split(' - ')
            if len(title_parts) > 1:
                artist = title_parts[1].strip()
                result['title'] = title_parts[0].strip()
        
        result['artist'] = artist
        return result
        
    except asyncio.TimeoutError:
        logger.warning(
            "Timeout extrayendo información de YouTube (code=youtube_extract_timeout, url_len=%d).",
            len(url or ""),
        )
        return None
    except Exception as e:
        logger.error(
            "Error extrayendo información de YouTube (code=youtube_extract_error, url_len=%d, exc=%s).",
            len(url or ""),
            type(e).__name__,
        )
        return None