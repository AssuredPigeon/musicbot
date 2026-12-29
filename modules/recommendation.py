# Sistema de recomendación
import logging
import random
from collections import Counter
from utils.error_handler import log_exception
from utils.youtube_utils import search_youtube

logger = logging.getLogger('musicbot.recommendation')

class RecommendationSystem:
    def __init__(self):
        # Podría expandirse para usar un modelo de recomendación más sofisticado
        pass
        
    async def get_user_recommendations(
        self,
        user_id,
        history,
        num_recommendations=3,
        *,
        should_cancel=None,
        max_general_attempts=None,
    ):
        """
        Genera recomendaciones basadas en el historial del usuario.

        Args:
            user_id: ID del usuario
            history: Lista de canciones escuchadas por el usuario
            num_recommendations: Número de recomendaciones a generar
            should_cancel: Callback opcional sin argumentos; si retorna True se aborta de inmediato
            max_general_attempts: Límite explícito de intentos en el fallback general

        Returns:
            Lista de canciones recomendadas
        """
        def _cancelled() -> bool:
            return callable(should_cancel) and bool(should_cancel())

        try:
            if not history or num_recommendations <= 0 or _cancelled():
                return []

            recommendations = []
            listened_song_ids = {
                song["song_id"]
                for song in history
                if isinstance(song, dict) and "song_id" in song
            }
            seen_ids = set(listened_song_ids)

            # Estrategia 1: Basada en artistas más escuchados
            artist_counter = Counter(
                song["artist"] for song in history if isinstance(song, dict) and song.get("artist")
            )
            top_artists = [artist for artist, _ in artist_counter.most_common(3)]

            for artist in top_artists:
                if len(recommendations) >= num_recommendations:
                    break
                if _cancelled():
                    return []

                try:
                    search_result = await search_youtube(
                        f"best songs {artist}", should_cancel=should_cancel
                    )
                    if _cancelled():
                        return []

                    if search_result and search_result.get("id") not in seen_ids:
                        song_id = search_result["id"]
                        seen_ids.add(song_id)
                        recommendations.append({
                            "title": search_result["title"],
                            "artist": search_result.get("artist") or artist,
                            "url": search_result["url"],
                            "id": song_id,
                        })
                except Exception as e:
                    logger.warning(
                        "Error buscando recomendación por artista (code=recommendation_artist_search_error, exc=%s).",
                        type(e).__name__,
                    )

            # Estrategia 2: Fallback general acotado (evita bucle infinito ante None/duplicados/errores)
            if len(recommendations) < num_recommendations and not _cancelled():
                popular_genres = ["pop hits", "rock classics", "trending songs", "viral hits"]
                attempts_limit = (
                    max(0, int(max_general_attempts))
                    if max_general_attempts is not None
                    else max(len(popular_genres) * 2, int(num_recommendations) * 3)
                )

                for _attempt in range(attempts_limit):
                    if len(recommendations) >= num_recommendations:
                        break
                    if _cancelled():
                        return []
                    try:
                        query = random.choice(popular_genres)
                        search_result = await search_youtube(query, should_cancel=should_cancel)
                        if _cancelled():
                            return []

                        if search_result and search_result.get("id") not in seen_ids:
                            song_id = search_result["id"]
                            seen_ids.add(song_id)
                            recommendations.append({
                                "title": search_result["title"],
                                "artist": search_result.get("artist") or "Artista Desconocido",
                                "url": search_result["url"],
                                "id": song_id,
                            })
                    except Exception as e:
                        logger.warning(
                            "Error en recomendación general (code=recommendation_general_search_error, exc=%s).",
                            type(e).__name__,
                        )

            if _cancelled():
                return []
            return recommendations

        except Exception as e:
            logger.error(
                "Error generando recomendaciones (code=recommendation_error, user=%s, exc=%s).",
                user_id,
                type(e).__name__,
            )
            return []