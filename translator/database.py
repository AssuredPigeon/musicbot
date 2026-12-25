# translator/database.py
#
# Base de datos SQLite para el modulo de traduccion.
# Completamente separada de la DB principal del music bot.
#
# Tablas:
#   translator_settings  -> idioma preferido por usuario
#   translator_glossary  -> glosario personal (correcciones aprendidas)
#   translator_history   -> historial de traducciones (para contexto ML)

import aiosqlite
import logging
import os
from datetime import datetime

logger = logging.getLogger("musicbot.translator.db")

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "translator.db")

# ──────────────────────────────────────────────────────────────
# Inicialización
# ──────────────────────────────────────────────────────────────

CREATE_SETTINGS = """
CREATE TABLE IF NOT EXISTS translator_settings (
    user_id       INTEGER PRIMARY KEY,
    target_lang   TEXT    NOT NULL DEFAULT 'es',
    source_lang   TEXT    NOT NULL DEFAULT 'auto',
    voice_name    TEXT,
    active        INTEGER NOT NULL DEFAULT 0,
    save_history  INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT,
    updated_at    TEXT
)
"""

CREATE_GLOSSARY = """
CREATE TABLE IF NOT EXISTS translator_glossary (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL,
    original      TEXT    NOT NULL,
    translation   TEXT    NOT NULL,
    src_lang      TEXT    NOT NULL DEFAULT 'auto',
    tgt_lang      TEXT    NOT NULL,
    usage_count   INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT
)
"""

CREATE_HISTORY = """
CREATE TABLE IF NOT EXISTS translator_history (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL,
    guild_id       INTEGER NOT NULL,
    original       TEXT    NOT NULL,
    detected_lang  TEXT,
    translated     TEXT,
    target_lang    TEXT,
    corrected      INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT
)
"""

SCHEMA_VERSION = 1


def _normalize_strict_flag(field_name: str, raw_val) -> int:
    """Acepta únicamente bool o enteros exactos 0/1 (excluye subclases como IntEnum)."""
    if type(raw_val) is bool:
        return int(raw_val)
    if type(raw_val) is int and raw_val in (0, 1):
        return raw_val
    raise ValueError(
        f"Valor inválido para '{field_name}': se esperaba bool o entero exacto 0/1, "
        f"se recibió {type(raw_val).__name__}."
    )


async def init_db():
    """
    Crea las tablas y ejecuta migraciones de privacidad de forma atómica e idempotente.

    Semántica de cancelación con aiosqlite (cola FIFO en hilo worker):
    - Si la corrutina se cancela antes de encolar COMMIT, el ROLLBACK en except BaseException
      y/o el cierre de conexión se encolan detrás y abortan la transacción completa.
    - Si se cancela después de encolar COMMIT, SQLite puede completar el COMMIT atómico en el
      hilo worker sin dejar estado parcial (todo o nada).
    """
    async with aiosqlite.connect(DB_PATH, timeout=10.0, isolation_level=None) as db:
        await db.execute("BEGIN IMMEDIATE")
        try:
            async with db.execute("PRAGMA user_version") as cur_ver:
                ver_row = await cur_ver.fetchone()
                current_version = int(ver_row[0]) if ver_row else 0

            if current_version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Versión de esquema no soportada en translator.db: "
                    f"encontrada v{current_version}, máxima soportada v{SCHEMA_VERSION}."
                )

            await db.execute(CREATE_SETTINGS)
            await db.execute(CREATE_GLOSSARY)
            await db.execute(CREATE_HISTORY)

            async with db.execute("PRAGMA table_info(translator_settings)") as cursor:
                cols = {row[1] for row in await cursor.fetchall()}

            if "save_history" not in cols:
                await db.execute(
                    "ALTER TABLE translator_settings "
                    "ADD COLUMN save_history INTEGER NOT NULL DEFAULT 0"
                )
                # Purga atómica de todo historial pre-consentimiento dentro de la misma transacción
                await db.execute("DELETE FROM translator_history")
                await db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif current_version < SCHEMA_VERSION:
                # Política B: en BD con save_history ya presente pero sin user_version (migración
                # parcial previa o procedencia ambigua), purga el historial ambiguo una sola vez,
                # reinicia save_history=0 para exigir re-consentimiento y preserva el resto de ajustes.
                await db.execute("DELETE FROM translator_history")
                await db.execute("UPDATE translator_settings SET save_history = 0")
                await db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

            await db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                try:
                    await db.execute("ROLLBACK")
                except Exception as rb_exc:
                    logger.warning(
                        "Error ejecutando ROLLBACK en init_db (%s).",
                        type(rb_exc).__name__,
                    )
            raise
    logger.info("Translator DB inicializada.")


# ──────────────────────────────────────────────────────────────
# Settings de usuario
# ──────────────────────────────────────────────────────────────

_UPDATABLE_SETTING_COLS = ("target_lang", "source_lang", "voice_name", "active", "save_history")


async def get_user_settings(user_id: int) -> dict:
    async with aiosqlite.connect(DB_PATH, timeout=10.0) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM translator_settings WHERE user_id = ?", (user_id,)
        ) as cursor:
            row = await cursor.fetchone()
            if row:
                data = dict(row)
                data.setdefault("save_history", 0)
                return data
            # Defaults (save_history desactivado por defecto por privacidad)
            return {
                "user_id": user_id,
                "target_lang": "es",
                "source_lang": "auto",
                "voice_name": None,
                "active": 0,
                "save_history": 0,
            }


async def save_user_settings(user_id: int, **kwargs):
    """
    Actualiza únicamente las columnas proporcionadas dentro de una transacción atómica,
    sin lectura previa ni reconstrucción completa del registro.

    Nota de cancelación con aiosqlite: cancelar antes de encolar COMMIT revierte la
    transacción completa; cancelar después de encolar COMMIT puede confirmar la transacción
    atómica completa sin dejar cambios parciales.
    """
    now = datetime.utcnow().isoformat()
    set_clauses: list[str] = []
    params: list = []
    normalized_save_history: int | None = None

    for col in _UPDATABLE_SETTING_COLS:
        if col in kwargs:
            raw_val = kwargs[col]
            if col in ("save_history", "active"):
                val = _normalize_strict_flag(col, raw_val)
                if col == "save_history":
                    normalized_save_history = val
            else:
                val = raw_val
            set_clauses.append(f"{col} = ?")
            params.append(val)

    set_clauses.append("updated_at = ?")
    params.append(now)
    params.append(user_id)

    revoking_history = normalized_save_history == 0

    async with aiosqlite.connect(DB_PATH, timeout=10.0, isolation_level=None) as db:
        await db.execute("BEGIN IMMEDIATE")
        try:
            await db.execute(
                """
                INSERT OR IGNORE INTO translator_settings
                    (user_id, target_lang, source_lang, voice_name, active, save_history, created_at, updated_at)
                VALUES (?, 'es', 'auto', NULL, 0, 0, ?, ?)
                """,
                (user_id, now, now),
            )
            await db.execute(
                f"UPDATE translator_settings SET {', '.join(set_clauses)} WHERE user_id = ?",
                tuple(params),
            )
            if revoking_history:
                await db.execute(
                    "DELETE FROM translator_history WHERE user_id = ?",
                    (user_id,),
                )
            await db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                try:
                    await db.execute("ROLLBACK")
                except Exception as rb_exc:
                    logger.warning(
                        "Error ejecutando ROLLBACK en save_user_settings (%s).",
                        type(rb_exc).__name__,
                    )
            raise


# ──────────────────────────────────────────────────────────────
# Glosario personal
# ──────────────────────────────────────────────────────────────

async def add_glossary_entry(
    user_id: int, original: str, translation: str, tgt_lang: str, src_lang: str = "auto"
):
    now = datetime.utcnow().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        # Si ya existe, actualiza la traduccion
        await db.execute(
            """
            INSERT INTO translator_glossary (user_id, original, translation, src_lang, tgt_lang, usage_count, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT DO NOTHING
            """,
            (user_id, original.lower().strip(), translation, src_lang, tgt_lang, now),
        )
        # Si existia, actualiza solo la traduccion
        await db.execute(
            """
            UPDATE translator_glossary
            SET translation = ?, src_lang = ?
            WHERE user_id = ? AND LOWER(original) = ? AND tgt_lang = ?
            """,
            (translation, src_lang, user_id, original.lower().strip(), tgt_lang),
        )
        await db.commit()


async def get_glossary(user_id: int, tgt_lang: str) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM translator_glossary WHERE user_id = ? AND tgt_lang = ? ORDER BY usage_count DESC",
            (user_id, tgt_lang),
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]


async def increment_glossary_usage(user_id: int, original: str, tgt_lang: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            UPDATE translator_glossary
            SET usage_count = usage_count + 1
            WHERE user_id = ? AND LOWER(original) = ? AND tgt_lang = ?
            """,
            (user_id, original.lower().strip(), tgt_lang),
        )
        await db.commit()


async def remove_glossary_entry(user_id: int, original: str, tgt_lang: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "DELETE FROM translator_glossary WHERE user_id = ? AND LOWER(original) = ? AND tgt_lang = ?",
            (user_id, original.lower().strip(), tgt_lang),
        )
        await db.commit()


# ──────────────────────────────────────────────────────────────
# Historial de traducciones
# ──────────────────────────────────────────────────────────────

async def delete_translation_history(user_id: int) -> int:
    """Elimina todo el historial de traducciones almacenado para un usuario."""
    async with aiosqlite.connect(DB_PATH, timeout=10.0) as db:
        cursor = await db.execute(
            "DELETE FROM translator_history WHERE user_id = ?",
            (user_id,),
        )
        await db.commit()
        return int(cursor.rowcount or 0)


async def save_translation(
    user_id: int,
    guild_id: int,
    original: str,
    detected_lang: str,
    translated: str,
    target_lang: str,
) -> bool:
    """Persiste una traducción únicamente si el usuario mantiene save_history=1 en DB."""
    now = datetime.utcnow().isoformat()
    async with aiosqlite.connect(DB_PATH, timeout=10.0) as db:
        cursor = await db.execute(
            """
            INSERT INTO translator_history
                (user_id, guild_id, original, detected_lang, translated, target_lang, corrected, created_at)
            SELECT ?, ?, ?, ?, ?, ?, 0, ?
            WHERE EXISTS (
                SELECT 1 FROM translator_settings
                WHERE user_id = ? AND save_history = 1
            )
            """,
            (user_id, guild_id, original, detected_lang, translated, target_lang, now, user_id),
        )
        await db.commit()
        return bool(cursor.rowcount and cursor.rowcount > 0)


async def get_recent_phrases(user_id: int, limit: int = 5) -> list[str]:
    """Devuelve las ultimas frases del usuario únicamente si save_history=1 sigue activo."""
    async with aiosqlite.connect(DB_PATH, timeout=10.0) as db:
        async with db.execute(
            """
            SELECT h.original
            FROM translator_history h
            WHERE h.user_id = ?
              AND EXISTS (
                  SELECT 1 FROM translator_settings s
                  WHERE s.user_id = h.user_id AND s.save_history = 1
              )
            ORDER BY h.created_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()
            return [r[0] for r in rows]


async def get_translation_history(user_id: int, limit: int = 10) -> list[dict]:
    """Devuelve el historial únicamente si save_history=1 sigue activo en DB."""
    async with aiosqlite.connect(DB_PATH, timeout=10.0) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT h.original, h.detected_lang, h.translated, h.target_lang, h.created_at
            FROM translator_history h
            WHERE h.user_id = ?
              AND EXISTS (
                  SELECT 1 FROM translator_settings s
                  WHERE s.user_id = h.user_id AND s.save_history = 1
              )
            ORDER BY h.created_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]
