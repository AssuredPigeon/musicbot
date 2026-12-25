# Security & Privacy Controls — Sewy

Sewy handles live microphone audio, speech transcripts, internal HTTP requests, and user preferences. The Gate 0A Beta release enforces defensive defaults across audio capture, logging, SQLite persistence, and the internal HTTP endpoint.

---

## 1. Authorized & Bounded Audio Capture
- **`DiscordAudioSink`** (`modules/voice_receiver.py`) only buffers PCM packets for explicitly authorized `user_id`s. An empty `allowed_users` set captures **no one**.
- **`TranslatorAudioSink`** (`translator/audio_sink.py`) tracks `active_users`. When the last participant leaves, the set becomes empty (`set()`), never `None`, preventing accidental capture of non-participating channel members.
- Both sinks cap per-user PCM accumulation (`DEFAULT_MAX_BUFFER_BYTES`: ~16 s stereo 48 kHz in `DiscordAudioSink`, ~10 s in `TranslatorAudioSink`) to bound memory consumption and discard excess data safely.

## 2. Log Hygiene & Temporary Audio Cleanup
- Literal user speech transcripts are omitted from operational `INFO`/`DEBUG` logs and error messages.
- Voice command capture and TTS synthesis write to unique temporary WAV/MP3 files that are removed in `finally` blocks, including on task cancellation or write errors.

## 3. Opt-In, Atomic Translation History (`translator/database.py`)
- Translation history storage is **disabled by default** (`save_history = 0`).
- Users control storage explicitly via `/translate history_optin enabled:True|False`:
  - `False` disables persistence and atomically purges existing translation history for that user.
  - `/translate history` verifies `save_history` before querying stored entries.
  - In-flight translation writes re-check consent inside SQLite at write time, preventing a revocation during processing from being overwritten by a late write.
- **Atomic schema & migration safety:**
  - `init_db()` and `save_user_settings()` use `isolation_level=None` with explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` transactions to serialize concurrent writers and prevent partial DDL+DML state.
  - Schema versioning uses `PRAGMA user_version` (`SCHEMA_VERSION = 1`).
  - Legacy databases missing `save_history` atomically add the column with `DEFAULT 0` and purge pre-consent history.
  - **Policy B (unversioned partial/ambiguous schemas):** If `save_history` already exists while `user_version < 1`, existing history is purged once, `save_history` is reset to `0`, and `user_version` is set to `1` so users explicitly re-consent.
  - Databases with `user_version > SCHEMA_VERSION` raise `RuntimeError` without mutating data.
  - Rollback failures are logged using exception class names (`type(rb_exc).__name__`) without leaking sensitive payloads.
- **Strict flag validation:** `_normalize_strict_flag()` accepts only `bool` or exact `int` values `0`/`1`, rejecting subclasses such as `IntEnum` and malformed inputs.
- **Cancellation semantics:** Documented against `aiosqlite`'s FIFO worker thread (cancelling before `COMMIT` enqueues `ROLLBACK`; cancelling after `COMMIT` is enqueued preserves all-or-nothing atomicity).

## 4. Internal HTTP Endpoint (`modules/transcription_server.py`)
- **Loopback only:** Binds to `127.0.0.1:5050` (not intended for public internet exposure).
- **Fail-closed authentication:**
  - `.env.example` ships with `TRANSCRIPTION_API_TOKEN=` empty.
  - When unset, `/transcription` rejects requests with HTTP `503`.
  - When set, requests must provide the shared secret in `X-Transcription-Token`, compared in constant time via `hmac.compare_digest` (shared-token verification, not per-request HMAC signing; HTTP `401` on missing/mismatch).
- **Input validation & caps:**
  - `MAX_CONTENT_LENGTH = 16 KB` (HTTP `413` above limit).
  - Strict JSON type checking (`user_id` and `guild_id` positive non-bool ints; non-empty string `transcription` capped at `300` chars).
  - Parsed intents must belong to `ALLOWED_HTTP_INTENTS` (`play_song`, `pause`, `resume`, `skip`, `stop`, `volume`, `queue`, `help`).
- **Idempotency & post-timeout cancellation gate:**
  - Bounded `request_id` ledger (`LEDGER_TTL_S = 300.0`, `LEDGER_MAX_ENTRIES = 500`) prevents duplicate executions on retry.
  - Calls into `bot.loop` via `asyncio.run_coroutine_threadsafe(..., timeout=8.0)` with an atomic cancellation event gate so timed-out requests abort before invoking `VoiceCommandHandler` if execution has not yet begun.

## 5. Secrets & Operational Hygiene
- `.env`, `cookies.txt`, SQLite database files, and model caches are excluded via `.gitignore`.
- CI runs with `permissions: contents: read` and requires zero Discord tokens, API keys, or cloud credentials.
