# Security & Privacy Controls — Sewy (`0.2.0-beta.2` Candidate)

Sewy handles live microphone audio, speech transcripts, internal HTTP requests, and user preferences. The `0.2.0-beta.2` candidate enforces defensive privacy-by-default controls across DAVE decryption, audio capture, STT processing, logging, SQLite persistence, and the internal HTTP endpoint.

---

## 1. DAVE Fail-Closed Reception (`utils/dave_guard.py`)
- When optional `discord-ext-voice-recv` PR #65 is installed, `utils/dave_guard.py` enforces fail-closed packet decryption: packets rejected by DAVE (`UnencryptedWhenPassthroughDisabled` or decryption errors) are dropped and never forwarded to Opus.
- Capture readiness checks verify active DAVE protocol negotiation (`proto >= 1`, `ready`, `can_encrypt`) before authorizing inbound voice capture.

## 2. Authorized, Bounded & Consent-Scoped Audio Capture
- **`DiscordAudioSink`** (`modules/voice_receiver.py`) only buffers PCM packets for explicitly authorized `user_id`s. An empty `allowed_users` set captures **no one**.
- **`TranslatorAudioSink`** (`translator/audio_sink.py`) tracks `active_users` (never widened to `None`), propagates per-user monotonic `consent_gen` end-to-end through `_tts_player_loop()`, and enforces aggregate per-user byte budgets covering active, pending, queued, and in-flight `ndarray.nbytes`.
- Voice command capture processes audio in RAM without writing temporary WAV files during **local STT** (`WHISPER_USE_API=false`). Explicit `WHISPER_USE_API=true` writes a temporary WAV file that is removed in a `finally` block.

## 3. Best-Effort `0x00` Wiping & Thread-Safe Buffer Ownership
- `zero_bytearray()` and `zero_numpy_array()` overwrite application-owned mutable audio buffers with `0x00` on revoke, cancel, error, drain, and completion paths.
- `run_dsp_with_buffer_ownership()` (`utils/audio_utils.py`) transfers exclusive ownership of mutable PCM `bytearray` inputs to the DSP worker thread (keeping in-flight accounting active during cancellation without cancelling the `run_in_executor` wrapper prematurely), wiping both the input buffer and any late `np.ndarray` output only after the worker exits.
- `STTQueueManager.transcribe()` isolates a private copy of submitted `numpy.ndarray` inputs by default (or takes explicit exclusive ownership via `take_buffer_ownership=True`). Once dispatched to the native worker thread, **only** the worker's `finally` block wipes the buffer after native inference returns, eliminating use-after-wipe races on `CancelledError` or `asyncio.run()` shutdown.
- **Limitation:** Immutable `bytes` returned by external libraries, internal temporary arrays inside DSP/inference libraries, and allocator arenas cannot be guaranteed cryptographically erased in CPython.

## 4. Revocation During Load, Offline Mode & External API Policy
- Lazy `backend.load()` runs separately from inference with a revocation barrier on the event loop plus a thread-safe `cancel_event` check in both backends, preventing revoked audio from starting inference after model loading finishes.
- **No automatic external API fallback:** When `WHISPER_USE_API=false`, local STT failures never route audio to OpenAI's API.
- **Offline mode (`STT_LOCAL_FILES_ONLY=true`):** Enforced fail-closed in both `faster_whisper` and `openai_whisper` (`STTOfflineModelMissingError` raised before calling `whisper.load_model()` if local model files are missing).

## 5. Log Hygiene & End-to-End Exception Sanitization
- Literal speech transcripts and raw audio samples are excluded from operational logs.
- STT errors are sanitized through `STTErrorCode` and `sanitize_stt_error()`, returning controlled `<code_name>:<ExceptionClass>` identifiers instead of arbitrary third-party exception messages.
- Consumer paths (`modules/voice_processor.py`, `modules/intent_processor.py`, `modules/voice_commands.py`, `modules/transcription_server.py`, `modules/music_player.py`, `modules/bot_client.py`, `utils/youtube_utils.py`, `utils/spotify_utils.py`, `translator/stt.py`, `translator/translate.py`, `translator/tts.py`, `translator/manager.py`, `utils/stt_backends.py`, `utils/stt_queue.py`) log controlled error codes and exception class names only on STT, translation, TTS, delivery, intent, voice-command, music search/provider, playback/callback/notification, HTTP, OpenAI client initialization, and PyTorch thread-configuration failures; suppress raw `yt-dlp` logger/stdout/stderr output via `build_safe_ydl_options()`; suppress channel error notifications for obsolete playback callbacks while still releasing tokens/resources; and never echo raw spoken search queries or upstream provider exception messages in user-facing responses (`P0.16`).
- Translator text deliveries are strictly scoped to each `(user_id, consent_gen)` destination channel with guild and permission checks before sending; active TTS clips are tracked by `(user_id, consent_gen, playback_token, voice_client)` and stopped individually on revocation.
- Physical voice-channel membership is revalidated before dispatching voice commands and inside `TranslatorSession._is_current()`, with `on_voice_state_update` revoking departing or moved users immediately.

## 6. Opt-In, Atomic Translation History (`translator/database.py`)
- Translation history storage is **disabled by default** (`save_history = 0`).
- `/translate history_optin enabled:True|False` enables storage or atomically disables & purges existing history for that user.
- In-flight translation writes re-check consent atomically inside SQLite at write time.
- `init_db()` and `save_user_settings()` use `isolation_level=None` with explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` transactions, `PRAGMA user_version = 1`, Policy B purge on ambiguous unversioned schemas, future schema rejection, and strict `0`/`1`/`bool` flag validation.

## 7. Internal HTTP Endpoint (`modules/transcription_server.py`)
- Loopback-only (`127.0.0.1:5050`), fail-closed `TRANSCRIPTION_API_TOKEN` auth (HTTP `503` when empty; constant-time comparison via `hmac.compare_digest` on `X-Transcription-Token`), `16 KB` cap, `300`-char text limit, `ALLOWED_HTTP_INTENTS` allow-list, and bounded `request_id` idempotency ledger with post-timeout cancellation gate.

## 8. Secrets & Operational Hygiene
- `.env`, `cookies.txt`, SQLite databases, and model caches are excluded via `.gitignore`.
- CI runs with `permissions: contents: read` and requires zero Discord tokens, API keys, or cloud credentials.
