# Changelog

All notable public changes to **Sewy** (Discord Music Bot) are documented in this file.

## [0.2.0-beta.2] — Candidate (Blocks A–D, Unreleased)

> **Status: Development Candidate (NOT tagged, merged, or live-validated).** Consolidated review and live Discord + Oracle ARM64 validation are still pending.

### Added
- **DAVE voice stack & guard (Block A):** Upgraded `discord.py[voice]==2.7.1` with pinned `davey==0.1.7`, added optional `requirements-voice-recv.txt` (`discord-ext-voice-recv` PR #65), and added `utils/dave_guard.py` (fail-closed decryption guard and DAVE readiness check).
- **DSP & speech endpointing (Block B):** Added `scipy>=1.10.0`, antialiased `scipy.signal.resample_poly` (`48 kHz -> 16 kHz`) in `utils/audio_utils.py`, `utils/audio_segmentation.py` (`AudioSegmenter` with onset frames, pre-roll, trailing silence, and DTX gap handling), and bounded coalesced dispatch queues in `TranslatorAudioSink`.
- **Configurable local STT backends (Block C):** Added Discord-agnostic `utils/stt_backends.py` (`STTBackend`, `STTBackendConfig`, `OpenAIWhisperBackend`, optional `FasterWhisperBackend`), optional `requirements-faster-whisper.txt`, separated timing metrics (`model_load_s`, `queue_wait_s`, `inference_s`/`latency_s`, `total_s`), and `STT_*` configuration options in `config.py` / `.env.example`.
- **Expanded automated regression suite & CI:** Added `tests/test_block_a_dave_and_guild_isolation.py`, `tests/voice_recv_real_integration_tests.py`, `tests/test_block_b_audio_segmentation.py`, `tests/test_block_c_stt_backends.py`, `tests/faster_whisper_real_integration_tests.py`, `tests/test_block_d_intent_spanish.py`, `tests/test_cross_block_stabilization.py`, `tests/test_boot_and_extensions_regression.py`, `tests/test_p0_17_transport_isolation.py`, and `tests/test_p1_22_transcript_guard.py`. Expanded GitHub Actions to **6 jobs** across Python `3.10` and `3.11` (`272` base tests, `279` in real `voice_recv` PR #65, and `275` in optional `faster-whisper` jobs).
- **Layered transcript & music query guard (`P1.22`):** Added pure, Discord/STT/DB-agnostic `utils/transcript_guard.py` enforcing profile-scoped length, character density, single-token/short-cycle/n-gram repetition, lexical TTR, `zlib` ratio, optional joint per-segment Whisper metadata, strict `urlsplit()` music URL validation (`<= 512` chars, bare standalone URLs in written commands only, structural outer-delimiter vs. internal-credential parsing replacing the bare-credentials regex so 31/32 ASCII punctuation chars inside credentials are rejected while `/` remains the RFC 3986 path boundary, rejecting wrapped/embedded/malformed/protocol-relative/Discord Markdown/credentialed URLs and raw-authority or nested query/fragment URLs or credentials including percent-encoded variants across all paths while preserving legitimate URL query parameters and titles like `AC/DC`, `will.i.am`, and `Mr. Brightside`), and unified NFC evaluation consistency (without NFKC) across `STTQueueManager`, `translator/stt.py`, `modules/voice_processor.py`, `modules/voice_commands.py`, `modules/music_player.py`, `modules/bot_client.py` (`!play`/`/play`), and `modules/transcription_server.py` (HTTP `400` Layer 1/Layer 2 preserving `request_id` idempotency). Removed raw-transcription fallback on `play_song` without a valid song entity and rejected anomalous queries before `join_voice_channel()` or external calls, with zero literal text logged.

### Changed
- **Multi-guild & revocation safety (Block A):** Atomic session creation (`get_or_create_session()`), safe empty-session reconciliation, synchronous revocation on `/stop_listen` and `/translate leave`, and pre-`defer()` request tickets.
- **RAM-only local voice commands & consent isolation (Block B):** Local STT voice command audio stays in RAM with best-effort `0x00` wiping (explicit `WHISPER_USE_API=true` creates a temporary WAV deleted in `finally`); translator tracks per-user monotonic `consent_gen` end-to-end and enforces aggregate per-user byte budgets including in-flight `ndarray.nbytes`.
- **STT safety, privacy & lifecycle (Block C):**
  - Strictly forbids automatic fallback from local STT backends to the external OpenAI API.
  - Consumes `faster-whisper` lazy segment generators completely inside the worker thread.
  - Enforces post-`load()` cancellation barriers with event-loop affinity and thread-safe `cancel_event` propagation.
  - Tracks real native worker lifetime separately from `asyncio.Future` cancellation so `shutdown()` / `asyncio.run()` never wipe active buffers or unload models prematurely.
  - Handles idle/early worker cancellation, interrupted/concurrent `shutdown()`, and Python `3.10` compatibility (`asyncio.gather(lag_task, return_exceptions=True)`).
  - Scopes shutdown/finalization by lifecycle generation (`_lifecycle_gen`) so overlapping restarts never receive stale `ShutdownResult` values.
  - Sanitizes STT exceptions/logs end-to-end via `STTErrorCode` and `sanitize_stt_error()`.
  - Enforces `STT_LOCAL_FILES_ONLY=true` fail-closed in both `faster_whisper` and `openai_whisper` backends.
- **Spanish `IntentProcessor` improvements (Block D):** NFC-first Unicode normalization preserving `ñ`/`Ñ` across NFC and NFD, structural volume precedence covering courteous/verb variants and STT punctuation (`:`, `,`, `;`), spoken Spanish numbers (`0`–`100`) rejecting negatives and decimals (including leading `.99`, `,5`, `.75`) with fail-closed behavior and no fallthrough to `play_song` (plus defensive consumer checks in `VoiceCommandHandler` and `MusicPlayer._process_basic_voice_command()`), delimited title protection (`"..."` / `«...»`) evaluated after initial negation guards, rejection of incomplete structural targets (`"la canción"`, `"de"`, `"la música"`, etc.), preservation of leading `"De"` after `"la canción"` in unquoted play commands, parentheses/hyphens/apostrophes/accents/`ñ` and embedded negations, stricter `queue` / `toca` matching, removal of the permissive `TRIGGER_KEYWORDS` fallback, and sanitized error logging.
- **Cross-block stabilization (post-`review/voice-dave-beta.2`):**
  - Isolated translator text destinations per `(user_id, consent_gen)` with guild/permission revalidation pre-send (never falling back to a shared guild text channel).
  - Tracked active TTS playback by `(user_id, consent_gen, playback_token, voice_client)` so revoking a user stops only that user's active clip while preserving other users and music.
  - Extended sanitized exception logging (controlled codes + exception class names only) across `translator/translate.py`, `translator/tts.py`, `translator/manager.py`, `modules/voice_commands.py`, `modules/transcription_server.py`, `modules/music_player.py`, `modules/bot_client.py`, `utils/youtube_utils.py`, and `utils/spotify_utils.py`; suppressed raw `yt-dlp` logger/stdout/stderr output via `build_safe_ydl_options()`, sanitized playback/callback/notification errors (`_play_next`, `_on_song_finished_in_loop`, `_notify_error`), skipped notifications for obsolete playback callbacks while still releasing tokens/resources, and removed raw search queries and upstream provider exception text from user-facing responses (`P0.16`).
  - Revalidated physical voice-channel membership before dispatching voice commands and inside `TranslatorSession._is_current()`, and wired `on_voice_state_update` to revoke departing/moved users immediately.
  - Fixed live-boot startup issues: removed duplicate `bot.tree.add_command(cog.translate_group)` in `translator/commands.py` (`P1.19`), made `dev_commands.setup()` async and awaited it in `modules/bot_client.py` (`P2.8`), made `/join` and `!join` check `join_voice_channel()` return value (`P2.7`), guarded `on_ready()`, `load_extensions()`, `start_cleanup_task()`, `CookieMonitor.start()`, and `load_auto_messages()` for idempotent reconnection, skipped global `bot.tree.sync()` on incomplete extension load with clean reconnect recovery (`P1.20`), propagated/sanitized `welcome_system.setup()` errors and verified required startup cogs/extensions/commands before syncing (`P1.20`), and made `ticket_system.setup()` independently idempotent for both cogs (`P2.9`).
  - Added exclusive worker-owned DSP preprocessing (`run_dsp_with_buffer_ownership()`) with thread-safe in-flight byte accounting on cancellation in both `VoiceReceiver` and `TranslatorSession`.
- **Public documentation:** Updated `README.md`, `CHANGELOG.md`, `docs/ARCHITECTURE.md`, `docs/VOICE_PROCESSING.md`, `docs/TESTING.md`, `docs/SECURITY.md`, and `docs/ROADMAP.md` (centralizing test counts in `docs/TESTING.md`).

### Known Issues / Pending Validation
- Consolidated review on `review/voice-dave-beta.2` is pending.
- Live Discord voice validation (outbound music playback, inbound `/listen` commands, `/translate` STT->TR->TTS) and sustained Oracle ARM64 runtime verification remain pending before tagging a stable `0.2.0` release.
- Controlled post-refactor head-to-head benchmarks on ARM64 remain pending.

## [0.2.0-beta.1] — Gate 0A (Beta Development Release)

> **Status: Beta (NOT production-validated).** Live Discord **DAVE (E2EE)** voice compatibility testing is still in progress.

### Added
- **`utils/voice_session_manager.py`:** Centralized per-guild voice lifecycle manager (`VoiceSessionManager`) coordinating `VoiceClient` identity checks, post-connect/post-move reconciliation, `AudioSink` exclusive ownership, playback arbitration tokens (music priority over auxiliary TTS), deferred disconnect tasks, and drained shutdown (`aclose()`).
- **`utils/stt_queue.py`:** Single-instance lazy Whisper manager (`STTQueueManager`) with strictly serialized `ThreadPoolExecutor(max_workers=1)` execution, bounded queue admission, staleness/cancellation checks, overload hysteresis (RTF + event-loop lag), and observational latency/recovery telemetry.
- **`.github/workflows/tests.yml`:** Automated GitHub Actions regression suite running on `ubuntu-latest` across Python `3.10` and `3.11` with real `aiosqlite` and `Flask`, strict stub-prevention guards, and `contents: read` permissions.
- **`tests/test_block_0a_regression.py`:** `61` automated regression tests covering STT serialization/overload/shutdown, voice session concurrency & lifecycle (`T1`–`T17`), review regressions (`R01`–`R11`), opt-in privacy & SQLite atomicity (`R12`–`R25`), and `/transcription` security/idempotency.
- **Privacy opt-in command:** `/translate history_optin <enabled>` to explicitly opt in or revoke & purge stored translation history.
- **Public engineering documentation:** `ARCHITECTURE.md`, `VOICE_PROCESSING.md`, `BENCHMARKS.md`, `TESTING.md`, `SECURITY.md`, and `ROADMAP.md`.

### Changed
- **Authorized bounded audio capture:** `DiscordAudioSink` (`modules/voice_receiver.py`) and `TranslatorAudioSink` (`translator/audio_sink.py`) enforce explicit per-user authorization, bounded byte buffers, and thread-safe dispatch via `loop.call_soon_threadsafe(...)`.
- **Opt-in atomic translation persistence:** `translator/database.py` defaults `save_history = 0`, tracks `PRAGMA user_version = 1`, executes migrations and partial preference updates inside explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` transactions, enforces Policy B purge on ambiguous unversioned schemas, rejects future schema versions without mutation, and validates flags strictly.
- **Hardened `/transcription` endpoint:** `modules/transcription_server.py` enforces loopback binding (`127.0.0.1:5050`), fail-closed `TRANSCRIPTION_API_TOKEN` authentication via `hmac.compare_digest`, `16 KB` payload cap, `300`-char text limit, intent allow-list (`ALLOWED_HTTP_INTENTS`), and `request_id` idempotency with post-timeout cancellation gating.
- **Coordinated shutdown & cleanup:** `main.py`, `modules/bot_client.py`, `modules/music_player.py`, `modules/voice_commands.py`, and `translator/manager.py` coordinate task draining, unique temp WAV/MP3 cleanup on cancellation, and multi-guild `guild_id` propagation.
- **Log hygiene:** Removed literal speech transcripts from operational `INFO`/`DEBUG` logs and error messages.

## [0.1.0] — Pre-Gate 0A Baseline
- Initial Discord music bot with YouTube/Spotify playback, LRU cache, local/API Whisper voice commands, Flask `/transcription` endpoint, and real-time translation module.
