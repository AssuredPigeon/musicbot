# Changelog

All notable public changes to **Sewy** (Discord Music Bot) are documented in this file.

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
- **Authorized bounded audio capture:** `DiscordAudioSink` (`modules/voice_receiver.py`) and `TranslatorAudioSink` (`translator/audio_sink.py`) now enforce explicit per-user authorization (empty allow-list captures no one), bounded byte buffers (`DEFAULT_MAX_BUFFER_BYTES`), and thread-safe dispatch via `loop.call_soon_threadsafe(...)`.
- **Opt-in atomic translation persistence:** `translator/database.py` now defaults `save_history = 0`, tracks `PRAGMA user_version = 1`, executes migrations and partial preference updates inside explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` transactions (`isolation_level=None`), enforces Policy B purge on ambiguous unversioned schemas, rejects future schema versions without mutation, and validates flags strictly (`bool` or exact `int` `0`/`1`).
- **Hardened `/transcription` endpoint:** `modules/transcription_server.py` enforces loopback binding (`127.0.0.1:5050`), fail-closed `TRANSCRIPTION_API_TOKEN` authentication via `hmac.compare_digest` (HTTP `503` when unset), `16 KB` payload cap, `300`-char text limit, intent allow-list (`ALLOWED_HTTP_INTENTS`), and `request_id` idempotency with an atomic post-timeout cancellation gate.
- **Coordinated shutdown & cleanup:** `main.py`, `modules/bot_client.py`, `modules/music_player.py`, `modules/voice_commands.py`, and `translator/manager.py` coordinate task draining, unique temp WAV/MP3 cleanup on cancellation, and multi-guild `guild_id` propagation.
- **Log hygiene:** Removed literal speech transcripts from operational `INFO`/`DEBUG` logs and error messages.
- **Test compatibility:** Audio playback assertions in `tests/test_block_0a_regression.py` now use constructor spies instead of stub-specific attributes, enabling `61/61` execution against real `discord.py` on ARM64.
- **`.env.example`:** Default `TRANSCRIPTION_API_TOKEN=` left empty (fail-closed).

### Known Issues / Pending Validation
- **Discord DAVE (E2EE):** `requirements.txt` remains pinned to `discord.py==2.5.2` and `discord-ext-voice-recv==0.4.2a145` while live outbound (`discord.py 2.7.1` + `davey`) and inbound voice-receive compatibility are being tested.
- **Live Discord runtime & final benchmarks:** Pending completion after DAVE compatibility is validated in a live voice channel.

## [0.1.0] — Pre-Gate 0A Baseline
- Initial Discord music bot with YouTube/Spotify playback, LRU cache, local/API Whisper voice commands, Flask `/transcription` endpoint, and real-time translation module.
