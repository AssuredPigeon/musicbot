# Testing & Continuous Integration — Sewy (`0.2.0-beta.2` Candidate)

Sewy enforces **`366` base automated tests** (`373` with real `voice_recv` PR #65, `369` with optional `faster-whisper`) across **6 GitHub Actions jobs** (`.github/workflows/tests.yml`) on Python `3.10` and `3.11`.

---

## GitHub Actions CI Matrix (6 Jobs)

| Job | Python | Extra Dependencies | Guard / Minimum |
|---|---|---|---|
| `Regression Suite Base` | `3.10` | Real `tortoise-orm==1.2.0`, `aiosqlite==0.22.1`, `Flask`, `discord.py 2.7.1`, `davey 0.1.7`, `numpy`, `scipy` (NO `faster-whisper` or `voice_recv`) | `>= 366` tests, `0` skipped, confirms `faster_whisper` absent |
| `Regression Suite Base` | `3.11` | Same as above | `>= 366` tests, `0` skipped, confirms `faster_whisper` absent |
| `Voice Recv Real PR #65 Integration` | `3.10` | Base + `requirements-voice-recv.txt` (`site-packages` verified) | `>= 373` tests, `0` skipped |
| `Voice Recv Real PR #65 Integration` | `3.11` | Base + `requirements-voice-recv.txt` (`site-packages` verified) | `>= 373` tests, `0` skipped |
| `Faster-Whisper Optional Integration` | `3.10` | Base + `requirements-faster-whisper.txt` (NO model download) | `>= 369` tests, `0` skipped |
| `Faster-Whisper Optional Integration` | `3.11` | Base + `requirements-faster-whisper.txt` (NO model download) | `>= 369` tests, `0` skipped |

CI runs with `permissions: contents: read`, `fail-fast: false`, `timeout-minutes: 10`, and fails immediately if any required package falls back to a test double or any test is skipped.

---

## Test Suite Modules

| Module | Scope |
|---|---|
| `tests/test_block_0a_regression.py` | Gate 0A core: `STTQueueManager`, `VoiceSessionManager` (`T1`–`T17`, `R01`–`R25`), SQLite opt-in & atomicity, `/transcription` security/idempotency, Python `3.10` AST checks |
| `tests/test_block_a_dave_and_guild_isolation.py` | Block A: `dave_guard` fail-closed/readiness, multi-guild isolation, `/listen` & `/translate` concurrency/revocation, atomic session creation & reconciliation |
| `tests/voice_recv_real_integration_tests.py` | Optional real `discord-ext-voice-recv` PR #65 `PacketDecoder` fail-closed integration (CI only) |
| `tests/test_block_b_audio_segmentation.py` | Block B: `resample_poly` DSP, `AudioSegmenter` VAD/onset/pre-roll/DTX, RAM-only capture, `0x00` wiping, per-user `consent_gen`, FIFO error isolation, bounded dispatch & `ndarray.nbytes` accounting |
| `tests/test_block_c_stt_backends.py` | Block C + `P2.1`: backend config/factory, optional dependency absence, single lazy load, generator consumption inside worker, post-`load()` revocation barrier, native-lifetime shutdown & `asyncio.run()`, idle/early worker cancel, cancelled/concurrent shutdown, overlapping restart generation isolation (`P2.1`), no external API fallback, end-to-end sentinel exception privacy, `STT_LOCAL_FILES_ONLY` fail-closed |
| `tests/faster_whisper_real_integration_tests.py` | Optional real `faster-whisper` / `ctranslate2` import, `WhisperModel` signature compatibility, and CPU compute-type checks without downloading model weights (CI only) |
| `tests/test_block_d_intent_spanish.py` | Block D + Axis A: NFC/NFD normalization preserving `ñ`, structural volume precedence & 60-case consumer matrix (including leading decimals `.99`/`,5`/`.75` and `/transcription` checks), README examples, natural Spanish `help`/`queue` variants (`comando`/`comandos`, `ayúdame`, `muéstrame la cola`, `enséñame la lista`, `qué canciones siguen/pendientes/tenemos`, capability questions), strict separation of read-only next-song queries (`queue`) vs. `skip`, conservative exclusions (`qué sigue`, `qué tenemos para escuchar`, bare `qué puedo hacer`), expanded `negation_guard` for `queue`/`help` plus courtesy/trailing cancellation guards, delimited & unquoted title protection (`"..."`/`«...»`, exact entities), incomplete structural target rejection, leading `"De"` preservation after `"la canción"`, `queue`/`toca` precision, consumer defensive bounds (`VoiceCommandHandler`, `MusicPlayer._process_basic_voice_command()`), sanitized error logging |
| `tests/test_cross_block_stabilization.py` | Cross-block stabilization: per-user/generation text channel isolation (`P0.13`), individual active TTS clip revocation preserving other users and music (`P0.14`), canary exception sanitization across translation/TTS/delivery/voice/HTTP (`P0.15`), music search query, playback/callback/notify error, and `yt-dlp` output sanitization across YouTube/Spotify/`_play_next`/`_on_song_finished_in_loop`/`_notify_error` (`P0.16`), physical voice-channel membership revalidation and `on_voice_state_update` revocation (`P1.17`), exclusive DSP buffer ownership & thread-safe cancellation accounting (`P1.18`) |
| `tests/test_boot_and_extensions_regression.py` | Live-boot regressions with real `discord.py 2.7.1` in CI: `translator.commands` load via `bot.load_extension()` with 1 `translate` group and 11 subcommands (`P1.19`), async `dev_commands.setup()` with zero `RuntimeWarning` (`P2.8`), `on_ready()` double-fire reconnection idempotency (extensions, `tree.sync`, cleanup task, `CookieMonitor`, `load_auto_messages`), skipping global `tree.sync()` on incomplete extension load with clean reconnect recovery (`P1.20`), `welcome_system.setup()` error propagation/sanitization and explicit pre-sync check for required startup cogs/extensions/commands including silent no-op recovery (`P1.20`), independent per-cog partial ticket system recovery (`P2.9`), and `/join` + `!join` boolean return handling (`P2.7`) |
| `tests/test_p0_17_transport_isolation.py` | Transport-level consent isolation (`P0.17`, `P1.24`) and deterministic `BarrierSocketReader` lifecycle (`P2.13` → `P1`, `T-P017-49`–`57`): drain/barrier cutoff, RFC 3550 extended sequence tracking, decoder reset & dirty-SSRC safety, global bidirectional SSRC cap, delayed-`run()` `start()`/`resume()`/`stop()` ordering, irreversible `stop()`, `register()`/`unregister()` idle-vs-explicit pause semantics, atomic `acquire_for_commit()` exclusion, selective generation-scoped invalidation in `pause()`/`unregister()`, deterministic `T-P017-30` socket wrapping (`50×` at `50µs`), and `100×` `50µs` startup concurrency stress |
| `tests/test_p1_22_transcript_guard.py` | Layered anomalous-transcript and music-query containment (`P1.22`, `T-P122-01`–`29`): length/density/short-loop/cycle/TTR/`zlib`/per-segment decoder metadata guards, no local fallback on anomalous API transcripts, HTTP `/transcription` Layer 1/Layer 2 `400` rejections preserving `request_id` idempotency, strict `urlsplit()` URL validation (`512` chars, scheme/host/credentials with structural outer-delimiter vs. internal-credential parsing covering the full 32-char ASCII punctuation matrix, raw-authority `#`/`?` inspection, Discord Markdown/wrapped/embedded/malformed URL rejection, and per-parameter nested query/fragment credential blocking with legitimate params and titles preserved), unified NFC evaluation consistency across NFC/NFD inputs (no NFKC), pre-join rejection on `!play`/`/play`/`play_song()`, positive controls, and sanitized logging |
| `tests/test_p1_21_graceful_shutdown.py` | Coordinated graceful shutdown (`P1.21`, `T-P121-01`–`37`): real subprocess OS signals (`SIGTERM`/`SIGINT`/`SIGBREAK` and lock-free `signal.signal()` fallback), double/mixed signals mid-cleanup, Werkzeug `make_server(poll_interval=0.1)` `503` gate & atomic admission-to-dispatch barrier (`R3`), `SystemExit`/occupied-port/readiness-timeout/late-start guards (`R5`), non-blocking event-loop shutdown, idempotency, absolute monotonic deadline & DB reserve with stubborn tasks, bounded loop teardown, real `discord.py 2.7.1` parallel `VoiceConnectionState.disconnect()` & partial `Client.close()` fallback closing `ws`/`http`, partial Tortoise `init()` → `generate_schemas()` cleanup, `CookieMonitor`/`AutoMessageSystem`/`on_ready()`/`interaction_check`/pre-admitted `/play`/voice shutdown guards (`R2`), post-`add_song_to_history` / `enqueue_song` / `_launch_play_next` / `_play_next` closing guards (`R2.1`), `get_recommendations()` & bounded deduplicated `RecommendationSystem` cancellation (`R2.2`), thread-safe `should_cancel` inside `search_youtube()` / `extract_youtube_info()` executor workers with single-worker occupied executor tests (`R2.3`), unified `!apagar` and `/apagar` delegation without `subprocess.run()` (`R1`), real `STTQueueManager` margin & `SHUTDOWN_PENDING` telemetry (`R4`), canary sanitization across logs/traceback/stdout/stderr (`R6`), and independent timing telemetry |
| `tests/test_voice_diagnostic_telemetry.py` | Opt-in non-PII voice diagnostic telemetry and independent structural `help` diagnostics (`T-DIAG-01`–`32`): disabled-by-default behavior & zero thread creation when idle, end-to-end pipeline emission, non-destructive snapshots/deltas across consecutive sessions and first vs. subsequent utterances, concurrent user and multi-guild isolation, revocation and late-callback cleanup, diagnostic-exception isolation preserving `0x00` buffer wiping, decoder resets, and multi-user cleanup (`P1.26`), shared non-blocking daemon dispatch for all 3 event types under a locked `logging.Handler`, queue saturation/recovery & zero raw text/closures in queue (`P1.26`), separated global window validity (`baseline_valid`/`delta_status`) vs. individual user attribution availability (`user_attribution_valid`/`user_attribution_status`: `ok`, `user_absent_both`, `user_appeared`, `user_disappeared`) with `null` individual/derived metrics (`P1.27`), pre-DSP snapshot windows and isolated per-participant `user_segmenter_totals` (`P2.12`), pending reset failure reporting, DTX gap inference and onset discard vs. pre-roll preservation, empty vs. populated pre-roll, cumulative attribution separation, sink defensive drops and `rtp_to_pcm_cb_diff`, `help` closed-vocabulary bucketed signals, telemetry-logger privacy canary sentinels (`T-DIAG-16` covers `musicbot.voice_telemetry`; legacy app logs still contain `user_id`) and exception-message canary isolation (`T-DIAG-26`), zero functional change & fault isolation, and bounded memory under churn |

---

## Offline vs. Live Verification Boundary

| Area | Status |
|---|---|
| Concurrency, lifecycle, DSP, segmentation, STT backends, privacy, SQLite, Spanish intent parsing | Verified in CI (6/6 jobs, Python `3.10` & `3.11`) |
| Real `discord-ext-voice-recv` PR #65 and real `faster-whisper` API compatibility (offline) | Verified in CI (no network / no model download) |
| Consolidated review on `review/voice-dave-beta.2` | **Pending** |
| Live Discord DAVE outbound playback, inbound `/listen`, and `/translate` | **Pending** |
| Sustained Oracle Cloud ARM64 runtime & head-to-head benchmarks | **Pending** |

---

## Running Tests Locally

```bash
pip install "flask>=3.0,<4" "aiosqlite>=0.20,<1" "discord.py[voice]==2.7.1" "davey==0.1.7" "numpy>=1.24.0" "scipy>=1.10.0"
python -m unittest discover -s tests -p "test_*.py" -v
```
