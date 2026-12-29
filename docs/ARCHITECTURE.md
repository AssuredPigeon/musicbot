# Architecture — Sewy (`0.2.0-beta.2` Candidate)

This document describes the modular backend architecture of **Sewy** as implemented in the `0.2.0-beta.2` development candidate (Gate 0A + Blocks A–D).

> **Scope note:** Automated regression tests and the 6-job GitHub Actions matrix verify these contracts offline (see [docs/TESTING.md](TESTING.md) for current suite counts and job definitions). Live end-to-end Discord + Oracle ARM64 validation for this candidate is still pending.

---

## High-Level Component Map

```text
+----------------------------------------------------------------------+
|                          Entry & Runtime                             |
|   main.py (startup, signal handling, ordered shutdown)               |
|   modules/bot_client.py (Discord commands, shared singletons)        |
+----------------------------+-----------------------------------------+
                             |
         +-------------------+-------------------+
         |                                       |
+--------v---------------------+     +-----------v---------------------+
| VoiceSessionManager          |     | STTQueueManager                 |
| utils/voice_session_manager  |     | utils/stt_queue.py              |
| utils/dave_guard.py          |     | utils/stt_backends.py           |
|                              |     |                                 |
| - Authoritative voice_clients|     | - Discord-agnostic STTBackend   |
| - DAVE fail-closed & ready   |     | - Lazy singleton (1 worker)     |
| - Lock separation per guild  |     | - Post-load cancel barrier      |
| - AudioSink ownership        |     | - Exclusive buffer ownership    |
| - Playback token arbiter     |     | - Generation-scoped shutdown    |
| - Deferred disconnect tasks  |     | - Sanitized error codes         |
| - Drained aclose()           |     +-----------+---------------------+
+---+----------------------+---+                 ^
    |                      |                     |
+---v------------+   +-----v-----------+   +-----+--------------------+
| MusicPlayer    |   | Voice Receiver  |   | Translator Session       |
| modules/       |   | modules/        |   | translator/              |
| music_player.py|   | voice_receiver  |   | manager.py               |
|                |   | audio_segment.  |   | TranslatorAudioSink      |
| Queue / Cache  |   | voice_processor |   | stt.py / translate.py    |
| LRU / History  |   | intent_processor|   | tts.py / database.py     |
| Spotify / YT   |   | voice_commands  |   | commands.py / profile.py |
+----------------+   +--------+--------+   +--------------------------+
                              ^
                     +--------+--------+
                     | Flask API       |
                     | modules/        |
                     | transcription_  |
                     | server.py       |
                     | 127.0.0.1:5050  |
                     +-----------------+
```

---

## Core Modules & Responsibilities

| Module | Path | Responsibility |
|---|---|---|
| Entry point | `main.py` | Supervises startup (`init_orm()`, deferred HTTP server start, `bot.start()`), wires `ShutdownCoordinator`, and runs 6-phase bounded shutdown |
| Shutdown coordinator | `utils/shutdown_coordinator.py` | Discord-agnostic OS signal coordinator (`loop.add_signal_handler` POSIX, lock-free `signal.signal` fallback), absolute monotonic deadline, bounded `asyncio.wait()` phases, and bounded event-loop teardown |
| Bot client | `modules/bot_client.py` | Discord gateway client, slash/prefix commands, pre-`defer()` request tickets, shared singletons |
| Voice session manager | `utils/voice_session_manager.py` | Per-guild `VoiceClient` lifecycle, lock discipline, sink ownership, playback arbitration, deferred disconnects |
| DAVE guard | `utils/dave_guard.py` | Fail-closed DAVE decryption guard and readiness check for optional `discord-ext-voice-recv` PR #65 |
| Audio utilities | `utils/audio_utils.py` | Overflow-safe PCM conversion, `scipy.signal.resample_poly` resampling, VAD helpers, best-effort `0x00` wiping |
| Audio segmenter | `utils/audio_segmentation.py` | Onset, pre-roll, trailing-silence segmentation, and DTX gap handling shared across voice commands and translation |
| STT backends | `utils/stt_backends.py` | Discord-agnostic `STTBackend` interface, validated `STTBackendConfig`, `OpenAIWhisperBackend`, optional `FasterWhisperBackend`, `STTErrorCode`, `sanitize_stt_error()` |
| STT queue manager | `utils/stt_queue.py` | Single lazy backend, serialized executor, post-load revocation barrier, native-lifetime shutdown, `_lifecycle_gen` scoping, admission control, telemetry |
| Music player | `modules/music_player.py` | Per-guild queues, playback state, LRU audio cache protection, `after`-callback thread bridge |
| Voice receiver | `modules/voice_receiver.py` | Authorized bounded `DiscordAudioSink`, RAM-only capture, `0x00` cleanup on revoke/error |
| Voice processor | `modules/voice_processor.py` | Coordinates RAM/file STT routing (zero automatic local → external API fallback) and sanitized error logging |
| Intent processor | `modules/intent_processor.py` | Spanish/basic English command parser with Unicode normalization (`ñ` preserved), numbers `0`–`100`, negation guards, and title preservation |
| Voice commands | `modules/voice_commands.py` | Executes parsed intents against `MusicPlayer` with explicit `guild_id` propagation |
| Transcription server | `modules/transcription_server.py` | Loopback-only HTTP endpoint with shared-token auth (`X-Transcription-Token` via `hmac.compare_digest`), caps, and idempotency ledger |
| Translator package | `translator/` | Isolated real-time STT → translation → TTS pipeline with per-user consent generations, coalesced dispatch queue, and opt-in SQLite DB |

---

## Key Architectural Contracts

### 1. Lock Separation (`VoiceSessionManager`)
Two distinct per-guild async locks prevent deadlocks and keep ownership unambiguous:
- **`_get_lock(guild_id)`** protects connection lifecycle, `self.voice_clients`, `_unreconciled_voice_clients`, `_voice_transitioning`, `AudioSink` ownership, and deferred disconnect mutations.
- **`_get_playback_lock(guild_id)`** protects playback arbitration tokens and preemption handoffs.
- Neither lock is nested inside the other.

### 2. `VoiceClient` Identity, DAVE Guard & Reconciliation
- `self.voice_clients` is the authoritative manager map for connected clients.
- `_probe_vc_connected(vc)` preserves tri-state semantics (`True`, `False`, or `None`/exception = indeterminate). Only explicit `False` permits removing a client as physically disconnected.
- Post-`connect()` and post-`move_to()` checks verify client non-nullity, connected status, `guild.voice_client is vc`, and destination channel.
- When optional `discord-ext-voice-recv` PR #65 is installed, `utils/dave_guard.py` enforces fail-closed handling so packets rejected by DAVE are never passed to Opus.

### 3. Playback Arbitration & Thread-to-Loop Bridge
- Discord's `after` playback callback executes on a background `threading.Thread` and dispatches completion back via `loop.call_soon_threadsafe(...)`.
- Audio playback holds an explicit ownership token (`music` vs. auxiliary `tts`); music preempts TTS and paused music blocks TTS.
- Cache files remain protected until their playback token is released.

### 4. Configurable Serialized STT & Generation-Scoped Lifecycle (`STTQueueManager`)
- Uses a single lazy `STTBackend` executed on `ThreadPoolExecutor(max_workers=1)`.
- **Two-phase dispatch:** lazy `backend.load()` runs separately from `backend.transcribe()`, with an event-loop revocation barrier between them plus a thread-safe `cancel_event` check inside both backends.
- **Exclusive buffer ownership:** `transcribe()` clones submitted `numpy.ndarray` inputs by default (or accepts `take_buffer_ownership=True`). Once dispatched to the native executor thread, only `_run_backend_sync`'s `finally` block wipes the array with `0x00` after native inference returns.
- **Native-lifetime & generation-scoped shutdown:** Real native activity (`_native_active`, `_native_done_event`) is tracked independently of `asyncio.Future` cancellation. Each `start()` increments `_lifecycle_gen`; `_on_worker_task_done()`, `_on_native_finished()`, `_finalize_shutdown_if_ready()`, and `shutdown()` are bound to their generation so overlapping restarts never receive stale `ShutdownResult` values or get mutated by an older shutdown.
- **Admission & telemetry:** Queue cap (`max_queue_size=3`), staleness eviction (`max_queue_wait_s=4.0`), overload hysteresis (`rtf_overload_threshold=1.35`), and separated timings (`model_load_s`, `queue_wait_s`, `inference_s`/`latency_s`, `total_s`).

### 5. Coordinated 6-Phase Shutdown (`15.0 s` Cooperative Budget)
`main.py` delegates OS signals (`SIGINT`, `SIGTERM`, and Windows `SIGBREAK`) and `!apagar` to the Discord-agnostic `ShutdownCoordinator` (`utils/shutdown_coordinator.py`). Handlers installed via `signal.signal()` never acquire `threading.Lock` and instead dispatch via `loop.call_soon_threadsafe()`. Each phase executes as an explicit task observed via `asyncio.wait()` under an absolute monotonic deadline (avoiding `asyncio.wait_for()` blocking on slow cancellations), with a `1.0 s` reserve for Phase 5 and bounded event-loop teardown:
0. **Admission & Background (`1.0 s`):** Close the HTTP `503` gate, stop `on_ready()` / `on_message()` admission, begin closing `VoiceSessionManager`, and cancel/drain `CookieMonitor` and `AutoMessageSystem.timed_tasks`.
1. **Translator & Consent (`2.0 s`):** Close all active translator sessions and pending join tickets.
2. **Music & HTTP Stop (`2.5 s`):** Clean up `MusicPlayer` (`<= 1.5 s`), then stop the Werkzeug `make_server(poll_interval=0.1)` HTTP server (`<= 1.0 s`) off the event loop with in-flight draining/cancellation.
3. **STT Queue (`4.0 s`):** Shut down `STTQueueManager`, preserving `SHUTDOWN_PENDING` and exclusive buffer ownership while any native inference thread is still running.
4. **Voice & Discord (`4.5 s`):** Drain `VoiceSessionManager.aclose()` (`<= 1.5 s`), disconnect `voice_clients` in parallel, and close `bot` (`<= 3.0 s`) without assuming `bot.is_closed()` finished closing `ws`/`http` (explicit bounded fallback on partial cancellation).
5. **ORM (`1.0 s` reserved):** Conditionally close Tortoise connections only if acquired (including partial `init()` → `generate_schemas()` failures).

> **Operational note (PM2):** Because native `ThreadPoolExecutor` threads may still finish during Python interpreter `atexit`, production deployments should configure a safety ceiling such as `kill_timeout: 20000` and `stop_exit_codes: [0]` (so owner `!apagar` / clean signal exit `0` is not auto-restarted). No `ecosystem.config.js` is shipped in the repository yet.
