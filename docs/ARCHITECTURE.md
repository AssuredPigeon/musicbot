# Architecture — Sewy (Gate 0A Beta)

This document describes the modular backend architecture of **Sewy** as implemented in the Gate 0A Beta release (`0.2.0-beta.1`).

> **Scope note:** Automated regression tests (`61/61`) and offline ARM64 checks verify these contracts in isolation. Live Discord **DAVE (E2EE)** voice validation is still in progress.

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
|                              |     |                                 |
| - Authoritative voice_clients|     | - Lazy singleton Whisper model  |
| - Lock separation per guild  |     | - Serialized 1-thread executor  |
| - Transition & recovery gate |     | - Bounded queue + staleness     |
| - AudioSink ownership        |     | - Overload hysteresis (RTF/lag) |
| - Playback token arbiter     |     | - Observational telemetry       |
| - Deferred disconnect tasks  |     | - Explicit shutdown state       |
| - Drained aclose()           |     +-----------+---------------------+
+---+----------------------+---+                 ^
    |                      |                     |
+---v------------+   +-----v-----------+   +-----+--------------------+
| MusicPlayer    |   | Voice Receiver  |   | Translator Session       |
| modules/       |   | modules/        |   | translator/              |
| music_player.py|   | voice_receiver  |   | manager.py               |
|                |   | DiscordAudioSink|   | TranslatorAudioSink      |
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
| Entry point | `main.py` | Loads singletons, wires lifecycle hooks, executes coordinated shutdown sequence |
| Bot client | `modules/bot_client.py` | Discord gateway client, slash/prefix commands, shares exact manager singletons |
| Voice session manager | `utils/voice_session_manager.py` | Per-guild `VoiceClient` lifecycle, lock discipline, sink ownership, playback arbitration, deferred disconnects |
| STT queue manager | `utils/stt_queue.py` | Single lazy Whisper instance, serialized worker thread, admission control, overload hysteresis, lag metrics |
| Music player | `modules/music_player.py` | Per-guild queues, playback state, LRU audio cache protection, `after`-callback thread bridge |
| Voice receiver | `modules/voice_receiver.py` | Authorized bounded `DiscordAudioSink`, VAD recording, unique temp WAV cleanup |
| Voice commands | `modules/voice_commands.py` | Executes parsed intents against `MusicPlayer` with explicit `guild_id` propagation |
| Intent processor | `modules/intent_processor.py` | Regex-based intent/entity extraction with negation guards and word boundaries |
| Transcription server | `modules/transcription_server.py` | Loopback-only HTTP endpoint with shared-token auth (`X-Transcription-Token` via `hmac.compare_digest`), payload/text limits, and idempotency ledger |
| Translator package | `translator/` | Isolated real-time STT -> translation -> TTS pipeline, personal glossary, opt-in SQLite DB |
| Regression suite | `tests/test_block_0a_regression.py` | `61` unit, concurrency, lifecycle, privacy, and security tests |

---

## Key Architectural Contracts

### 1. Lock Separation (`VoiceSessionManager`)
Two distinct per-guild async locks prevent deadlocks and keep ownership unambiguous:
- **`_get_lock(guild_id)`** protects connection lifecycle, `self.voice_clients`, `_unreconciled_voice_clients`, `_voice_transitioning`, `AudioSink` ownership, and all mutations to deferred disconnect records.
- **`_get_playback_lock(guild_id)`** protects playback arbitration tokens and preemption handoffs.
- Neither lock is nested inside the other.

### 2. `VoiceClient` Identity & Reconciliation
- `self.voice_clients` is the authoritative manager map for connected clients.
- `_probe_vc_connected(vc)` preserves tri-state semantics (`True`, `False`, or `None`/exception = indeterminate). Only an explicit `False` permits removing a client instance as physically disconnected.
- Post-`connect()` and post-`move_to()` checks verify client non-nullity, connected status, `guild.voice_client is vc`, and destination channel. Any mismatch triggers reconciliation and records non-disconnected candidates in `_unreconciled_voice_clients` instead of granting playback tokens.
- If `connect()` returns `None` and `guild.voice_client` is `None`, the lifecycle hook does **not** report a confirmed physical disconnect (`physically_disconnected = bool(candidates) and not any_non_false`).
- If `self.voice_clients[guild_id]` holds a disconnected stale instance while `guild.voice_client` points to a different instance, the latter is inspected and reconciled before any new connection is attempted.
- **Operational tradeoff:** Holding `_get_lock(guild_id)` across `connect()`/`move_to()` (with bounded timeouts: `CONNECT_INTERNAL_TIMEOUT_S = 10.0`, `CONNECT_OUTER_TIMEOUT_S = 12.0`, `MOVE_TIMEOUT_S = 10.0`) prevents concurrent duplicate connects. Availability is still bounded by the external voice library honoring cancellation.

### 3. Playback Arbitration & Thread-to-Loop Bridge
- Discord's `after` playback callback executes on a background `threading.Thread`. It never mutates shared asyncio state directly; it dispatches completion back to the event loop via `loop.call_soon_threadsafe(...)`.
- Audio playback holds an explicit playback ownership token (`music` vs. auxiliary `tts`). Music preempts auxiliary TTS; paused music blocks auxiliary TTS.
- Cache files tracked in `_in_use_cache_files` are never evicted until their corresponding playback token is released after the physical playback callback or synchronous failure `finally` block.
- Deferred disconnects follow explicit `PENDING` / `RUNNING` records under `_get_lock(guild_id)` so races with new music or translation acquisitions cancel or reschedule cleanly.

### 4. Single-Instance Serialized STT (`STTQueueManager`)
- Replaces concurrent ad-hoc Whisper model loading with a single lazy instance executed on `ThreadPoolExecutor(max_workers=1)`.
- Admission control checks queue depth (`max_queue_size=3`), staleness (`max_queue_wait_s=4.0`), caller cancellation before and after inference, and overload hysteresis (`rtf_overload_threshold=1.35`, `loop_lag_overload_ms=25.0`, `loop_lag_recover_ms=12.0`, `overload_cooldown_s=3.0`).
- During shutdown, if an inference is still running on the worker thread, state transitions to `SHUTDOWN_PENDING` and avoids dropping the model until the thread exits.
- Purely observational metrics (RTF history, event-loop lag buckets, recovery durations) are collected without mutating admission thresholds.

### 5. Coordinated Shutdown Order
On exit, `main.py` coordinates graceful draining across subsystems:
1. Close active translator sessions and stop their sinks/background tasks.
2. Stop voice command loops, receivers, and active playback tasks in `MusicPlayer`.
3. Shut down `STTQueueManager` (draining or transitioning cleanly if inference is in flight).
4. Call `VoiceSessionManager.aclose()`, which iteratively drains `_lifecycle_tasks`, `_finalizer_tasks`, and running deferred disconnect tasks (`DeferredDisconnectRecord.task`), including finalizers spawned during shutdown.
