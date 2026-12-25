# Testing & Continuous Integration — Sewy

Sewy enforces `61` automated regression tests via `unittest` and GitHub Actions (`.github/workflows/tests.yml`).

---

## Latest Verified Results (Commit `337553e`)

| Environment | Python | SQLite | Key Real Libraries | Result | Duration |
|---|---|---|---|---|---|
| GitHub Actions (`ubuntu-latest`) | `3.10` | runner default | `aiosqlite`, `Flask` | **61/61 OK** (`0` skipped) | `17 s` job |
| GitHub Actions (`ubuntu-latest`) | `3.11` | runner default | `aiosqlite`, `Flask` | **61/61 OK** (`0` skipped) | `16 s` job |
| Local Windows | `3.11.9` | `3.45.1` | `aiosqlite 0.22.1`, `Flask 3.1.2` | **61/61 OK** (`0` skipped) | `8.889 s` |
| Local Windows | `3.10.11` | `3.40.1` | `aiosqlite 0.22.1`, `Flask 3.1.3` | **61/61 OK** (`0` skipped) | `8.441 s` |
| Oracle Cloud ARM64 (isolated venv) | `3.10.4` | `3.26.0` | `aiosqlite 0.21.0`, `Flask 3.1.0`, `discord.py 2.5.2`, `voice-recv 0.4.2a145`, `torch 2.6.0`, `numpy 2.2.4`, `tortoise 0.25.0` (`TestDoubles=[]`) | **61/61 OK** (`0` skipped) | `5.089 s` |
| Oracle Cloud ARM64 (experimental DAVE venv) | `3.10.4` | `3.26.0` | `aiosqlite 0.21.0`, `Flask 3.1.0`, `discord.py 2.7.1`, `davey 0.2.1`, experimental `voice-recv 0.5.4a182` | **61/61 OK** (`0` skipped) | `5.037 s` |

- Verified GitHub Actions run: [Run `51840208799`](https://github.com/AssuredPigeon/musicbot/actions/runs/51840208799) (both Python `3.10` and `3.11` jobs green).

---

## CI Workflow Guards (`.github/workflows/tests.yml`)

- Runs on `ubuntu-latest` for pushes to `dev/gate-0a-fixes` and `main`, and on pull requests targeting `main`.
- Uses minimal permissions (`contents: read`), `fail-fast: false`, and `timeout-minutes: 10`.
- Installs real `flask>=3.0,<4` and `aiosqlite>=0.20,<1` (avoids downloading PyTorch/Whisper models in CI).
- **Fails immediately** if:
  - `aiosqlite` or `flask` falls back to a test double/stub.
  - Any test is skipped.
  - Fewer than `61` tests execute.

---

## Regression Suite Matrix (`tests/test_block_0a_regression.py` — 61 Tests)

| Test Class | Count | Coverage |
|---|---:|---|
| `TestSTTQueueManager` | `6` | Serialization across both routes, queue-full & staleness drops, in-flight cancellation, overload hysteresis & recovery metrics, `SHUTDOWN_PENDING` safety |
| `TestVoiceSessionAndMusicPriority` | `9` | `AudioSink` base init & idempotent cleanup, sink isolation, standard VC upgrade blocking, paused-music TTS gating, deferred TTS expiration, playback preemption arbiter, translator revocation, real-thread `call_soon_threadsafe` dispatch |
| `TestIntentAndTranscriptionEndpoint` | `1` | Intent negation guard and word-boundary matching |
| `TestTranscriptionSecurityAndIdempotency` | `2` | Fail-closed auth, payload/text validation, allow-list enforcement, idempotency ledger, post-timeout duplicate-execution prevention |
| `TestSingletonsAndPython310Compat` | `2` | Exact singleton sharing between `main` and `bot_client`; Python `3.10` AST compatibility |
| `TestGate0AConcurrencyAndLifecycle` (`T1`–`T17`) | `16` | Stop during cache/preemption, thread-bridge lock ownership, 3-skip interleavings, stop/play unwind races, `guild_none` & `_voice_transitioning`, retry gate wakeup, deferred disconnect races, constructor/cleanup error isolation, VC replacement generation invalidation, monotonic lag buckets, closed-loop fail-closed metrics, cache protection until `pb_token` release, bounded concurrent sequences (`k=4`), `connect()`/`move_to()` postconditions & `physically_disconnected` semantics |
| `TestGate0AReviewRegressions` (`R01`–`R25`) | `25` | `aclose()` draining running disconnects & shutdown-spawned finalizers, authorized user-only capture & buffer caps, `acquire_sink()` rollback, stale sink clearing on reconnect, `_invoke_connect()` signature handling, multi-guild `guild_id`, temp WAV/MP3 cleanup & log redaction, opt-in translator history, unique temp WAVs, real SQLite legacy migration & purge, atomic in-flight consent revocation, Policy B ambiguous schema purge, concurrent `init_db()`, strict flag validation (`IntEnum` rejected), idempotent re-init, future `user_version` rejection |

### Real-Library Compatibility Note
Playback ordering assertions in `test_deferred_tts_waits_for_music_and_expires_old_clips` and `_run_three_skips_trace` use constructor spies on `discord.FFmpegPCMAudio` / `discord.PCMVolumeTransformer` (`id(obj) -> source_path`) rather than mock-only attributes, allowing the full suite to execute cleanly with zero test doubles on ARM64 (`TestDoubles=[]`).

---

## Offline vs. Live Verification Boundary

| Area | Status |
|---|---|
| Unit, concurrency, lock-ownership, privacy, SQLite migration tests | Verified (`61/61` CI + ARM64) |
| Real-library `AudioSink` inheritance & thread-to-loop dispatch | Verified offline (ARM64) |
| Real Whisper `base` serialization via `STTQueueManager` | Verified offline (ARM64) |
| Live Discord voice connect & outbound playback (**DAVE E2EE**) | **Pending** |
| Live Discord inbound voice capture & real-time translation (**DAVE E2EE**) | **Pending** |
| Sustained multi-user load & YouTube extraction with refreshed cookies | **Pending** |

---

## Running Tests Locally

```bash
pip install "flask>=3.0,<4" "aiosqlite>=0.20,<1"
python -m unittest discover -s tests -v
```
