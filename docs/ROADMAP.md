# Roadmap — Sewy (Discord Music Bot)

Public milestone tracking for **Sewy**. Items marked *planned* are not yet implemented or live-validated.

---

## Completed in Gate 0A Beta (`0.2.0-beta.1`)
- Centralized `VoiceSessionManager` with lock separation, post-connect/post-move reconciliation, playback arbitration, and drained shutdown (`aclose()`).
- Centralized `STTQueueManager` with single lazy Whisper instance, single-thread serialization, admission control, and overload hysteresis.
- Authorized bounded `AudioSink` capture, log redaction, and temp WAV/MP3 cleanup on cancellation.
- Opt-in translation history with atomic SQLite migrations (`BEGIN IMMEDIATE`, `PRAGMA user_version = 1`, Policy B purge, strict flag validation).
- Hardened loopback `/transcription` API (fail-closed shared-token auth via `X-Transcription-Token` / `hmac.compare_digest`, caps, intent allow-list, idempotency).
- `61`-test automated regression suite with GitHub Actions CI (Python `3.10` & `3.11`, real `aiosqlite` & `Flask`).
- ARM64 offline validation with real installed dependencies (`TestDoubles=[]`) and isolated DAVE dependency evaluation.

---

## Next Milestones (In Progress / Planned)

### 1. Discord DAVE (E2EE) Compatibility — *In Progress*
- Evaluate live outbound voice playback using `discord.py >= 2.7.0` + `davey`.
- Verify live inbound DAVE audio reception and decryption strategy (tracking upstream `discord-ext-voice-recv` progress vs. pinned evaluated release).
- Guard `VoiceSessionManager` connect/upgrade behavior cleanly when standard vs. receive-capable voice clients are needed.
- Promote verified dependency pins in a dedicated development branch and Pull Request.

### 2. Live Discord Functional Validation — *Planned*
- Validate end-to-end `/play`, `/skip`, `/stop`, queueing, and YouTube extraction (with refreshed cookies) in a live Discord guild.
- Validate `/listen` hands-free voice commands and `/translate` speech-to-speech (`Whisper` -> `deep-translator` -> `edge-tts`) with multiple concurrent users.
- Verify deferred disconnect races, reconnect recovery, and clean PM2 shutdown/restart behavior.

### 3. Controlled Post-Refactor Benchmarks — *Planned*
- Re-run identical audio inputs and full-stack runtime conditions on ARM64 to publish apples-to-apples memory (`VmRSS`/`VmHWM`), latency, RTF, and event-loop jitter comparisons against the pre-refactor baseline.

### 4. Production Promotion (v1.0) — *Planned*
- Promote Sewy from Beta to a tagged stable release once DAVE voice compatibility, live Discord scenarios, and controlled ARM64 benchmarks pass.
