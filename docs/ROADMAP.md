# Roadmap — Sewy (Discord Music Bot)

Public milestone tracking for **Sewy**. Items marked *pending* are not yet completed or live-validated.

---

## Completed in `0.2.0-beta.2` Candidate (Blocks A–D on `dev/voice-dave-integration`)
- **Block A — DAVE & isolation:** `discord.py[voice]==2.7.1`, pinned `davey==0.1.7`, optional `requirements-voice-recv.txt`, `utils/dave_guard.py`, multi-guild isolation, atomic session creation/reconciliation, and synchronous revocation.
- **Block B — Audio & segmentation:** `scipy.signal.resample_poly`, `utils/audio_segmentation.py` (onset/pre-roll/trailing-silence/DTX), RAM-only local STT voice commands (temp WAV removed in `finally` for explicit `WHISPER_USE_API=true`), per-user `consent_gen`, coalesced dispatch queues, aggregate byte budgets, and `0x00` best-effort wiping.
- **Block C — STT backends & safety:** Discord-agnostic `utils/stt_backends.py`, optional `faster-whisper` (`requirements-faster-whisper.txt`), post-`load()` revocation barrier, native-lifetime & generation-scoped shutdown (`P2.1` included), sanitized STT exceptions/logs, `STT_LOCAL_FILES_ONLY` fail-closed in both backends, and zero automatic local → external API fallback.
- **Block D — Spanish commands & docs:** Unicode normalization preserving `ñ`, Spanish numbers (`0`–`100`), strengthened negation guards, title/artist preservation, removal of permissive keyword fallback, `test_block_d_intent_spanish.py`, and updated public documentation for the `0.2.0-beta.2` candidate.
- **Cross-block stabilization:** Per-`(user_id, consent_gen)` translator text isolation, active TTS clip revocation scoped by playback token, end-to-end exception sanitization across translation/TTS/delivery/voice/HTTP, music search/provider/playback/callback errors, and `yt-dlp` stdout/stderr output (`P0.16`), physical voice-channel revalidation & `on_voice_state_update` revocation, and exclusive DSP buffer ownership on cancellation.
- **CI:** 6 GitHub Actions jobs across Python `3.10` and `3.11` (`268` base, `275` real `voice_recv` PR #65, `271` real `faster-whisper` API offline).

## Completed Earlier in Gate 0A (`0.2.0-beta.1`)
- Centralized `VoiceSessionManager` & `STTQueueManager`, opt-in atomic SQLite history (`PRAGMA user_version = 1`, Policy B), hardened loopback `/transcription` endpoint, and initial `61`-test regression suite.

---

## Next Milestones (Pending)

### 1. Consolidated Candidate Review (`review/voice-dave-beta.2`) — *Pending*
- Freeze candidate snapshot on `review/voice-dave-beta.2` for cross-block review before any merge to `main` or release tag.

### 2. Live Discord & Oracle Cloud ARM64 Validation — *Pending*
- Validate live outbound playback, YouTube extraction (with refreshed cookies), inbound `/listen` commands, `/translate` (STT → translation → TTS) over active DAVE, live revocation, and memory stability under PM2 (`max_memory_restart: "1G"`).

### 3. Controlled Post-Refactor Benchmarks — *Pending*
- Re-run identical audio inputs and full-stack runtime conditions on ARM64 to publish apples-to-apples comparisons against the pre-refactor diagnostic baseline.

### 4. Stable Public Release (`0.2.0`) — *Pending*
- Promote from `0.2.0-beta.2` candidate to a tagged stable release only after consolidated review, live Discord/ARM64 validation, and controlled benchmarks pass.
