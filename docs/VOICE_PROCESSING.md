# Voice Processing Pipeline — Sewy

Sewy provides two audio-input pipelines backed by shared voice-session arbitration and a single serialized Whisper inference engine:

1. **Voice Command Pipeline** (`modules/voice_receiver.py` -> `utils/stt_queue.py` -> `modules/intent_processor.py` -> `modules/voice_commands.py`)
2. **Real-Time Translation Pipeline** (`translator/audio_sink.py` -> `utils/stt_queue.py` -> `translator/translate.py` -> `translator/tts.py`)

---

## Discord DAVE (E2EE) Compatibility Status

> **Current Status: In Progress — NOT yet live-validated.**

Discord enforces **DAVE (Discord Audio & Video End-to-End Encryption)** on voice calls as of **March 1, 2026**. Voice clients without DAVE support are rejected by Discord voice servers (`Close Code 4017`).

| Layer | Current `requirements.txt` | Compatibility Findings (Offline Evaluation) | Live Discord Status |
|---|---|---|---|
| **Discord client (outbound voice)** | `discord.py[voice]==2.5.2` | `discord.py 2.5.2` does not include DAVE (`davey` absent). Isolated tests with `discord.py 2.7.1` + `davey 0.2.1` (official `aarch64` wheel available) confirm API availability (`VoiceClient.voice_privacy_code`). | Pending live channel test |
| **Audio receive (`voice_recv`)** | `discord-ext-voice-recv==0.4.2a145` | Official PyPI releases lack DAVE decryption support (upstream issues tracked on `imayhaveborkedit/discord-ext-voice-recv`). An experimental fork/PR (`0.5.4a182`, MIT) passed offline DAVE unit checks (`10/10`) and Sewy's `61/61` suite on ARM64 in an isolated venv. | Pending live inbound test |

**Current repository stance:**
- `requirements.txt` is intentionally unchanged during this Beta documentation release.
- Experimental dependency upgrades are evaluated strictly in isolated virtual environments before being promoted via a future Pull Request.
- Live playback, inbound voice commands, and real-time translation over Discord RTP/Opus remain **pending validation**.

---

## Voice Command Pipeline

```text
User speaks in voice channel (48 kHz stereo int16 PCM)
         |
DiscordAudioSink (modules/voice_receiver.py)
  - Explicit allow-list (empty set = capture nobody)
  - Bounded per-user buffer (DEFAULT_MAX_BUFFER_BYTES = ~16 s PCM)
  - Drops oldest excess bytes safely and tracks dropped_bytes
         |
VAD & Resampling (utils/audio_utils.py)
  - Detects voice activity and trims silence
  - Resamples 48 kHz stereo -> 16 kHz mono WAV (unique temp file)
  - Always cleans temp WAV in finally blocks (including cancellations)
         |
STTQueueManager (utils/stt_queue.py)
  - Single lazy Whisper base model (free, local CPU by default)
  - Strict 1-worker serialization (no kv_cache thread races)
  - Queue cap, staleness check, overload hysteresis
         |
IntentProcessor (modules/intent_processor.py)
  - Regex intent extraction with negation guards and word boundaries
         |
VoiceCommandHandler (modules/voice_commands.py)
  - Propagates guild_id explicitly into MusicPlayer
```

### Transcription Modes

| Mode | Configuration | Cost | Network |
|---|---|---|---|
| Local Whisper (`base`) | `WHISPER_USE_API=false` (default) | Free | Offline after model download |
| OpenAI API (`whisper-1`) | `WHISPER_USE_API=true` + `OPENAI_API_KEY` | Pay per use | Required (falls back to local on error) |

---

## Real-Time Translation Pipeline (`translator/`)

```text
Authorized speaker PCM (48 kHz stereo int16)
         |
TranslatorAudioSink (translator/audio_sink.py)
  - active_users allow-list (set() = capture nobody, never widened to None)
  - Bounded buffer (DEFAULT_MAX_BUFFER_BYTES = ~10 s PCM/user)
  - Thread-safe callback dispatch via loop.call_soon_threadsafe(...)
  - Silence segmentation (SILENCE_SECONDS = 0.8, MAX_SPEECH_SECONDS = 8.0)
         |
STTQueueManager (shared Whisper base instance)
  - Auto-detects spoken language
  - Optional user prompt context (only when history opt-in is enabled)
         |
Translator (translator/translate.py — deep-translator)
  - Applies personal glossary pre- and post-translation
         |
TTS (translator/tts.py — edge-tts)
  - Synthesizes speech into unique temp MP3s (cleaned in finally blocks)
  - Respects VoiceSessionManager playback arbitration (music has priority)
         |
Discord VoiceClient + text embed summary
```

### Revocation & Cancellation Guarantees
- Removing a user or ending a session invalidates in-flight job tokens before synthesis and before persistence.
- Opting out of history (`/translate history_optin enabled:False`) re-checks consent atomically inside SQLite at write time, preventing in-flight translations from saving after revocation.
- `TranslatorSession.start()` rolls back sink ownership and session state if `acquire_sink()` fails.

---

## Offline Audio Validation Performed (ARM64)

Prior to live Discord testing, the following components were exercised offline on Oracle Cloud ARM64 with real installed libraries (`discord.py 2.5.2`, `voice-recv 0.4.2a145`, `numpy 2.2.4`, `torch 2.6.0`, FFmpeg `7.0.2-static`, and cached Whisper `base`):
- `DiscordAudioSink` and `TranslatorAudioSink` inheritance from real `voice_recv.AudioSink`.
- Cross-thread `write()` from a real `threading.Thread` dispatched via `call_soon_threadsafe` into the asyncio loop.
- Rejection of unauthorized user packets.
- `48 kHz -> 16 kHz` resampling, VAD, and FFmpeg `WAV -> Opus/Ogg -> WAV` transcoding.
- Concurrent submission of two synthetic `3.0 s` audio requests through `STTQueueManager` with `0` errors (see [docs/BENCHMARKS.md](BENCHMARKS.md)).
