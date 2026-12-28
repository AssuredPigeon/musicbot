# Voice Processing Pipeline — Sewy (`0.2.0-beta.2` Candidate)

Sewy provides two audio-input pipelines backed by shared voice-session arbitration, unified DSP/segmentation helpers, and a single serialized STT engine:

1. **Voice Command Pipeline** (`modules/voice_receiver.py` → `utils/audio_segmentation.py` → `utils/stt_queue.py` → `modules/intent_processor.py` → `modules/voice_commands.py`)
2. **Real-Time Translation Pipeline** (`translator/audio_sink.py` → `utils/audio_segmentation.py` → `utils/stt_queue.py` → `translator/translate.py` → `translator/tts.py`)

---

## Discord DAVE (E2EE) Compatibility Status

> **Current Status: Integrated in `0.2.0-beta.2` candidate — live end-to-end validation pending.**

Discord enforces **DAVE (Discord Audio & Video End-to-End Encryption)** on voice calls (since March 1, 2026).

| Layer | Repository Pin | Status |
|---|---|---|
| **Discord client (outbound voice)** | `discord.py[voice]==2.7.1` + `davey==0.1.7` | Integrated in `requirements.txt` (`davey 0.1.7` pinned; `0.2.1` broke handshake). Verified in CI; candidate live test pending. |
| **Audio receive (`voice_recv`)** | Optional `requirements-voice-recv.txt` (PR #65) | Installed optionally with `--no-deps`; guarded by `utils/dave_guard.py` (fail-closed decryption + DAVE readiness check). Verified offline in CI; candidate live test pending. |
| **Music-only operation** | `requirements.txt` only | Functions with standard `discord.VoiceClient` when `voice_recv` is not installed. |

---

## Shared DSP & Speech Segmentation

- **Resampling (`utils/audio_utils.py`):** Overflow-safe `int16` stereo → mono `float32` conversion and antialiased polyphase resampling via `scipy.signal.resample_poly` (`48 kHz → 16 kHz`).
- **Segmentation (`utils/audio_segmentation.py`):** `AudioSegmenter` tracks VAD onset frames, pre-roll buffer, trailing silence, maximum utterance length, and DTX gaps consistently across voice commands and translation.
- **Memory & wiping:** Voice command capture runs in RAM without writing temp WAVs during local STT. `zero_bytearray()` and `zero_numpy_array()` perform best-effort `0x00` wiping of application-owned mutable buffers.

---

## Configurable Local STT Backends (`utils/stt_backends.py` & `utils/stt_queue.py`)

| Setting | Default | Description |
|---|---|---|
| `STT_BACKEND` | `auto` | `auto` (uses `faster_whisper` if installed, else `openai_whisper`), `faster_whisper`, or `openai_whisper`. Explicit missing backend fails closed. |
| `STT_MODEL_SIZE` / `STT_MODEL_PATH` | `base` / empty | Model size or local filesystem path |
| `STT_DEVICE` / `STT_COMPUTE_TYPE` | `cpu` / `int8` | Compute device and quantization type (`faster_whisper`) |
| `STT_CPU_THREADS` | `2` | CPU worker threads for `faster_whisper` |
| `STT_BEAM_SIZE` / `STT_BEST_OF` | `1` / `1` | Greedy single-pass decoding defaults (`best_of` omitted on `openai_whisper` when `temperature=0.0`) |
| `STT_TEMPERATURE` | `0.0` | Deterministic decoding temperature |
| `STT_CONDITION_ON_PREVIOUS_TEXT` | `false` | Disables cross-utterance conditioning |
| `STT_VAD_FILTER` | `false` | Disabled by default since audio is already segmented by `AudioSegmenter` |
| `STT_LOCAL_FILES_ONLY` | `false` | When `true`, enforces fail-closed offline loading without network downloads in **both** `faster_whisper` and `openai_whisper` |
| `STT_DOWNLOAD_ROOT` | empty | Optional custom local model cache directory |

### Key STT Guarantees
- **Optional `faster-whisper`:** Base installations and CI run cleanly without `faster-whisper`. Install via `pip install -r requirements-faster-whisper.txt` (includes Python `3.10` upper-bound constraints compatible with Oracle Linux 8 ARM64 / `glibc 2.28`).
- **No automatic external API fallback:** When `WHISPER_USE_API=false`, local STT failures **never** fall back to the OpenAI API.
- **Consumer parameter isolation:** Voice commands pass `language="es"` with the Spanish music command prompt; translator passes `language=None` (auto-detect) and optional personal glossary prompt only when history opt-in is enabled.
- **Worker-thread generator consumption:** `faster-whisper` lazy segment generators are fully consumed inside the worker thread before returning to the event loop.
- **Separated timings:** `STTResult` and observability metrics report `model_load_s`, `queue_wait_s`, `inference_s` (`latency_s`), and `total_s` separately.

---

## Voice Command Parsing (`modules/intent_processor.py`)

- Unicode normalization (`normalize_spanish_text()`) removes accents while strictly preserving `ñ`.
- Supports digits and spoken Spanish numbers (`0`–`100`) via `parse_spanish_number()`.
- Evaluates control intents (`volume`, `pause`, `resume`, `skip`, `stop`, `queue`, `help`) before `play_song` to avoid misclassifying commands like `"pon el volumen a 50"`.
- Accepts optional leading/trailing courtesy phrases (e.g. `"por favor"`, `"oye"`, `"sewy"`).
- Applies negation guards at utterance start while preserving embedded negations inside song titles (`"pon la de no me dejes"`, `"reproduce No Woman No Cry"`).
- Preserves accents, `ñ`, hyphens, and apostrophes in song/artist entities.
- Drops the legacy permissive keyword fallback so conversational phrases do not trigger unintended `play_song` actions.
- Sanitizes internal error logs to exception class names only.

---

## Real-Time Translation Pipeline (`translator/`)

- Authorized-only `TranslatorAudioSink` with per-user monotonic `consent_gen`, bounded byte budgets (including in-flight `ndarray.nbytes`), and coalesced single-drainer dispatch queue.
- Revoking a user or ending a session invalidates in-flight job tokens before inference (including post-`load()` barrier), before TTS synthesis, and before SQLite persistence.
- Opting out of history (`/translate history_optin enabled:False`) re-checks consent atomically inside SQLite at write time.
- Exceptions raised inside `_on_speech()` are logged by exception class name only.
