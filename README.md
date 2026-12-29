# Sewy — Voice-Controlled Discord Music Bot

> **Status: `0.2.0-beta.2` Candidate (Development Release — Blocks A–D)**
>
> DAVE voice integration (`discord.py 2.7.1` + `davey 0.1.7` + fail-closed guard), DSP resampling & endpointing, configurable local STT backends (`openai_whisper` / optional `faster-whisper`), Spanish command normalization, layered anomalous-transcript & music-query containment (`P1.22`, incl. structural outer-delimiter vs. internal-credential parsing, Discord Markdown wrapped/embedded/malformed URL & nested-credential rejection, and NFC consistency), cross-block stabilization (`P0.13`–`P0.17`, `P1.17`–`P1.20`, `P1.24`, `P2.7`–`P2.9`, `P2.13`→`P1` deterministic `BarrierSocketReader` lifecycle, atomic `acquire_for_commit()`, & generation-scoped selective invalidation), `281` base automated tests (`288` with real `voice_recv` PR #65, `284` with optional `faster-whisper`), and **6 GitHub Actions CI jobs** are complete on the development branch. **Live Discord + Oracle ARM64 validation is still pending** — do not treat this candidate as stable or production-validated yet.

[![Regression Tests (Gate 0A + Blocks A-D)](https://github.com/AssuredPigeon/musicbot/actions/workflows/tests.yml/badge.svg?branch=dev/voice-dave-integration)](https://github.com/AssuredPigeon/musicbot/actions/workflows/tests.yml)
![Status](https://img.shields.io/badge/status-0.2.0--beta.2%20candidate-orange)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![Tests](https://img.shields.io/badge/base%20tests-281%20passing-brightgreen)

**Sewy** is a modular Discord bot for music playback, hands-free voice command control (local Whisper / optional `faster-whisper`), and real-time speech-to-speech translation. Engineered with explicit async concurrency guarantees, single-instance serialized speech inference, privacy-by-default persistence, sanitized error handling, and automated CI regression testing.

---

## Documentation Index

| Document | Scope |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Module layout, `VoiceSessionManager`, `STTQueueManager`, `STTBackend` abstraction, `AudioSegmenter`, and shutdown lifecycle |
| [Voice Processing](docs/VOICE_PROCESSING.md) | DAVE (E2EE) status, `resample_poly` & endpointing/DTX, configurable local STT backends, Spanish `IntentProcessor`, and translation pipeline |
| [Benchmarks](docs/BENCHMARKS.md) | Pre-refactor diagnostic baseline vs. preliminary offline ARM64 measurements (separate experimental conditions) |
| [Testing & CI](docs/TESTING.md) | `281`/`288`/`284`-test regression matrix, 6-job GitHub Actions workflow, optional real-package checks, and offline vs. live boundary |
| [Security & Privacy](docs/SECURITY.md) | DAVE fail-closed guard, per-user consent generations, thread-safe `0x00` buffer ownership, sanitized errors, offline mode, and `/transcription` hardening |
| [Roadmap](docs/ROADMAP.md) | Status of `0.2.0-beta.2` candidate and remaining consolidated review / live Discord + ARM64 validation steps |
| [Changelog](CHANGELOG.md) | Release notes for `0.2.0-beta.2` (Candidate), `0.2.0-beta.1`, and `0.1.0` |

---

## Known Limitations (`0.2.0-beta.2` Candidate)

- **Live Discord & Oracle ARM64 validation pending:** Automated tests (`281` base / `288` real `voice_recv` PR #65 / `284` optional `faster-whisper` suites across Python `3.10` and `3.11`) pass in CI, including real `discord.py 2.7.1`, `davey 0.1.7`, optional `discord-ext-voice-recv` PR #65, and optional `faster-whisper` API signature checks. End-to-end live Discord RTP/Opus playback, inbound DAVE voice commands, `edge-tts` delivery, and sustained multi-user sessions on Oracle ARM64 are **not yet validated for this candidate**.
- **Rule-based Spanish parser limitations:** Colloquial non-musical phrases starting with bare `"pon"` (such as `"pon atención"` or `"pon la mesa"`) remain a known ambiguity of the public regex command parser. Ambiguous unquoted song titles (such as titles matching cancellation phrases or distinguishing leading `"De"` from a preposition) cannot guarantee literal extraction without delimiters (`"..."` or `«...»`).
- **Optional dependencies for voice receive and accelerated STT:** Core music playback runs with `requirements.txt` alone. Voice reception (`/listen` and `/translate`) requires the optional `requirements-voice-recv.txt`, and CTranslate2 INT8 STT requires the optional `requirements-faster-whisper.txt`.
- **No automatic fallback to paid external APIs:** When `WHISPER_USE_API=false` (default), Sewy **never** falls back from a local STT backend to the OpenAI API. Missing optional backends fail closed locally.
- **Preliminary benchmarks only:** Post-refactor ARM64 measurements in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) were collected offline under conditions different from the initial diagnostic baseline; final controlled head-to-head benchmarks remain pending.
- **No release published yet:** `0.2.0-beta.2` is currently a development candidate awaiting consolidated review before tagging or merging.

---

## Features

| Feature | Details |
|---|---|
| **DAVE-compatible voice stack** | `discord.py[voice]==2.7.1` + pinned `davey==0.1.7` + fail-closed DAVE decryption guard (`utils/dave_guard.py`) |
| **DSP & speech endpointing** | Antialiased `scipy.signal.resample_poly` (`48 kHz -> 16 kHz`), VAD onset/pre-roll/trailing-silence segmentation, DTX gap handling (`utils/audio_segmentation.py`) |
| **Configurable local STT** | Discord-agnostic `STTBackend` interface (`auto`, `faster_whisper`, `openai_whisper`) with single lazy load, serialized worker, separated timings, and zero automatic external API fallback |
| **Spanish voice commands** | Unicode normalization preserving `ñ`, spoken Spanish numbers (`0`–`100`), negation guards, courtesy prefix/suffix handling, and reduced false `play_song` triggers |
| **Music playback & arbitration** | YouTube search, Spotify metadata, URL playback, per-guild queues, LRU cache protection, music-over-TTS ownership tokens, and deferred disconnects |
| **Real-time translation** | Speech-to-speech pipeline (`STT` -> `deep-translator` -> `edge-tts`) with per-user consent generations, bounded dispatch queues, and personal glossaries |
| **Privacy by default** | RAM-only voice commands during **local STT** (explicit `WHISPER_USE_API=true` writes a temporary WAV removed in `finally`), best-effort `0x00` wiping with thread-safe worker buffer ownership, sanitized STT exceptions/logs, and opt-in SQLite history (`save_history = 0`) |
| **Hardened internal endpoint** | Loopback-only Flask `/transcription` API with fail-closed `X-Transcription-Token` auth (`hmac.compare_digest`), caps, intent allow-list, and idempotency ledger |
| **Automated CI** | `6` GitHub Actions jobs across Python `3.10` & `3.11`: base (no optional `faster-whisper`/`voice_recv`), real `voice_recv` PR #65, and real `faster-whisper` API check |

---

## Architecture Overview

```text
+----------------------------------------------------------------------+
|                          Discord Gateway                             |
|                (discord.py 2.7.1 + davey 0.1.7)                      |
+----------------------------------+-----------------------------------+
                                   |
                      +------------v------------+
                      |       Bot Client        |  modules/bot_client.py
                      |   Slash + Prefix cmds   |  main.py (coordinated shutdown)
                      +----+---------------+----+
                           |               |
          +----------------v---+       +---v--------------------+
          | VoiceSessionManager|       |    STTQueueManager     |
          | utils/             |       |    utils/stt_queue.py  |
          | - VC lifecycle     |       | - STTBackend interface |
          | - DAVE ready guard |       | - Generation-scoped    |
          | - Sink ownership   |       |   shutdown & restart   |
          | - Playback arbiter |       | - Exclusive worker     |
          | - Deferred disc.   |       |   buffer ownership     |
          +---+------------+---+       | - Sanitized errors     |
              |            |           +---+----------------+---+
      +-------v------+   +-v---------------+-+   +----------+---------+
      | MusicPlayer  |   |   Voice Pipeline  |   | Translator Session |
      | modules/     |   | modules/          |   | translator/        |
      | Queue / LRU  |   | DiscordAudioSink  |   | TranslatorAudioSink|
      | Spotify / YT |   | AudioSegmenter    |   | deep-translator    |
      | History DB   |   | IntentProcessor   |   | edge-tts           |
      +--------------+   | VoiceCmdHandler   |   | SQLite (opt-in)    |
                         +---------+---------+   +--------------------+
                                   ^
                         +---------+---------+
                         | Flask Endpoint    |  modules/transcription_server.py
                         | 127.0.0.1:5050    |  X-Transcription-Token + 16 KB cap
                         +-------------------+
```

For full invariants, lock hierarchy, state machines, and shutdown ordering, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Getting Started

### Prerequisites

- Python `3.10` or `3.11`
- FFmpeg installed and available on `PATH`
- A Discord application with a bot token ([Discord Developer Portal](https://discord.com/developers/applications))
- Spotify app credentials ([Spotify for Developers](https://developer.spotify.com/dashboard))

### Local Installation

```bash
# 1. Clone the repository
git clone https://github.com/AssuredPigeon/musicbot.git
cd musicbot

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 3. Install base dependencies (music playback + local openai-whisper)
pip install -r requirements.txt

# 4. Optional: enable voice reception (/listen and /translate)
pip install --no-deps -r requirements-voice-recv.txt

# 5. Optional: enable accelerated local faster-whisper (CTranslate2 INT8)
pip install -r requirements-faster-whisper.txt

# 6. Configure environment variables
cp .env.example .env
# Edit .env with your credentials

# 7. Run the bot
python main.py
```

### Running the Regression Suite

```bash
pip install "flask>=3.0,<4" "aiosqlite>=0.20,<1" "discord.py[voice]==2.7.1" "davey==0.1.7" "numpy>=1.24.0" "scipy>=1.10.0"
python -m unittest discover -s tests -p "test_*.py" -v
```

### Docker

```bash
docker build -t sewy-musicbot .
docker run --env-file .env sewy-musicbot
```

---

## Commands

### Music & Voice Slash Commands

| Command | Description |
|---|---|
| `/play <song>` | Search and play a song (YouTube / Spotify / URL) |
| `/skip` | Skip to the next song |
| `/stop` | Stop playback and disconnect |
| `/join` | Join your voice channel |
| `/listen` | Activate authorized voice command capture for your user |
| `/stop_listen` | Deactivate voice command capture |
| `/recommend` | Get personalized song recommendations |
| `/ping` | Check bot latency |
| `/cookies` | Check YouTube cookie status (owners only) |

### Translation Slash Commands (`/translate`)

| Command | Description |
|---|---|
| `/translate join` | Join your voice channel and start real-time voice translation |
| `/translate leave` | Leave translation mode (destroys session when last user leaves) |
| `/translate lang <code>` | Set your target listening language (e.g. `es`, `en`, `fr`, `de`, `ja`) |
| `/translate voice <name>` | Choose an `edge-tts` neural voice |
| `/translate voices <lang>` | List available `edge-tts` neural voices for a language |
| `/translate status` | View active translation session participants and target languages |
| `/translate history` | View recent translation history (only when explicitly opted in) |
| `/translate history_optin <enabled>` | Enable (`True`) or disable & purge (`False`) translation history storage |
| `/translate glossary_add <original> <corrected>` | Add a personal term correction rule |
| `/translate glossary_remove <original>` | Remove a personal correction rule |
| `/translate glossary_list` | List your personal glossary entries |

### Voice Commands (after `/listen`)

| Spoken example | Action |
|---|---|
| `"reproduce Niña Bonita"` | Play `"niña bonita"` (accents and `ñ` preserved) |
| `"pon la de no me dejes"` | Play song titles containing `"no"` |
| `"pausa"` / `"pausa la música, por favor"` | Pause playback |
| `"continúa la música"` / `"reanuda"` | Resume playback |
| `"salta"` / `"siguiente canción"` | Skip current song |
| `"detén la música"` / `"apaga la música"` | Stop playback |
| `"volumen 70"` / `"pon el volumen a setenta y cinco"` | Set volume (supports digits and Spanish words `0`–`100`) |
| `"sube el volumen al cien por ciento"` | Set volume to 100% |
| `"muestra la cola"` | Show queue |
| `"ayuda"` | List available voice commands |

---

## Configuration

Copy `.env.example` to `.env` and fill in your values:

```env
# Discord
BOT_TOKEN=your_discord_bot_token_here
BOT_PREFIX=!

# Spotify
SPOTIFY_CLIENT_ID=your_spotify_client_id_here
SPOTIFY_CLIENT_SECRET=your_spotify_client_secret_here

# Database
DATABASE_URL=sqlite:///musicbot.db

# Speech-to-Text (local by default; NEVER falls back automatically to external API)
WHISPER_USE_API=false
OPENAI_API_KEY=your_openai_api_key_here

# Optional local STT backend configuration
# Values: auto | faster_whisper | openai_whisper
# - auto: uses faster_whisper when installed, otherwise openai_whisper
# STT_BACKEND=auto
# STT_MODEL_SIZE=base
# STT_MODEL_PATH=
# STT_DEVICE=cpu
# STT_COMPUTE_TYPE=int8
# STT_CPU_THREADS=2
# STT_BEAM_SIZE=1
# STT_BEST_OF=1
# STT_TEMPERATURE=0.0
# STT_CONDITION_ON_PREVIOUS_TEXT=false
# STT_VAD_FILTER=false
# STT_LOCAL_FILES_ONLY=false  # true = fail-closed without network downloads in both backends
# STT_DOWNLOAD_ROOT=

# Internal loopback HTTP endpoint /transcription
# Empty = disabled (fail-closed, HTTP 503). Set a long random secret to enable.
TRANSCRIPTION_API_TOKEN=
```

> Never commit `.env` or `cookies.txt` to version control. Both are ignored in `.gitignore`.

---

## Cookie Management (YouTube)

YouTube may require authenticated cookies to avoid bot detection and rate limiting.

- Sewy checks cookie expiry on startup and re-checks periodically via `CookieMonitor`.
- Owners can inspect cookie status with `/cookies`.
- Renew cookies from a local workstation using `scripts/refresh_cookies.sh` after editing the script's connection variables.

---

## Deployment Notes (ARM64 / PM2)

Sewy is designed to run on a constrained **Oracle Cloud ARM64** VM (`2 vCPUs`, `~11.7 GB RAM`, `4 GB swap`, `Oracle Linux Server 8.10`, `glibc 2.28`) under **PM2** with a configured memory restart threshold (`max_memory_restart: "1G"` in `musicbot_pm2.json`).

- `requirements-faster-whisper.txt` includes Python `3.10` upper-bound markers for `onnxruntime` and `av` compatible with Oracle Linux 8 ARM64 (`glibc 2.28`).
- Live deployment of `0.2.0-beta.2` is intentionally deferred until consolidated review and live Discord validation are completed.

---

## License & Status

Developed by AssuredPigeon as **Sewy**, a Beta voice-controlled Discord music bot. Production stability claims are withheld until consolidated review, live DAVE voice validation, and controlled ARM64 benchmarks are complete.
