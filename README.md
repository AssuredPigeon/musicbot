# Sewy — Voice-Controlled Discord Music Bot

> **Status: Beta (Development Release — Gate 0A)**
>
> Core architecture, concurrency hardening, privacy controls, regression suite (`61/61`), and GitHub Actions CI are complete. **Discord DAVE (E2EE) live voice validation is currently in progress** — do not treat this release as stable or production-validated yet.

[![Gate 0A Regression Tests](https://github.com/AssuredPigeon/musicbot/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/AssuredPigeon/musicbot/actions/workflows/tests.yml)
![Status](https://img.shields.io/badge/status-beta%20(development)-orange)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![Tests](https://img.shields.io/badge/regression%20tests-61%20passing-brightgreen)

**Sewy** is a modular Discord bot for music playback, hands-free voice command control (OpenAI Whisper), and real-time speech-to-speech translation. Engineered as a backend systems project with explicit async concurrency guarantees, single-instance serialized speech inference, privacy-by-default persistence, and automated regression testing.

---

## Documentation Index

| Document | Scope |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Module layout, `VoiceSessionManager`, `STTQueueManager`, playback arbitration, and shutdown lifecycle |
| [Voice Processing](docs/VOICE_PROCESSING.md) | Audio capture sinks, VAD/resampling, Whisper queue, real-time translation pipeline, and **DAVE (E2EE) status** |
| [Benchmarks](docs/BENCHMARKS.md) | Pre-refactor baseline diagnostics vs. preliminary offline post-refactor ARM64 validation (separate experimental conditions) |
| [Testing & CI](docs/TESTING.md) | 61-test regression matrix, GitHub Actions workflow, ARM64 real-dependency verification, and offline vs. live scope |
| [Security & Privacy](docs/SECURITY.md) | Capture authorization, log hygiene, opt-in SQLite history with atomic migrations, and loopback `/transcription` hardening |
| [Roadmap](docs/ROADMAP.md) | Remaining validation work for Sewy (DAVE compatibility, live Discord verification, final benchmarks) |
| [Changelog](CHANGELOG.md) | Gate 0A engineering milestones and Beta release notes |

---

## Known Limitations (Beta)

- **Discord DAVE (E2EE) voice validation in progress:** Discord enforces DAVE end-to-end encryption on voice calls (since March 1, 2026). `requirements.txt` is currently pinned to `discord.py==2.5.2` and `discord-ext-voice-recv==0.4.2a145` while live outbound and inbound DAVE compatibility are being evaluated. See [docs/VOICE_PROCESSING.md](docs/VOICE_PROCESSING.md#discord-dave-e2ee-compatibility-status) for details.
- **Offline vs. live validation:** Automated tests (`61/61`) and ARM64 offline audio/Whisper checks pass, but live Discord RTP/Opus playback, inbound DAVE voice commands, `edge-tts` delivery, and sustained multi-user sessions are **not yet validated**.
- **Preliminary benchmarks only:** Post-refactor ARM64 measurements were collected offline with synthetic audio under conditions different from the initial diagnostic baseline; final head-to-head benchmarks are pending. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **No paid API keys required by default:** Local Whisper (`base`) runs on CPU without external transcription APIs; OpenAI API mode is opt-in.

---

## Features

| Feature | Details |
|---|---|
| **Voice commands** | Control music playback by speaking — local Whisper (`base`) with single-instance serialized queue |
| **Music playback** | YouTube search, Spotify metadata lookup, URL playback, per-guild isolated queues |
| **Playback arbitration** | Explicit music-over-TTS ownership tokens, preemption windows, and deferred disconnects |
| **Authorized audio capture** | Per-user `AudioSink` allow-lists with bounded byte buffers and thread-safe event-loop dispatch |
| **LRU audio cache** | Avoids redundant downloads while protecting in-use audio files until playback threads finish |
| **Real-time translation** | Speech-to-speech pipeline (`Whisper` -> `deep-translator` -> `edge-tts`) with personal glossaries |
| **Privacy-by-default history** | Translation history is **opt-in** (`save_history = 0` by default) with atomic SQLite migration and purge |
| **Hardened internal endpoint** | Loopback-only Flask `/transcription` API with fail-closed shared-token auth (`X-Transcription-Token` via `hmac.compare_digest`), caps, and idempotency ledger |
| **Automated regression suite** | `61` concurrency, lifecycle, privacy, and security tests enforced by GitHub Actions (Python `3.10` & `3.11`) |

---

## Architecture Overview

```text
+-------------------------------------------------------------------+
|                        Discord Gateway                            |
|                  (discord.py / WebSocket)                         |
+-------------------------------+-----------------------------------+
                                |
                   +------------v------------+
                   |       Bot Client        |  modules/bot_client.py
                   |   Slash + Prefix cmds   |  main.py (coordinated shutdown)
                   +----+---------------+----+
                        |               |
       +----------------v---+       +---v--------------------+
       | VoiceSessionManager|       |    STTQueueManager     |
       | utils/             |       |    utils/stt_queue.py  |
       | - VC lifecycle     |       | - Single lazy Whisper  |
       | - Sink ownership   |       | - Serialized worker    |
       | - Playback arbiter |       | - Overload hysteresis  |
       | - Deferred disc.   |       | - Lag / RTF telemetry  |
       +---+------------+---+       +---+----------------+---+
           |            |               ^                ^
   +-------v------+   +-v---------------+-+   +----------+---------+
   | MusicPlayer  |   |   Voice Pipeline  |   | Translator Session |
   | modules/     |   | modules/          |   | translator/        |
   | Queue / LRU  |   | DiscordAudioSink  |   | TranslatorAudioSink|
   | Spotify / YT |   | VoiceReceiver     |   | deep-translator    |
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

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env with your credentials

# 5. Run the bot
python main.py
```

### Running the Regression Suite

```bash
# Requires real flask and aiosqlite for full coverage
pip install "flask>=3.0,<4" "aiosqlite>=0.20,<1"
python -m unittest discover -s tests -v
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
| `"reproduce Shape of You"` | Play `"Shape of You"` |
| `"pausa"` | Pause playback |
| `"continua"` | Resume playback |
| `"salta"` | Skip current song |
| `"deten la musica"` | Stop and disconnect |
| `"volumen 70"` | Set volume to 70% |
| `"muestra la cola"` | Show queue |
| `"deten escucha"` | Deactivate voice command mode |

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

# Speech-to-Text (local Whisper by default; OpenAI API optional)
WHISPER_USE_API=false
OPENAI_API_KEY=your_openai_api_key_here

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

Sewy is designed to run on a constrained **Oracle Cloud ARM64** VM (`2 vCPUs`, `~11.7 GB RAM`, `4 GB swap`, `Oracle Linux Server 8.10`) under **PM2** with a configured memory restart threshold (`max_memory_restart: "1G"` in `musicbot_pm2.json`).

```bash
pm2 start musicbot_pm2.json
pm2 status
pm2 logs discord-musicbot
```

> Live deployment of the Gate 0A Beta release is intentionally deferred until Discord DAVE (E2EE) validation is completed.

---

## License & Status

Developed by AssuredPigeon as **Sewy**, a Beta voice-controlled Discord music bot. Production stability claims are withheld until live DAVE voice validation and comparative benchmarks are complete.
