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
- **Memory & wiping:** Voice command capture runs in RAM without writing temp WAVs during **local STT** (`WHISPER_USE_API=false`). Explicit `WHISPER_USE_API=true` creates a temporary WAV file that is removed in a `finally` block. `zero_bytearray()` and `zero_numpy_array()` perform best-effort `0x00` wiping of application-owned mutable buffers.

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

- NFC-first Unicode normalization (`normalize_spanish_text()`) removes accents while strictly preserving `ñ`/`Ñ` in both NFC and NFD inputs.
- Supports digits and spoken Spanish numbers (`0`–`100`) via `parse_spanish_number()`, rejecting negatives, decimals (including leading-separator decimals such as `.99`, `,5`, `.75`), and values above `100` without falling through to `play_song` or clamping invalid inputs to max volume. Structural volume precedence covers courteous/verb variants (`pon`, `ponme`, `puedes poner`, `podrías poner`, infinitives) and STT punctuation (`:`, `,`, `;`), while explicit song searches (e.g. `"Reproduce la canción Volumen 50"`) remain routed to `play_song`. Both `VoiceCommandHandler` and `MusicPlayer._process_basic_voice_command()` enforce matching `0`–`100` integer bounds defensively.
- Evaluates initial negation guards first (including `queue`/`help` verbs such as `enseñar`, `mostrar`, `querer`, `necesitar`, `decir`, and `ayudar`), then explicitly delimited song titles (`"..."` and `«...»`, so e.g. `'Reproduce "Olvídalo"'` and `'Reproduce "Mejor No"'` succeed while `'No reproduzcas "Olvídalo"'` stays `unknown`), then trailing cancellation guards, then control intents (`volume`, `pause`, `resume`, `skip`, `stop`, `queue`, `help`), and finally unquoted `play_song`.
- Supports deterministic natural Spanish `help` and `queue` expressions (singular/plural `comando`/`comandos`, `ayúdame`, explicit help/command requests, bot-capability questions, enclitic `muéstrame`/`enséñame`/`dame`, `lista de reproducción`, and musical-noun-anchored queue queries such as `"¿Qué canciones siguen?"` / `"¿Qué canciones hay pendientes?"` / `"¿Qué canciones tenemos?"`). Read-only next-song queries (`"¿Cuál es la siguiente canción?"`, `"¿Qué canción sigue?"`) map strictly to `queue` and never execute `skip`, whereas imperative `"Siguiente canción"` / `"Salta"` / `"Cambia de canción"` continue executing `skip`. Ambiguous unanchored expressions (`"qué sigue"`, `"qué tenemos para escuchar"`, bare `"qué hay"`, bare `"qué tenemos"`, bare `"qué puedo hacer"`) are deliberately excluded (`unknown`), with no fuzzy matching or bare-stem acceptance.
- Restricts `toca`/`tocar` to explicit musical markers (`"toca la canción ..."`) to avoid non-musical colloquial meanings.
- Strips optional leading/trailing courtesy phrases coherently before validating empty or incomplete structural targets (e.g. `"Pon la canción, por favor"`, `"Pon la canción de"`, `"Pon la música"`).
- Applies initial negation guards and conservative trailing cancellation guards (`"mejor no"`, `"olvídalo"`, `"déjalo así"`, `"y no reproduzcas nada"`) while preserving embedded negations inside song titles (`"pon la de no me dejes"`, `"reproduce No Woman No Cry"`, `"pon No me olvides"`).
- Preserves leading `"De"` after `"la canción"` in unquoted play commands (so `"Pon la canción De Música Ligera"` retains `"de música ligera"`), as well as parentheses, hyphens, apostrophes, accents, and `ñ`.
- **Known rule-based limitations:**
  - Unquoted ambiguous inputs cannot guarantee absolute literal entity preservation: without quotes or capitalization, lowercase `"la canción de <x>"` cannot distinguish a title starting with `"De"` from a preposition before an artist (so unquoted `"de"` is kept), and titles ending in/matching cancellation phrases require quotes (`"..."` or `«...»`).
  - Colloquial phrases using bare `"pon"` (such as `"pon atención"` or `"pon la mesa"`) remain an inherent ambiguity of a lightweight public regex parser and are intentionally not enumerated as ad-hoc exceptions.
- Sanitizes internal error logs to exception class names only.

---

## Real-Time Translation Pipeline (`translator/`)

- Authorized-only `TranslatorAudioSink` with per-user monotonic `consent_gen`, bounded byte budgets (including in-flight `ndarray.nbytes`), and coalesced single-drainer dispatch queue.
- Revoking a user or ending a session invalidates in-flight job tokens before inference (including post-`load()` barrier), before TTS synthesis, and before SQLite persistence.
- Opting out of history (`/translate history_optin enabled:False`) re-checks consent atomically inside SQLite at write time.
- Exceptions raised inside `_on_speech()` are logged by exception class name only.

---

## Opt-In Diagnostic Telemetry (`utils/voice_telemetry.py` & `utils/help_diagnostics.py`)

Both diagnostic facilities are **disabled by default** and introduce no functional change to authorization, revocation, VAD, DAVE, DSP, STT decoding, prompts, classification, or command dispatch:

| Environment Variable | Default | Purpose |
|---|---|---|
| `VOICE_TELEMETRY_ENABLED` | `false` | Emits one structured `INFO` summary per utterance (`event=voice_utterance_telemetry`) and per user session end (`event=voice_session_telemetry`) covering transport, sink, segmentation, preprocessing, and STT timing deltas. |
| `VOICE_HELP_DIAGNOSTICS_ENABLED` | `false` | Independent structural diagnostics (`event=voice_help_diagnostic`) reporting `parser_stage`, `char_len`, `token_count`, decoder numeric metadata (`avg_logprob`, `no_speech_prob`, `compression_ratio`), closed-vocabulary booleans (`has_help_stem`, `has_bot_token`, `has_music_stem`, `has_negation_token`), and bucketed signals (`prompt_overlap_bucket`, `help_edit_dist_bucket`). |

### Privacy & Lifecycle Guarantees
- **Diagnostic telemetry scope (vs. legacy app logs):** Structured diagnostic events on `musicbot.voice_telemetry` never include literal transcripts, fragments, queries, URLs, audio bytes, transcript hashes, `user_id`, `ssrc`, raw packet payloads, or exception messages (`str(exc)`). Correlation uses ephemeral per-session counters (`session_token`, `participant_slot`, `consent_gen`, `utterance_idx`). Note that general legacy application logs (for example in `modules/voice_processor.py`) still include `user_id`; this diagnostic guarantee applies strictly to the telemetry logger.
- **Revocation-first non-blocking dispatch (`P1.26`):** `revoke_user()`, reauthorization, `_handle_revoked()`, and `cleanup()` always neutralize logical, transport, and sink authorization and wipe application-owned buffers to `0x00` independently of diagnostic extraction (failures inside `_build_user_stats_locked()` or `_build_snapshot_locked()` never skip buffer wiping, decoder resets, sink revocation, or cleanup of subsequent users). All three diagnostic event types (`voice_session_telemetry`, `voice_utterance_telemetry`, `voice_help_diagnostic`) share one lazy, bounded (`maxsize=256`, drop-newest) daemon queue (`sewy-voice-telemetry`). Help and utterance events are sanitized into plain JSON strings before enqueuing (zero raw text, prompts, audio, live user objects, or closures capturing them), and caller error paths never acquire logging handler locks. Slow or failing logging never blocks consent revocation or the event loop. No background thread is created when telemetry is disabled.
- **Non-destructive snapshots, global validity & user attribution availability (`P1.27`):** Cumulative counters on `ConsentTransportGate` and `DiscordAudioSink` are never reset destructively. Every transport/sink delta separates global window validity (`baseline_valid`, `delta_status`: `ok`, `missing_current`, `missing_baseline`, `transport_changed`, `session_changed`, `sink_changed`, `generation_changed`, `counter_reset`) from individual attribution availability (`user_attribution_valid`, `user_attribution_status`: `ok`, `user_absent_both`, `user_appeared`, `user_disappeared`, or the global invalid status). When the global window is valid but individual attribution is unavailable, global metrics remain populated while individual and derived metrics (`gate_user_fwd_pkts`, `gate_user_fwd_bytes`, `gate_other_auth_fwd_pkts`, `gate_user_policy_drops`, `gate_user_post_reset_drops`, `sink_pcm_callbacks`, `sink_pcm_bytes`, `sink_pcm_duration_ms`, `rtp_to_pcm_cb_diff`) emit `null` rather than misleading zeros. `rtp_to_pcm_cb_diff` is computed only when both transport and sink report valid global windows **and** valid individual user attribution.
- **Scoped attribution & pre-DSP measurement window (`P2.12`):** Participant session summaries report strictly per-user `user_segmenter_totals` without mixing global segmenter counts (`global_segmenter_totals` stays `null` unless explicitly provided). Utterance transport/sink snapshots are taken immediately after utterance extraction and **before** asynchronous DSP (`measurement_window.snapshot_point = "pre_dsp_post_extract"`), avoiding bleed from subsequent utterances arriving during DSP.
- **No hot-path logging & bounded memory:** No log writes occur per packet. Per-user diagnostic records live strictly in memory, are scoped to active sessions, and are cleared immediately upon revocation or session cleanup. Telemetry failures are isolated and never affect pipeline output.

### Known Observability Limits
- **RTP-to-PCM correspondence:** `rtp_to_pcm_cb_diff` compares forwarded transport packets against `DiscordAudioSink.write()` callbacks. It highlights observable discrepancies but cannot pinpoint drops inside external jitter buffering, DAVE decryption, or Opus decoding on its own.
- **Inferred vs. observed DTX:** `dtx_observed_available` is `false` because upstream receive dependencies do not expose raw DTX comfort-noise signaling separately from inter-packet timing gaps (`temporal_gap_count` / `dtx_inferred_gap_count`).
- **Pre-roll & onset:** `pre_roll_bytes_used == 0` is normal after silence under DTX. Confirmation frames in `AudioSegmenter.onset_buf` are preserved inside the emitted utterance rather than discarded, and `noise_spikes_rejected` can increment when incomplete onset frames are moved into `pre_roll` rather than dropped.
- **Non-attributable drops:** Global counters such as `dropped_unknown_ssrc` or `dropped_unauthorized` indicate drops occurred in the window, not necessarily that they belonged to the evaluated utterance.
