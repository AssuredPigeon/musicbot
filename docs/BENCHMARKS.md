# Benchmarks — Sewy (Diagnostic Baseline & Preliminary Offline Validation)

> **Important:** The two measurement sets below were captured under **different experimental conditions** (isolated diagnostic harnesses vs. `STTQueueManager` offline smoke test with synthetic audio). **No final percentage improvement is claimed yet.** Controlled head-to-head benchmarks on the live release are pending.

---

## Test Hardware & Environment (ARM64)

| Property | Value |
|---|---|
| Platform | Oracle Cloud ARM64 VM (`Oracle Linux Server 8.10`) |
| Kernel | `5.15.0-307.178.5.el8uek.aarch64` |
| CPU | `2` vCPUs (`Neoverse-N1`) |
| RAM / Swap | `11,671 MB` RAM / `4,095 MB` swap |
| Python / SQLite | Python `3.10.4` / SQLite `3.26.0` |
| FFmpeg | `7.0.2-static` |
| Process memory limit | PM2 `max_memory_restart: "1G"` |

---

## 1. Pre-Refactor Diagnostic Baseline (Phase -1)

Captured **before** Gate 0A refactoring to identify root causes of memory spikes, concurrency crashes, and latency bottlenecks.

### Whisper `base` — Isolated Process (`3.0 s` audio)

| Measurement | Observed Value |
|---|---|
| Python baseline RSS | `19.45 MB` |
| After imports (`numpy` + `torch` + `whisper`) | `247.29 MB` |
| Single loaded `base` model RSS | `623.55 MB` (`+376.26 MB`, load time `1.245 s`) |
| Single inference latency (p50) | `2.021 s` (`RTF 0.674`) |
| 2 threads sharing 1 model (no lock) | **`5/5` crashes** (`KeyError` on `kv_cache` hooks) |
| 2 separate model instances in parallel | `4.396 s` total, **`1,308.0 MB`** `VmRSS` / **`1,531.19 MB`** `VmHWM` |
| 2 requests serialized (1 instance + lock) | `4.355 s` total |

### Full-Stack Bot Memory Profile (Pre-Refactor)

| Stage | `VmRSS` | `VmHWM` |
|---|---|---|
| Full bot imports + 1st Whisper instance | `637.83 MB` | `698.36 MB` |
| With 2nd Whisper instance loaded | `985.81 MB` | `1,036.25 MB` |
| After 3 transcriptions | `1,006.71 MB` | — |

> Exceeding `1 GB` RSS triggered PM2's `max_memory_restart: "1G"` guardrail during dual-instance usage.

### Audio Preprocessing, Event Loop & SQLite Baseline

| Operation | p50 | p95 | Max |
|---|---|---|---|
| PCM `48 kHz -> 16 kHz` + VAD (`1.0 s` clip) | `0.892 ms` | `0.934 ms` | — |
| PCM `48 kHz -> 16 kHz` + VAD (`3.0 s` clip) | `2.655 ms` | `2.813 ms` | — |
| PCM `48 kHz -> 16 kHz` + VAD (`5.0 s` clip) | `4.436 ms` | `4.659 ms` | — |
| Event-loop jitter (`20 ms` ticks; FFmpeg + Whisper offloaded to executor) | `0.744 ms` | `1.162 ms` | `1.974 ms` |
| SQLite WAL `INSERT + COMMIT` | `1.302 ms` | `1.576 ms` | — |
| SQLite WAL indexed `SELECT` | `0.013 ms` | `0.019 ms` | — |

---

## 2. Preliminary Post-Refactor Offline Validation (Gate 0A — ARM64)

Captured offline on the same ARM64 class environment using `STTQueueManager` with the real cached Whisper `base` model and **2 concurrent synthetic `3.0 s` `440 Hz` tone requests**.

### Request Serialization & Timing

| Request | Condition | Queue Wait | Latency | RTF | Error |
|---|---|---:|---:|---:|---|
| Request 1 | Cold (triggers lazy model load) | `0.000 s` | `4.520 s` | — | None |
| Request 2 | Warm (queued behind Request 1) | `4.520 s` | `2.780 s` | `0.927` | None |
| **Total wall time** | 2 concurrent submissions | — | **`7.300 s`** | — | **`0/2` errors** |

### Process Memory Trajectory

| Checkpoint | `VmRSS` | `VmHWM` |
|---|---:|---:|
| After `numpy` / `audio_utils` / `stt_queue` / `torch` | `253.6 MB` | — |
| After `whisper` import | `298.7 MB` | — |
| After 2 concurrent STT requests | `658.0 MB` | `723.9 MB` |
| Post-shutdown | `456.8 MB` | — |

---

## Why These Numbers Are Reported Separately

| Dimension | Pre-Refactor Baseline | Post-Refactor Preliminary Check |
|---|---|---|
| Input audio | Reference audio clip (`3.0 s`) | Synthetic `440 Hz` tone (`3.0 s`) |
| Execution harness | Isolated script / dual-instance stress test | `STTQueueManager` offline integration check |
| Model instances in memory | `2` (for parallel test) | `1` (lazy singleton) |
| Full Discord/bot runtime loaded | Separate full-stack row above | Offline STT harness only (no live gateway) |

**Qualitative takeaways confirmed so far:**
1. Sharing one Whisper instance without serialization caused `5/5` crashes; `STTQueueManager`'s single-worker serialization completed `2/2` concurrent requests with `0` errors.
2. Keeping a single lazy Whisper model avoids loading a duplicate instance (`+~350–380 MB` per extra instance in baseline).
3. Head-to-head full-stack memory, latency, and RTF measurements under identical audio inputs and live Discord load remain scheduled for post-DAVE validation (see [docs/ROADMAP.md](ROADMAP.md)).
