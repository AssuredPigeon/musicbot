# utils/audio_utils.py
#
# Utilidades DSP compartidas para comandos de voz (/listen) y traductor (/translate).
#
# Garantías y limitaciones de memoria/privacidad:
#   - Conversión PCM int16 -> mono float32 en rango [-1.0, 1.0] sin overflow ni doble normalización.
#   - Remuestreo polifásico con filtrado antialiasing vía scipy.signal.resample_poly.
#   - zero_bytearray() y zero_numpy_array() aplican sobrescritura best-effort con 0x00
#     sobre buffers mutables controlados por la aplicación.
#   - Limitación real de CPython/NumPy/SciPy: objetos bytes inmutables entregados por
#     librerías externas, copias temporales internas de resample_poly y arenas del
#     allocator del proceso no pueden garantizarse borradas criptográficamente.

from __future__ import annotations

import asyncio
import logging
import math
import threading
from typing import Any, Callable

import numpy as np
from scipy.signal import resample_poly

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - opcional en entornos sin soundfile
    sf = None  # type: ignore[assignment]

try:
    import noisereduce as nr
except ImportError:  # pragma: no cover - opcional en entornos sin noisereduce
    nr = None  # type: ignore[assignment]

logger = logging.getLogger("musicbot.audio_utils")

DISCORD_SAMPLE_RATE = 48_000
WHISPER_SAMPLE_RATE = 16_000
DISCORD_CHANNELS = 2
BYTES_PER_INT16_SAMPLE = 2
INT16_SCALE = np.float32(32768.0)


def zero_bytearray(buf: bytearray | None) -> None:
    """Sobrescribe best-effort con 0x00 un bytearray mutable controlado por el bot."""
    if not buf:
        return
    try:
        mv = memoryview(buf)
        mv[:] = b"\x00" * len(buf)
        mv.release()
    except Exception:
        for i in range(len(buf)):
            buf[i] = 0


def zero_numpy_array(arr: Any) -> None:
    """Sobrescribe best-effort con 0 un numpy.ndarray mutable."""
    if arr is None:
        return
    if isinstance(arr, np.ndarray):
        try:
            if arr.size > 0 and arr.flags.writeable:
                arr.fill(0)
        except Exception:
            pass


async def run_dsp_with_buffer_ownership(
    pcm_buffer: bytearray,
    dsp_fn: Callable[[bytearray], np.ndarray],
    *,
    on_release: Callable[[], None] | None = None,
) -> np.ndarray:
    """
    Ejecuta una función DSP en hilo secundario transfiriendo la propiedad exclusiva
    del bytearray de entrada hasta que el hilo termine completamente (P1.18).

    - Mientras el hilo DSP está ejecutándose, una cancelación en el event loop NO
      sobrescribe `pcm_buffer` ni libera contabilidad (`on_release`).
    - Cuando el hilo termina tras una cancelación, sobrescribe `pcm_buffer` con 0x00,
      descarta y sobrescribe el resultado tardío (`np.ndarray`), y ejecuta `on_release`.
    """
    state_lock = threading.Lock()
    state: dict[str, Any] = {
        "done": False,
        "cancelled": False,
        "released": False,
        "result": None,
    }

    def _safe_release() -> None:
        if on_release is None:
            return
        try:
            on_release()
        except Exception:
            pass

    def _worker() -> np.ndarray:
        result_arr: np.ndarray | None = None
        succeeded = False
        try:
            result_arr = dsp_fn(pcm_buffer)
            succeeded = True
            return result_arr
        finally:
            zero_bytearray(pcm_buffer)
            should_release = False
            was_cancelled = False
            with state_lock:
                state["done"] = True
                was_cancelled = bool(state["cancelled"])
                if not was_cancelled and succeeded:
                    state["result"] = result_arr
                elif not state["released"]:
                    state["released"] = True
                    should_release = True
            if was_cancelled and result_arr is not None:
                zero_numpy_array(result_arr)
            if should_release:
                _safe_release()

    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(None, _worker)
    try:
        arr = await asyncio.shield(fut)
    except BaseException:
        # NO llamar fut.cancel() sobre asyncio.Future: en run_in_executor puede devolver
        # True aunque el hilo secundario siga ejecutándose (P1.18).
        late_arr: np.ndarray | None = None
        should_release_here = False
        with state_lock:
            state["cancelled"] = True
            if state["done"]:
                late_arr = state["result"]
                state["result"] = None
                if not state["released"]:
                    state["released"] = True
                    should_release_here = True
        if late_arr is not None:
            zero_numpy_array(late_arr)
        if should_release_here:
            _safe_release()
        raise

    with state_lock:
        state["result"] = None
    return arr


async def run_array_op_with_buffer_ownership(
    arr: np.ndarray,
    op_fn: Callable[[np.ndarray], Any],
    *,
    on_release: Callable[[], None] | None = None,
) -> Any:
    """
    Ejecuta una operación en hilo secundario transfiriendo la propiedad exclusiva
    de un `numpy.ndarray` hasta que el hilo termine completamente (P1.18).

    - No llama `fut.cancel()` sobre el `asyncio.Future` de `run_in_executor`.
    - Sobrescribe `arr` con 0.0 únicamente en el `finally` del hilo trabajador,
      tras finalizar `op_fn(arr)`, incluso si la corrutina fue cancelada.
    """

    def _safe_release() -> None:
        if on_release is None:
            return
        try:
            on_release()
        except Exception:
            pass

    def _worker() -> Any:
        try:
            return op_fn(arr)
        finally:
            zero_numpy_array(arr)
            _safe_release()

    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(None, _worker)
    return await asyncio.shield(fut)


def pcm_int16_to_mono_float32(
    raw_pcm: bytes | bytearray | memoryview,
    *,
    channels: int = DISCORD_CHANNELS,
) -> np.ndarray:
    """
    Convierte PCM int16 little-endian intercalado a mono float32 normalizado en [-1.0, 1.0].

    Promedia en float32 antes de escalar para evitar overflow en (-32768, -32768).
    Trunca bytes sueltos que no completen un frame entero (2 * channels bytes).
    """
    if channels < 1:
        raise ValueError(f"channels debe ser >= 1, recibido: {channels}")
    if not raw_pcm:
        return np.empty(0, dtype=np.float32)

    frame_bytes = BYTES_PER_INT16_SAMPLE * channels
    usable_bytes = (len(raw_pcm) // frame_bytes) * frame_bytes
    if usable_bytes == 0:
        return np.empty(0, dtype=np.float32)

    samples_i16 = np.frombuffer(raw_pcm, dtype="<i2", count=usable_bytes // BYTES_PER_INT16_SAMPLE)
    samples_f32 = samples_i16.astype(np.float32, copy=True)

    if channels == 1:
        mono = samples_f32
        mono /= INT16_SCALE
    else:
        stereo = samples_f32.reshape(-1, channels)
        mono = stereo.mean(axis=1, dtype=np.float32)
        mono /= INT16_SCALE
        zero_numpy_array(samples_f32)

    np.clip(mono, -1.0, 1.0, out=mono)
    return np.ascontiguousarray(mono, dtype=np.float32)


def resample_audio_float32(
    audio: np.ndarray,
    orig_sr: int = DISCORD_SAMPLE_RATE,
    target_sr: int = WHISPER_SAMPLE_RATE,
) -> np.ndarray:
    """
    Remuestrea audio mono a float32 usando scipy.signal.resample_poly (antialiasing FIR).

    Solo normaliza por 32768.0 si la entrada llega como np.int16, evitando doble normalización
    cuando la entrada ya es flotante en [-1.0, 1.0].
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Tasas de muestreo inválidas: orig_sr={orig_sr}, target_sr={target_sr}")

    arr = np.asarray(audio)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.astype(np.float32, copy=False).mean(axis=1, dtype=np.float32)

    was_int16 = arr.dtype == np.int16
    if was_int16:
        x = arr.astype(np.float32, copy=True)
        x /= INT16_SCALE
    else:
        x = arr.astype(np.float32, copy=False)

    if orig_sr == target_sr:
        out = np.array(x, dtype=np.float32, copy=True)
    else:
        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        out = resample_poly(x, up, down).astype(np.float32, copy=False)
        if was_int16:
            zero_numpy_array(x)

    out = np.ascontiguousarray(out, dtype=np.float32)
    np.clip(out, -1.0, 1.0, out=out)
    return out


def pcm_48k_stereo_to_16k_mono_float32(
    raw_pcm: bytes | bytearray | memoryview,
    *,
    orig_sr: int = DISCORD_SAMPLE_RATE,
    target_sr: int = WHISPER_SAMPLE_RATE,
    channels: int = DISCORD_CHANNELS,
) -> np.ndarray:
    """
    Pipeline compartido: PCM int16 intercalado -> mono float32 -> resample_poly a target_sr.

    Mantiene todo el procesamiento en float32 (sin truncado intermedio a int16).
    """
    mono = pcm_int16_to_mono_float32(raw_pcm, channels=channels)
    if mono.size == 0:
        return mono
    try:
        out = resample_audio_float32(mono, orig_sr=orig_sr, target_sr=target_sr)
        return out
    finally:
        zero_numpy_array(mono)


def compute_frame_energy(
    raw_pcm: bytes | bytearray | memoryview,
    *,
    channels: int = DISCORD_CHANNELS,
) -> float:
    """Calcula la energía media cuadrática normalizada (float32) de un frame PCM int16."""
    mono = pcm_int16_to_mono_float32(raw_pcm, channels=channels)
    if mono.size == 0:
        return 0.0
    try:
        return float(np.mean(mono * mono, dtype=np.float32))
    finally:
        zero_numpy_array(mono)


def is_silence(audio_data, threshold=500):
    """
    Detecta si un segmento de audio es silencio usando RMS.
    Convierte a float32 para evitar overflow cuando llega int16.
    """
    if len(audio_data) == 0:
        return True

    arr = np.asarray(audio_data, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float32))))
    return rms < threshold


def detect_voice_activity(
    audio_data,
    frame_length=1024,
    hop_length=512,
    threshold=0.0005,
    min_speech_duration=0.3,
    sample_rate=48000,
):
    """
    Detecta actividad de voz en un segmento de audio.

    Args:
        audio_data:          Datos de audio en numpy array (int16 o float)
        frame_length:        Longitud de ventana para análisis
        hop_length:          Salto entre ventanas
        threshold:           Umbral de energía normalizada (referencia Bloque B: 0.0005)
        min_speech_duration: Duración mínima reservada para compatibilidad
        sample_rate:         Tasa de muestreo reservada para compatibilidad
    """
    if len(audio_data) < frame_length:
        return False

    arr = np.asarray(audio_data)
    if arr.dtype == np.int16:
        audio_float = arr.astype(np.float32) / INT16_SCALE
    else:
        audio_float = arr.astype(np.float32, copy=False)

    n_frames = 1 + (len(audio_float) - frame_length) // hop_length
    if n_frames == 0:
        return False

    active_frames = 0
    for i in range(n_frames):
        start = i * hop_length
        end = start + frame_length
        frame = audio_float[start:end]
        energy = float(np.mean(frame * frame, dtype=np.float32))
        if energy > threshold:
            active_frames += 1

    return active_frames > n_frames * 0.2


def save_audio_to_file(audio_data, sample_rate, file_path):
    """
    Guarda datos de audio en un archivo asegurando rango seguro en float32.
    """
    if sf is None:
        logger.error("soundfile no está disponible para guardar audio.")
        return False
    try:
        arr = np.asarray(audio_data)
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
        sf.write(file_path, arr, sample_rate)
        return True
    except Exception as e:
        logger.error("Error guardando audio: %s", e)
        return False


def apply_noise_reduction(audio_data, sample_rate):
    """
    Aplica reducción de ruido opcional a los datos de audio.
    """
    if nr is None:
        return audio_data
    try:
        noise_len = min(int(sample_rate * 0.5), len(audio_data) // 4)
        noise_sample = audio_data[:noise_len]
        return nr.reduce_noise(
            y=audio_data,
            sr=sample_rate,
            y_noise=noise_sample,
            prop_decrease=0.75,
        )
    except Exception as e:
        logger.error("Error en reducción de ruido: %s", e)
        return audio_data
