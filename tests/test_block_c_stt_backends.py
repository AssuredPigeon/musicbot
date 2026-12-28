"""Bloque C — Regresiones deterministas para backends STT configurables (openai_whisper y
faster_whisper opcional), carga lazy única, consumo completo de generadores en el hilo worker,
cancelación lógica vs inferencia nativa, revocación y reingreso, propiedad thread-safe de
buffers (anti data-race / 0x00), prohibición de fallback automático a API externa y privacidad.

Ejecutable sin Discord, sin red, sin descargas de modelos y sin requerir faster-whisper.
"""

from __future__ import annotations

import asyncio
import builtins
import logging
import math
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

# Cargar harness de stubs ligeros solo para dependencias ausentes (discord, tortoise, etc.)
import tests.test_block_0a_regression as base_reg  # noqa: F401

import config
from modules import voice_processor
from translator import stt as translator_stt
from translator.audio_sink import TranslatorAudioSink
from translator.manager import TranslatorSession
from utils.stt_backends import (
    FasterWhisperBackend,
    OpenAIWhisperBackend,
    STTBackendConfig,
    STTBackendRequest,
    STTBackendUnavailableError,
    STTErrorCode,
    STTOfflineModelMissingError,
    create_stt_backend,
    resolve_stt_backend_name,
)
from utils.stt_queue import STTQueueManager, STTStatus
from utils.voice_session_manager import VoiceSessionManager


class _FakeSeg:
    def __init__(self, text: str, avg_logprob: float | None = -0.2):
        self.text = text
        self.avg_logprob = avg_logprob


class _FakeInfo:
    def __init__(self, language: str | None = "en", language_probability: float | None = 0.91):
        self.language = language
        self.language_probability = language_probability


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(self.format(record))
        except Exception:
            self.messages.append(str(record.getMessage()))


class TestSTTBackendConfigAndFactory(unittest.TestCase):
    """Categorías 1, 2 y 16: selección, validación estricta, dependencia ausente y OpenAI kwargs."""

    def test_01_backend_resolution_and_config_validation(self):
        self.assertEqual(resolve_stt_backend_name("auto", faster_whisper_available=True), "faster_whisper")
        self.assertEqual(resolve_stt_backend_name("auto", faster_whisper_available=False), "openai_whisper")
        self.assertEqual(resolve_stt_backend_name("FASTER_WHISPER", faster_whisper_available=False), "faster_whisper")
        self.assertEqual(resolve_stt_backend_name("openai_whisper", faster_whisper_available=True), "openai_whisper")

        with self.assertRaises(ValueError):
            resolve_stt_backend_name("invalid_engine")

        fake_cfg = types.SimpleNamespace(
            WHISPER_MODEL_SIZE="base",
            STT_BACKEND="faster_whisper",
            STT_MODEL_SIZE="small",
            STT_MODEL_PATH="/opt/models/fw-small",
            STT_DEVICE="cpu",
            STT_COMPUTE_TYPE="int8_float32",
            STT_CPU_THREADS="2",
            STT_BEAM_SIZE="1",
            STT_BEST_OF="1",
            STT_TEMPERATURE="0.0",
            STT_CONDITION_ON_PREVIOUS_TEXT="false",
            STT_VAD_FILTER="false",
            STT_LOCAL_FILES_ONLY="true",
            STT_DOWNLOAD_ROOT="/opt/cache",
        )
        cfg = STTBackendConfig.from_config(fake_cfg)
        self.assertEqual(cfg.backend, "faster_whisper")
        self.assertEqual(cfg.model_size, "small")
        self.assertEqual(cfg.model_path, "/opt/models/fw-small")
        self.assertEqual(cfg.compute_type, "int8_float32")
        self.assertEqual(cfg.cpu_threads, 2)
        self.assertTrue(cfg.local_files_only)
        self.assertFalse(cfg.vad_filter)
        self.assertFalse(cfg.condition_on_previous_text)

        # Validaciones estrictas
        invalid_kwargs = [
            {"backend": "unknown"},
            {"model_size": "", "model_path": None},
            {"cpu_threads": 0},
            {"torch_num_threads": 0},
            {"num_workers": 0},
            {"beam_size": 0},
            {"best_of": 0},
            {"cpu_threads": True},
            {"temperature": -0.1},
            {"temperature": math.nan},
            {"temperature": True},
            {"device": ""},
            {"compute_type": "   "},
        ]
        for bad in invalid_kwargs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    STTBackendConfig(**bad)

    def test_02_optional_dependency_absent_auto_vs_explicit(self):
        # auto sin faster_whisper -> openai_whisper
        b_auto = create_stt_backend(
            STTBackendConfig(backend="auto"),
            faster_whisper_available=False,
        )
        self.assertIsInstance(b_auto, OpenAIWhisperBackend)

        # auto con faster_whisper -> faster_whisper
        b_auto_fw = create_stt_backend(
            STTBackendConfig(backend="auto"),
            faster_whisper_available=True,
        )
        self.assertIsInstance(b_auto_fw, FasterWhisperBackend)

        # explícito faster_whisper cuando falta el paquete -> falla cerrado con STTBackendUnavailableError
        real_import = builtins.__import__

        def _block_fw(name, *args, **kwargs):
            if name == "faster_whisper" or name.startswith("faster_whisper."):
                raise ImportError("No module named 'faster_whisper'")
            return real_import(name, *args, **kwargs)

        b_explicit = create_stt_backend(
            STTBackendConfig(backend="faster_whisper"),
            faster_whisper_available=False,
        )
        self.assertIsInstance(b_explicit, FasterWhisperBackend)
        with patch("builtins.__import__", side_effect=_block_fw):
            with self.assertRaises(STTBackendUnavailableError) as ctx:
                b_explicit.load()
        self.assertIn("requirements-faster-whisper.txt", str(ctx.exception))
        self.assertFalse(b_explicit.is_loaded)

    def test_16_openai_whisper_backend_omits_best_of_at_zero_temperature(self):
        recorded: list[dict] = []

        class StrictFakeWhisper:
            def transcribe(self, audio_input, **kwargs):
                recorded.append(dict(kwargs))
                if kwargs.get("temperature") == 0.0 and "best_of" in kwargs:
                    raise AssertionError("best_of must not be passed when temperature == 0.0")
                return {"text": "pausa", "language": "es", "segments": [{"avg_logprob": -0.25}]}

        b_zero = OpenAIWhisperBackend(
            STTBackendConfig(backend="openai_whisper", temperature=0.0, best_of=5),
            model_loader=StrictFakeWhisper,
        )
        r_zero = b_zero.transcribe(STTBackendRequest(audio_input=np.zeros(160, dtype=np.float32), language="es"))
        self.assertEqual(r_zero.text, "pausa")
        self.assertNotIn("best_of", recorded[0])
        self.assertAlmostEqual(r_zero.confidence, 0.75, places=5)

        b_pos = OpenAIWhisperBackend(
            STTBackendConfig(backend="openai_whisper", temperature=0.2, best_of=3),
            model_loader=StrictFakeWhisper,
        )
        b_pos.transcribe(STTBackendRequest(audio_input=np.zeros(160, dtype=np.float32), language=None))
        self.assertEqual(recorded[1].get("best_of"), 3)
        self.assertNotIn("language", recorded[1])

    def test_03a_multithread_concurrent_load_runs_once(self):
        loads = 0
        lock = threading.Lock()
        barrier = threading.Barrier(4)

        def _factory(model_id, **kwargs):
            nonlocal loads
            time.sleep(0.05)
            with lock:
                loads += 1
            return types.SimpleNamespace(model=types.SimpleNamespace(compute_type="int8"))

        backend = FasterWhisperBackend(
            STTBackendConfig(backend="faster_whisper", model_size="base", compute_type="int8"),
            model_factory=_factory,
        )
        errors: list[BaseException] = []

        def _worker():
            try:
                barrier.wait(timeout=2.0)
                backend.load()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)

        self.assertEqual(errors, [])
        self.assertEqual(loads, 1)
        self.assertTrue(backend.is_loaded)
        self.assertEqual(backend.compute_type_effective, "int8")


class TestBlockCSTTQueueAndPrivacy(unittest.IsolatedAsyncioTestCase):
    """Categorías 3–15 sobre STTQueueManager, voice_processor y translator.stt."""

    async def test_02b_explicit_unavailable_backend_returns_error_without_crashing_worker(self):
        real_import = builtins.__import__

        def _block_fw(name, *args, **kwargs):
            if name == "faster_whisper" or name.startswith("faster_whisper."):
                raise ImportError("No module named 'faster_whisper'")
            return real_import(name, *args, **kwargs)

        mgr = STTQueueManager(
            backend_config=STTBackendConfig(backend="faster_whisper"),
        )
        mgr.start(asyncio.get_running_loop())
        try:
            with patch("builtins.__import__", side_effect=_block_fw):
                res = await mgr.transcribe(np.full(320, 0.25, dtype=np.float32), language="es")
            self.assertEqual(res.status, STTStatus.ERROR)
            self.assertIn("STTBackendUnavailableError", res.error or "")
            self.assertEqual(mgr.metrics["errors"], 1)
            self.assertEqual(mgr.state, "RUNNING")
            self.assertFalse(mgr.model_loaded)
        finally:
            await mgr.shutdown(timeout=5.0)

    async def test_03b_single_lazy_load_and_consumer_param_isolation(self):
        load_calls = 0
        init_kwargs_seen: list[dict] = []
        transcribe_kwargs_seen: list[dict] = []
        lock = threading.Lock()

        class FakeFWModel:
            def __init__(self, model_id, **kwargs):
                nonlocal load_calls
                time.sleep(0.03)
                with lock:
                    load_calls += 1
                    init_kwargs_seen.append({"model_id": model_id, **kwargs})
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                with lock:
                    transcribe_kwargs_seen.append(dict(kwargs))
                time.sleep(0.02)
                lang = kwargs.get("language") or "fr"
                prompt = kwargs.get("initial_prompt") or ""
                def _gen():
                    yield _FakeSeg("bonjour" if lang == "fr" else "pausa", avg_logprob=-0.15)
                return _gen(), _FakeInfo(language=lang, language_probability=0.94 if prompt != "no_prob" else None)

        cfg = STTBackendConfig(
            backend="faster_whisper",
            model_size="base",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        backend = FasterWhisperBackend(cfg, model_factory=FakeFWModel)
        mgr = STTQueueManager(max_queue_size=8, max_queue_wait_s=5.0, backend=backend)
        mgr.start(asyncio.get_running_loop())
        try:
            self.assertFalse(mgr.model_loaded)
            with patch.object(voice_processor, "stt_queue_manager", mgr), patch.object(
                translator_stt, "stt_queue_manager", mgr
            ), patch.object(config, "WHISPER_USE_API", False):
                res_cmd, res_tr = await asyncio.gather(
                    voice_processor.process_audio_array(np.full(1600, 0.2, dtype=np.float32), user_id=1),
                    translator_stt.transcribe(np.full(1600, 0.2, dtype=np.float32), initial_prompt="glosario_medico"),
                )
        finally:
            await mgr.shutdown(timeout=5.0)

        self.assertEqual(load_calls, 1)
        self.assertEqual(init_kwargs_seen[0]["compute_type"], "int8")
        self.assertEqual(init_kwargs_seen[0]["cpu_threads"], 2)
        self.assertEqual(init_kwargs_seen[0]["device"], "cpu")
        self.assertIsNotNone(res_cmd)
        self.assertEqual(res_tr["language"], "fr")
        self.assertEqual(res_tr["backend"], "faster_whisper")
        self.assertGreater(res_tr["inference_s"], 0.0)
        self.assertGreaterEqual(res_tr["total_s"], res_tr["inference_s"])

        # Comandos ES llevan language="es" y prompt musical; traductor NO lleva language ni prompt musical
        cmd_kw = [k for k in transcribe_kwargs_seen if k.get("language") == "es"]
        tr_kw = [k for k in transcribe_kwargs_seen if "language" not in k]
        self.assertEqual(len(cmd_kw), 1)
        self.assertEqual(len(tr_kw), 1)
        self.assertEqual(cmd_kw[0]["initial_prompt"], voice_processor._VOICE_COMMANDS_PROMPT)
        self.assertEqual(tr_kw[0]["initial_prompt"], "glosario_medico")
        self.assertNotIn("pausa la música", tr_kw[0]["initial_prompt"])
        for kw in transcribe_kwargs_seen:
            self.assertEqual(kw["beam_size"], 1)
            self.assertEqual(kw["best_of"], 1)
            self.assertEqual(kw["temperature"], 0.0)
            self.assertFalse(kw["condition_on_previous_text"])
            self.assertFalse(kw["vad_filter"])

    async def test_04_result_conversion_language_prob_and_separated_timings(self):
        class FakeFWModel:
            def __init__(self, model_id, **kwargs):
                time.sleep(0.03)
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                def _gen():
                    time.sleep(0.025)
                    yield _FakeSeg("hello", avg_logprob=None)
                    yield _FakeSeg("world", avg_logprob=None)
                return _gen(), _FakeInfo(language="en", language_probability=0.88)

        backend = FasterWhisperBackend(
            STTBackendConfig(backend="faster_whisper"),
            model_factory=FakeFWModel,
        )
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        try:
            r1 = await mgr.transcribe(np.full(1600, 0.1, dtype=np.float32), language=None)
            r2 = await mgr.transcribe(np.full(1600, 0.1, dtype=np.float32), language=None)
            obs = mgr.get_observability_metrics()
        finally:
            await mgr.shutdown(timeout=5.0)

        self.assertEqual(r1.status, STTStatus.OK)
        self.assertEqual(r1.text, "hello world")
        self.assertEqual(r1.language, "en")
        self.assertAlmostEqual(r1.language_probability or 0.0, 0.88, places=5)
        self.assertAlmostEqual(r1.confidence, 0.88, places=5)
        self.assertEqual(r1.backend, "faster_whisper")
        self.assertGreaterEqual(r1.model_load_s, 0.02)
        self.assertGreaterEqual(r1.inference_s, 0.02)
        self.assertAlmostEqual(r1.latency_s, r1.inference_s, places=6)
        self.assertAlmostEqual(r1.total_s, r1.queue_wait_s + r1.model_load_s + r1.inference_s, places=6)

        # Segunda llamada NO vuelve a cargar modelo
        self.assertEqual(r2.model_load_s, 0.0)
        self.assertEqual(obs["backend"]["name"], "faster_whisper")
        self.assertEqual(obs["backend"]["compute_type_effective"], "int8")
        self.assertGreaterEqual(obs["timings"]["inference_s"]["samples"], 2)
        self.assertGreaterEqual(obs["timings"]["last_model_load_s"], 0.02)

    async def test_05_lazy_segment_generator_fully_consumed_inside_worker_thread(self):
        event_loop_tid = threading.get_ident()
        yield_tids: list[int] = []
        generator_exhausted = False
        returned_from_model = False

        class FakeFWModel:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal returned_from_model
                returned_from_model = True

                def _gen():
                    nonlocal generator_exhausted
                    for word in ("uno", "dos", "tres"):
                        yield_tids.append(threading.get_ident())
                        time.sleep(0.015)
                        yield _FakeSeg(word, avg_logprob=-0.1)
                    generator_exhausted = True

                return _gen(), _FakeInfo(language="es", language_probability=0.95)

        backend = FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=FakeFWModel)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        try:
            res = await mgr.transcribe(np.full(800, 0.1, dtype=np.float32), language="es")
        finally:
            await mgr.shutdown(timeout=5.0)

        self.assertTrue(returned_from_model)
        self.assertTrue(generator_exhausted)
        self.assertEqual(len(yield_tids), 3)
        self.assertEqual(len(set(yield_tids)), 1)
        self.assertNotEqual(yield_tids[0], event_loop_tid)
        self.assertEqual(res.text, "uno dos tres")
        self.assertGreaterEqual(res.inference_s, 0.035)

    async def test_06_cancel_before_worker_skips_inference_and_wipes_buffer(self):
        entered_1 = threading.Event()
        release_1 = threading.Event()
        calls: list[str] = []

        class BlockingBackendModel:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                val = float(audio_input[0])
                calls.append(f"{val:.1f}")
                if abs(val - 0.1) < 0.01:
                    entered_1.set()
                    release_1.wait(timeout=2.0)
                return iter([_FakeSeg("ok", -0.1)]), _FakeInfo("es", 0.9)

        backend = FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=BlockingBackendModel)
        mgr = STTQueueManager(max_queue_size=3, backend=backend)
        mgr.start(asyncio.get_running_loop())
        arr1 = np.full(160, 0.1, dtype=np.float32)
        arr2 = np.full(160, 0.2, dtype=np.float32)
        try:
            t1 = asyncio.create_task(mgr.transcribe(arr1, take_buffer_ownership=True))
            await asyncio.to_thread(entered_1.wait, 2.0)

            cancel_2 = False
            t2 = asyncio.create_task(
                mgr.transcribe(arr2, is_cancelled_cb=lambda: cancel_2, take_buffer_ownership=True)
            )
            await asyncio.sleep(0.01)
            cancel_2 = True
            release_1.set()

            r1, r2 = await asyncio.gather(t1, t2)
            self.assertEqual(r1.status, STTStatus.OK)
            self.assertEqual(r2.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(calls, ["0.1"])
            self.assertTrue(np.all(arr1 == 0.0))
            self.assertTrue(np.all(arr2 == 0.0))
        finally:
            release_1.set()
            await mgr.shutdown(timeout=5.0)

    async def test_07_and_08_revocation_rejoin_and_stale_result_discard(self):
        entered_gen1 = threading.Event()
        release_gen1 = threading.Event()
        in_flight = 0
        max_in_flight = 0
        lock = threading.Lock()

        class FakeFWModel:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal in_flight, max_in_flight
                with lock:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                prompt = kwargs.get("initial_prompt") or ""
                if prompt == "gen1":
                    entered_gen1.set()
                    release_gen1.wait(timeout=2.0)
                    text = "resultado_viejo_gen1"
                else:
                    text = "resultado_nuevo_gen2"
                with lock:
                    in_flight -= 1
                return iter([_FakeSeg(text, -0.1)]), _FakeInfo("es", 0.95)

        active_gen = 1
        backend = FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=FakeFWModel)
        mgr = STTQueueManager(max_queue_size=4, backend=backend)
        mgr.start(asyncio.get_running_loop())
        try:
            # Usuario autorizado en gen=1 envía audio
            t_gen1 = asyncio.create_task(
                mgr.transcribe(
                    np.full(320, 0.3, dtype=np.float32),
                    initial_prompt="gen1",
                    is_cancelled_cb=lambda: active_gen != 1,
                )
            )
            await asyncio.to_thread(entered_gen1.wait, 2.0)

            # Revoca (gen=0) y reingresa inmediatamente (gen=2)
            active_gen = 0
            active_gen = 2
            t_gen2 = asyncio.create_task(
                mgr.transcribe(
                    np.full(320, 0.4, dtype=np.float32),
                    initial_prompt="gen2",
                    is_cancelled_cb=lambda: active_gen != 2,
                )
            )
            await asyncio.sleep(0.02)
            # gen2 no puede correr en paralelo mientras gen1 sigue en el hilo nativo
            self.assertFalse(t_gen2.done())

            release_gen1.set()
            r1, r2 = await asyncio.gather(t_gen1, t_gen2)

            self.assertEqual(max_in_flight, 1)
            self.assertEqual(r1.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(r1.text, "")
            self.assertEqual(r2.status, STTStatus.OK)
            self.assertEqual(r2.text, "resultado_nuevo_gen2")
            self.assertEqual(mgr.metrics["completed_ok"], 1)
            self.assertEqual(mgr.metrics["dropped_cancelled"], 1)
        finally:
            release_gen1.set()
            await mgr.shutdown(timeout=5.0)

    async def test_09_thread_safe_buffer_ownership_no_race_on_cancel(self):
        entered = threading.Event()
        release = threading.Event()
        worker_saw_buffer: list[np.ndarray] = []
        values_after_caller_cancel: list[tuple[float, float]] = []

        class InspectingModel:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                worker_saw_buffer.append(audio_input)
                entered.set()
                release.wait(timeout=2.0)
                values_after_caller_cancel.append((float(np.min(audio_input)), float(np.max(audio_input))))
                return iter([_FakeSeg("pausa", -0.1)]), _FakeInfo("es", 0.95)

        backend = FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=InspectingModel)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())

        caller_arr = np.full(1600, 0.5, dtype=np.float32)
        try:
            with patch.object(voice_processor, "stt_queue_manager", mgr), patch.object(
                config, "WHISPER_USE_API", False
            ):
                task = asyncio.create_task(voice_processor.process_audio_array(caller_arr, user_id=7))
                await asyncio.to_thread(entered.wait, 2.0)

                # Cancelar corrutina llamadora mientras el worker nativo sigue leyendo su copia
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

                # El buffer del llamador ya fue puesto en 0.0 por process_audio_array.finally
                self.assertTrue(np.all(caller_arr == 0.0))
                # El worker NO comparte memoria con el llamador
                worker_arr = worker_saw_buffer[0]
                self.assertIsNot(worker_arr, caller_arr)
                self.assertTrue(np.all(worker_arr == 0.5))

                release.set()
                # Esperar a que el worker termine y borre su copia privada
                await mgr.shutdown(timeout=5.0)

            self.assertEqual(values_after_caller_cancel, [(0.5, 0.5)])
            self.assertTrue(np.all(worker_saw_buffer[0] == 0.0))
        finally:
            release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_09b_take_buffer_ownership_wipes_on_all_rejection_paths(self):
        # 1. pre_cancelled
        mgr = STTQueueManager(backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=lambda *a, **k: None))
        mgr.set_music_active_callback(lambda: True)
        mgr.start(asyncio.get_running_loop())
        try:
            a_cancel = np.full(64, 0.7, dtype=np.float32)
            r = await mgr.transcribe(a_cancel, is_cancelled_cb=lambda: True, take_buffer_ownership=True)
            self.assertEqual(r.status, STTStatus.DROPPED_CANCELLED)
            self.assertTrue(np.all(a_cancel == 0.0))

            # 2. overloaded
            mgr._overloaded = True
            mgr._overloaded_at = time.monotonic()
            a_ov = np.full(64, 0.7, dtype=np.float32)
            r = await mgr.transcribe(a_ov, take_buffer_ownership=True)
            self.assertEqual(r.status, STTStatus.DROPPED_OVERLOAD)
            self.assertTrue(np.all(a_ov == 0.0))
            mgr._overloaded = False
        finally:
            await mgr.shutdown(timeout=5.0)

        # 3. STOPPED -> SHUTDOWN_PENDING / STOPPING
        mgr._state = "STOPPING"
        a_stop = np.full(64, 0.7, dtype=np.float32)
        r = await mgr.transcribe(a_stop, take_buffer_ownership=True)
        self.assertEqual(r.status, STTStatus.DROPPED_CANCELLED)
        self.assertTrue(np.all(a_stop == 0.0))
        mgr._state = "STOPPED"

        # 4. queue_full y 5. error de backend
        entered = threading.Event()
        release = threading.Event()

        class BoomModel:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                entered.set()
                release.wait(timeout=2.0)
                raise RuntimeError("boom")

        mgr2 = STTQueueManager(
            max_queue_size=1,
            backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=BoomModel),
        )
        mgr2.start(asyncio.get_running_loop())
        a_err = np.full(64, 0.7, dtype=np.float32)
        a_slot = np.full(64, 0.7, dtype=np.float32)
        a_full = np.full(64, 0.7, dtype=np.float32)
        try:
            t1 = asyncio.create_task(mgr2.transcribe(a_err, take_buffer_ownership=True))
            await asyncio.to_thread(entered.wait, 2.0)
            t2 = asyncio.create_task(mgr2.transcribe(a_slot, take_buffer_ownership=True))
            await asyncio.sleep(0.01)
            r_full = await mgr2.transcribe(a_full, take_buffer_ownership=True)
            self.assertEqual(r_full.status, STTStatus.DROPPED_QUEUE_FULL)
            self.assertTrue(np.all(a_full == 0.0))

            # shutdown drenará a_slot y esperará a_err
            release.set()
            r1 = await t1
            self.assertEqual(r1.status, STTStatus.ERROR)
            self.assertTrue(np.all(a_err == 0.0))
            await mgr2.shutdown(timeout=5.0)
            await t2
            self.assertTrue(np.all(a_slot == 0.0))
        finally:
            release.set()
            await mgr2.shutdown(timeout=5.0)

    async def test_10_queue_full_stale_and_overload_with_faster_whisper_backend(self):
        entered = threading.Event()
        release = threading.Event()
        calls = 0

        class SlowFW:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    entered.set()
                    release.wait(timeout=2.0)
                else:
                    time.sleep(0.05)
                return iter([_FakeSeg("ok", -0.1)]), _FakeInfo("es", 0.9)

        music_playing = True
        mgr = STTQueueManager(
            max_queue_size=1,
            max_queue_wait_s=0.05,
            rtf_overload_threshold=1.35,
            overload_cooldown_s=0.1,
            backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=SlowFW),
        )
        mgr.set_music_active_callback(lambda: music_playing)
        mgr.start(asyncio.get_running_loop())
        a1 = np.full(320, 0.2, dtype=np.float32)
        a2 = np.full(320, 0.2, dtype=np.float32)
        a3 = np.full(320, 0.2, dtype=np.float32)
        try:
            t1 = asyncio.create_task(mgr.transcribe(a1, audio_duration_s=0.02, take_buffer_ownership=True))
            await asyncio.to_thread(entered.wait, 2.0)
            t2 = asyncio.create_task(mgr.transcribe(a2, audio_duration_s=0.02, take_buffer_ownership=True))
            await asyncio.sleep(0.01)
            r3 = await mgr.transcribe(a3, audio_duration_s=0.02, take_buffer_ownership=True)
            self.assertEqual(r3.status, STTStatus.DROPPED_QUEUE_FULL)
            self.assertTrue(np.all(a3 == 0.0))

            await asyncio.sleep(0.07)
            release.set()
            r1, r2 = await asyncio.gather(t1, t2)
            self.assertEqual(r1.status, STTStatus.OK)
            self.assertEqual(r2.status, STTStatus.DROPPED_STALE)
            self.assertTrue(np.all(a1 == 0.0))
            self.assertTrue(np.all(a2 == 0.0))

            # Provocar sobrecarga tras warm-up
            await mgr.transcribe(np.full(320, 0.1, dtype=np.float32), audio_duration_s=0.02)
            await mgr.transcribe(np.full(320, 0.1, dtype=np.float32), audio_duration_s=0.02)
            self.assertTrue(mgr.is_overloaded)
            r_ov = await mgr.transcribe(np.full(320, 0.1, dtype=np.float32), audio_duration_s=0.02)
            self.assertEqual(r_ov.status, STTStatus.DROPPED_OVERLOAD)

            # Recuperación cuando termina la música
            music_playing = False
            r_rec = await mgr.transcribe(np.full(320, 0.1, dtype=np.float32), audio_duration_s=1.0)
            self.assertEqual(r_rec.status, STTStatus.OK)
            self.assertFalse(mgr.is_overloaded)
        finally:
            release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_11_backend_load_and_transcribe_errors_recover_cleanly(self):
        load_attempts = 0
        tr_attempts = 0

        class FlakyModel:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal tr_attempts
                tr_attempts += 1
                if tr_attempts == 1:
                    raise RuntimeError("transient decode failure")
                return iter([_FakeSeg("recuperado", -0.1)]), _FakeInfo("es", 0.92)

        def _flaky_factory(model_id, **kwargs):
            nonlocal load_attempts
            load_attempts += 1
            if load_attempts == 1:
                raise RuntimeError("transient load failure")
            return FlakyModel(model_id, **kwargs)

        backend = FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=_flaky_factory)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        a_load_fail = np.full(160, 0.4, dtype=np.float32)
        a_tr_fail = np.full(160, 0.4, dtype=np.float32)
        try:
            r1 = await mgr.transcribe(a_load_fail, take_buffer_ownership=True)
            self.assertEqual(r1.status, STTStatus.ERROR)
            self.assertFalse(mgr.model_loaded)
            self.assertTrue(np.all(a_load_fail == 0.0))

            r2 = await mgr.transcribe(a_tr_fail, take_buffer_ownership=True)
            self.assertEqual(r2.status, STTStatus.ERROR)
            self.assertTrue(mgr.model_loaded)
            self.assertTrue(np.all(a_tr_fail == 0.0))

            r3 = await mgr.transcribe(np.full(160, 0.4, dtype=np.float32))
            self.assertEqual(r3.status, STTStatus.OK)
            self.assertEqual(r3.text, "recuperado")
            self.assertEqual(load_attempts, 2)
        finally:
            await mgr.shutdown(timeout=5.0)

    async def test_12_shutdown_drains_pending_and_holds_unload_during_active_inference(self):
        entered = threading.Event()
        release = threading.Event()
        unload_calls = 0

        class TrackedBackend(FasterWhisperBackend):
            def unload(self) -> None:
                nonlocal unload_calls
                unload_calls += 1
                super().unload()

        class StuckFW:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                entered.set()
                release.wait(timeout=2.0)
                return iter([_FakeSeg("tardio", -0.1)]), _FakeInfo("es", 0.9)

        backend = TrackedBackend(STTBackendConfig(backend="faster_whisper"), model_factory=StuckFW)
        mgr = STTQueueManager(max_queue_size=3, backend=backend)
        mgr.start(asyncio.get_running_loop())
        a_active = np.full(160, 0.6, dtype=np.float32)
        a_pending = np.full(160, 0.6, dtype=np.float32)
        try:
            t_active = asyncio.create_task(mgr.transcribe(a_active, take_buffer_ownership=True))
            await asyncio.to_thread(entered.wait, 2.0)
            t_pending = asyncio.create_task(mgr.transcribe(a_pending, take_buffer_ownership=True))
            await asyncio.sleep(0.01)

            sd = await mgr.shutdown(timeout=0.05)
            self.assertFalse(sd.completed)
            self.assertTrue(sd.pending_inference)
            self.assertEqual(sd.state, "SHUTDOWN_PENDING")
            # El pendiente ya fue drenado y limpiado con 0x00
            r_pending = await t_pending
            self.assertEqual(r_pending.status, STTStatus.DROPPED_CANCELLED)
            self.assertTrue(np.all(a_pending == 0.0))
            # El modelo activo NO se descarga mientras el hilo nativo siga corriendo
            self.assertTrue(mgr.model_loaded)
            self.assertEqual(unload_calls, 0)

            release.set()
            r_active = await t_active
            self.assertEqual(r_active.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(r_active.text, "")
            await asyncio.sleep(0.1)
            self.assertEqual(mgr.state, "STOPPED")
            self.assertFalse(mgr.model_loaded)
            self.assertEqual(unload_calls, 1)
            self.assertTrue(np.all(a_active == 0.0))
        finally:
            release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_13_multi_user_and_multi_guild_isolation(self):
        class EchoModel:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                time.sleep(0.01)
                return iter([_FakeSeg(f"resp_{kwargs.get('initial_prompt')}", -0.1)]), _FakeInfo("es", 0.9)

        mgr = STTQueueManager(
            max_queue_size=6,
            backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=EchoModel),
        )
        mgr.start(asyncio.get_running_loop())
        cancelled_g1_u1 = True
        try:
            r1, r2, r3 = await asyncio.gather(
                mgr.transcribe(
                    np.full(160, 0.1, dtype=np.float32),
                    initial_prompt="g1_u1",
                    is_cancelled_cb=lambda: cancelled_g1_u1,
                ),
                mgr.transcribe(
                    np.full(160, 0.1, dtype=np.float32),
                    initial_prompt="g1_u2",
                    is_cancelled_cb=lambda: False,
                ),
                mgr.transcribe(
                    np.full(160, 0.1, dtype=np.float32),
                    initial_prompt="g2_u1",
                    is_cancelled_cb=lambda: False,
                ),
            )
            self.assertEqual(r1.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(r2.status, STTStatus.OK)
            self.assertEqual(r2.text, "resp_g1_u2")
            self.assertEqual(r3.status, STTStatus.OK)
            self.assertEqual(r3.text, "resp_g2_u1")
        finally:
            await mgr.shutdown(timeout=5.0)

    async def test_14_forbid_automatic_fallback_to_external_api(self):
        real_import = builtins.__import__

        def _block_fw(name, *args, **kwargs):
            if name == "faster_whisper" or name.startswith("faster_whisper."):
                raise ImportError("No module named 'faster_whisper'")
            return real_import(name, *args, **kwargs)

        mgr = STTQueueManager(backend_config=STTBackendConfig(backend="faster_whisper"))
        mgr.start(asyncio.get_running_loop())
        import tempfile, os

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name
            f.write(b"RIFF0000")

        try:
            with patch.object(config, "WHISPER_USE_API", False), patch.object(
                config, "OPENAI_API_KEY", "sk-test-forbidden-no-fallback"
            ), patch.object(voice_processor, "stt_queue_manager", mgr), patch.object(
                translator_stt, "stt_queue_manager", mgr
            ), patch.object(
                voice_processor, "_load_openai_client", side_effect=AssertionError("API client forbidden!")
            ), patch.object(
                voice_processor, "_transcribe_with_api", side_effect=AssertionError("API call forbidden!")
            ), patch("builtins.__import__", side_effect=_block_fw):
                res_file = await voice_processor.transcribe_audio(wav_path, language="es")
                res_arr = await voice_processor.process_audio_array(np.full(320, 0.2, dtype=np.float32), user_id=9)
                res_tr = await translator_stt.transcribe(np.full(320, 0.2, dtype=np.float32))
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)
            await mgr.shutdown(timeout=5.0)

        self.assertIsNone(res_file)
        self.assertIsNone(res_arr)
        self.assertEqual(res_tr["text"], "")
        self.assertEqual(res_tr["status"], STTStatus.ERROR.value)

    async def test_15_no_audio_or_literal_transcriptions_in_logs(self):
        sentinel = "FRASE_CENTINELA_SECRETA_BLOQUE_C_918273"
        mode = "ok"

        class PrivacyFW:
            def __init__(self, model_id, **kwargs):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                if mode == "error":
                    raise RuntimeError(f"failed near {sentinel}")
                if mode == "hallucination":
                    return iter([_FakeSeg("gracias", -0.1)]), _FakeInfo("es", 0.9)
                return iter([_FakeSeg(sentinel, -0.1)]), _FakeInfo("es", 0.95)

        handler = _ListLogHandler()
        loggers = [
            logging.getLogger("musicbot"),
            logging.getLogger("musicbot.stt_backends"),
            logging.getLogger("musicbot.stt_queue"),
            logging.getLogger("musicbot.voice"),
            logging.getLogger("musicbot.translator.stt"),
        ]
        prev_levels = {}
        for lg in loggers:
            prev_levels[lg.name] = lg.level
            lg.setLevel(logging.DEBUG)
            lg.addHandler(handler)

        mgr = STTQueueManager(
            backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=PrivacyFW)
        )
        mgr.start(asyncio.get_running_loop())
        try:
            with patch.object(voice_processor, "stt_queue_manager", mgr), patch.object(
                translator_stt, "stt_queue_manager", mgr
            ), patch.object(config, "WHISPER_USE_API", False):
                mode = "ok"
                await voice_processor.process_audio_array(np.full(320, 0.3, dtype=np.float32), user_id=1)
                await translator_stt.transcribe(np.full(320, 0.3, dtype=np.float32))
                mode = "hallucination"
                await mgr.transcribe(np.full(320, 0.3, dtype=np.float32), hallucination_set={"gracias"})
                mode = "error"
                await mgr.transcribe(np.full(320, 0.3, dtype=np.float32))
        finally:
            await mgr.shutdown(timeout=5.0)
            for lg in loggers:
                lg.removeHandler(handler)
                lg.setLevel(prev_levels[lg.name])

        joined = "\n".join(handler.messages)
        self.assertNotIn(sentinel, joined)
        self.assertNotIn("0.3, 0.3", joined)


async def _until(predicate, timeout: float = 2.0, step: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(step)
    raise AssertionError(f"Condición no alcanzada tras {timeout:.2f}s")


def _until_sync(predicate, timeout: float = 2.0, step: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(step)
    raise AssertionError(f"Condición síncrona no alcanzada tras {timeout:.2f}s")


class _TrackedFW(FasterWhisperBackend):
    def __init__(self, backend_config: STTBackendConfig, *, model_factory):
        super().__init__(backend_config, model_factory=model_factory)
        self.unload_calls = 0

    def unload(self) -> None:
        self.unload_calls += 1
        super().unload()


class _TrackedOW(OpenAIWhisperBackend):
    def __init__(self, backend_config: STTBackendConfig, *, model_loader):
        super().__init__(backend_config, model_loader=model_loader)
        self.unload_calls = 0

    def unload(self) -> None:
        self.unload_calls += 1
        super().unload()


class TestBlockCRound2(unittest.IsolatedAsyncioTestCase):
    """Regresiones deterministas de Bloque C Ronda 2: P0.10, P0.11, P0.12 y P1.10."""

    async def test_r2_revocation_during_load_openai_and_faster(self):
        loop_tid = threading.get_ident()
        for backend_kind in ("openai_whisper", "faster_whisper"):
            with self.subTest(backend=backend_kind):
                load_entered = threading.Event()
                load_release = threading.Event()
                transcribe_calls = 0
                cb_tids: list[int] = []
                revoked = False

                class FakeModel:
                    def __init__(self):
                        self.model = types.SimpleNamespace(compute_type="int8")

                    def transcribe(self, audio_input, **kwargs):
                        nonlocal transcribe_calls
                        transcribe_calls += 1
                        if backend_kind == "faster_whisper":
                            return iter([_FakeSeg("no_debe_correr", -0.1)]), _FakeInfo("es", 0.9)
                        return {"text": "no_debe_correr", "language": "es", "segments": []}

                def _slow_load(*_args, **_kwargs):
                    load_entered.set()
                    load_release.wait(timeout=2.0)
                    return FakeModel()

                def _is_cancelled() -> bool:
                    cb_tids.append(threading.get_ident())
                    return revoked

                if backend_kind == "openai_whisper":
                    backend = _TrackedOW(STTBackendConfig(backend="openai_whisper"), model_loader=_slow_load)
                else:
                    backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=_slow_load)

                mgr = STTQueueManager(backend=backend)
                mgr.start(asyncio.get_running_loop())
                arr = np.full(160, 0.5, dtype=np.float32)
                try:
                    task = asyncio.create_task(
                        mgr.transcribe(arr, is_cancelled_cb=_is_cancelled, take_buffer_ownership=True)
                    )
                    await asyncio.to_thread(load_entered.wait, 2.0)
                    revoked = True
                    load_release.set()

                    res = await asyncio.wait_for(task, timeout=2.0)
                    self.assertEqual(res.status, STTStatus.DROPPED_CANCELLED)
                    self.assertEqual(res.error, STTErrorCode.CANCELLED.value)
                    self.assertEqual(transcribe_calls, 0)
                    self.assertTrue(np.all(arr == 0.0))
                    self.assertTrue(cb_tids)
                    self.assertTrue(all(tid == loop_tid for tid in cb_tids))
                finally:
                    load_release.set()
                    await mgr.shutdown(timeout=5.0)

    async def test_r2_consumer_cancel_during_load(self):
        load_entered = threading.Event()
        load_release = threading.Event()
        transcribe_calls = 0

        class FakeFW:
            def __init__(self, *_a, **_k):
                load_entered.set()
                load_release.wait(timeout=2.0)
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal transcribe_calls
                transcribe_calls += 1
                return iter([_FakeSeg("no_debe_correr", -0.1)]), _FakeInfo("es", 0.9)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=FakeFW)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        arr = np.full(160, 0.5, dtype=np.float32)
        try:
            task = asyncio.create_task(mgr.transcribe(arr, take_buffer_ownership=True))
            await asyncio.to_thread(load_entered.wait, 2.0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            load_release.set()
            await _until(lambda: mgr._current_job is None, timeout=2.0)
            self.assertEqual(transcribe_calls, 0)
            self.assertTrue(np.all(arr == 0.0))
        finally:
            load_release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_r2_shutdown_during_load(self):
        load_entered = threading.Event()
        load_release = threading.Event()
        transcribe_calls = 0

        class FakeFW:
            def __init__(self, *_a, **_k):
                load_entered.set()
                load_release.wait(timeout=2.0)
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal transcribe_calls
                transcribe_calls += 1
                return iter([_FakeSeg("no_debe_correr", -0.1)]), _FakeInfo("es", 0.9)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=FakeFW)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        arr = np.full(160, 0.5, dtype=np.float32)
        try:
            task = asyncio.create_task(mgr.transcribe(arr, take_buffer_ownership=True))
            await asyncio.to_thread(load_entered.wait, 2.0)
            sd = await mgr.shutdown(timeout=0.05)
            self.assertFalse(sd.completed)
            self.assertTrue(sd.pending_inference)
            self.assertEqual(sd.state, "SHUTDOWN_PENDING")

            load_release.set()
            await _until(lambda: mgr.state == "STOPPED", timeout=2.0)
            res = await asyncio.wait_for(task, timeout=2.0)
            self.assertEqual(res.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(transcribe_calls, 0)
            self.assertEqual(backend.unload_calls, 1)
            self.assertFalse(mgr.model_loaded)
            self.assertTrue(np.all(arr == 0.0))
        finally:
            load_release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_r2_worker_task_cancel_with_native_blocked(self):
        entered = threading.Event()
        release = threading.Event()
        seen_minmax: list[tuple[float, float]] = []

        class BlockingFW:
            def __init__(self, *_a, **_k):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                entered.set()
                release.wait(timeout=2.0)
                seen_minmax.append((float(np.min(audio_input)), float(np.max(audio_input))))
                return iter([_FakeSeg("tardio", -0.1)]), _FakeInfo("es", 0.9)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=BlockingFW)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        arr = np.full(160, 0.5, dtype=np.float32)
        try:
            consumer_task = asyncio.create_task(mgr.transcribe(arr, take_buffer_ownership=True))
            await asyncio.to_thread(entered.wait, 2.0)

            worker_task = mgr._worker_task
            assert worker_task is not None
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)

            # Antes de liberar el hilo nativo: sigue SHUTDOWN_PENDING y el buffer intacto en 0.5
            self.assertNotEqual(mgr.state, "STOPPED")
            self.assertEqual(mgr.state, "SHUTDOWN_PENDING")
            self.assertTrue(mgr.model_loaded)
            self.assertEqual(backend.unload_calls, 0)
            self.assertTrue(np.all(arr == 0.5))

            res = await asyncio.wait_for(consumer_task, timeout=1.0)
            self.assertEqual(res.status, STTStatus.DROPPED_CANCELLED)

            release.set()
            await _until(lambda: mgr.state == "STOPPED", timeout=2.0)
            self.assertEqual(seen_minmax, [(0.5, 0.5)])
            self.assertTrue(np.all(arr == 0.0))
            self.assertEqual(backend.unload_calls, 1)
            self.assertFalse(mgr.model_loaded)

            # Limpieza idempotente
            self.assertTrue(mgr._finalize_shutdown_if_ready())
            self.assertEqual(backend.unload_calls, 1)
        finally:
            release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_r2_sentinel_exceptions_never_leak_end_to_end(self):
        sentinel = "PRUEBA_TEXTO_PRIVADO_P0_12"
        captured_messages: list[str] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                try:
                    captured_messages.append(self.format(record))
                except Exception:
                    captured_messages.append(str(record.getMessage()))

        handler = _CaptureHandler(level=logging.DEBUG)
        root_logger = logging.getLogger()
        mb_logger = logging.getLogger("musicbot")
        prev_root_level = root_logger.level
        prev_mb_level = mb_logger.level
        root_logger.setLevel(logging.DEBUG)
        mb_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(handler)
        mb_logger.addHandler(handler)
        returned_errors: list[str] = []

        try:
            # (a) factory lanza en load() vía voice_processor.process_audio_array
            def _load_boom(*_a, **_k):
                raise RuntimeError(sentinel)

            mgr_a = STTQueueManager(
                backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=_load_boom)
            )
            mgr_a.start(asyncio.get_running_loop())
            try:
                with patch.object(voice_processor, "stt_queue_manager", mgr_a), patch.object(
                    config, "WHISPER_USE_API", False
                ):
                    r_a = await voice_processor.process_audio_array(np.full(320, 0.2, dtype=np.float32), user_id=11)
                    self.assertIsNone(r_a)
            finally:
                await mgr_a.shutdown(timeout=5.0)

            # (b) transcribe() lanza vía translator_stt.transcribe
            class _TranscribeBoom:
                def __init__(self, *_a, **_k):
                    self.model = types.SimpleNamespace(compute_type="int8")

                def transcribe(self, *_a, **_k):
                    raise RuntimeError(sentinel)

            mgr_b = STTQueueManager(
                backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=_TranscribeBoom)
            )
            mgr_b.start(asyncio.get_running_loop())
            try:
                with patch.object(translator_stt, "stt_queue_manager", mgr_b):
                    r_b = await translator_stt.transcribe(np.full(320, 0.2, dtype=np.float32))
                    for val in r_b.values():
                        if isinstance(val, str):
                            returned_errors.append(val)
            finally:
                await mgr_b.shutdown(timeout=5.0)

            # (c) generador perezoso lanza a mitad vía mgr.transcribe directo
            class _GenBoom:
                def __init__(self, *_a, **_k):
                    self.model = types.SimpleNamespace(compute_type="int8")

                def transcribe(self, *_a, **_k):
                    def _gen():
                        yield _FakeSeg("parcial", -0.1)
                        raise RuntimeError(sentinel)

                    return _gen(), _FakeInfo("es", 0.9)

            mgr_c = STTQueueManager(
                backend=FasterWhisperBackend(STTBackendConfig(backend="faster_whisper"), model_factory=_GenBoom)
            )
            mgr_c.start(asyncio.get_running_loop())
            try:
                r_c = await mgr_c.transcribe(np.full(320, 0.2, dtype=np.float32))
                self.assertEqual(r_c.status, STTStatus.ERROR)
                self.assertEqual(r_c.error, "stt_inference_error:RuntimeError")
                returned_errors.append(r_c.error or "")
            finally:
                await mgr_c.shutdown(timeout=5.0)

            # (d) process_audio_file con wav temporal y transcribe_audio lanzando centinela
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                wav_path = tf.name
                tf.write(b"RIFF0000")
            try:
                with patch.object(voice_processor, "transcribe_audio", side_effect=RuntimeError(sentinel)):
                    r_d = await voice_processor.process_audio_file(wav_path, user_id=22)
                    self.assertIsNone(r_d)
            finally:
                if os.path.exists(wav_path):
                    os.remove(wav_path)

            # (e) TranslatorSession._on_speech con stt.transcribe lanzando centinela
            loop = asyncio.get_running_loop()
            g = base_reg.FakeGuild(9201)
            bot = types.SimpleNamespace(get_guild=lambda _gid: g, loop=loop)
            vsm = VoiceSessionManager()
            sess = TranslatorSession(9201, bot, session_manager=vsm)
            sess._listening_active = True
            sess._revoked = False
            sess._session_token = 99
            sink = TranslatorAudioSink(
                on_speech=sess._on_speech,
                active_users=set(),
                loop=loop,
                pass_generation=True,
                owner_tracks_inflight=True,
            )
            sess.sink = sink
            sess.add_user(101)
            gen = sess.get_user_consent_generation(101)
            pcm = bytearray(4800 * 4)
            try:
                with patch(
                    "translator.manager.get_user_settings",
                    new_callable=AsyncMock,
                    return_value={"target_lang": "es", "save_history": 0},
                ), patch("translator.manager.stt.transcribe", side_effect=RuntimeError(sentinel)):
                    await sess._on_speech(101, pcm, consent_gen=gen)
            finally:
                sink.cleanup()
                await vsm.aclose()
        finally:
            root_logger.removeHandler(handler)
            mb_logger.removeHandler(handler)
            root_logger.setLevel(prev_root_level)
            mb_logger.setLevel(prev_mb_level)

        joined_logs = "\n".join(captured_messages)
        self.assertNotIn(sentinel, joined_logs)
        for err in returned_errors:
            self.assertNotIn(sentinel, err)

    async def test_r2_local_files_only_openai_and_faster(self):
        sentinel = "PRUEBA_TEXTO_PRIVADO_P0_12"
        load_mock = MagicMock(return_value=object())
        fake_whisper = types.SimpleNamespace(
            _MODELS={"base": "https://example.invalid/x/base.pt"},
            load_model=load_mock,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules, {"whisper": fake_whisper}):
                b_empty = OpenAIWhisperBackend(
                    STTBackendConfig(
                        backend="openai_whisper",
                        model_size="base",
                        local_files_only=True,
                        download_root=tmp,
                    )
                )
                with self.assertRaises(STTOfflineModelMissingError):
                    b_empty.load()
                self.assertEqual(load_mock.call_count, 0)

                b_missing_path = OpenAIWhisperBackend(
                    STTBackendConfig(
                        backend="openai_whisper",
                        model_path=os.path.join(tmp, "missing.pt"),
                        local_files_only=True,
                    )
                )
                with self.assertRaises(STTOfflineModelMissingError):
                    b_missing_path.load()
                self.assertEqual(load_mock.call_count, 0)

                local_pt = os.path.join(tmp, "base.pt")
                with open(local_pt, "wb") as f:
                    f.write(b"stub")
                b_ok = OpenAIWhisperBackend(
                    STTBackendConfig(
                        backend="openai_whisper",
                        model_size="base",
                        local_files_only=True,
                        download_root=tmp,
                    )
                )
                b_ok.load()
                self.assertEqual(load_mock.call_count, 1)
                self.assertEqual(load_mock.call_args.args[0], local_pt)

        seen_kwargs: list[dict] = []

        def _fw_factory(model_id, **kwargs):
            seen_kwargs.append(dict(kwargs))
            raise RuntimeError(sentinel)

        mgr = STTQueueManager(
            backend=FasterWhisperBackend(
                STTBackendConfig(backend="faster_whisper", local_files_only=True),
                model_factory=_fw_factory,
            )
        )
        mgr.start(asyncio.get_running_loop())
        try:
            res = await mgr.transcribe(np.full(160, 0.2, dtype=np.float32))
            self.assertEqual(res.status, STTStatus.ERROR)
            self.assertEqual(res.error, "stt_load_error:RuntimeError")
            self.assertNotIn(sentinel, res.error or "")
            self.assertEqual(len(seen_kwargs), 1)
            self.assertIs(seen_kwargs[0].get("local_files_only"), True)
        finally:
            await mgr.shutdown(timeout=5.0)


class TestBlockCRound2AsyncioRun(unittest.TestCase):
    """Regresión real con asyncio.run() tras SHUTDOWN_PENDING (P0.11)."""

    def test_r2_asyncio_run_after_shutdown_pending(self):
        entered = threading.Event()
        release = threading.Event()
        seen_minmax: list[tuple[float, float]] = []

        class BlockingFW:
            def __init__(self, *_a, **_k):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                entered.set()
                release.wait(timeout=3.0)
                seen_minmax.append((float(np.min(audio_input)), float(np.max(audio_input))))
                return iter([_FakeSeg("tardio", -0.1)]), _FakeInfo("es", 0.9)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=BlockingFW)
        mgr = STTQueueManager(max_queue_size=3, backend=backend)
        arr_active = np.full(160, 0.5, dtype=np.float32)
        arr_pending = np.full(160, 0.6, dtype=np.float32)
        holder: dict[str, object] = {}

        async def scenario():
            mgr.start(asyncio.get_running_loop())
            asyncio.create_task(mgr.transcribe(arr_active, take_buffer_ownership=True))
            await asyncio.to_thread(entered.wait, 2.0)
            t_pending = asyncio.create_task(mgr.transcribe(arr_pending, take_buffer_ownership=True))
            await _until(lambda: mgr._queue is not None and mgr._queue.qsize() == 1, timeout=1.0)
            assert mgr._current_job is not None
            holder["job_future"] = mgr._current_job.future
            holder["sd"] = await mgr.shutdown(timeout=0.05)
            holder["pending_res"] = await t_pending
            # Salir SIN await del consumidor activo: asyncio.run() cancelará tareas y cerrará el loop

        try:
            asyncio.run(scenario())

            sd = holder["sd"]
            pending_res = holder["pending_res"]
            job_future = holder["job_future"]

            # Tras cerrar el loop, mientras el hilo nativo siga bloqueado:
            self.assertEqual(sd.state, "SHUTDOWN_PENDING")
            self.assertEqual(mgr.state, "SHUTDOWN_PENDING")
            self.assertTrue(mgr.model_loaded)
            self.assertEqual(backend.unload_calls, 0)
            self.assertTrue(np.all(arr_active == 0.5))
            self.assertEqual(pending_res.status, STTStatus.DROPPED_CANCELLED)
            self.assertTrue(np.all(arr_pending == 0.0))
            self.assertTrue(job_future.done())
            self.assertEqual(job_future.result().status, STTStatus.DROPPED_CANCELLED)

            release.set()
            self.assertTrue(mgr.wait_for_native_completion(timeout=2.0))
            _until_sync(lambda: mgr.state == "STOPPED", timeout=2.0)
            self.assertEqual(seen_minmax, [(0.5, 0.5)])
            self.assertTrue(np.all(arr_active == 0.0))
            self.assertFalse(mgr.model_loaded)
            self.assertEqual(backend.unload_calls, 1)

            # Limpieza idempotente
            self.assertTrue(mgr._finalize_shutdown_if_ready())
            self.assertEqual(backend.unload_calls, 1)
        finally:
            release.set()


class TestBlockCRound3(unittest.IsolatedAsyncioTestCase):
    """Regresiones deterministas de Bloque C Ronda 3: P1.11, P1.12 y P0.12 residual."""

    async def test_r3_worker_cancel_while_idle_queue_get(self):
        class OkFW:
            def __init__(self, *_a, **_k):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                return iter([_FakeSeg("ok_restart", -0.1)]), _FakeInfo("es", 0.95)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=OkFW)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        await asyncio.sleep(0.02)
        worker_task = mgr._worker_task
        lag_task = mgr._lag_task
        assert worker_task is not None
        assert lag_task is not None

        worker_task.cancel()
        await _until(lambda: mgr.state == "STOPPED" and lag_task.done(), timeout=2.0)
        self.assertTrue(worker_task.done())
        self.assertTrue(lag_task.done())
        self.assertIsNone(mgr._worker_task)
        self.assertIsNone(mgr._lag_task)
        self.assertFalse(mgr.model_loaded)

        res = await asyncio.wait_for(
            mgr.transcribe(np.full(160, 0.2, dtype=np.float32), take_buffer_ownership=True),
            timeout=2.0,
        )
        self.assertEqual(res.status, STTStatus.OK)
        self.assertEqual(res.text, "ok_restart")
        await mgr.shutdown(timeout=5.0)
        self.assertEqual(mgr.state, "STOPPED")

    async def test_r3_worker_cancel_immediately_after_start_before_body(self):
        class OkFW:
            def __init__(self, *_a, **_k):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                return iter([_FakeSeg("ok_after_early_cancel", -0.1)]), _FakeInfo("es", 0.95)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=OkFW)
        mgr = STTQueueManager(backend=backend)
        loop = asyncio.get_running_loop()
        mgr.start(loop)
        worker_task = mgr._worker_task
        lag_task = mgr._lag_task
        assert worker_task is not None
        assert lag_task is not None
        worker_task.cancel()

        arr_immediate = np.full(160, 0.4, dtype=np.float32)
        # await directo (sin wait_for) ejecuta el prólogo síncrono de transcribe() en el mismo tick
        res_immediate = await mgr.transcribe(arr_immediate, take_buffer_ownership=True)
        self.assertEqual(res_immediate.status, STTStatus.DROPPED_CANCELLED)
        self.assertEqual(res_immediate.error, STTErrorCode.SHUTDOWN.value)
        self.assertTrue(np.all(arr_immediate == 0.0))

        await _until(lambda: mgr.state == "STOPPED" and lag_task.done(), timeout=2.0)
        self.assertTrue(lag_task.done())
        self.assertFalse(mgr.model_loaded)

        res_ok = await asyncio.wait_for(
            mgr.transcribe(np.full(160, 0.2, dtype=np.float32), take_buffer_ownership=True),
            timeout=2.0,
        )
        self.assertEqual(res_ok.status, STTStatus.OK)
        self.assertEqual(res_ok.text, "ok_after_early_cancel")
        await mgr.shutdown(timeout=5.0)

    async def test_r3_shutdown_cancelled_during_load_and_inference(self):
        for phase in ("load", "inference"):
            with self.subTest(phase=phase):
                entered = threading.Event()
                release = threading.Event()
                transcribe_calls = 0
                seen_minmax: list[tuple[float, float]] = []

                class PhasedFW:
                    def __init__(self, *_a, **_k):
                        if phase == "load":
                            entered.set()
                            release.wait(timeout=3.0)
                        self.model = types.SimpleNamespace(compute_type="int8")

                    def transcribe(self, audio_input, **kwargs):
                        nonlocal transcribe_calls
                        transcribe_calls += 1
                        if phase == "inference":
                            entered.set()
                            release.wait(timeout=3.0)
                            seen_minmax.append((float(np.min(audio_input)), float(np.max(audio_input))))
                        return iter([_FakeSeg("ok_restart", -0.1)]), _FakeInfo("es", 0.95)

                backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=PhasedFW)
                mgr = STTQueueManager(backend=backend)
                loop = asyncio.get_running_loop()
                mgr.start(loop)
                arr = np.full(160, 0.5, dtype=np.float32)
                try:
                    consumer = asyncio.create_task(mgr.transcribe(arr, take_buffer_ownership=True))
                    await asyncio.to_thread(entered.wait, 2.0)

                    sd_task = asyncio.create_task(mgr.shutdown(timeout=5.0))
                    await asyncio.sleep(0.02)
                    sd_task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await sd_task

                    self.assertEqual(mgr.state, "SHUTDOWN_PENDING")
                    self.assertEqual(backend.unload_calls, 0)
                    if phase == "inference":
                        self.assertTrue(np.all(arr == 0.5))

                    release.set()
                    await _until(lambda: mgr.state == "STOPPED", timeout=2.0)
                    res_c = await asyncio.wait_for(consumer, timeout=2.0)
                    self.assertEqual(res_c.status, STTStatus.DROPPED_CANCELLED)
                    self.assertFalse(mgr.model_loaded)
                    self.assertEqual(backend.unload_calls, 1)
                    self.assertIsNone(mgr._worker_task)
                    self.assertIsNone(mgr._lag_task)
                    self.assertTrue(np.all(arr == 0.0))
                    if phase == "load":
                        self.assertEqual(transcribe_calls, 0)
                    else:
                        self.assertEqual(seen_minmax, [(0.5, 0.5)])

                    mgr.start(loop)
                    await mgr.shutdown(timeout=5.0)
                    self.assertEqual(mgr.state, "STOPPED")
                finally:
                    release.set()
                    await mgr.shutdown(timeout=5.0)

    async def test_r3_concurrent_and_idempotent_shutdowns(self):
        entered = threading.Event()
        release = threading.Event()
        block_next = True

        class BlockingThenOkFW:
            def __init__(self, *_a, **_k):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                if block_next:
                    entered.set()
                    release.wait(timeout=3.0)
                return iter([_FakeSeg("despues_reinicio", -0.1)]), _FakeInfo("es", 0.95)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=BlockingThenOkFW)
        mgr = STTQueueManager(max_queue_size=4, backend=backend)
        loop = asyncio.get_running_loop()
        mgr.start(loop)
        arr_active = np.full(160, 0.5, dtype=np.float32)
        arr_pending = np.full(160, 0.6, dtype=np.float32)
        try:
            c_active = asyncio.create_task(mgr.transcribe(arr_active, take_buffer_ownership=True))
            await asyncio.to_thread(entered.wait, 2.0)
            c_pending = asyncio.create_task(mgr.transcribe(arr_pending, take_buffer_ownership=True))
            await _until(lambda: mgr._queue is not None and mgr._queue.qsize() == 1, timeout=1.0)

            sd1 = asyncio.create_task(mgr.shutdown(timeout=5.0))
            sd2 = asyncio.create_task(mgr.shutdown(timeout=5.0))
            sd3 = asyncio.create_task(mgr.shutdown(timeout=5.0))
            await asyncio.sleep(0.02)
            self.assertEqual(backend.unload_calls, 0)
            self.assertTrue(np.all(arr_active == 0.5))

            release.set()
            r_sd1, r_sd2, r_sd3 = await asyncio.gather(sd1, sd2, sd3)
            for r_sd in (r_sd1, r_sd2, r_sd3):
                self.assertTrue(r_sd.completed)
                self.assertFalse(r_sd.pending_inference)
                self.assertEqual(r_sd.state, "STOPPED")

            r_active, r_pending = await asyncio.gather(c_active, c_pending)
            self.assertEqual(r_active.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(r_pending.status, STTStatus.DROPPED_CANCELLED)
            self.assertTrue(np.all(arr_active == 0.0))
            self.assertTrue(np.all(arr_pending == 0.0))
            self.assertEqual(backend.unload_calls, 1)

            r_sd4 = await mgr.shutdown(timeout=5.0)
            self.assertTrue(r_sd4.completed)
            self.assertEqual(r_sd4.state, "STOPPED")
            self.assertEqual(backend.unload_calls, 1)

            block_next = False
            mgr.start(loop)
            res_ok = await mgr.transcribe(np.full(160, 0.2, dtype=np.float32))
            self.assertEqual(res_ok.status, STTStatus.OK)
            self.assertEqual(res_ok.text, "despues_reinicio")
            await mgr.shutdown(timeout=5.0)
        finally:
            release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_r3_sentinel_in_openai_client_init_and_pytorch_threads_config(self):
        sentinel_openai = "TOKEN_CENTINELA_OPENAI_P0_12"
        sentinel_torch = "TORCH_CENTINELA_P0_12"
        captured: list[str] = []

        class _CapHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                try:
                    captured.append(self.format(record))
                except Exception:
                    captured.append(str(record.getMessage()))

        handler = _CapHandler(level=logging.DEBUG)
        root_lg = logging.getLogger()
        mb_lg = logging.getLogger("musicbot")
        prev_root = root_lg.level
        prev_mb = mb_lg.level
        root_lg.setLevel(logging.DEBUG)
        mb_lg.setLevel(logging.DEBUG)
        root_lg.addHandler(handler)
        mb_lg.addHandler(handler)

        def _fake_async_openai(**_kwargs):
            raise RuntimeError(sentinel_openai)

        def _fake_set_num_threads(_n):
            raise RuntimeError(sentinel_torch)

        fake_openai = types.SimpleNamespace(AsyncOpenAI=_fake_async_openai)
        fake_torch = types.SimpleNamespace(set_num_threads=_fake_set_num_threads)
        prev_client = voice_processor._openai_client
        voice_processor._openai_client = None
        try:
            with patch.dict(sys.modules, {"openai": fake_openai, "torch": fake_torch}), patch.object(
                config, "OPENAI_API_KEY", "fake-api-key-init-only"
            ):
                client = voice_processor._load_openai_client()
                self.assertIsNone(client)
                backend = OpenAIWhisperBackend(STTBackendConfig(backend="openai_whisper"))
                backend._configure_torch_threads_once()
        finally:
            voice_processor._openai_client = prev_client
            root_lg.removeHandler(handler)
            mb_lg.removeHandler(handler)
            root_lg.setLevel(prev_root)
            mb_lg.setLevel(prev_mb)

        joined = "\n".join(captured)
        self.assertNotIn(sentinel_openai, joined)
        self.assertNotIn(sentinel_torch, joined)
        self.assertIn("RuntimeError", joined)

    async def test_p2_1_single_shutdown_overlapping_restart(self):
        gen1_entered = threading.Event()
        gen1_release = threading.Event()
        gen2_entered = threading.Event()
        gen2_release = threading.Event()
        call_idx = 0

        class OverlapFW:
            def __init__(self, *_a, **_k):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    gen1_entered.set()
                    gen1_release.wait(timeout=3.0)
                    return iter([_FakeSeg("gen1", -0.1)]), _FakeInfo("es", 0.9)
                gen2_entered.set()
                gen2_release.wait(timeout=3.0)
                return iter([_FakeSeg("gen2_ok", -0.1)]), _FakeInfo("es", 0.95)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=OverlapFW)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        holder: dict[str, asyncio.Task] = {}
        try:
            c1 = asyncio.create_task(mgr.transcribe(np.full(160, 0.5, dtype=np.float32)))
            await asyncio.to_thread(gen1_entered.wait, 2.0)

            w1 = mgr._worker_task
            assert w1 is not None
            # Al terminar gen 1 (después de _on_worker_task_done), disparar reinicio de gen 2 inmediatamente
            def _restart_on_gen1_done(_t):
                if mgr.state == "STOPPED":
                    holder["t_new"] = asyncio.create_task(
                        mgr.transcribe(np.full(160, 0.2, dtype=np.float32))
                    )

            w1.add_done_callback(_restart_on_gen1_done)
            sd_task = asyncio.create_task(mgr.shutdown(timeout=5.0))
            await asyncio.sleep(0.02)
            gen1_release.set()

            sd_res = await asyncio.wait_for(sd_task, timeout=2.0)
            self.assertTrue(sd_res.completed)
            self.assertFalse(sd_res.pending_inference)
            self.assertEqual(sd_res.state, "STOPPED")

            await _until(lambda: "t_new" in holder, timeout=2.0)
            await asyncio.to_thread(gen2_entered.wait, 2.0)
            self.assertEqual(mgr.state, "RUNNING")

            gen2_release.set()
            r1 = await asyncio.wait_for(c1, timeout=2.0)
            r_new = await asyncio.wait_for(holder["t_new"], timeout=2.0)
            self.assertEqual(r1.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(r_new.status, STTStatus.OK)
            self.assertEqual(r_new.text, "gen2_ok")
        finally:
            gen1_release.set()
            gen2_release.set()
            await mgr.shutdown(timeout=5.0)

    async def test_p2_1_concurrent_shutdowns_overlapping_restart(self):
        gen1_entered = threading.Event()
        gen1_release = threading.Event()
        gen2_entered = threading.Event()
        gen2_release = threading.Event()
        call_idx = 0

        class OverlapFW:
            def __init__(self, *_a, **_k):
                self.model = types.SimpleNamespace(compute_type="int8")

            def transcribe(self, audio_input, **kwargs):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    gen1_entered.set()
                    gen1_release.wait(timeout=3.0)
                    return iter([_FakeSeg("gen1", -0.1)]), _FakeInfo("es", 0.9)
                gen2_entered.set()
                gen2_release.wait(timeout=3.0)
                return iter([_FakeSeg("gen2_concurrent_ok", -0.1)]), _FakeInfo("es", 0.95)

        backend = _TrackedFW(STTBackendConfig(backend="faster_whisper"), model_factory=OverlapFW)
        mgr = STTQueueManager(backend=backend)
        mgr.start(asyncio.get_running_loop())
        holder: dict[str, asyncio.Task] = {}
        try:
            c1 = asyncio.create_task(mgr.transcribe(np.full(160, 0.5, dtype=np.float32)))
            await asyncio.to_thread(gen1_entered.wait, 2.0)

            w1 = mgr._worker_task
            assert w1 is not None

            def _restart_on_gen1_done(_t):
                if mgr.state == "STOPPED":
                    holder["t_new"] = asyncio.create_task(
                        mgr.transcribe(np.full(160, 0.2, dtype=np.float32))
                    )

            w1.add_done_callback(_restart_on_gen1_done)
            sd1 = asyncio.create_task(mgr.shutdown(timeout=5.0))
            sd2 = asyncio.create_task(mgr.shutdown(timeout=5.0))
            sd3 = asyncio.create_task(mgr.shutdown(timeout=5.0))
            await asyncio.sleep(0.02)
            gen1_release.set()

            r_sd1, r_sd2, r_sd3 = await asyncio.wait_for(asyncio.gather(sd1, sd2, sd3), timeout=2.0)
            for r_sd in (r_sd1, r_sd2, r_sd3):
                self.assertTrue(r_sd.completed)
                self.assertFalse(r_sd.pending_inference)
                self.assertEqual(r_sd.state, "STOPPED")

            await _until(lambda: "t_new" in holder, timeout=2.0)
            await asyncio.to_thread(gen2_entered.wait, 2.0)
            self.assertEqual(mgr.state, "RUNNING")

            gen2_release.set()
            r1 = await asyncio.wait_for(c1, timeout=2.0)
            r_new = await asyncio.wait_for(holder["t_new"], timeout=2.0)
            self.assertEqual(r1.status, STTStatus.DROPPED_CANCELLED)
            self.assertEqual(r_new.status, STTStatus.OK)
            self.assertEqual(r_new.text, "gen2_concurrent_ok")
        finally:
            gen1_release.set()
            gen2_release.set()
            await mgr.shutdown(timeout=5.0)



