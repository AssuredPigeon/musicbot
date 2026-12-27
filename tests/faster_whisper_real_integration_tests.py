"""Pruebas offline de integración contra la dependencia opcional faster-whisper.

Se ejecuta en el job CI `regression-faster-whisper-optional` tras instalar:
  pip install -r requirements-faster-whisper.txt
No descarga pesos de modelos ni accede a la red.
"""

from __future__ import annotations

import inspect
import unittest

import ctranslate2  # type: ignore
import faster_whisper  # type: ignore
from faster_whisper import WhisperModel  # type: ignore

from utils.stt_backends import (
    FasterWhisperBackend,
    STTBackendConfig,
    create_stt_backend,
    is_faster_whisper_available,
    resolve_stt_backend_name,
)


class TestRealFasterWhisperOptionalIntegration(unittest.TestCase):
    def test_packages_loaded_from_site_packages_and_auto_resolution(self):
        fw_file = inspect.getfile(faster_whisper).replace("\\", "/")
        ct2_file = inspect.getfile(ctranslate2).replace("\\", "/")
        self.assertIn("site-packages", fw_file)
        self.assertIn("site-packages", ct2_file)
        self.assertTrue(is_faster_whisper_available())
        self.assertEqual(resolve_stt_backend_name("auto"), "faster_whisper")

        backend = create_stt_backend(STTBackendConfig(backend="auto"))
        self.assertIsInstance(backend, FasterWhisperBackend)
        self.assertFalse(backend.is_loaded)

    def test_whisper_model_init_and_transcribe_signatures_match_backend_kwargs(self):
        init_sig = inspect.signature(WhisperModel.__init__)
        init_params = set(init_sig.parameters.keys())
        has_init_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in init_sig.parameters.values()
        )
        expected_init_kwargs = {
            "device",
            "compute_type",
            "cpu_threads",
            "num_workers",
            "local_files_only",
            "download_root",
        }
        if not has_init_var_kw:
            missing_init = expected_init_kwargs - init_params
            self.assertEqual(missing_init, set(), f"Faltan kwargs en WhisperModel.__init__: {missing_init}")

        tr_sig = inspect.signature(WhisperModel.transcribe)
        tr_params = set(tr_sig.parameters.keys())
        has_tr_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in tr_sig.parameters.values()
        )
        expected_tr_kwargs = {
            "language",
            "task",
            "beam_size",
            "best_of",
            "temperature",
            "condition_on_previous_text",
            "vad_filter",
            "initial_prompt",
        }
        if not has_tr_var_kw:
            missing_tr = expected_tr_kwargs - tr_params
            self.assertEqual(missing_tr, set(), f"Faltan kwargs en WhisperModel.transcribe: {missing_tr}")

    def test_cpu_compute_types_include_float32_and_int8(self):
        supported = set(ctranslate2.get_supported_compute_types("cpu"))
        self.assertIn("float32", supported)
        self.assertTrue(
            "int8" in supported or "int8_float32" in supported,
            f"Se esperaba soporte int8 en CPU, obtenido: {sorted(supported)}",
        )
