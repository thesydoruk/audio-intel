"""Thread limit for NumPy's BLAS (``BLAS_THREADS``)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audio_intel.blas_threads import (  # noqa: E402
    OPENBLAS_VARIABLE,
    blas_thread_limit,
    limit_blas_threads,
)


class BlasThreadsTest(unittest.TestCase):
    def test_one_thread_by_default_on_a_gpu(self) -> None:
        for environ in ({}, {"ASR_DEVICE": "cuda"}, {"BLAS_THREADS": "auto"}):
            with self.subTest(environ=environ):
                self.assertEqual(limit_blas_threads(environ), 1)
                self.assertEqual(environ[OPENBLAS_VARIABLE], "1")

    def test_a_cpu_install_keeps_the_library_default(self) -> None:
        environ = {"ASR_DEVICE": "cpu"}
        self.assertEqual(limit_blas_threads(environ), 0)
        self.assertEqual(environ, {"ASR_DEVICE": "cpu"})

    def test_an_explicit_count_applies_on_any_device(self) -> None:
        environ = {"ASR_DEVICE": "cpu", "BLAS_THREADS": "4"}
        self.assertEqual(limit_blas_threads(environ), 4)
        self.assertEqual(environ[OPENBLAS_VARIABLE], "4")

    def test_zero_turns_the_limit_off(self) -> None:
        environ = {"BLAS_THREADS": "0"}
        self.assertEqual(limit_blas_threads(environ), 0)
        self.assertNotIn(OPENBLAS_VARIABLE, environ)

    def test_a_count_that_is_already_set_wins(self) -> None:
        environ = {OPENBLAS_VARIABLE: "6"}
        limit_blas_threads(environ)
        self.assertEqual(environ[OPENBLAS_VARIABLE], "6")

    def test_nonsense_falls_back_to_auto(self) -> None:
        self.assertEqual(blas_thread_limit({"BLAS_THREADS": "many"}), 1)


if __name__ == "__main__":
    unittest.main()
