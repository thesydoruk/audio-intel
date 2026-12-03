"""Keep NumPy's BLAS from filling the machine with idle threads.

OpenBLAS, the BLAS inside the NumPy wheels, starts a thread per core the first time it
multiplies two matrices, and those threads spin for a while after every product before
they sleep. With the models on a GPU the service's own matrix work is small and
frequent (the mel filter bank of every Whisper window is one product), so on a
many-core host the pool mostly burns cores, and the threads that feed the GPU wait
behind it. Measured on a 32-core host with 16 short requests in flight: 15 cores busy
and 10.3 requests a second with the pool at its default, 4 cores and 12.5 with one
thread.

OpenBLAS reads its thread count once, when it loads, so :func:`limit_blas_threads`
runs from :mod:`audio_intel.config` before anything imports NumPy. A count that is
already set in the environment is left alone. PyTorch's and CTranslate2's own pools
are not touched.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

OPENBLAS_VARIABLE = "OPENBLAS_NUM_THREADS"


def blas_thread_limit(environ: MutableMapping[str, str]) -> int:
    """Threads for NumPy's BLAS asked for by ``BLAS_THREADS`` (0 = the library's default).

    Unset or ``auto``: one thread when Whisper runs on a GPU, no limit on a CPU-only
    install, where nothing was measured.
    """
    raw = environ.get("BLAS_THREADS", "").strip().lower()
    if raw not in ("", "auto"):
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    on_cpu = environ.get("ASR_DEVICE", "").strip().lower() == "cpu"
    return 0 if on_cpu else 1


def limit_blas_threads(environ: MutableMapping[str, str] | None = None) -> int:
    """Hand the limit to OpenBLAS through its variable; returns it (0 = left alone)."""
    environ = os.environ if environ is None else environ
    threads = blas_thread_limit(environ)
    if threads > 0:
        environ.setdefault(OPENBLAS_VARIABLE, str(threads))
    return threads
