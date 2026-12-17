"""
buffer.py — Thread-local stdout capture.

A naive `sys.stdout = io.StringIO()` reassignment is safe under forked
worker processes (each has its own sys.stdout) but races under real
threads (sys.stdout is one process-global object — concurrent redirects
overwrite each other, and print() output lands in the wrong buffer).

install_thread_local_stdout() installs a proxy, once, that routes write()
to whichever buffer the calling thread registered via capture_stdout().
Threads that never call capture_stdout() pass through to the real stdout
unchanged.
"""
from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from io import StringIO

_tls = threading.local()


class _ThreadLocalStdout:
    def __init__(self, real):
        self._real = real

    def write(self, s: str) -> int:
        buf = getattr(_tls, "buf", None)
        return (buf or self._real).write(s)

    def flush(self) -> None:
        buf = getattr(_tls, "buf", None)
        (buf or self._real).flush()

    def __getattr__(self, name):
        # Anything not overridden above (isatty, encoding, ...) — delegate
        # to the real stdout so libraries probing for stream capabilities
        # don't break.
        return getattr(self._real, name)


def install_thread_local_stdout() -> None:
    """Call once at process startup, before any ThreadPoolExecutor work
    starts. Idempotent."""
    if not isinstance(sys.stdout, _ThreadLocalStdout):
        sys.stdout = _ThreadLocalStdout(sys.stdout)


@contextmanager
def capture_stdout():
    """Redirect this thread's print() output into a fresh StringIO.
    Other concurrently running threads are unaffected.

    Installs the thread-local stdout proxy itself if it isn't already in
    place — callers don't need to remember the setup step, and repeated
    calls are cheap (install is idempotent)."""
    install_thread_local_stdout()
    buf = StringIO()
    _tls.buf = buf
    try:
        yield buf
    finally:
        _tls.buf = None


def inherit_stdout_buffer(buf: StringIO):
    """Register an already-existing buffer as this thread's target —
    used so a nested ThreadPoolExecutor's child threads write into the
    same buffer as their parent worker instead of getting their own."""
    _tls.buf = buf
