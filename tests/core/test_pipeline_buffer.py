from __future__ import annotations

import threading
import time

from src.core.pipeline.buffer import capture_stdout, install_thread_local_stdout


def test_capture_stdout_isolates_concurrent_threads():
    install_thread_local_stdout()
    results: dict[str, str] = {}

    def worker(tag: str, delay: float):
        with capture_stdout() as buf:
            print(f"start-{tag}")
            time.sleep(delay)
            print(f"end-{tag}")
            results[tag] = buf.getvalue()

    # Thread A prints slowly, thread B prints fast and finishes first —
    # a naive `sys.stdout = buf` swap would let B's redirect clobber A's,
    # causing A's later print to land in B's buffer.
    t_a = threading.Thread(target=worker, args=("A", 0.05))
    t_b = threading.Thread(target=worker, args=("B", 0.0))
    t_a.start()
    t_b.start()
    t_a.join()
    t_b.join()

    assert results["A"] == "start-A\nend-A\n"
    assert results["B"] == "start-B\nend-B\n"


def test_capture_stdout_falls_back_to_real_stdout_outside_context(capsys):
    install_thread_local_stdout()
    print("not captured")
    out = capsys.readouterr().out
    assert "not captured" in out
