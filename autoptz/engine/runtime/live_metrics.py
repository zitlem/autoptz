"""CPU / memory metrics for the running UI, without stalling the video pipeline.

:func:`~autoptz.engine.runtime.diagnostics.system_metrics` makes psutil calls
that can take hundreds of milliseconds each on some Windows machines, holding the
GIL.  Polled about once a second from the app process, that starves the capture
and inference threads.  On Windows the sampling therefore runs in a small helper
process, and callers here only read the latest result it sent.

Other platforms sample in-process, as before.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
import threading
import time
from typing import Any

log = logging.getLogger(__name__)

_INTERVAL_S = 3.0  # pause between samples in the helper
_STALE_S = 20.0  # older results are reported as unavailable
_RESTART_S = 30.0  # minimum gap between helper (re)starts

_lock = threading.Lock()
_proc: Any | None = None
_conn: Any | None = None
_latest: dict[str, Any] | None = None
_latest_t = 0.0
_started_t: float | None = None


def _use_helper_process() -> bool:
    return sys.platform == "win32"


def live_metrics() -> dict[str, Any]:
    """Return the newest metrics without blocking.

    Same keys as ``system_metrics``; ``{"available": False}`` until the first
    sample arrives, or when the helper has stopped reporting.
    """
    if not _use_helper_process():
        from autoptz.engine.runtime.diagnostics import system_metrics

        return system_metrics()

    global _latest, _latest_t
    with _lock:
        now = time.monotonic()
        try:
            if _proc is None or not _proc.is_alive():
                _start(now)
            while _conn is not None and _conn.poll():
                _latest, _latest_t = _conn.recv(), now
        except Exception:  # noqa: BLE001 — metrics must never break the caller
            log.debug("metrics helper unavailable", exc_info=True)
        if _latest is None or now - _latest_t > _STALE_S:
            return {"available": False}
        return dict(_latest)


def _start(now: float) -> None:
    """(Re)start the helper process, rate limited.  Caller holds ``_lock``."""
    global _proc, _conn, _started_t
    if _started_t is not None and now - _started_t < _RESTART_S:
        return
    _started_t = now
    if _conn is not None:
        _conn.close()
        _conn = None
    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_sample_forever,
        args=(sender, os.getpid(), _INTERVAL_S),
        name="autoptz-metrics",
        daemon=True,
    )
    proc.start()
    sender.close()
    _proc, _conn = proc, receiver


def shutdown() -> None:
    """Stop the helper process, if any."""
    global _proc, _conn, _latest, _started_t
    with _lock:
        if _proc is not None:
            _proc.terminate()
            _proc.join(timeout=2.0)
        if _conn is not None:
            _conn.close()
        _proc = _conn = _latest = _started_t = None


def _sample_forever(conn: Any, app_pid: int, interval_s: float) -> None:
    """Helper-process entry point: sample the app's metrics until it exits."""
    import psutil

    from autoptz.engine.runtime import diagnostics

    # Report on the app's process tree, not on this helper.
    diagnostics._PROC = psutil.Process(app_pid)
    diagnostics._EXCLUDE_PIDS.add(os.getpid())
    parent = mp.parent_process()
    while True:
        try:
            conn.send(diagnostics.system_metrics())
        except (BrokenPipeError, OSError):
            return
        if parent is None:
            time.sleep(interval_s)
            continue
        parent.join(interval_s)
        if not parent.is_alive():
            return
