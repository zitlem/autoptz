"""A DirectML session that serialises ``run`` and survives losing the GPU.

DirectML does not support concurrent ``Run`` calls on one session: doing so
crashes the process with an access violation.  Cameras share detector sessions,
so each session carries its own lock.

Windows can also remove or suspend the GPU device (driver reset, crash, ...),
after which every ``run`` fails for as long as a session on that device exists.
Recovery therefore releases *all* DirectML sessions, then rebuilds each one on
its next use.  If Windows keeps handing back the dead device, ``run`` keeps
raising :class:`GpuDeviceLost`, which the camera worker shows to the operator.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
import weakref
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

PROVIDER = "DmlExecutionProvider"
_RETRY_S = 5.0
# DXGI_ERROR_DEVICE_REMOVED / _HUNG / _RESET / DRIVER_INTERNAL_ERROR
_LOST_MARKERS = (
    "887a0005",
    "887a0006",
    "887a0007",
    "887a0020",
    "device instance has been suspended",
    "getdeviceremovedreason",
)

_sessions: weakref.WeakSet[DirectMLSession] = weakref.WeakSet()
_release_lock = threading.Lock()


class GpuDeviceLost(RuntimeError):
    """The GPU device is gone and has not been recovered (yet)."""


def is_device_lost(message: str) -> bool:
    text = message.lower()
    return any(marker in text for marker in _LOST_MARKERS)


class DirectMLSession:
    """Stands in for an ``InferenceSession`` created with the DirectML provider.

    Args:
        session: the freshly built session.
        rebuild: builds a replacement after the GPU device was lost.
    """

    def __init__(self, session: Any, rebuild: Callable[[], Any]) -> None:
        self._inner: Any | None = session
        self._rebuild = rebuild
        self._lock = threading.Lock()
        self._retry_at = 0.0
        self._providers = list(session.get_providers())
        self._inputs = getattr(session, "get_inputs", list)()
        self._outputs = getattr(session, "get_outputs", list)()
        _sessions.add(self)

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_inputs(self) -> Any:
        return self._inputs

    def get_outputs(self) -> Any:
        return self._outputs

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self._inner is None:
                self._restore()
            try:
                return self._inner.run(*args, **kwargs)
            except Exception as exc:
                if not is_device_lost(str(exc)):
                    raise
                # Keep only the text: the traceback references the dead session.
                reason = str(exc)
        log.error("GPU device lost; releasing DirectML sessions to rebuild them. %s", reason)
        _release_all()
        raise GpuDeviceLost(f"GPU connection lost: {reason}")

    def _restore(self) -> None:
        """Rebuild the session, at most once per retry interval.  Holds ``_lock``."""
        now = time.monotonic()
        if now < self._retry_at:
            raise GpuDeviceLost("GPU connection lost: waiting to retry")
        self._retry_at = now + _RETRY_S
        failure = ""
        try:
            session = self._rebuild()
            if session.get_providers()[0] == PROVIDER:
                self._inner = session
            else:  # never fall back to the CPU without saying so
                failure = "the GPU is not available"
        except Exception as exc:  # noqa: BLE001 — retried later
            failure = str(exc)
        if failure:
            raise GpuDeviceLost(f"GPU connection lost: rebuild failed: {failure}")
        log.warning("DirectML session rebuilt after losing the GPU device.")


def _release_all() -> None:
    """Drop every DirectML session so that Windows can create a new device."""
    with _release_lock:
        sessions = list(_sessions)
        retry_at = time.monotonic() + 1.0
        for session in sessions:
            session._retry_at = max(session._retry_at, retry_at)
        for session in sessions:
            with session._lock:
                session._inner = None
        gc.collect()
