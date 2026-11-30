"""Panasonic AW-series PTZ over the camera's HTTP CGI interface.

Command set as used by the MIT-licensed Bitfocus module
``companion-module-panasonic-ptz``:

  ``/cgi-bin/aw_ptz?cmd=%23<command>&res=1``
    ``PTSppss``  pan/tilt speed, 01-99 each, 50 = stop (pan >50 right, tilt >50 up)
    ``Znn``      zoom speed, 01-99, 50 = stop (>50 tele)
    ``Rnn``/``Mnn``  recall / store preset 00-99
    ``APCpppptttt``  absolute pan/tilt (8000 8000 = home)

The control loop calls :meth:`PanasonicPTZBackend.move_velocity` many times a
second from the video thread, so nothing here blocks the caller: a sender thread
transmits only the newest pan/tilt and zoom values, only when they change, and
leaves at least :data:`_MIN_INTERVAL_S` between requests as the cameras expect.
Unchanged values are not repeated, so an idle tracker does not override moves
made from another controller.
"""

from __future__ import annotations

import logging
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable

from autoptz.engine.ptz.base import PTZBackend, PTZCaps

log = logging.getLogger(__name__)

_MIN_INTERVAL_S = 0.13
_RETRY_S = 0.5
_TIMEOUT_S = 1.0
_STOP_PT = "PTS5050"
_STOP_ZOOM = "Z50"

# Requests go straight to the camera on the LAN, never through a system proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_get(url: str) -> str:
    with _OPENER.open(url, timeout=_TIMEOUT_S) as response:
        return response.read(256).decode("ascii", "replace").strip()


def _speed(value: float) -> int:
    """Map a normalised velocity [-1, 1] to the camera's 01-99 scale."""
    return 50 + round(max(-1.0, min(1.0, float(value))) * 49)


class PanasonicPTZBackend(PTZBackend):
    """PTZ backend for Panasonic AW cameras (AW-UE150 and relatives).

    Args:
        host:  Camera address.
        port:  HTTP port.
        fetch: ``url -> response text``; injectable for tests.

    Raises:
        ConnectionError: the host does not answer as a Panasonic AW camera.
    """

    def __init__(self, host: str, port: int = 80, fetch: Callable[[str], str] = _http_get) -> None:
        super().__init__()
        self._base = f"http://{host}:{port}/cgi-bin"
        self._fetch = fetch
        try:
            ident = fetch(f"{self._base}/aw_cam?cmd=QID&res=1")
        except OSError as exc:
            raise ConnectionError(f"no answer from {host}:{port}") from exc
        if not ident.startswith("OID:"):
            raise ConnectionError(f"{host}:{port} is not a Panasonic AW camera")
        self.model = ident[4:]
        self.caps = PTZCaps(native_presets=True)

        self._cond = threading.Condition()
        self._wanted: dict[str, str] = {}  # "pt" / "zoom" -> newest command
        self._sent: dict[str, str] = {}  # what the camera last acknowledged
        self._queue: deque[str] = deque()  # one-off commands, in order
        self._last_key: str | None = None  # speed axis sent most recently
        self._closed = False
        self._failing = False
        self._last_request_t = 0.0
        self._thread = threading.Thread(target=self._send_loop, name="panasonic-ptz", daemon=True)
        self._thread.start()

    # ── PTZBackend interface ──────────────────────────────────────────────────

    def move_velocity(self, pan: float, tilt: float, zoom: float = 0.0) -> None:
        self._want(pt=f"PTS{_speed(pan):02d}{_speed(tilt):02d}", zoom=f"Z{_speed(zoom):02d}")

    def stop(self) -> None:
        self._want(pt=_STOP_PT, zoom=_STOP_ZOOM)

    def goto_preset(self, idx: int) -> None:
        self._one_off(f"R{int(idx):02d}", idx, moves=True)

    def save_preset(self, idx: int) -> None:
        self._one_off(f"M{int(idx):02d}", idx)

    def home(self) -> None:
        self._one_off("APC80008000", 0, moves=True)

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            moving = (
                self._wanted.get("pt", _STOP_PT) != _STOP_PT
                or self._wanted.get("zoom", _STOP_ZOOM) != _STOP_ZOOM
                or self._sent.get("pt", _STOP_PT) != _STOP_PT
                or self._sent.get("zoom", _STOP_ZOOM) != _STOP_ZOOM
            )
            self._cond.notify_all()
        self._thread.join(timeout=_TIMEOUT_S + _MIN_INTERVAL_S + 0.5)
        if moving:  # never leave the camera drifting
            for command in (_STOP_PT, _STOP_ZOOM):
                self._pace()
                self._request(command)

    # ── sending ───────────────────────────────────────────────────────────────

    def _want(self, **commands: str) -> None:
        with self._cond:
            if self._closed:
                return
            for key, command in commands.items():
                # A camera we have never moved needs no initial stop.
                idle = command in (_STOP_PT, _STOP_ZOOM)
                if idle and key not in self._wanted:
                    continue
                self._wanted[key] = command
            self._cond.notify_all()

    def _one_off(self, command: str, idx: int, *, moves: bool = False) -> None:
        if not 0 <= int(idx) <= 99:
            log.warning("Panasonic preset %s out of range 0-99; ignored.", idx)
            return
        with self._cond:
            if self._closed:
                return
            if moves:  # halt any speed move first (stops are sent before one-offs)
                for key in self._wanted:
                    self._wanted[key] = _STOP_PT if key == "pt" else _STOP_ZOOM
            self._queue.append(command)
            self._cond.notify_all()

    def _next(self) -> tuple[str | None, str] | None:
        """Pick the next command to send.  Caller holds ``_cond``."""
        pending = [k for k in ("pt", "zoom") if self._wanted.get(k) != self._sent.get(k)]
        # Stops go first, then one-off commands, then speed changes.
        for key in pending:
            if self._wanted[key] in (_STOP_PT, _STOP_ZOOM):
                return key, self._wanted[key]
        if self._queue:
            return None, self._queue[0]
        if pending:
            # Take turns: a pan/tilt value that keeps changing must not starve zoom.
            key = next((k for k in pending if k != self._last_key), pending[0])
            return key, self._wanted[key]
        return None

    def _send_loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._closed or self._next() is not None)
                if self._closed:
                    return
            self._pace()
            with self._cond:  # re-read: a newer value may have arrived meanwhile
                item = self._next()
                if self._closed:
                    return
            if item is None:
                continue
            key, command = item
            ok = self._request(command)
            with self._cond:
                self._last_key = key
                if key is None:
                    if self._queue:
                        self._queue.popleft()  # one-offs are not retried
                    if not command.startswith("M"):
                        # The camera is now moving to a position: forget speed
                        # state so an idle stop does not interrupt it.
                        self._wanted.clear()
                        self._sent.clear()
                elif ok:
                    self._sent[key] = command
                else:
                    self._sent.pop(key, None)
                    self._cond.wait(timeout=_RETRY_S)

    def _pace(self) -> None:
        delay = self._last_request_t + _MIN_INTERVAL_S - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def _request(self, command: str) -> bool:
        self._last_request_t = time.monotonic()
        try:
            reply = self._fetch(f"{self._base}/aw_ptz?cmd=%23{command}&res=1")
        except Exception as exc:  # noqa: BLE001 — a PTZ hiccup must not crash anything
            if not self._failing:
                log.warning("Panasonic PTZ request failed (%s); retrying.", exc)
            self._failing = True
            return False
        self._failing = False
        if reply[:2] in ("er", "eR", "ER"):
            log.warning("Panasonic camera rejected %s: %s", command, reply)
        return True
