"""Capture-loop pacing: live sources must not lose frames to loop sleeps."""

from __future__ import annotations

import time

import numpy as np
import pytest

from autoptz.engine.pipeline.ingest import RTSPAdapter, SourceAdapter, USBAdapter

_FRAME = np.zeros((4, 4, 3), dtype=np.uint8)


class _LiveSource(SourceAdapter):
    """Blocking source that emits frames on a fixed schedule, like a camera."""

    _source_paced = True

    def __init__(self, source_fps: float, target_fps: float) -> None:
        super().__init__("pacing", target_fps=target_fps)
        self._period = 1.0 / source_fps
        self._next = 0.0
        self.produced = 0

    def _open(self) -> bool:
        self._next = time.monotonic()
        return True

    def _read_frame(self):
        self._next += self._period
        time.sleep(max(0.0, self._next - time.monotonic()))
        self.produced += 1
        return _FRAME

    def _close(self) -> None:
        pass


class _PullSource(_LiveSource):
    """Non-blocking source (like NDI FrameSync): the loop sets the pace."""

    _source_paced = False

    def _read_frame(self):
        self.produced += 1
        return _FRAME


def _run(adapter: _LiveSource, seconds: float = 2.0) -> tuple[float, float]:
    adapter.start()
    time.sleep(0.3)
    delivered, produced, t0 = adapter.status.frames_total, adapter.produced, time.monotonic()
    time.sleep(seconds)
    delivered = adapter.status.frames_total - delivered
    produced = adapter.produced - produced
    elapsed = time.monotonic() - t0
    adapter.stop()
    return delivered / elapsed, produced / elapsed


@pytest.mark.parametrize("target", [30.0, 60.0])
def test_live_source_is_fully_drained(target: float) -> None:
    delivered, read = _run(_LiveSource(source_fps=30.0, target_fps=target))
    assert delivered == pytest.approx(30.0, abs=2.0)
    assert read == pytest.approx(30.0, abs=2.0)


def test_live_source_drops_surplus_but_keeps_reading() -> None:
    delivered, read = _run(_LiveSource(source_fps=60.0, target_fps=15.0))
    assert delivered == pytest.approx(15.0, abs=2.0)
    assert read == pytest.approx(60.0, abs=4.0)


def test_pull_source_holds_target_despite_sleep_overshoot() -> None:
    adapter = _PullSource(source_fps=30.0, target_fps=30.0)
    real_wait = adapter._stop_event.wait
    adapter._stop_event.wait = lambda timeout=None: real_wait((timeout or 0.0) + 0.012)
    delivered, _ = _run(adapter)
    assert delivered == pytest.approx(30.0, abs=2.0)


@pytest.mark.parametrize(
    ("url", "expected"),
    [("rtsp://host/s", True), ("RTMP://host/s", True), ("http://host/clip.mp4", False)],
)
def test_rtsp_source_pacing_depends_on_url(url: str, expected: bool) -> None:
    assert RTSPAdapter("r", url=url)._source_paced is expected


def test_usb_is_source_paced() -> None:
    assert USBAdapter("u", source=0)._source_paced is True
