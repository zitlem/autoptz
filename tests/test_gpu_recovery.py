"""Losing the GPU device is recovered where possible and never hidden."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from autoptz.config.models import CameraConfig
from autoptz.engine import camera_worker as cw
from autoptz.engine.camera_worker import CameraWorker
from autoptz.engine.runtime import directml
from autoptz.engine.runtime.directml import DirectMLSession, GpuDeviceLost
from autoptz.engine.runtime.messages import DETECTION_FAILING, HealthState
from autoptz.ui.widgets.camera_tile import _health_chip_text

LOST = "[ONNXRuntimeError] 887A0005 The GPU device instance has been suspended."


class Session:
    def __init__(self, provider: str = directml.PROVIDER, error: str = "") -> None:
        self.provider, self.error = provider, error

    def get_providers(self):
        return [self.provider]

    def run(self, *args):
        if self.error:
            raise RuntimeError(self.error)
        return "ok"


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(directml.time, "monotonic", lambda: now[0])
    return now


def _session(first: Session, *later):
    queue, built = list(later), []

    def rebuild():
        built.append(1)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return DirectMLSession(first, rebuild), built


def test_other_errors_pass_through_and_keep_the_session(clock) -> None:
    first = Session(error="bad input shape")
    session, built = _session(first)
    with pytest.raises(RuntimeError, match="bad input"):
        session.run()
    first.error = ""
    assert session.run() == "ok"
    assert not built


def test_lost_device_releases_every_session_then_rebuilds(clock) -> None:
    a, _ = _session(Session(error=LOST), Session())
    b, _ = _session(Session(), Session())
    with pytest.raises(GpuDeviceLost, match="887A0005"):
        a.run()
    assert a._inner is None and b._inner is None
    with pytest.raises(GpuDeviceLost):  # too soon to rebuild
        b.run()
    clock[0] += 2.0
    assert a.run() == "ok"
    assert b.run() == "ok"
    assert a.get_providers() == [directml.PROVIDER]


@pytest.mark.parametrize("failure", [RuntimeError(LOST), Session("CPUExecutionProvider")])
def test_failed_rebuild_is_reported_and_retried_later(clock, failure) -> None:
    session, built = _session(Session(error=LOST), failure, Session())
    with pytest.raises(GpuDeviceLost):
        session.run()
    clock[0] += 2.0
    with pytest.raises(GpuDeviceLost, match="rebuild failed"):
        session.run()
    with pytest.raises(GpuDeviceLost, match="waiting"):
        session.run()
    assert len(built) == 1
    clock[0] += directml._RETRY_S + 0.1
    assert session.run() == "ok"


def _health_sent(streak: int, age: float = 0.0):
    sent = []
    w = CameraWorker("gpuhealth0", CameraConfig(name="c"), sent.append)
    w._infer_fail_streak = streak
    w._infer_fail_t = cw.time.monotonic() - age
    w._infer_last_error = "boom" if streak else None
    w._emit_telemetry(tracks=[], health=HealthState.OK, last_error=None)
    return sent[-1].health


def test_repeated_detection_failure_is_not_healthy() -> None:
    health = _health_sent(cw._INFER_FAILING_STREAK)
    assert health.state is HealthState.ERROR
    assert health.last_error.startswith(DETECTION_FAILING)


@pytest.mark.parametrize(("streak", "age"), [(0, 0.0), (1, 0.0), (9, 60.0)])
def test_isolated_or_old_failures_stay_ok(streak, age) -> None:
    assert _health_sent(streak, age).state is HealthState.OK


def test_tile_names_the_problem() -> None:
    def rec(error):
        return SimpleNamespace(telemetry=SimpleNamespace(health=SimpleNamespace(last_error=error)))

    assert _health_chip_text(rec(f"{DETECTION_FAILING}: x"), "error").startswith("NO DETECTION")
    assert _health_chip_text(rec("capture thread error"), "error") == "ERROR"
