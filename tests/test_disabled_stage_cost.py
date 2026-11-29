"""Stages that stopped running must not keep counting against the frame budget."""

from __future__ import annotations

import time
from types import SimpleNamespace

from autoptz.config.models import CameraConfig
from autoptz.engine import camera_worker as cw
from autoptz.engine.camera_worker import CameraWorker
from autoptz.ui.widgets.camera_info_panel import _setting_cost


def _worker(*, async_face: bool = False) -> CameraWorker:
    worker = CameraWorker("stalecost0", CameraConfig(name="c"), lambda msg: None)
    worker._async_appearance = async_face
    return worker


def _age(worker: CameraWorker, key: str, seconds: float) -> None:
    worker._stage_last_t[key] = time.monotonic() - seconds


def test_stale_stage_is_not_counted() -> None:
    w = _worker()
    w._record_stage("track", 2.0)
    w._record_stage("face", 800.0)
    assert w._amortized_cost_ms() > 50.0
    _age(w, "face", cw._STAGE_FRESH_S + 1.0)
    assert w._amortized_cost_ms() == 2.0


def test_quality_recovers_after_an_expensive_stage_stops() -> None:
    w = _worker()
    w._record_stage("detect", 8.0)
    w._record_stage("face", 800.0)
    assert w._effective_detect_interval() > 1
    _age(w, "face", cw._STAGE_FRESH_S + 1.0)
    for _ in range(50):
        interval = w._effective_detect_interval()
    assert interval == 1


def test_background_face_work_does_not_throttle_detection() -> None:
    w = _worker(async_face=True)
    w._record_stage("detect", 8.0)
    w._record_stage("face", 800.0)
    assert w._amortized_cost_ms() == 8.0
    assert w._effective_detect_interval() == 1


def test_setting_cost_ignores_stages_that_are_not_running() -> None:
    rows = [
        {"key": "detect", "status": "active", "avg_ms": 30.0},
        {"key": "face", "status": "disabled", "avg_ms": 800.0},
        {"key": "pose", "status": "stale", "avg_ms": 20.0},
    ]
    assert _setting_cost(SimpleNamespace(stage_timings=rows)) == "30.0 ms avg ML/tracking"
