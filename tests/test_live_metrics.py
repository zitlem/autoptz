"""Live metrics are sampled off the app process on Windows."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

from autoptz.engine.runtime import diagnostics, live_metrics
from autoptz.ui.widgets.camera_info_panel import _runtime_load


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.setattr(live_metrics, "_use_helper_process", lambda: True)
    monkeypatch.setattr(live_metrics, "_INTERVAL_S", 0.2)
    live_metrics.shutdown()
    yield live_metrics
    live_metrics.shutdown()


def test_helper_samples_without_blocking_or_sampling_here(helper, monkeypatch) -> None:
    def forbidden():
        raise AssertionError("sampled in the app process")

    monkeypatch.setattr(diagnostics, "system_metrics", forbidden)
    assert helper.live_metrics() == {"available": False}
    deadline = time.monotonic() + 30
    result = {"available": False}
    while not result["available"] and time.monotonic() < deadline:
        time.sleep(0.1)
        started = time.perf_counter()
        result = helper.live_metrics()
        assert time.perf_counter() - started < 0.25
    assert result["available"]
    assert result["app_rss_mb"] > 0
    assert helper._proc.pid != os.getpid()


def test_stale_results_are_unavailable(helper, monkeypatch) -> None:
    monkeypatch.setattr(helper, "_start", lambda now: None)
    helper._latest, helper._latest_t = {"available": True}, time.monotonic() - 60
    assert helper.live_metrics() == {"available": False}


def test_excluded_pid_is_not_counted(monkeypatch) -> None:
    monkeypatch.setattr(diagnostics, "_CHILD_PROCS", {})
    monkeypatch.setattr(diagnostics, "_EXCLUDE_PIDS", {7})
    child = SimpleNamespace(pid=7, cpu_percent=lambda interval=None: 50.0)
    parent = SimpleNamespace(children=lambda recursive: [child])
    assert diagnostics._app_tree_cpu(parent) == 0.0
    assert diagnostics._CHILD_PROCS == {}


def test_runtime_load_ignores_frame_wait() -> None:
    tel = SimpleNamespace(latency_ms=60.0, processing_ms=10.0)
    assert _runtime_load(tel, 33.3)[0] == "30% of frame budget"
