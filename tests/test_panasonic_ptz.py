"""Panasonic AW HTTP PTZ backend."""

from __future__ import annotations

import threading
import time

import pytest

from autoptz.config.models import PTZConfig
from autoptz.engine.ptz import factory, panasonic
from autoptz.engine.ptz.panasonic import PanasonicPTZBackend


class Camera:
    def __init__(self) -> None:
        self.commands: list[tuple[float, str]] = []
        self.urls: list[str] = []
        self.fail = 0
        self.delay = 0.0
        self.lock = threading.Lock()

    def __call__(self, url: str) -> str:
        if "cmd=QID" in url:
            return "OID:AW-UE150"
        time.sleep(self.delay)
        with self.lock:
            self.urls.append(url)
            if self.fail:
                self.fail -= 1
                raise OSError("down")
            self.commands.append((time.monotonic(), url.split("%23")[1].split("&")[0]))
        return "ok"

    @property
    def sent(self) -> list[str]:
        return [c for _, c in self.commands]


def settle(seconds: float = 0.6) -> None:
    time.sleep(seconds)


@pytest.fixture
def camera():
    return Camera()


@pytest.fixture
def backend(camera):
    b = PanasonicPTZBackend("cam", fetch=camera)
    yield b
    b.close()


@pytest.mark.parametrize(
    ("velocity", "expected"),
    [((1, 1, 0), "PTS9999"), ((-1, -1, 0), "PTS0101"), ((0.5, -0.25, 0), "PTS7438")],
)
def test_velocity_mapping(backend, camera, velocity, expected) -> None:
    backend.move_velocity(*velocity)
    settle()
    assert camera.sent == [expected]
    assert camera.urls[0] == f"http://cam:80/cgi-bin/aw_ptz?cmd=%23{expected}&res=1"


def test_zoom(backend, camera) -> None:
    backend.move_velocity(0, 0, 1)
    settle()
    assert camera.sent == ["Z99"]


def test_idle_and_repeated_values_are_not_sent(backend, camera) -> None:
    backend.stop()
    backend.move_velocity(0, 0, 0)
    settle(0.3)
    assert camera.sent == []
    for _ in range(30):
        backend.move_velocity(0.5, 0, 0)
        time.sleep(0.01)
    settle()
    assert camera.sent == ["PTS7450"]


def test_latest_value_wins_and_requests_are_spaced(backend, camera) -> None:
    for i in range(1, 101):
        backend.move_velocity(i / 100, 0, 0)
        time.sleep(0.005)
    backend.stop()
    settle()
    assert camera.sent[-1] == "PTS5050"
    assert len(camera.sent) < 8
    times = [t for t, _ in camera.commands]
    assert (
        min(b - a for a, b in zip(times, times[1:], strict=False))
        >= panasonic._MIN_INTERVAL_S - 0.02
    )


def test_changing_pan_does_not_starve_zoom(backend, camera) -> None:
    for i in range(160):
        backend.move_velocity(0.2 + (i % 50) / 100, 0, 0.2 + (i % 40) / 100)
        time.sleep(0.01)
    zoom = [c for c in camera.sent if c.startswith("Z")]
    pan = [c for c in camera.sent if c.startswith("PTS")]
    assert len(zoom) >= 3
    assert abs(len(zoom) - len(pan)) <= 2


def test_move_velocity_never_blocks(backend, camera) -> None:
    camera.delay = 0.5
    started = time.perf_counter()
    for _ in range(100):
        backend.move_velocity(1, 0, 0)
        backend.stop()
    assert time.perf_counter() - started < 0.2


def test_failed_stop_is_retried(backend, camera) -> None:
    backend.move_velocity(1, 0, 0)
    settle(0.3)
    camera.fail = 1
    backend.stop()
    settle(1.2)
    assert camera.sent == ["PTS9950", "PTS5050"]


def test_presets_and_home(backend, camera) -> None:
    backend.save_preset(3)
    backend.goto_preset(3)
    backend.home()
    backend.goto_preset(100)
    settle()
    assert camera.sent == ["M03", "R03", "APC80008000"]


def test_preset_recall_halts_motion_and_is_not_interrupted(backend, camera) -> None:
    backend.move_velocity(1, 0, 0)
    settle(0.3)
    backend.goto_preset(3)
    settle()
    backend.stop()
    settle(0.3)
    assert camera.sent == ["PTS9950", "PTS5050", "R03"]


def test_close_stops_a_moving_camera(camera) -> None:
    b = PanasonicPTZBackend("cam", fetch=camera)
    b.move_velocity(1, 0, 1)
    settle()
    b.close()
    assert camera.sent[-2:] == ["PTS5050", "Z50"]


def test_close_leaves_an_untouched_camera_alone(camera) -> None:
    PanasonicPTZBackend("cam", fetch=camera).close()
    assert camera.sent == []


def test_other_devices_are_rejected() -> None:
    with pytest.raises(ConnectionError):
        PanasonicPTZBackend("cam", fetch=lambda url: "<html>")


@pytest.mark.parametrize(
    ("backend_name", "address", "host", "expected"),
    [
        ("auto", None, "10.0.0.5", "10.0.0.5"),
        ("panasonic", None, "10.0.0.5", "10.0.0.5"),
        ("panasonic", "10.0.0.9", "10.0.0.5", "10.0.0.9"),
    ],
)
def test_factory_finds_the_camera(monkeypatch, backend_name, address, host, expected) -> None:
    seen = []

    class Fake:
        model = "AW-UE150"

        def __init__(self, h, p):
            seen.append(h)

    monkeypatch.setattr(panasonic, "PanasonicPTZBackend", Fake)
    cfg = PTZConfig(backend=backend_name, address=address)
    assert isinstance(factory.build_backend(cfg, source_host=host), Fake)
    assert seen == [expected]
