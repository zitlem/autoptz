"""DirectML sessions must never run concurrently (it crashes the process)."""

from __future__ import annotations

import threading
import time

import pytest

from autoptz.engine.runtime import inference
from autoptz.engine.runtime.inference import EP


class _Session:
    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.active = 0
        self.peak = 0
        self._count = threading.Lock()

    def get_providers(self) -> list[str]:
        return [self.provider]

    def run(self, outputs, feeds):
        with self._count:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.01)
        with self._count:
            self.active -= 1
        return [feeds]


def _make(monkeypatch, provider: EP) -> _Session:
    fake = _Session(provider.value)
    monkeypatch.setattr(inference, "get_best_ep", lambda prefs=None: provider)
    monkeypatch.setattr(inference.ort, "InferenceSession", lambda *a, **k: fake)
    return inference.make_session("model.onnx")


def _hammer(session: _Session) -> None:
    def work() -> None:
        for i in range(5):
            assert session.run(None, i) == [i]

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def test_directml_runs_take_turns(monkeypatch) -> None:
    session = _make(monkeypatch, EP.DIRECTML)
    _hammer(session)
    assert session.peak == 1


@pytest.mark.parametrize("provider", [EP.CPU, EP.COREML])
def test_other_providers_stay_concurrent(monkeypatch, provider: EP) -> None:
    session = _make(monkeypatch, provider)
    _hammer(session)
    assert session.peak > 1


def test_lock_released_after_error(monkeypatch) -> None:
    fake = _Session(EP.DIRECTML.value)
    calls = []

    def flaky(outputs, feeds):
        calls.append(feeds)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return [feeds]

    fake.run = flaky
    monkeypatch.setattr(inference, "get_best_ep", lambda prefs=None: EP.DIRECTML)
    monkeypatch.setattr(inference.ort, "InferenceSession", lambda *a, **k: fake)
    session = inference.make_session("model.onnx")
    with pytest.raises(RuntimeError):
        session.run(None, 1)
    assert session.run(None, 2) == [2]
