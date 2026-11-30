"""Face recognition is limited to the followed person, or a few faces per pass."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from autoptz.config.models import CameraConfig
from autoptz.engine import camera_worker as cw
from autoptz.engine.camera_worker import CameraWorker
from autoptz.engine.pipeline.identify import FaceObservation, FaceRecognizer


def _scene(count: int):
    """*count* people side by side, one face each; later faces are larger."""
    tracks, faces = [], []
    for i in range(count):
        x = i * 100.0
        box = SimpleNamespace(x1=x, y1=0.0, x2=x + 90, y2=200.0)
        tracks.append(SimpleNamespace(track_id=i + 1, bbox=box, lost=False))
        faces.append(FaceObservation((x + 20, 10, x + 40 + i, 30 + i), None, 0.9))
    return tracks, faces


@pytest.fixture
def worker() -> CameraWorker:
    return CameraWorker("facelimit0", CameraConfig(name="c"), lambda msg: None)


def _ids(worker, faces, tracks, now) -> list[int]:
    return [i + 1 for i in worker._select_faces(faces, tracks, now)]


def test_search_is_capped_and_reaches_everyone(worker) -> None:
    tracks, faces = _scene(8)
    seen: list[int] = []
    for n in range(3):
        picked = _ids(worker, faces, tracks, 10.0 + n)
        assert len(picked) <= cw._FACE_MAX_PER_PASS
        seen += picked
    assert set(seen) == set(range(1, 9))
    assert seen[:3] == [8, 7, 6]  # largest faces first


def test_only_the_followed_face_is_checked(worker) -> None:
    tracks, faces = _scene(8)
    worker._target_track_id = 2
    assert _ids(worker, faces, tracks, 10.0) == [2]


def test_search_resumes_when_the_followed_face_is_hidden(worker) -> None:
    tracks, faces = _scene(5)
    worker._target_track_id = 2
    del faces[1]
    assert len(worker._select_faces(faces, tracks, 10.0)) == cw._FACE_MAX_PER_PASS


def test_wanted_identity_is_verified_then_rescanned(worker) -> None:
    tracks, faces = _scene(6)
    worker._target_track_id = 2
    worker._target_identity_id = "alice"
    assert len(_ids(worker, faces, tracks, 10.0)) == cw._FACE_MAX_PER_PASS  # unverified
    worker._track_identity[2] = ("alice", "Alice", 0.9)
    assert _ids(worker, faces, tracks, 10.5) == [2]
    rescan = _ids(worker, faces, tracks, 10.0 + cw._FACE_RESCAN_S)
    assert rescan[0] == 2 and len(rescan) == cw._FACE_MAX_PER_PASS


def test_identity_being_confirmed_is_checked_again(worker) -> None:
    tracks, faces = _scene(8)
    worker._target_identity_id = "alice"
    _ids(worker, faces, tracks, 10.0)
    worker._identity_recover_candidate = ("alice", 8, 1)
    assert 8 in _ids(worker, faces, tracks, 11.0)


def test_click_to_assign_and_untracked_faces(worker) -> None:
    tracks, faces = _scene(8)
    faces.append(FaceObservation((5000, 10, 5200, 200), None, 0.9))  # on no track
    worker._target_track_id = 2
    worker._pending_enroll = {5: ("id", "Bob", None)}
    assert sorted(_ids(worker, faces, tracks, 10.0)) == [2, 5]


def test_only_selected_faces_are_embedded() -> None:
    embedded = []

    def embed(frame, face):
        embedded.append(float(face.bbox[0]))
        face.embedding = np.ones(512, dtype=np.float32)

    boxes = np.array([[0, 0, 10, 10, 0.9], [20, 0, 30, 10, 0.8]], dtype=np.float32)
    recognizer = FaceRecognizer.__new__(FaceRecognizer)
    recognizer._available = True
    recognizer._app = SimpleNamespace(
        det_model=SimpleNamespace(detect=lambda *a, **k: (boxes, None)),
        models={"recognition": SimpleNamespace(get=embed)},
    )
    out = recognizer.detect(np.zeros((40, 40, 3), np.uint8), select=lambda found: [1])
    assert embedded == [20.0]
    assert out[0].embedding is None
    assert out[1].embedding is not None
