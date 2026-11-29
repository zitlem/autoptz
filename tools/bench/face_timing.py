"""Where does face-recognition time go?  Detection vs per-face embedding vs waiting.

    python -m tools.bench.face_timing [SOURCE ...]

Each SOURCE is an image file or a stream URL (a few frames are grabbed).  With no
source, the sample group photo shipped with insightface is used.
"""

from __future__ import annotations

import os
import statistics as st
import sys
import threading
import time

import cv2

from autoptz.engine.pipeline.identify import FaceRecognizer


def _frames(source: str, count: int = 5) -> list:
    image = cv2.imread(source)
    if image is not None:
        return [image]
    capture = cv2.VideoCapture(source)
    out = []
    for i in range(count * 15):
        ok, frame = capture.read()
        if not ok:
            break
        if i % 15 == 0:
            out.append(frame)
    capture.release()
    return out


def _timed(obj, name: str, log: list) -> None:
    inner = getattr(obj, name)

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            log.append((time.perf_counter() - start) * 1000.0)

    setattr(obj, name, wrapper)


def main(sources: list[str]) -> int:
    if not sources:
        import insightface

        sources = [os.path.join(os.path.dirname(insightface.__file__), "data", "images", "t1.jpg")]
    recognizer = FaceRecognizer()
    if not recognizer.available:
        print(f"face recognition unavailable: {recognizer.last_error}")
        return 1
    detect_ms: list[float] = []
    embed_ms: list[float] = []
    _timed(recognizer._app.det_model, "detect", detect_ms)
    _timed(recognizer._app.models["recognition"], "get", embed_ms)
    print(f"cpu threads: {os.cpu_count()}")
    for number, source in enumerate(sources, 1):
        frames = _frames(source)
        if not frames:
            print(f"source {number}: no frames")
            continue
        recognizer.detect(frames[0])  # warm-up
        detect_ms.clear()
        embed_ms.clear()
        total, faces = [], []
        for frame in frames * (10 // len(frames) or 1):
            start = time.perf_counter()
            faces.append(len(recognizer.detect(frame)))
            total.append((time.perf_counter() - start) * 1000.0)
        per_face = st.median(embed_ms) if embed_ms else 0.0
        print(
            f"source {number}: faces {st.median(faces):.0f} | total {st.median(total):.0f} ms | "
            f"find faces {st.median(detect_ms):.0f} ms | each face {per_face:.0f} ms",
            flush=True,
        )

    # Cameras take turns on one recognizer: how long does each caller wait?
    frame = _frames(sources[0])[0]
    for cameras in (1, 3, 4):
        lock = threading.Lock()
        waits, works = [], []

        def camera(lock=lock, waits=waits, works=works) -> None:
            for _ in range(6):
                asked = time.perf_counter()
                with lock:
                    got = time.perf_counter()
                    recognizer.detect(frame)
                    works.append((time.perf_counter() - got) * 1000.0)
                waits.append((got - asked) * 1000.0)
                time.sleep(0.25)  # the app asks about four times a second

        threads = [threading.Thread(target=camera) for _ in range(cameras)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        print(
            f"{cameras} camera(s) sharing: waiting {st.mean(waits):.0f} ms avg (max {max(waits):.0f}) + "
            f"processing {st.mean(works):.0f} ms avg",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
