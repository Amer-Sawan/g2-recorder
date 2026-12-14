"""Read every camera on its own thread; the tick only publishes what is fresh.

Why: the cam_reader node read all cameras serially on
one tick, each `get_latest_image` with a 1 s timeout. One camera that stops
delivering (service restart, USB drop) then stalls the tick for up to 1 s per
read, the healthy cameras are published at ~1 Hz, their frames go stale in
the writer's staleness gate, and the sampler drops every tick blaming a
HEALTHY camera. Here a dead camera only blocks its own thread.

Frames are de-duplicated on `ts_ns`: a camera at 30 fps polled faster than
that yields the same frame repeatedly, and the dora tick (30.3 Hz) beats
against the camera clock — a frame already published is never sent again.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from recorder.models import CameraFrame
from recorder.readers.base import CameraReader


class ParallelCameraSource:
    def __init__(
        self,
        reader: CameraReader,
        *,
        poll_period_s: float = 0.01,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._reader = reader
        self._keys = tuple(reader.keys)
        self._poll_period_s = poll_period_s
        self._sleep = sleep
        self._lock = threading.Lock()
        self._latest: dict[str, CameraFrame] = {}
        self._published_ts: dict[str, int] = {}
        self._errors: dict[str, int] = {}
        self._stop = threading.Event()
        # daemon: a thread stuck inside a vendor call must not block node exit
        self._threads = [
            threading.Thread(target=self._loop, args=(key,), name=f"cam-{key}", daemon=True)
            for key in self._keys
        ]
        for t in self._threads:
            t.start()

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    def take_fresh(self) -> list[CameraFrame]:
        """Frames captured since the last call — at most one per camera."""
        out: list[CameraFrame] = []
        with self._lock:
            for key in self._keys:
                frame = self._latest.get(key)
                if frame is not None and self._published_ts.get(key) != frame.ts_ns:
                    self._published_ts[key] = frame.ts_ns
                    out.append(frame)
        return out

    def close(self, join_timeout_s: float = 2.0) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=join_timeout_s)
        self._reader.close()

    def _loop(self, key: str) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                frame = self._reader.read_frame(key)
            except Exception as exc:  # noqa: BLE001 — a reader bug must not kill the thread
                count = self._errors.get(key, 0) + 1
                self._errors[key] = count
                if count == 1 or count % 100 == 0:
                    print(f"[cam_reader] {key}: read_frame raised ({exc}) — {count}×", flush=True)
                frame = None
            if frame is not None:
                with self._lock:
                    self._latest[key] = frame
            # pace the poll: a reader that answers instantly (mock, or the GDK
            # handing back the same latest frame) must not spin a core
            remaining = self._poll_period_s - (time.monotonic() - started)
            if remaining > 0:
                self._sleep(remaining)
