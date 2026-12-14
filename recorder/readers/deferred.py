"""Deferred camera reader: a blocked GDK init must not hang the node silently.

With the head camera unplugged, the vendor init (gdk_init/Camera) can block
forever inside the C++ call — cam_reader then never reaches its first print and
the only symptom is a missing log file (seen on-robot 2026-08-19). Build the
real reader in a background thread instead: the node starts and ticks
immediately, the log says exactly which step is stuck, and reads return None
until the cameras are live (the writer's sampler then reports
'camera <key>: no frame' as the recording blocker).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from recorder.models import CameraFrame
from recorder.readers.base import CameraReader


class DeferredCameraReader:
    """Wrap a CameraReader factory whose construction may block or fail.

    The factory runs in a daemon thread; until it returns, `read_frame` yields
    None and a watchdog prints a STILL WAITING line every `warn_every_s` once
    `warn_after_s` has passed. A factory that raises is retried every
    `retry_s`; a factory that hangs is diagnosed by the last `init:` step it
    printed before blocking.
    """

    def __init__(
        self,
        keys: tuple[str, ...],
        factory: Callable[[], CameraReader],
        *,
        retry_s: float = 30.0,
        warn_after_s: float = 15.0,
        warn_every_s: float = 30.0,
    ):
        self._keys = tuple(keys)
        self._factory = factory
        self._retry_s = retry_s
        self._warn_after_s = warn_after_s
        self._warn_every_s = warn_every_s
        self._reader: CameraReader | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._started_at = time.monotonic()
        self._last_warn_at: float | None = None
        # daemon: a thread stuck inside a vendor call must not block node exit
        self._thread = threading.Thread(target=self._build_loop, name="camera-init", daemon=True)
        self._thread.start()

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    def read_frame(self, key: str) -> CameraFrame | None:
        with self._lock:
            reader = self._reader
        if reader is None:
            self._warn_if_stalled()
            return None
        return reader.read_frame(key)

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            reader, self._reader = self._reader, None
        if reader is not None:
            reader.close()
        # no join: the init thread may be blocked inside a vendor call forever

    def _build_loop(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            attempt += 1
            t0 = time.monotonic()
            print(
                f"[cam_reader] init: building GDK camera reader "
                f"(attempt {attempt}, keys={self._keys})",
                flush=True,
            )
            try:
                reader = self._factory()
            except Exception as exc:  # noqa: BLE001 — any init error means: no cameras yet
                print(
                    f"[cam_reader] INIT FAILED (attempt {attempt}): {exc!r} — "
                    f"camera unplugged or camera service down? No frames are "
                    f"published; recording is blocked ('camera <key>: no frame'). "
                    f"Retrying in {self._retry_s:.0f}s",
                    flush=True,
                )
                self._stop.wait(self._retry_s)
                continue
            if self._stop.is_set():  # closed while the factory was running
                reader.close()
                return
            with self._lock:
                self._reader = reader
            print(
                f"[cam_reader] init done in {time.monotonic() - t0:.1f}s — "
                f"cameras live: {self._keys}",
                flush=True,
            )
            return

    def _warn_if_stalled(self) -> None:
        now = time.monotonic()
        waited = now - self._started_at
        if waited < self._warn_after_s:
            return
        if self._last_warn_at is not None and now - self._last_warn_at < self._warn_every_s:
            return
        self._last_warn_at = now
        print(
            f"[cam_reader] STILL WAITING for GDK camera init after {waited:.0f}s — "
            f"camera unplugged or camera service down? The last 'init:' line above "
            f"names the stuck step. No frames are published; recording is blocked "
            f"('camera <key>: no frame')",
            flush=True,
        )
