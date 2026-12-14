"""Background episode saver — the encode no longer blocks the writer node.

`save_episode` (stats + H.264 encode + parquet + metadata) used to run inline in
the writer node's event loop, holding it for about as long as the episode lasted
(0.8–1.0× on the G2: a 12 s episode blocked for 10–13 s, a 24 s one for 18 s —
2026-08-21 logs). Meanwhile the next `start` queued behind the encode and the
between-episode motion sequence waited for `saving` to clear, so every episode
paid the encode time twice over in wall-clock.

The writer now splits a save in two: a fast *detach* (the controller's thread:
freeze the episode buffer, allocate its index, hand out a fresh buffer — ms)
and the slow *save* of the detached episode, which this class runs on ONE worker
thread, in FIFO order. Episode indices are allocated at detach time, so order is
fixed before any save starts; the writers' on-disk metadata is only ever touched
by this thread. Sampling continues on the node's loop meanwhile — the worker
spends its time waiting on the encoder processes and on disk, not on the GIL.

`async_=False` keeps the old inline behaviour (`G2_REC__SAVE_ASYNC=0`) for
A/B measurements on the robot: everything runs on the caller's thread and
`pending` never reads 1 from outside.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SaveResult:
    """What the worker reports back for one detached episode."""

    episode_index: int
    # Wall seconds the save took (stats + encode + parquet + metadata).
    seconds: float
    error: BaseException | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


SaveFn = Callable[[Any], int]
DoneFn = Callable[[SaveResult], None]


class EpisodeSaver:
    """Serial background executor for detached episode saves."""

    def __init__(self, *, async_: bool = True) -> None:
        self._async = async_
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._pending = 0
        self._queue: queue.Queue[tuple[Any, SaveFn, DoneFn] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._closed = False

    # ── producer side (the controller's thread) ────────────────────────────────

    @property
    def pending(self) -> int:
        """Detached episodes not yet on disk (0 = the dataset is quiescent)."""
        with self._lock:
            return self._pending

    def submit(self, pending_episode: Any, save: SaveFn, on_done: DoneFn) -> None:
        """Queue `save(pending_episode)`; `on_done` runs on the worker thread
        (inline in sync mode) once it finished — success or failure."""
        with self._lock:
            if self._closed:
                raise RuntimeError("saver is closed")
            self._pending += 1
        if not self._async:
            self._run_one(pending_episode, save, on_done)
            return
        self._ensure_thread()
        self._queue.put((pending_episode, save, on_done))

    def drain(self, timeout_s: float | None = None) -> bool:
        """Block until every queued save finished. False on timeout."""
        with self._idle:
            return self._idle.wait_for(lambda: self._pending == 0, timeout=timeout_s)

    def close(self, timeout_s: float = 5.0) -> None:
        """Finish what is queued and stop the worker. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        if thread is not None:
            self._queue.put(None)
            thread.join(timeout=timeout_s)

    # ── worker side ────────────────────────────────────────────────────────────

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._worker, name="episode-saver", daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            self._run_one(*item)

    def _run_one(self, pending_episode: Any, save: SaveFn, on_done: DoneFn) -> None:
        t0 = time.monotonic()
        error: BaseException | None = None
        index = getattr(pending_episode, "episode_index", -1)
        try:
            index = save(pending_episode)
        except BaseException as exc:  # noqa: BLE001 — reported via on_done, never kills the worker
            traceback.print_exc()
            error = exc
        result = SaveResult(episode_index=index, seconds=time.monotonic() - t0, error=error)
        try:
            on_done(result)
        finally:
            with self._idle:
                self._pending -= 1
                self._idle.notify_all()
