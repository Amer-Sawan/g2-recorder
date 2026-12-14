"""Async image writer — vendored from LeRobot, torch stripped.

Copyright 2024 The HuggingFace Inc. team. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import multiprocessing
import queue
import threading
from pathlib import Path

import numpy as np
import PIL.Image


def safe_stop_image_writer(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            dataset = kwargs.get("dataset")
            image_writer = getattr(dataset, "image_writer", None) if dataset else None
            if image_writer is not None:
                print("Waiting for image writer to terminate...")
                image_writer.stop()
            raise e

    return wrapper


def image_array_to_pil_image(image_array: np.ndarray, range_check: bool = True) -> PIL.Image.Image:
    if image_array.ndim != 3:
        raise ValueError(
            f"The array has {image_array.ndim} dimensions, but 3 is expected for an image."
        )

    if image_array.shape[0] == 3:
        # Transpose from (C, H, W) to (H, W, C)
        image_array = image_array.transpose(1, 2, 0)
    elif image_array.shape[-1] != 3:
        raise NotImplementedError(
            f"The image has {image_array.shape[-1]} channels, but 3 is required for now."
        )

    if image_array.dtype != np.uint8:
        if range_check:
            max_ = image_array.max().item()
            min_ = image_array.min().item()
            if max_ > 1.0 or min_ < 0.0:
                raise ValueError(
                    "The image data type is float, which requires values in the range [0.0, 1.0]. "
                    f"However, the provided range is [{min_}, {max_}]. Please adjust the range or "
                    "provide a uint8 image with values in the range [0, 255]."
                )
        image_array = (image_array * 255).astype(np.uint8)

    return PIL.Image.fromarray(image_array)


def write_image(
    image: np.ndarray | PIL.Image.Image | bytes | bytearray,
    fpath: Path,
    compress_level: int = 1,
):
    """Write one frame to `fpath`. Raises on failure — see `_report_write_error`.

    Deliberately not swallowing: this runs on a background thread, so an exception
    cannot reach the writer's save path directly. It is recorded in `_WRITE_ERRORS`
    and re-raised from `AsyncImageWriter.wait_until_done()`, which the save path
    already calls before reading any frame back. Previously the exception was
    swallowed here with a bare print, which left a 0-byte or truncated file on disk
    and surfaced three layers later as PIL's "cannot identify image file" during
    the stats pass — naming neither the camera, nor the cause (a full disk), nor
    the frame. Worse, the episode still "saved", so the corruption was committed.
    """
    if isinstance(image, (bytes, bytearray)):
        # pre-encoded camera frame (JPEG, or 16-bit PNG for depth) —
        # written verbatim (no decode/re-encode)
        fpath.write_bytes(image)
        return
    if isinstance(image, np.ndarray):
        img = image_array_to_pil_image(image)
    elif isinstance(image, PIL.Image.Image):
        img = image
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")
    img.save(fpath, compress_level=compress_level)


# Write failures, collected on the worker threads and re-raised on the writer's
# own thread by wait_until_done(). Keyed by frame path so the message names the
# frame; bounded so a persistently failing disk cannot grow it without limit.
_WRITE_ERRORS: dict[str, str] = {}
_MAX_RECORDED_ERRORS = 20
_write_error_count = 0


def _report_write_error(fpath: Path, exc: BaseException) -> None:
    global _write_error_count
    _write_error_count += 1
    if len(_WRITE_ERRORS) < _MAX_RECORDED_ERRORS:
        _WRITE_ERRORS[str(fpath)] = f"{type(exc).__name__}: {exc}"
    print(f"Error writing image {fpath}: {exc}", flush=True)


def _pop_write_errors() -> list[str]:
    """Drain the collected write failures (called from the writer thread)."""
    global _write_error_count
    if not _WRITE_ERRORS and _write_error_count == 0:
        return []
    count, _write_error_count = _write_error_count, 0
    errors = list(_WRITE_ERRORS.items())
    _WRITE_ERRORS.clear()
    shown = "\n  ".join(f"{path}: {msg}" for path, msg in errors)
    extra = "" if count <= len(errors) else f"\n  … and {count - len(errors)} more"
    return [f"{count} camera frame(s) failed to write:\n  {shown}{extra}"]


def worker_thread_loop(q: queue.Queue):
    while True:
        item = q.get()
        if item is None:
            q.task_done()
            break
        image_array, fpath, compress_level = item
        try:
            write_image(image_array, fpath, compress_level)
        except Exception as exc:  # noqa: BLE001 — recorded and re-raised on the writer thread
            _report_write_error(fpath, exc)
        q.task_done()


def worker_process(q: queue.Queue, num_threads: int):
    threads = []
    for _ in range(num_threads):
        t = threading.Thread(target=worker_thread_loop, args=(q,))
        t.daemon = True
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


class AsyncImageWriter:
    """Async image writer using threads or processes for high-fps recording."""

    def __init__(self, num_processes: int = 0, num_threads: int = 1):
        self.num_processes = num_processes
        self.num_threads = num_threads
        self.queue = None
        self.threads = []
        self.processes = []
        self._stopped = False

        if num_threads <= 0 and num_processes <= 0:
            raise ValueError("Number of threads and processes must be greater than zero.")

        if self.num_processes == 0:
            self.queue = queue.Queue()
            for _ in range(self.num_threads):
                t = threading.Thread(target=worker_thread_loop, args=(self.queue,))
                t.daemon = True
                t.start()
                self.threads.append(t)
        else:
            self.queue = multiprocessing.JoinableQueue()
            for _ in range(self.num_processes):
                p = multiprocessing.Process(
                    target=worker_process, args=(self.queue, self.num_threads)
                )
                p.daemon = True
                p.start()
                self.processes.append(p)

    def save_image(self, image: np.ndarray | PIL.Image.Image, fpath: Path, compress_level: int = 1):
        self.queue.put((image, fpath, compress_level))

    def wait_until_done(self):
        self.queue.join()
        errors = _pop_write_errors()
        if errors:
            # The save path calls this before reading any frame back, so raising
            # here aborts the episode save with the real cause instead of letting
            # a corrupt frame reach the stats/encode passes (or the dataset).
            raise OSError("\n".join(errors))

    def stop(self):
        if self._stopped:
            return

        if self.num_processes == 0:
            for _ in self.threads:
                self.queue.put(None)
            for t in self.threads:
                t.join()
        else:
            num_nones = self.num_processes * self.num_threads
            for _ in range(num_nones):
                self.queue.put(None)
            for p in self.processes:
                p.join()
                if p.is_alive():
                    p.terminate()
            self.queue.close()
            self.queue.join_thread()

        self._stopped = True
