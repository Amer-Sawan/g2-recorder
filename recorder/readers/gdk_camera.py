"""Camera reader via the GDK Camera API.

Colour frames arrive JPEG-encoded at native 30 fps and are passed through verbatim,
which keeps the invariant the write path relies on: `CameraFrame.data` is always a
complete image file, read back by the video encoder (the 3→30 fps lesson).

Depth recording is switched OFF. The Z16→PNG conversion, the `bit_depth` +
`color_format` detection and the per-frame encode cache all lived here and have been
removed (a stale depth frame discarded the whole
observation, and no depth stream proved reliable enough to record by default).
`kHandLeftDepth`/`kHandRightDepth` are also absent — their DDS topics publish nothing
on this robot. Re-enabling depth means restoring this path, the camera key, and the
resolution table together.

agibot_gdk is imported lazily; it exists only on the robot. Use
recorder.readers.mock off-robot.
"""

from __future__ import annotations

import time

from recorder.models import CameraFrame

# camera key -> name of the agibot_gdk.CameraType enum member
KEY_TO_CAMERA_TYPE = {
    "head_color": "kHeadColor",
    "hand_left_color": "kHandLeftColor",
    "hand_right_color": "kHandRightColor",
}


class GdkCameraReader:
    """Reads the latest JPEG-encoded frame per camera from the GDK Camera API."""

    def __init__(self, keys: tuple[str, ...], init_wait_s: float = 3.0, timeout_ms: float = 1000.0):
        import agibot_gdk

        unknown = [key for key in keys if key not in KEY_TO_CAMERA_TYPE]
        if unknown:
            raise ValueError(f"unknown camera keys: {unknown}")

        self._keys = keys
        self._timeout_ms = timeout_ms
        self._camera_types = {
            key: getattr(agibot_gdk.CameraType, KEY_TO_CAMERA_TYPE[key]) for key in keys
        }
        # The Camera API needs an initialized GDK session. Without gdk_init the
        # vendor lib logs "GDK is not initialized" and get_latest_image serves
        # null frames forever — seen after a full robot reboot (earlier
        # sessions only worked because leftover vendor state masked it).
        # One step-print per vendor call: each can block forever inside C++
        # when the camera is unplugged — the last "init:" line in the log then
        # names the stuck step (seen on-robot 2026-08-19: node hung before its
        # first print, leaving no log at all).
        self._gdk = agibot_gdk
        print("[cam_reader] init: gdk_init()", flush=True)
        res = agibot_gdk.gdk_init()
        ok = (0, getattr(getattr(agibot_gdk, "GDKRes", None), "kSuccess", 0))
        if res not in ok:
            raise RuntimeError(f"gdk_init failed (res={res})")
        print("[cam_reader] init: Camera()", flush=True)
        self._camera = agibot_gdk.Camera()
        # consecutive get_latest_image failures per key (reset on success)
        self._read_failures: dict[str, int] = {}
        print(f"[cam_reader] init: warmup {init_wait_s:.1f}s", flush=True)
        time.sleep(init_wait_s)  # let the camera pipeline warm up

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    def read_frame(self, key: str) -> CameraFrame | None:
        camera_type = self._camera_types.get(key)
        if camera_type is None:
            return None
        try:
            img = self._camera.get_latest_image(camera_type, self._timeout_ms)
        except RuntimeError as exc:
            # GDK raises ("Failed to get latest image") on a read timeout, e.g.
            # while the camera service is busy/restarting. That is transient:
            # skip the tick and keep the node alive — one such raise killed the
            # whole dataflow on-robot (2026-08-17). The writer's per-sensor
            # staleness gate covers the gap.
            return self._count_failure(key, f"get_latest_image failed ({exc})")
        if img is None:
            # No exception, but no frame either (the service returned nothing).
            # Operationally identical to a failed read — and counting it as a
            # RECOVERY, as this used to, reset the counter on every null frame:
            # a camera flapping between raises and nulls never reached the
            # every-100 log and looked healthy in between.
            return self._count_failure(key, "returned no image")
        if self._read_failures.get(key):
            print(
                f"[cam_reader] {key}: recovered after {self._read_failures[key]} failed reads",
                flush=True,
            )
            self._read_failures[key] = 0
        return CameraFrame(
            ts_ns=int(img.timestamp_ns),
            key=key,
            width=int(img.width),
            height=int(img.height),
            encoding="jpeg",
            data=bytes(img.data),
        )

    def _count_failure(self, key: str, reason: str) -> None:
        """Account a frameless read and log the first / every 100th one."""
        count = self._read_failures.get(key, 0) + 1
        self._read_failures[key] = count
        if count == 1 or count % 100 == 0:
            print(
                f"[cam_reader] {key}: {reason} — {count} consecutive failures, skipping",
                flush=True,
            )
        return None

    def fps(self, key: str) -> float:
        camera_type = self._camera_types.get(key)
        return float(self._camera.get_image_fps(camera_type)) if camera_type is not None else 0.0

    def close(self) -> None:
        self._camera = None
        release = getattr(self._gdk, "gdk_release", None)
        if release is not None:
            try:
                release()
            except Exception as exc:  # noqa: BLE001 — best-effort teardown
                print(f"[cam_reader] gdk_release failed: {exc}", flush=True)
