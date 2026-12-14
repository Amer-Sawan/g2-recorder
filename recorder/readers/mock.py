"""Hardware-free mock readers for development and tests.

Both readers stamp samples from a shared clock (the wall clock by default, or an
injectable callable for deterministic tests) so state, action and camera timestamps
align within the sampler's skew window. MockJointReader makes state lag action
slightly, as a real servo does.
"""

from __future__ import annotations

import io
import math
import os
import time
from collections.abc import Callable
from typing import Any

from PIL import Image

from recorder.dataset.features import CAMERA_RESOLUTIONS, is_metric_depth_key
from recorder.joints import CANONICAL_JOINTS, GRIPPER_JOINTS, NUM_JOINTS
from recorder.models import WBC_MODE_POSITION, CameraFrame, JointSample, WrenchSample

Clock = Callable[[], int]  # nanoseconds

# Indices of the gripper joints in the canonical vector, so the mock can cycle
# them through the real omnipicker range instead of the generic arm sinusoid.
_GRIPPER_INDICES = frozenset(CANONICAL_JOINTS.index(j) for j in GRIPPER_JOINTS)


class MockJointReader:
    def __init__(self, clock: Clock | None = None, lag_ns: int = 5_000_000):
        self._now = clock or time.time_ns
        self._lag_ns = lag_ns

    @staticmethod
    def _trajectory(ns: int) -> list[float]:
        seconds = ns / 1e9
        # Grippers cycle within ~[-0.785, 0] (omnipicker travel); the rest follow
        # a gentle per-joint sinusoid.
        return [
            (-0.39 + 0.39 * math.sin(seconds))
            if i in _GRIPPER_INDICES
            else 0.5 * math.sin(seconds + i * 0.1)
            for i in range(NUM_JOINTS)
        ]

    def read_action(self) -> JointSample:
        now_ns = self._now()
        return JointSample(ts_ns=now_ns, joints=self._trajectory(now_ns))

    def read_state(self) -> JointSample:
        now_ns = self._now()
        return JointSample(
            ts_ns=now_ns,
            joints=self._trajectory(now_ns - self._lag_ns),
            effort=self._effort(now_ns - self._lag_ns),
        )

    @staticmethod
    def _effort(ns: int) -> list[float]:
        """Motor torque in N·m, roughly proportional to the joint velocity the
        trajectory implies — enough for a hardware-free run to exercise the effort
        column, the encoder round-trip and the stats path."""
        seconds = ns / 1e9
        return [5.0 * math.cos(seconds + i * 0.1) for i in range(NUM_JOINTS)]

    def read_wrench(self) -> WrenchSample:
        """A plausible wrist wrench: a gravity-load baseline plus a slow oscillation.

        Shaped like the real signal — idle magnitudes in the tens of newtons with
        sub-0.2 N wobble — so a dev run produces statistics that look like the real
        thing instead of clean zeros.
        """
        now_ns = self._now()
        seconds = now_ns / 1e9
        wobble = [0.1 * math.sin(seconds * 3 + i) for i in range(6)]
        left = [40.0 + wobble[0], -2.0 + wobble[1], 45.0 + wobble[2], 0.1, 0.2, 0.3]
        right = [35.0 + wobble[3], -1.5 + wobble[4], 42.0 + wobble[5], 0.1, -0.2, 0.3]
        return WrenchSample(
            ts_ns=now_ns,
            mode=WBC_MODE_POSITION,
            left=left,
            right=right,
            left_valid=True,
            right_valid=True,
        )

    def wrench_seen(self) -> bool:
        return True

    def close(self) -> None:
        pass


def _solid_color_jpeg(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _synthetic_depth_png16(width: int, height: int) -> bytes:
    """A 16-bit greyscale PNG standing in for a Z16 depth frame.

    A tilted plane in millimetres (500→2500 across the frame) with a few zero
    (no-return) pixels, so downstream code sees the real thing: 16-bit values,
    one channel, and zeros meaning "invalid" rather than "0 mm".
    """
    import numpy as np

    ramp = np.linspace(500, 2500, width, dtype=np.uint16)
    plane = np.tile(ramp, (height, 1))
    plane[: height // 16, : width // 16] = 0
    buffer = io.BytesIO()
    Image.fromarray(plane).save(buffer, format="PNG")
    return buffer.getvalue()


class MockCameraReader:
    """Emits a solid colour per key by default, or live laptop-webcam frames when
    G2_REC__WEBCAM is set (OpenCV VideoCapture; G2_REC__WEBCAM_DEVICE, default 0)."""

    def __init__(
        self, keys: tuple[str, ...] = tuple(CAMERA_RESOLUTIONS), clock: Clock | None = None
    ):
        self._keys = keys
        self._now = clock or time.time_ns
        # Depth keys get a 16-bit PNG, colour keys a JPEG — the mock must honour
        # the same encodings the real reader emits, or a hardware-free run writes
        # depth as JPEG and the bug only shows up on-robot.
        self._encoded_by_key = {
            key: (
                _synthetic_depth_png16(*_size(key))
                if is_metric_depth_key(key)
                else _solid_color_jpeg(*_size(key), (40, 80, 120))
            )
            for key in keys
        }
        self._encoding_by_key = {
            key: ("png16" if is_metric_depth_key(key) else "jpeg") for key in keys
        }
        self._cv2: Any = None
        self._cap: Any = None
        self._frame: Any = None
        self._frame_ns = 0
        if os.environ.get("G2_REC__WEBCAM", "") not in ("", "0", "false", "False"):
            self._open_webcam()

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    def read_frame(self, key: str) -> CameraFrame | None:
        if key not in self._keys:
            return None
        width, height = _size(key)
        if is_metric_depth_key(key):
            # A webcam has no depth to give; never substitute RGB for it.
            payload, encoding = self._encoded_by_key[key], "png16"
        else:
            payload = (
                self._webcam_jpeg(width, height)
                if self._cap is not None
                else self._encoded_by_key[key]
            )
            encoding = "jpeg"
        return CameraFrame(
            ts_ns=self._now(), key=key, width=width, height=height, encoding=encoding, data=payload
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def _open_webcam(self) -> None:
        import cv2

        device = int(os.environ.get("G2_REC__WEBCAM_DEVICE", "0"))
        cap = cv2.VideoCapture(device)
        if not cap.isOpened():
            print(f"[mock_camera] webcam {device} unavailable; using solid colour", flush=True)
            return
        self._cv2, self._cap = cv2, cap

    def _webcam_jpeg(self, width: int, height: int) -> bytes:
        now = self._now()
        if self._frame is None or now - self._frame_ns > 10_000_000:  # regrab ~every 10 ms
            ok, frame = self._cap.read()
            if ok:
                self._frame, self._frame_ns = frame, now
        if self._frame is None:
            return _solid_color_jpeg(width, height, (40, 80, 120))
        resized = self._cv2.resize(self._frame, (width, height))
        rgb = self._cv2.cvtColor(resized, self._cv2.COLOR_BGR2RGB)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG")
        return buffer.getvalue()


def _size(key: str) -> tuple[int, int]:
    return CAMERA_RESOLUTIONS.get(key, (64, 64))
