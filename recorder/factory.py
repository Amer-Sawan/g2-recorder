"""Reader factory: real GDK readers or mocks, selected by environment.

Set G2_REC__MOCK=1 to run without robot hardware. On the robot
(after `source env.sh`) leave it unset for the real readers.
"""

from __future__ import annotations

import os

from recorder.models import RecordingConfig
from recorder.readers.base import CameraReader, JointReader


def use_mock() -> bool:
    return os.environ.get("G2_REC__MOCK", "") not in ("", "0", "false", "False")


def make_joint_reader() -> JointReader:
    if use_mock():
        from recorder.readers.mock import MockJointReader

        return MockJointReader()
    from recorder.readers.gdk_bus import GdkBusJointReader

    return GdkBusJointReader()


def make_camera_reader(cfg: RecordingConfig) -> CameraReader:
    if use_mock():
        from recorder.readers.mock import MockCameraReader

        return MockCameraReader(keys=cfg.camera_keys)
    from recorder.readers.deferred import DeferredCameraReader
    from recorder.readers.gdk_camera import GdkCameraReader

    # Deferred: the GDK init can block forever with the camera unplugged —
    # build it in the background so the node comes up and the log says what
    # is stuck instead of the node hanging before its first print.
    return DeferredCameraReader(cfg.camera_keys, lambda: GdkCameraReader(keys=cfg.camera_keys))
