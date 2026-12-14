"""dora node: aligned LeRobot v3 writer driven by the control state machine.

Inputs:
  state, action            -> latest joint samples (from bus_reader)
  wrench                   -> latest end-effector force/torque (from bus_reader)
  <camera_key> per camera  -> latest encoded frame (from cam_reader)
  tick                     -> fixed-rate sampling trigger
  control                  -> ControlCommand JSON (from the control node)

After every `control` command the node emits a `status` output (RecordingStatus JSON).
"""

from __future__ import annotations

import pyarrow as pa
from dora import Node

from recorder.arrow_codec import decode_camera, decode_joint, decode_wrench
from recorder.config import load_config
from recorder.control import ControlCommand, RecordingController, decode_command
from recorder.models import CameraFrame, JointSample, WrenchSample


def main() -> None:
    cfg = load_config()
    camera_keys = cfg.camera_keys
    controller = RecordingController(cfg)
    node = Node()
    print(f"[writer] started (cameras={camera_keys})", flush=True)

    state: JointSample | None = None
    action: JointSample | None = None
    wrench: WrenchSample | None = None
    frames: dict[str, CameraFrame | None] = dict.fromkeys(camera_keys)

    def emit_status() -> None:
        node.send_output("status", pa.array([controller.status().model_dump_json()], pa.string()))

    # Push live status at ~5 Hz while recording so the status stream
    # reflects the ticking frame_count / recording_seconds, not just transitions.
    status_every = max(1, cfg.fps // 5)
    ticks = 0
    emit_status()  # initial snapshot so consumers see state before any command

    for event in node:
        if event["type"] != "INPUT":
            continue
        input_id = event["id"]
        if input_id == "control":
            # on_progress pushes the saving=True ack out BEFORE finalize blocks
            # this loop (it drains the background saves and closes the dataset)
            # — without it, no status would leave this node until then and
            # every submit() would time out stale. Episode saves on stop run
            # on the controller's saver thread and never block here.
            controller.handle(decode_command(event["value"]), on_progress=emit_status)
            emit_status()
        elif input_id == "state":
            state = decode_joint(event["value"])
        elif input_id == "action":
            action = decode_joint(event["value"])
        elif input_id == "wrench":
            wrench = decode_wrench(event["value"])
        elif input_id in camera_keys:
            frames[input_id] = decode_camera(event["value"], key=input_id)
        elif input_id == "tick":
            controller.feed(state, action, frames, wrench)
            ticks += 1
            if controller.take_status_dirty():
                # a background save landed: push the new episode_index /
                # saving flag now (dora outputs stay on this thread)
                emit_status()
            elif controller.recording:
                if ticks % status_every == 0:
                    emit_status()
            elif ticks % cfg.fps == 0:
                # ~1 Hz heartbeat while idle: the motion orchestrator's teleop
                # gate polls action_age_ms and must see it evolve
                # between episodes, not only on command transitions.
                emit_status()

    controller.handle(ControlCommand(type="finalize"))  # drains pending saves
    controller.close()


if __name__ == "__main__":
    main()
