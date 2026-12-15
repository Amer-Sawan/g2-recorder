"""Typed payloads exchanged between nodes and the recording session config."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from recorder.joints import NUM_JOINTS

# force x/y/z then torque x/y/z.
WRENCH_DIM = 6

# Publisher motion-control mode, carried per frame for context: 1 = joint position
# control (the startup default), 2 = Cartesian impedance, 3 = joint impedance
# (agibot-gdk docs). NOT a validity filter — measured on the robot 2026-10-06 the
# wrenches were fully populated at mode 1 (drift 0.014 N).
WBC_MODE_POSITION = 1
WBC_MODE_CARTESIAN_IMPEDANCE = 2
WBC_MODE_JOINT_IMPEDANCE = 3


class JointSample(BaseModel):
    """A joint vector reading, in CANONICAL_JOINTS order (radians)."""

    ts_ns: int
    joints: list[float] = Field(min_length=NUM_JOINTS, max_length=NUM_JOINTS)
    # For `action` samples: True when the vector is a real commanded target
    # (from /retarget/target_state, possibly latched/held), False when it is the
    # pre-command seed derived from observed state (a hold proxy — see the writer's
    # latch policy). Always True for `state` samples. Recorded for audit.
    is_commanded: bool = True
    # Per-joint motor torque in N·m, CANONICAL_JOINTS order, from the same topics
    # as `joints`: /hal/joint_state.effort for the 22 body/head/arm joints and
    # EndState.end_state[0].effort for the two grippers. None on `action` samples
    # (a commanded target carries no measured torque) and on any sample from a
    # reader that does not provide it.
    effort: list[float] | None = Field(default=None, min_length=NUM_JOINTS, max_length=NUM_JOINTS)


class WrenchSample(BaseModel):
    """End-effector force/torque for both arms, in N and N·m.

    Source: `/wbc/motion_control_status` (`genie_msgs.msg.pb.MotionControlStatus`),
    field `frame_wrenchs` — one entry per configured end-effector frame. Each entry
    is a Wrench of `force` (Vector3, N) and `torque` (Vector3, N·m), expressed in
    its own frame (the name in `frame_names`); no conversion or scaling is applied.

    Four frames are published but they are only TWO independent signals: measured on
    the robot, `arm_l_end_link` and `left_tool0_body` carry an identical value in
    every sample, as do `arm_r_end_link` and `right_tool0_body`. The duplicates are
    collapsed to one wrench per arm here.

    These are controller estimates, not a raw sensor readout: the whole-body
    controller fuses measurement with a dynamics model, so gravity compensation
    depends on the configured end-effector payload, which is NOT persisted across a
    reboot (GDK `set_payload`). Idle drift was measured at sigma ~0.17 N with
    individual elements wandering up to 0.71 N, so treat small values as noise.

    `mode` is the publisher's control mode (5 = G2_Servo is the only mode in which
    the values were verified populated; other modes are unverified). `left_valid` /
    `right_valid` record whether a wrench for that arm was actually present in the
    message — the four published frames are named, and an arm whose frame name is
    absent yields an invalid flag rather than a plausible-looking zero.
    """

    ts_ns: int
    mode: int = 0
    left: list[float] = Field(min_length=WRENCH_DIM, max_length=WRENCH_DIM)
    right: list[float] = Field(min_length=WRENCH_DIM, max_length=WRENCH_DIM)
    left_valid: bool = True
    right_valid: bool = True

    @property
    def valid(self) -> tuple[bool, bool]:
        return self.left_valid, self.right_valid

    @staticmethod
    def unavailable(ts_ns: int) -> WrenchSample:
        """A reading where no arm reported a wrench.

        Written instead of omitting the columns, so the dataset schema stays
        constant; the `valid` flags keep the zeros from being read as a real
        measurement.
        """
        return WrenchSample(
            ts_ns=ts_ns,
            mode=0,
            left=[0.0] * WRENCH_DIM,
            right=[0.0] * WRENCH_DIM,
            left_valid=False,
            right_valid=False,
        )


# How a CameraFrame's `data` is encoded, and therefore which on-disk suffix and
# video codec the writers must use for it:
#   jpeg   — vendor JPEG, 3-channel colour, written .jpg, H.264
# `png16` (16-bit greyscale, for metric depth) is still a valid member: the vendored
# writers branch on it, so it stays declared even though depth recording is off
# . Re-enabling depth needs no change here.
FrameEncoding = Literal["jpeg", "png16"]


class CameraFrame(BaseModel):
    """A single camera frame, already encoded for verbatim write (see FrameEncoding).

    `data` is a complete image file, never a raw sensor buffer: the writer writes
    it byte-for-byte and the video encoder reads it back (the 3→30 fps lesson — no
    decode/re-encode on the capture hot path). Depth arrives from GDK as a raw Z16
    buffer, so the reader converts it to a 16-bit PNG here to keep that invariant.
    """

    ts_ns: int
    key: str
    width: int
    height: int
    encoding: FrameEncoding = "jpeg"
    data: bytes = Field(repr=False)


class TrainingPose(BaseModel):
    """A named joint-space start pose for a training campaign.

    Stored dataset-wide under the ``training_pose_definition`` key in ``meta/info.json``
    (it travels with the dataset) and referenced per episode via the
    ``training_pose_id`` episode-metadata column. ``joint_names`` are written out
    explicitly so the pose stays self-describing even if CANONICAL_JOINTS changes
    again (it already did once: 22 -> 24 DOF).
    """

    id: str
    joints: list[float] = Field(min_length=NUM_JOINTS, max_length=NUM_JOINTS)
    joint_names: list[str] = Field(min_length=NUM_JOINTS, max_length=NUM_JOINTS)
    captured_at_unix: float
    captured_by: str = ""  # operator
    note: str = ""


class RecordingConfig(BaseModel):
    """Configuration for a recording session."""

    robot_type: str = "g2"
    fps: int = Field(30, gt=0)
    # Depth (head_depth, kHeadDepth Z16) is ON by default and recorded losslessly
    # (16-bit PNG frames -> png/gray16be in the .mp4). ⚠️ It joins the
    # embodiment fingerprint, so a depth dataset is NOT compatible with a
    # colour-only one — G2_REC__CAMERA_KEYS is the only way to record without
    # it.
    camera_keys: tuple[str, ...] = (
        "head_color",
        "hand_left_color",
        "hand_right_color",
    )
    # cam_reader polls each camera on its own thread (a camera that stops
    # delivering blocks only itself, not the tick); 0 = serial read per tick.
    # Assumes the vendor Camera object tolerates concurrent get_latest_image
    # calls — flip this off if the robot log shows cross-camera corruption.
    camera_read_parallel: bool = True
    max_sensor_skew_ms: float = Field(
        250.0, gt=0, description="Drop a reading older than this relative to the sample time."
    )
    # Canonical dataset location on the robot.
    # store (point both at the same path). Created on first dataset open if missing.
    # Override with G2_REC__STORAGE_ROOT (e.g. a tmp dir for dev/tests).
    # validate_default so a ``~`` in an override is expanded too.
    storage_root: str = Field("/data/g2-recorder/datasets", validate_default=True)

    # On-disk dataset format. v2.1 is the organisation's standard
    # (what Isaac-GR00T trains from, no conversion step).
    dataset_format: Literal["v3.0", "v2.1"] = "v2.1"
    # Save episodes on a background thread: stop/discard/start stay
    # instant and the between-episode motion starts at the stop instead of
    # after the encode. 0 = the older inline save (A/B on the robot).
    save_async: bool = True
    # `nice` value for the per-camera encoder processes (0 = untouched). A
    # background encode competes with cam_reader/writer for the same cores
    # while the NEXT episode records — make the OS prefer the capture path.
    encoder_nice: int = Field(10, ge=0, le=19)

    # Default operator name pinned to recorded episodes; usually set at
    # runtime via the control API / CLI rather than here. Empty = unattributed.
    operator: str = ""

    # External control plane. The HTTP transport is the stable interface
    # for clients; the FIFO transport is a zero-dependency local/dev fallback.
    control_transport: Literal["http", "fifo"] = "http"
    # All interfaces by default, so the API (and its /docs page) is reachable from
    # other machines on the robot's network. Anyone there can start/stop recordings;
    # set G2_REC__API_HOST=127.0.0.1 to restrict it to the robot itself.
    api_host: str = "0.0.0.0"
    api_port: int = Field(8077, gt=0, lt=65536)
    control_fifo: str = "/tmp/g2-recorder.ctl"

    @field_validator("storage_root")
    @classmethod
    def _expand_storage_root(cls, v: str) -> str:
        return str(Path(v).expanduser())


class RecordingStatus(BaseModel):
    """Snapshot of recorder state, emitted after each control command and streamed
    live over the status WebSocket."""

    recording: bool
    dataset_id: str | None = None
    task_id: str | None = None
    episode_index: int | None = None
    frame_count: int = 0
    recording_seconds: float = 0.0
    dropped_frames: int = 0
    # Alignment drops BEFORE the first written frame of the episode. A few are
    # normal warm-up; a count that grows for the whole take while frame_count
    # stays 0 means nothing is being recorded (dead camera / no state) — the
    # 2026-08-18 sessions produced seven empty episodes with dropped_frames=0.
    warmup_dropped: int = 0
    # Which sensor blocked the most recent sampling tick ("" while frames are
    # flowing). Pinned to e.g. "camera hand_left_color: no frame" for a camera
    # that never streams — render it RED whenever recording && frame_count==0.
    stall_reason: str = ""
    # Frames whose action was the pre-command state seed (episode opened before
    # the first retarget target) — the auditable proxy stretch, per episode.
    seeded_frames: int = 0
    # Frames written without complete force/torque data (no wrist wrench, an arm
    # flagged invalid, or a state sample with no joint effort). The force columns
    # are always present so the schema is stable, which means this counter is the
    # only in-band way to tell a real wrench from the placeholder — a nonzero
    # value on a whole episode means /wbc/motion_control_status is not publishing
    # on this unit and every wrench in it is a zero.
    force_invalid_frames: int = 0
    # Why the last start was refused or the last stop saved nothing — the
    # machine-readable copy of what was previously only a writer-node print
    # (clients saw HTTP 200 + recording=false and no reason). Cleared by the
    # next successful start.
    last_error: str = ""
    # Operator pinned to upcoming episodes. Surfaced so the TUI
    # app can show WHO is recording before 50 episodes land under the wrong name.
    operator: str = ""
    # Human-readable local wall time ("YYYY-MM-DD HH:MM:SS"): when the RUNNING
    # episode started (None while idle), and when the episode referenced by
    # episode_index (the last SAVED one) was recorded — so a client can verify
    # which episodes were recorded when without opening the dataset.
    episode_started_at: str | None = None
    last_episode_recorded_at: str | None = None
    # The active training pose, written into the dataset on open and
    # referenced per episode; None until captured/set/inherited from a dataset.
    training_pose: TrainingPose | None = None
    # Failed sidecar flushes for the open dataset (disk full/unwritable). The
    # events stay buffered for retry at the next episode boundary; a nonzero
    # value tells the operator the cell-event trail is at risk.
    event_write_errors: int = 0
    # Sequence number of the last applied command, echoed so a request/reply caller
    # can tell its command took effect (vs. a periodic status emitted meanwhile).
    command_seq: int = 0
    # True while episode saves are pending in the background (video encode
    # after a stop) or the dataset is closing (finalize). A stop/finalize
    # response carries this ack instead of blocking for the encode; clients
    # detect the END of saving from the status stream (saving flips back to
    # False). A save does not block the writer: `recording`
    # and `saving` can both be True (the next episode records while the
    # previous one encodes) — derive the UI state from `recording` first.
    saving: bool = False
    # True only while finalize drains the pending saves and closes the dataset
    # on the writer loop — the ONE state in which a command legitimately waits
    # minutes for its ack. Background saves (saving=True, closing=False) never
    # block the loop, so a missing ack then is a dead writer, not a busy one.
    closing: bool = False
    # Detached episodes not yet on disk; 0 whenever saving is False.
    saves_pending: int = 0
    # Wall seconds the most recent episode save took (None before the first).
    last_save_s: float | None = None
    # Milliseconds since the last /retarget/target_state sample was observed;
    # None until one is seen. Small = the VR operator is actively teleoperating.
    action_age_ms: float | None = None
    # Max abs joint error (rad) between the latest observed state and the
    # active training pose; None without a pose or a state.
    pose_error_rad: float | None = None
