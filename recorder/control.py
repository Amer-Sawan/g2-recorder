"""Recording control protocol and state machine.

A ControlCommand drives the recorder; RecordingController applies it. The dataset
model is: each start..stop records one episode, a dataset holds many episodes, and
finalize closes the dataset so the next start opens a new one.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pyarrow as pa
from pydantic import BaseModel

from recorder.dataset.base import DatasetWriter
from recorder.dataset.factory import make_dataset_writer
from recorder.dataset.features import build_features
from recorder.dataset.training_pose import TrainingPosePolicy
from recorder.dataset.writer import DEFAULT_TASK
from recorder.dataset_id import check_dataset_id
from recorder.joints import CANONICAL_JOINTS, clamp_to_limits
from recorder.models import (
    CameraFrame,
    JointSample,
    RecordingConfig,
    RecordingStatus,
    TrainingPose,
    WrenchSample,
)
from recorder.sampler import EpisodeSampler
from recorder.saver import EpisodeSaver, SaveResult

CommandType = Literal[
    "start",
    "stop",
    "discard",
    "set_phase",
    "event",
    "finalize",
    "shutdown",
    "set_operator",
    "capture_pose",
    "set_pose",
]

EventType = Literal["success", "failure", "reset", "intervention_start", "intervention_end"]

# Id of the pose snapshotted automatically when a dataset is created without one
# (safety net). Unlike an operator-captured or externally set pose — which
# is campaign-sticky by design — this one belongs to the dataset it was taken
# for; see _open_dataset.
AUTO_POSE_ID = "auto_start"

# Cell events are buffered in memory until the next episode boundary (see
# _event); the cap bounds a chattering sensor bridge, not normal operation.
_MAX_BUFFERED_EVENTS = 10_000


def _clamp_pose_joints(joints: list[float], pose_id: str) -> list[float]:
    """Clamp a pose into the command limits, logging what moved.

    A training pose is a future goto_joints command; the live state it is
    captured from can sit slightly outside the command range, and the GDK then
    rejects the whole homing request (out-of-range wrist, on-robot 2026-08-19).
    """
    clamped, changes = clamp_to_limits(joints)
    if changes:
        detail = ", ".join(
            f"{name} {old:+.4f} -> {new:+.4f}" for name, (old, new) in changes.items()
        )
        print(
            f"[control] pose '{pose_id}': clamped to command limits: {detail}",
            flush=True,
        )
    return clamped


class ControlCommand(BaseModel):
    """A command to the recorder, exchanged as JSON between the control and writer nodes."""

    type: CommandType
    task_id: str | None = None
    task_description: str | None = None
    phase: str | None = None
    stop_reason: str = "completed"
    dataset_id: str | None = None
    # type="event": a cell-side signal (success sensor, teleop takeover) to be
    # timestamped and appended to the dataset's events sidecar.
    event: EventType | None = None
    event_source: str | None = None
    # type="start"/"set_operator": operator name to pin to upcoming episodes
    # . None = keep the current one (sticky across episodes).
    operator: str | None = None
    # type="capture_pose": name/note for the pose captured from the live state.
    pose_id: str | None = None
    pose_note: str | None = None
    # type="set_pose": a full pose pushed from outside (e.g. a stored pose).
    training_pose: TrainingPose | None = None
    # type="start": how to resolve a conflict between the active pose and one
    # already stored in the dataset being resumed. None = refuse loudly.
    training_pose_policy: TrainingPosePolicy | None = None
    # type="start": chassis offset (m, vs. the campaign start position) the
    # episode records under. Attached by the control node from the
    # motion orchestrator; None = 0/0 (no randomisation active).
    chassis_offset_x: float | None = None
    chassis_offset_y: float | None = None
    # Assigned by the HTTP transport for request/reply correlation; echoed back in
    # RecordingStatus.command_seq. 0 means "uncorrelated" (e.g. the FIFO transport).
    command_seq: int = 0
    # Wall clock (ns) when the transport received the request. Events are
    # timestamped with THIS, not with the writer-node clock at dequeue: the
    # writer's loop blocks for seconds inside save_episode(), so a command
    # queued behind a stop would otherwise be stamped seconds late.
    received_ns: int | None = None


def encode_command(cmd: ControlCommand) -> pa.Array:
    return pa.array([cmd.model_dump_json()], type=pa.string())


def decode_command(arr: pa.Array) -> ControlCommand:
    return ControlCommand.model_validate_json(arr[0].as_py())


def _fmt_wall_time(ns: int | None) -> str | None:
    """Human-readable local wall time for status payloads:
    lets a client verify when episodes were recorded without opening files."""
    if ns is None:
        return None
    from datetime import datetime

    return datetime.fromtimestamp(ns / 1e9).strftime("%Y-%m-%d %H:%M:%S")


WriterFactory = Callable[..., DatasetWriter]


class RecordingController:
    """Owns the writer and sampler lifecycle across episodes within a dataset.

    `handle` applies control commands; `feed` samples a frame while recording is
    active. The writer factory and clock are injectable for testing.
    """

    def __init__(
        self,
        cfg: RecordingConfig,
        *,
        writer_factory: WriterFactory = make_dataset_writer,
        clock: Callable[[], int] = time.time_ns,
    ) -> None:
        self._cfg = cfg
        self._make_writer = writer_factory
        self._clock = clock
        self._keys = cfg.camera_keys
        self._writer: DatasetWriter | None = None
        self._sampler: EpisodeSampler | None = None
        self._active = False
        self._dataset_count = 0
        self._dataset_id: str | None = None
        self._task_id: str | None = None
        self._phase: str | None = None
        self._last_episode: int | None = None
        self._last_command_seq = 0
        # True while the dataset is CLOSING (finalize drains the saver and
        # rewrites metadata inline); surfaced as status.saving together with
        # the saver's pending count, so finalize is acknowledged BEFORE that
        # blocking work (a 3 s transport timeout must never
        # answer with a stale snapshot).
        self._closing = False
        # Episode saves run off the sampling thread: stop detaches the
        # episode and returns; the saver encodes it while the next one records.
        self._saver = EpisodeSaver(async_=cfg.save_async)
        # Guards the fields the saver's completion callback writes from its
        # thread (_last_episode, _last_episode_started_ns, _last_error,
        # _last_save_s, _save_failed, _status_dirty) against status() readers.
        self._lock = threading.Lock()
        self._last_save_s: float | None = None
        # episode_index -> start stamp of detached episodes awaiting their save
        self._saving_started_ns: dict[int, int | None] = {}
        # A background save failed: later episodes of this dataset would save
        # out of order, so new starts are refused until the dataset is
        # finalized (the dataset on disk stays consistent up to the failure).
        self._save_failed = False
        # Set by the saver thread when a save lands; the writer node polls it
        # per tick to push a fresh status (dora outputs stay on the node thread).
        self._status_dirty = False
        self._on_progress: Callable[[], None] | None = None
        self._episode_started_ns: int | None = None
        # Start stamp of the last SAVED episode (pairs with _last_episode).
        self._last_episode_started_ns: int | None = None
        # status.last_error — refusal/nothing-saved reason for clients (the
        # print alone left them with HTTP 200 + recording=false and no why).
        self._last_error = ""
        self._event_buffer: list[dict] = []
        self._events_dropped = 0
        self._event_write_errors = 0
        # Sticky across episodes and datasets: set once per shift.
        self._operator = cfg.operator
        # The active training pose; written into datasets on open.
        self._training_pose: TrainingPose | None = None
        # Dataset the ACTIVE pose was auto-captured for (None when the pose was
        # set explicitly, and therefore meant to stay across datasets).
        self._auto_pose_dataset: str | None = None
        # Latest observed state, kept even while idle so capture_pose works
        # without recording (a pure read — the recorder stays read-only on the bus).
        self._last_state: JointSample | None = None
        # Bus timestamp of the newest action sample seen; stops advancing the
        # moment the VR operator disengages — status.action_age_ms is the
        # teleop-activity signal the motion orchestrator gates on.
        self._last_action_ns: int | None = None

    def handle(
        self, cmd: ControlCommand, *, on_progress: Callable[[], None] | None = None
    ) -> RecordingStatus:
        """Apply a command and return the resulting status.

        on_progress: emitted once with an intermediate status right before a
        BLOCKING step (dataset close on finalize — it drains the background
        saves and rewrites metadata inline), so the caller (the writer node)
        can push an honest saving=True ack while this method holds its loop.
        Episode saves on stop no longer block.
        """
        self._on_progress = on_progress
        self._last_command_seq = cmd.command_seq
        handlers = {
            "start": self._start,
            "stop": self._stop,
            "discard": self._discard,
            "set_phase": self._set_phase,
            "event": self._event,
            "finalize": self._finalize,
            "shutdown": self._finalize,
            "set_operator": self._set_operator,
            "capture_pose": self._capture_pose,
            "set_pose": self._set_pose,
        }
        try:
            handlers[cmd.type](cmd)
        except Exception as exc:  # noqa: BLE001 — a command must never kill the writer node
            # Previously fatal: a save_episode/finalize failure (disk full,
            # encoder error) escaped RIGHT AFTER the saving=true ack went out —
            # the node died, every client hung on a spinner and each later
            # command waited the full save extension before 504ing. Keep the
            # node alive: drop the broken take's buffer, report, stay idle.
            traceback.print_exc()
            self._closing = False
            self._active = False
            self._last_error = f"{cmd.type} failed: {exc}"
            print(f"[control] {cmd.type} FAILED: {exc}", flush=True)
            if self._writer is not None:
                # writer already broken; keep the report
                with contextlib.suppress(Exception):
                    self._writer.discard_episode()
        return self.status()

    def feed(
        self,
        state: JointSample | None,
        action: JointSample | None,
        frames: dict[str, CameraFrame | None],
        wrench: WrenchSample | None = None,
    ) -> bool:
        """Sample one frame if recording; return True when a frame was written."""
        if state is not None:
            self._last_state = state
        if action is not None and action.is_commanded:
            self._last_action_ns = max(self._last_action_ns or 0, action.ts_ns)
        if not self._active or self._sampler is None:
            return False
        return self._sampler.sample(
            state,
            self._episode_action(state, action),
            frames,
            now_ns=self._clock(),
            wrench=wrench,
        )

    def _episode_action(
        self, state: JointSample | None, action: JointSample | None
    ) -> JointSample | None:
        """Drop a commanded target that predates this episode.

        The bus reader LATCHES the last /retarget/target_state forever (the
        retargeter is motion-gated: silence means "hold"), which is right inside
        an episode but wrong across the boundary. Between episodes the arms are
        moved by something other than the retargeter — so the latched target
        still points at wherever the PREVIOUS episode ended: the new episode
        would open with an action commanding the arms back there, contradicting
        its own observed state, until the operator moves the VR controllers
        again. At episode start the implicit command is "hold the current pose",
        so we seed from the observed state and mark it uncommanded, exactly as
        the cold-start path does (audited via sampler.frames_seeded).
        """
        if action is None or state is None or not action.is_commanded:
            return action
        if self._episode_started_ns is None or action.ts_ns >= self._episode_started_ns:
            return action
        return JointSample(ts_ns=state.ts_ns, joints=state.joints, is_commanded=False)

    def _emit_progress(self) -> None:
        if self._on_progress is not None:
            self._on_progress()

    def take_status_dirty(self) -> bool:
        """True once after a background save landed (the node pushes a status)."""
        with self._lock:
            dirty, self._status_dirty = self._status_dirty, False
            return dirty

    @property
    def saving(self) -> bool:
        return self._closing or self._saver.pending > 0

    def close(self) -> None:
        """Stop the saver thread (node shutdown). Finalize first to drain it."""
        self._saver.close()

    def _on_saved(self, result: SaveResult) -> None:
        """Saver-thread callback: publish the outcome of one episode save."""
        with self._lock:
            self._last_save_s = round(result.seconds, 2)
            if result.ok:
                self._last_episode = result.episode_index
                self._last_episode_started_ns = self._saving_started_ns.pop(
                    result.episode_index, self._last_episode_started_ns
                )
                # keep a start refusal visible; clear only a previous save error
                if self._last_error.startswith("episode save failed"):
                    self._last_error = ""
            else:
                self._saving_started_ns.pop(result.episode_index, None)
                self._save_failed = True
                self._last_error = (
                    f"episode save failed (episode {result.episode_index}): "
                    f"{result.error} — finalize this dataset and start a new one"
                )
            self._status_dirty = True
        if result.ok:
            print(
                f"[control] episode {result.episode_index} saved in {result.seconds:.1f}s"
                + (f" ({self._saver.pending - 1} more pending)" if self._saver.pending > 1 else ""),
                flush=True,
            )
        else:
            print(f"[control] {self._last_error}", flush=True)

    @property
    def recording(self) -> bool:
        """Cheap per-tick flag for the writer node's hot loop — building the
        full RecordingStatus (pydantic model + pose-error max over 24 joints)
        30x/s just to branch on one boolean competed with frame sampling."""
        return self._active

    def status(self) -> RecordingStatus:
        with self._lock:
            # one consistent snapshot of what the saver thread writes
            last_episode = self._last_episode
            last_episode_started_ns = self._last_episode_started_ns
            last_error = self._last_error
            last_save_s = self._last_save_s
        frame_count = self._writer.get_frame_count() if self._writer else 0
        action_age_ms = (
            (self._clock() - self._last_action_ns) / 1e6
            if self._last_action_ns is not None
            else None
        )
        # Read-only homing verification: an external homing command returns
        # before the move completes, so the motion orchestrator watches this
        # error converge to detect "pose reached" (or a control-mode rejection
        # that never converges).
        pose_error_rad = None
        if self._training_pose is not None and self._last_state is not None:
            pose_error_rad = max(
                abs(target - actual)
                for target, actual in zip(
                    self._training_pose.joints, self._last_state.joints, strict=True
                )
            )
        return RecordingStatus(
            action_age_ms=action_age_ms,
            pose_error_rad=pose_error_rad,
            recording=self._active,
            dataset_id=self._dataset_id,
            task_id=self._task_id,
            episode_index=last_episode,
            frame_count=frame_count,
            recording_seconds=frame_count / self._cfg.fps,
            dropped_frames=self._sampler.frames_dropped if self._sampler else 0,
            warmup_dropped=self._sampler.frames_warmup_dropped if self._sampler else 0,
            stall_reason=self._sampler.stall_reason if self._sampler else "",
            seeded_frames=self._sampler.frames_seeded if self._sampler else 0,
            force_invalid_frames=self._sampler.frames_force_invalid if self._sampler else 0,
            last_error=last_error,
            event_write_errors=self._event_write_errors,
            command_seq=self._last_command_seq,
            saving=self.saving,
            closing=self._closing,
            saves_pending=self._saver.pending,
            last_save_s=last_save_s,
            operator=self._operator,
            episode_started_at=(_fmt_wall_time(self._episode_started_ns) if self._active else None),
            last_episode_recorded_at=_fmt_wall_time(last_episode_started_ns),
            training_pose=self._training_pose,
        )

    def _open_dataset(self, cmd: ControlCommand) -> None:
        if self._writer is not None:
            return
        self._dataset_count += 1
        # client-supplied: it becomes a directory under storage_root and the
        # name of the state/receipt/events files next to it (see check_dataset_id)
        dataset_id = check_dataset_id(cmd.dataset_id or f"rec_{self._dataset_count:04d}")
        if self._auto_pose_dataset is not None and self._auto_pose_dataset != dataset_id:
            # The pose was never chosen by anyone — it is a snapshot of where
            # THAT dataset started. Carrying it into another one records a stale
            # start pose (the robot has homed, the chassis has moved, it may be
            # another day) and, on resume, collides with the pose that dataset
            # already stores. Drop it: a fresh dataset snapshots its own below,
            # a resumed one inherits its stored pose.
            print(
                f"[control] dropping the pose auto-captured for "
                f"'{self._auto_pose_dataset}' — '{dataset_id}' gets its own",
                flush=True,
            )
            self._training_pose = None
            self._auto_pose_dataset = None
        # A dataset must never leave the robot without its starting pose: when no
        # pose was captured/set (the operator skipped [c]) and this start CREATES
        # a dataset, snapshot the live state as the pose — the robot is standing
        # exactly where the campaign starts. Only for a FRESH dataset: a resumed
        # one carries its own stored pose (adopted below), and auto-capturing
        # first would raise a pose conflict in the writer's resume path.
        creates_new = not (
            Path(self._cfg.storage_root) / dataset_id / "meta" / "info.json"
        ).exists()
        if creates_new and self._training_pose is None:
            if self._last_state is not None:
                self._training_pose = TrainingPose(
                    id=AUTO_POSE_ID,
                    joints=_clamp_pose_joints(list(self._last_state.joints), AUTO_POSE_ID),
                    joint_names=list(CANONICAL_JOINTS),
                    captured_at_unix=(
                        cmd.received_ns if cmd.received_ns is not None else self._clock()
                    )
                    / 1e9,
                    captured_by=cmd.operator or self._operator,
                    note="auto-captured from the live state at first episode start "
                    "(no training pose was set)",
                )
                self._auto_pose_dataset = dataset_id
                print(
                    f"[control] no training pose set — auto-captured the current "
                    f"state as pose '{AUTO_POSE_ID}' for '{dataset_id}'",
                    flush=True,
                )
            else:
                print(
                    "[control] no training pose set and no joint state observed "
                    "yet — dataset opens WITHOUT a starting pose",
                    flush=True,
                )
        # Build the writer first: when the dataset already exists on disk it
        # RESUMES (appends episodes with continuing indices). An incompatible
        # embodiment (or format, or an unresolved training-pose conflict) raises
        # here, before we touch any state, so a failed open leaves us cleanly
        # idle (see _start's guard) rather than half-initialised.
        writer = self._make_writer(
            storage_path=Path(self._cfg.storage_root),
            dataset_id=dataset_id,
            robot_type=self._cfg.robot_type,
            fps=self._cfg.fps,
            features=build_features(self._keys),
            task_description=cmd.task_description or DEFAULT_TASK,
            dataset_format=self._cfg.dataset_format,
            training_pose=self._training_pose,
            training_pose_policy=cmd.training_pose_policy,
        )
        # Adopt the dataset's effective pose (it may have been inherited from the
        # resumed dataset, or kept over ours by policy="keep").
        self._training_pose = getattr(writer, "training_pose", None) or self._training_pose
        self._dataset_id = dataset_id
        resumed = getattr(writer, "resumed", False)
        if not resumed:
            # a FRESH dataset must never inherit a stale sidecar: the same
            # dataset_id can recur after a re-record or a recorder restart
            # (rec_%04d counts per process) — the sidecar is 1:1 with THIS dataset.
            # On RESUME we KEEP it: events append to the existing sidecar.
            try:
                self._sidecar_path().unlink(missing_ok=True)
            except OSError as error:
                # keep recording; a survived stale sidecar is the lesser evil
                # than refusing to record (and it implies a broken filesystem
                # that the parquet/video writes will surface loudly anyway)
                print(f"[control] could not remove stale sidecar: {error}", flush=True)
        self._event_buffer.clear()
        self._events_dropped = 0
        self._event_write_errors = 0
        self._writer = writer
        self._sampler = EpisodeSampler(
            writer=writer,
            camera_keys=self._keys,
            max_sensor_skew_ms=self._cfg.max_sensor_skew_ms,
        )
        if resumed:
            print(
                f"[control] resuming dataset '{dataset_id}' — appending from "
                f"episode {writer.num_episodes()}",
                flush=True,
            )
        else:
            print(f"[control] created dataset '{dataset_id}'", flush=True)

    def _start(self, cmd: ControlCommand) -> None:
        # Already recording? Do NOT re-enter: _open_dataset would keep the open
        # writer but the rest of this method resets the episode start stamp,
        # task and chassis offset UNDER the frames already sampled. A duplicate
        # start is a normal client retry (a slow ack answered 504 leaves the
        # first start queued), so it is a silent no-op — the returned status
        # already says recording=True, which is the honest answer.
        if self._active:
            print(
                "[control] start ignored: episode already recording (stop or discard it first)",
                flush=True,
            )
            return
        if self._save_failed:
            # the dataset's next index is taken by an episode that never landed
            # — anything recorded now would save out of order
            with self._lock:
                self._last_error = (
                    "start refused: a background episode save failed on this dataset — "
                    "finalize it and start a new dataset_id. " + self._last_error
                )
            print(f"[control] {self._last_error}", flush=True)
            return
        # An episode without an operator cannot be re-attributed after the fact
        # — refuse to record until one is set. Authoritative guard for
        # every transport (the HTTP layer additionally answers 422 up front).
        operator = (cmd.operator if cmd.operator is not None else self._operator).strip()
        if not operator:
            self._last_error = (
                "start refused: no operator set — set one via POST /api/v1/operator, "
                "recorder_ctl set-operator, or the start request's 'operator' field"
            )
            print(f"[control] {self._last_error}", flush=True)
            return
        try:
            self._open_dataset(cmd)
        except Exception as exc:  # noqa: BLE001 — keep the node alive; report and stay idle
            # e.g. appending into a dataset with an incompatible embodiment
            self._last_error = f"cannot start recording on dataset {cmd.dataset_id!r}: {exc}"
            print(f"[control] {self._last_error}", flush=True)
            return
        with self._lock:
            self._last_error = ""
        assert self._writer is not None
        self._writer.set_task_description(cmd.task_description or DEFAULT_TASK)
        self._operator = operator  # validated non-empty by the guard above
        self._writer.set_operator(self._operator)
        # Chassis offset for THIS episode — reset every start; a start
        # without an offset must not inherit the previous episode's value.
        self._writer.set_chassis_offset(cmd.chassis_offset_x or 0.0, cmd.chassis_offset_y or 0.0)
        if self._sampler is not None:
            # per-episode drop/seed accounting (a dataset's sampler outlives its
            # episodes; warm-up drops belong to the episode that warms up)
            self._sampler.begin_episode()
        self._task_id = cmd.task_id
        self._phase = cmd.phase
        self._active = True
        # transport-receipt clock, same domain as event stamps (discard filters
        # by comparing the two); dequeue-time fallback for direct callers
        self._episode_started_ns = cmd.received_ns if cmd.received_ns is not None else self._clock()

    def _stop(self, cmd: ControlCommand) -> None:
        if self._active and self._writer is not None:
            if self._writer.get_frame_count() > 0:
                # Sampling is over. Detach the episode (ms) and hand it to the
                # saver: the stop is acknowledged with recording=False,
                # saving=True while the encode runs on the saver's thread
                # ; episode_index stays at the previous value until
                # the save lands (clients watch saving flip back / the index
                # advance). This loop keeps sampling — the next start needs no
                # wait, and the between-episode motion starts now.
                self._active = False
                pending = self._writer.detach_episode()
                if self._save_failed:
                    # The index this take recorded under is burnt (the failed
                    # save left the dataset short of it); a regular save would
                    # raise "out of order" and the take would be lost. Keep the
                    # raw data next to the dataset instead.
                    rescued = self._writer.rescue_detached(pending)
                    with self._lock:
                        self._last_error = (
                            f"episode {pending.episode_index} NOT saved: an earlier save of "
                            f"this dataset failed — its raw data is kept at {rescued}; "
                            "finalize this dataset and start a new one"
                        )
                    print(f"[control] {self._last_error}", flush=True)
                    return
                with self._lock:
                    # WHEN the episode was recorded — surfaced as
                    # status.last_episode_recorded_at once it is saved
                    self._saving_started_ns[pending.episode_index] = self._episode_started_ns
                self._saver.submit(pending, self._writer.save_detached, self._on_saved)
            else:
                # No frames captured — save_episode raises on an empty buffer and
                # would crash the writer node. Drop it and report instead of taking
                # down the dataflow. Name the sensor that actually blocked sampling
                # (the sampler pins it): the 2026-08-18 empty sessions were a dead
                # hand camera, not the retargeter this message used to guess at.
                self._writer.discard_episode()
                blocker = self._sampler.stall_reason if self._sampler else ""
                warmup = self._sampler.frames_warmup_dropped if self._sampler else 0
                self._last_error = "stop: 0 frames captured — nothing saved" + (
                    f" (blocked by: {blocker}; {warmup} ticks dropped)"
                    if blocker
                    else " (no sampling ticks — is the dataflow running?)"
                )
                print(f"[control] {self._last_error}", flush=True)
        self._active = False
        self._flush_events()

    def _discard(self, cmd: ControlCommand) -> None:
        if self._writer is not None:
            self._writer.discard_episode()
            if self._active and self._episode_started_ns is not None:
                # the discarded episode's events were never flushed (flush
                # happens at stop/finalize), so dropping them is pure memory
                cutoff_s = self._episode_started_ns / 1e9
                self._event_buffer = [r for r in self._event_buffer if r["t_unix"] < cutoff_s]
        self._active = False

    def _set_phase(self, cmd: ControlCommand) -> None:
        self._phase = cmd.phase

    def _set_operator(self, cmd: ControlCommand) -> None:
        """Pin the operator for upcoming episodes. Sticky: survives
        episodes and datasets until changed again. A blank name never clears an
        already-set operator — the operator field must stay non-empty."""
        if cmd.operator is None or not cmd.operator.strip():
            return
        self._operator = cmd.operator.strip()
        if self._writer is not None:
            self._writer.set_operator(self._operator)

    def _capture_pose(self, cmd: ControlCommand) -> None:
        """Snapshot the live 24-DOF state as the training pose.

        A pure read of the latest observed state — no robot motion (moving back
        to the pose is done by the operator). Fails soft on a cold
        start (no state seen yet): reported, node stays alive, pose unchanged.
        """
        if self._last_state is None:
            print(
                "[control] capture_pose: no joint state observed yet (is the bus reader running?)",
                flush=True,
            )
            return
        pose = TrainingPose(
            id=cmd.pose_id or "training_pose",
            joints=list(self._last_state.joints),
            joint_names=list(CANONICAL_JOINTS),
            captured_at_unix=(cmd.received_ns if cmd.received_ns is not None else self._clock())
            / 1e9,
            captured_by=self._operator,
            note=cmd.pose_note or "",
        )
        self._adopt_pose(pose)

    def _set_pose(self, cmd: ControlCommand) -> None:
        """Adopt a pose pushed from outside — the caller owns the pose
        registry and pushes the selected one here."""
        if cmd.training_pose is not None:
            self._adopt_pose(cmd.training_pose)

    def _adopt_pose(self, pose: TrainingPose) -> None:
        # An explicitly captured/pushed pose is campaign-sticky: it
        # survives datasets until replaced, so it is never dataset-scoped.
        clamped = _clamp_pose_joints(list(pose.joints), pose.id)
        if clamped != list(pose.joints):
            pose = pose.model_copy(update={"joints": clamped})
        self._auto_pose_dataset = None
        self._training_pose = pose
        if self._writer is not None:
            self._writer.set_training_pose(pose)

    def _event(self, cmd: ControlCommand) -> None:
        """Buffer a timestamped cell event for the open dataset's sidecar JSONL.

        Buffered, NOT written: this handler runs on the writer node's single
        event loop, which also services the fixed-rate sampling ticks —
        per-event file I/O here would jitter the recording cadence (rule:
        no blocking calls in the sampling/writer hot paths). The buffer is
        flushed at episode boundaries (stop/finalize), where the loop blocks
        for the episode save anyway. Crash semantics: unflushed events die
        with the process — consistent with the in-progress episode's frames.

        The sidecar lives NEXT to the dataset dir (never inside meta/ — the
        dataset tree stays untouched) and uses the schema downstream
        enrichment consumes verbatim: {"t_unix": s, "event": ..., "source": ...}.
        Events without an open dataset are dropped (there is nothing to anchor
        them to); the caller sees the unchanged status snapshot.
        """
        if cmd.event is None or self._dataset_id is None:
            return
        if len(self._event_buffer) >= _MAX_BUFFERED_EVENTS:
            # a chattering sensor bridge must not grow memory unboundedly
            if self._events_dropped == 0:
                print(
                    f"[control] event buffer full ({_MAX_BUFFERED_EVENTS}) — "
                    "dropping further cell events until the next flush",
                    flush=True,
                )
            self._events_dropped += 1
            return
        # transport-receipt time, NOT dequeue time: this command may have sat
        # in the queue behind a stop while save_episode encoded the episode —
        # the stamp must reflect the physical signal, or downstream anchors
        # next.reward/next.done to the wrong frames
        t_ns = cmd.received_ns if cmd.received_ns is not None else self._clock()
        self._event_buffer.append(
            {
                "t_unix": t_ns / 1e9,
                "event": cmd.event,
                "source": cmd.event_source or "unknown",
            }
        )

    def _sidecar_path(self) -> Path:
        return Path(self._cfg.storage_root) / f"{self._dataset_id}.events.jsonl"

    def _flush_events(self) -> None:
        """Append buffered events to the sidecar — one write per episode
        boundary instead of one per event. Only called off the hot path.

        An OSError (disk full/unwritable — videos and parquet share the
        volume) must not propagate: it would crash the writer node with the
        dataset open, losing the in-flight episode and the metadata flush.
        The auxiliary sidecar never takes down the primary recording path;
        events stay buffered for retry at the next boundary and the failure
        is counted in RecordingStatus.event_write_errors."""
        if not self._event_buffer or self._dataset_id is None:
            return
        try:
            with self._sidecar_path().open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in self._event_buffer)
        except OSError as error:
            self._event_write_errors += 1
            print(
                f"[control] sidecar flush failed ({error}); "
                f"{len(self._event_buffer)} events stay buffered for retry",
                flush=True,
            )
            return
        self._event_buffer.clear()
        self._events_dropped = 0

    def _finalize(self, cmd: ControlCommand) -> None:
        self._flush_events()  # while _dataset_id still names the sidecar
        if self._writer is not None:
            # Ack before blocking: closing the dataset waits for the pending
            # background saves, then rewrites index/stats inline. dataset_id
            # stays set through the ack — the session coordinator's
            # finalized-edge (→ auto-upload) must only fire once the dataset
            # is complete on disk.
            self._closing = True
            self._emit_progress()
            try:
                self._saver.drain()
                self._writer.finalize()
                self._writer.close()
            except BaseException:
                # The dataset context is dropped EITHER WAY: keeping a writer
                # whose finalize failed made the next start record into it with
                # last_error wiped. Whatever is on disk
                # stays; the operator opens a fresh dataset.
                with contextlib.suppress(Exception):
                    self._writer.close()
                self._reset_dataset_context()
                raise
            finally:
                self._closing = False
                self._save_failed = False
        self._reset_dataset_context()

    def _reset_dataset_context(self) -> None:
        self._writer = self._sampler = None
        self._active = False
        self._episode_started_ns = None
        self._dataset_id = None
        self._task_id = None
        self._phase = None
        self._last_episode = None
        self._last_episode_started_ns = None
