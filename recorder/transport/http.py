"""HTTP + WebSocket control transport — the recorder's control API.

`GET /` serves the operator web page (ui.html). Commands are REST
(`POST /api/v1/recordings/{start,stop,discard,finalize}`), each
returning the resulting RecordingStatus; live status is pushed over the WebSocket
`GET /api/v1/status/stream`. FastAPI + uvicorn run in a background thread; the dora
control node stays single-threaded and merely drains `poll_commands` and calls
`publish_status`.

Threading model:
  - inbound commands: HTTP handlers `submit()` onto a thread-safe Queue; the dora
    node drains it via `poll_commands()`.
  - outbound status: the dora node calls `publish_status()`; that updates the latest
    snapshot (under a Condition, so blocked `submit()` calls return a fresh status)
    and fans out to WebSocket subscribers on the server's event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, field_validator

from recorder.control import ControlCommand, EventType
from recorder.dataset.catalog import DatasetSummary, list_datasets
from recorder.dataset.training_pose import TrainingPosePolicy, read_training_pose
from recorder.dataset_id import UnsafeDatasetId, check_dataset_id
from recorder.models import RecordingStatus, TrainingPose

# How long a command waits for the writer to acknowledge it (the round-trip is
# one control-node tick + bus; stop/finalize ack BEFORE their blocking save).
# No ack in time means the writer is gone — the request fails with 504 rather
# than answering with a stale snapshot presented as current.
_ACK_TIMEOUT_S = 3.0
# When status.saving shows a dataset close in flight (finalize drains the
# background saves and rewrites metadata on the writer's loop), the loop is
# legitimately blocked and a queued command will only be seen afterwards —
# extend the wait once per observed save instead of timing out on a healthy node.
# (Episode saves on stop run on a saver thread and block nothing.)
_SAVE_TIMEOUT_S = 600.0
_NOT_RECORDING = RecordingStatus(recording=False)
# The operator web page served at `/` (a single self-contained file, no build step).
_UI_HTML = Path(__file__).with_name("ui.html")


class StartRequest(BaseModel):
    task_id: str
    task_description: str
    phase: str | None = None
    dataset_id: str | None = None
    # Operator to pin to the episodes; omit to keep the current one.
    # If given it must be non-blank; either way an operator MUST be set before
    # recording starts (the endpoint answers 422 otherwise).
    operator: str | None = None

    @field_validator("operator")
    @classmethod
    def _strip_or_none(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None  # a blank override means "keep the current one"

    # Resolves a training-pose conflict when resuming a dataset that already
    # stores a different pose; omitted = the start fails loudly.
    training_pose_policy: TrainingPosePolicy | None = None


class OperatorRequest(BaseModel):
    """Set the operator for upcoming episodes without starting one.
    The name is mandatory and non-blank — episodes recorded without an operator
    cannot be re-attributed after the fact."""

    name: str

    @field_validator("name")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("operator name must not be blank")
        return v


class CapturePoseRequest(BaseModel):
    """Capture the robot's current joint state as the training pose."""

    id: str
    note: str = ""


class StopRequest(BaseModel):
    reason: str = "completed"


class SetPhaseRequest(BaseModel):
    phase: str


class EventRequest(BaseModel):
    """A cell-side signal (success sensor, teleop takeover). Timestamped on
    receipt and appended to the open dataset's events sidecar."""

    event: EventType
    source: str = "unknown"


class HttpControlTransport:
    """Serves the control REST+WS API and bridges it to the dora control node."""

    def __init__(
        self, *, host: str = "0.0.0.0", port: int = 8077, storage_root: str | None = None
    ) -> None:
        self._host = host
        self._port = port
        # Dataset store on THIS host — lets read-only endpoints (training pose
        # from an existing dataset) serve straight from disk, no writer round-trip.
        self._storage_root = storage_root
        self._commands: queue.Queue[ControlCommand] = queue.Queue()
        self._cond = threading.Condition()
        self._latest: RecordingStatus | None = None
        self._command_seq = 0
        self._subscribers: set[asyncio.Queue[RecordingStatus]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    # ── ControlTransport protocol (called from the dora node thread) ──────────

    def start(self) -> None:
        config = uvicorn.Config(
            build_app(self),
            host=self._host,
            port=self._port,
            log_level="warning",
            # uvicorn's default reaps idle keep-alive connections after 5 s —
            # exactly a client's /healthz poll interval. The race made
            # httpx's pooled connection die mid-reuse (RemoteProtocolError),
            # the client reported the recorder unreachable, and tore
            # down and rebuilt itself (WS closed) — 3× in the 2026-08-21 logs.
            # Outlive any sane poll interval so a pooled connection is never
            # reaped under a client.
            timeout_keep_alive=75,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="recorder-api", daemon=True)
        self._thread.start()
        self._wait_until_serving()
        print(f"[control] HTTP transport serving on {self._host}:{self._port}", flush=True)

    def _wait_until_serving(self, timeout: float = 10.0) -> None:
        """Block until uvicorn has bound the port, or raise if it can't.

        A failed bind (e.g. port already in use) otherwise dies silently in the
        server thread, leaving the node up while another process answers on the
        port — surfacing as a confusing 404. Fail loudly instead.
        """
        assert self._server is not None
        deadline = time.monotonic() + timeout
        while not self._server.started:
            if not (self._thread and self._thread.is_alive()):
                raise RuntimeError(
                    f"control API failed to start on {self._host}:{self._port} "
                    "(is the port already in use?)"
                )
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"control API did not bind within {timeout:.0f}s on {self._host}:{self._port}"
                )
            time.sleep(0.02)

    def poll_commands(self) -> list[ControlCommand]:
        commands = []
        while True:
            try:
                commands.append(self._commands.get_nowait())
            except queue.Empty:
                return commands

    def publish_status(self, status: RecordingStatus) -> None:
        with self._cond:
            self._latest = status
            self._cond.notify_all()
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._fanout, status)

    def close(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    # ── Used by the API handlers (run in uvicorn's threadpool / event loop) ──

    def submit(self, cmd: ControlCommand) -> RecordingStatus:
        """Enqueue a command and block until the status acknowledging *it* arrives.

        Each command gets a sequence number echoed back in RecordingStatus.command_seq;
        we wait for a status that has applied at least this command, so the response is
        never a periodic status emitted before the command took effect. stop detaches
        the episode to a background save and finalize is acked BEFORE it
        drains those saves and closes the dataset (status.saving=True), so this
        returns promptly; clients detect the END of saving from the status stream.
        A writer that never acks is a fault — 504, never a stale snapshot.
        """
        with self._cond:
            self._command_seq += 1
            seq = self._command_seq
            self._commands.put(
                # received_ns: stamp at request receipt — the writer node may
                # dequeue later (a finalize drains the background saves inline)
                cmd.model_copy(update={"command_seq": seq, "received_ns": time.time_ns()})
            )
            deadline = time.monotonic() + _ACK_TIMEOUT_S
            extended_for = -1
            while True:
                latest = self._latest
                if latest is not None and latest.command_seq >= seq:
                    return latest
                if latest is not None and latest.closing and latest.command_seq > extended_for:
                    # an earlier finalize is draining saves / closing the dataset
                    # on the writer loop; our command is queued behind it — wait
                    # it out (granted once per observed close, so a writer that
                    # dies mid-close still times out). NOT keyed on `saving`:
                    # that is the normal state for 10–20 s after
                    # every stop and never blocks the loop — a writer that died
                    # then used to cost every command the full 600 s.
                    extended_for = latest.command_seq
                    deadline = max(deadline, time.monotonic() + _SAVE_TIMEOUT_S)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise HTTPException(
                        status_code=504,
                        detail=f"writer did not acknowledge '{cmd.type}' — is the "
                        "writer node alive? Current state: GET /api/v1/status",
                    )
                self._cond.wait(timeout=remaining)

    def latest(self) -> RecordingStatus:
        with self._cond:
            return self._latest or _NOT_RECORDING

    def _fanout(self, status: RecordingStatus) -> None:
        for sub in self._subscribers:
            with contextlib.suppress(asyncio.QueueFull):
                sub.put_nowait(status)  # a slow client drops frames, not the stream

    async def _stream(self, ws: WebSocket) -> None:
        await ws.accept()
        sub: asyncio.Queue[RecordingStatus] = asyncio.Queue(maxsize=16)
        self._subscribers.add(sub)
        try:
            await ws.send_text(self.latest().model_dump_json())
            while True:
                await ws.send_text((await sub.get()).model_dump_json())
        except WebSocketDisconnect:
            pass
        finally:
            self._subscribers.discard(sub)


def build_app(transport: HttpControlTransport) -> FastAPI:
    """Build the control API bound to a transport (separated for testing)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        transport._loop = asyncio.get_running_loop()
        yield

    app = FastAPI(title="g2-recorder control API", version="1.0.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def ui() -> HTMLResponse:
        """The operator web page: live status, start/save/discard, pose, datasets."""
        return HTMLResponse(_UI_HTML.read_text(encoding="utf-8"))

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        """Liveness check."""
        return {"ok": True}

    @app.get("/api/v1/status", response_model=RecordingStatus)
    def status() -> RecordingStatus:
        return transport.latest()

    @app.post("/api/v1/recordings/start", response_model=RecordingStatus)
    def start(req: StartRequest) -> RecordingStatus:
        # An operator must be set before any episode records. The
        # writer-side guard is authoritative; this answers with an explicit 422
        # so clients can prompt the user instead of decoding a refused status.
        # Only once a real writer status has been seen: before the first one
        # arrives, latest() is the boot sentinel (operator="") and this check
        # would 422 a start the writer-side guard (which sees G2_REC__OPERATOR)
        # accepts — flaky automation depending on dora startup order.
        if transport._latest is not None and not (
            req.operator or transport.latest().operator.strip()
        ):
            raise HTTPException(
                status_code=422,
                detail="operator is required before recording — set it via "
                "POST /api/v1/operator or pass 'operator' in this request",
            )
        return transport.submit(ControlCommand(type="start", **req.model_dump()))

    @app.post("/api/v1/recordings/stop", response_model=RecordingStatus)
    def stop(req: StopRequest | None = None) -> RecordingStatus:
        reason = req.reason if req else "completed"
        return transport.submit(ControlCommand(type="stop", stop_reason=reason))

    @app.post("/api/v1/recordings/discard", response_model=RecordingStatus)
    def discard() -> RecordingStatus:
        return transport.submit(ControlCommand(type="discard"))

    @app.post("/api/v1/recordings/set-phase", response_model=RecordingStatus)
    def set_phase(req: SetPhaseRequest) -> RecordingStatus:
        return transport.submit(ControlCommand(type="set_phase", phase=req.phase))

    @app.post("/api/v1/recordings/finalize", response_model=RecordingStatus)
    def finalize() -> RecordingStatus:
        return transport.submit(ControlCommand(type="finalize"))

    @app.post("/api/v1/events", response_model=RecordingStatus)
    def event(req: EventRequest) -> RecordingStatus:
        return transport.submit(
            ControlCommand(type="event", event=req.event, event_source=req.source)
        )

    @app.post("/api/v1/operator", response_model=RecordingStatus)
    def set_operator(req: OperatorRequest) -> RecordingStatus:
        """Pin the operator for upcoming episodes — the 'before recording'
        step; sticky until changed."""
        return transport.submit(ControlCommand(type="set_operator", operator=req.name))

    @app.post("/api/v1/training-pose/capture", response_model=TrainingPose)
    def capture_training_pose(req: CapturePoseRequest) -> TrainingPose:
        """Snapshot the live joint state as the active training pose.

        A capture with no joint state on the bus fails soft in the controller
        (it keeps the node alive), so the 409 cannot be derived from "there is
        no pose" alone: with a pose already active, the unchanged OLD pose came
        back as a 200 and the caller believed it had just captured it. The
        capture is confirmed by its stamp instead.
        """
        requested_at = time.time()
        status = transport.submit(
            ControlCommand(type="capture_pose", pose_id=req.id, pose_note=req.note)
        )
        pose = status.training_pose
        if pose is None or pose.captured_at_unix < requested_at:
            raise HTTPException(
                status_code=409,
                detail="no joint state observed yet — cannot capture a pose "
                "(is the bus reader running?)",
            )
        return pose

    @app.get("/api/v1/training-pose", response_model=TrainingPose | None)
    def get_training_pose() -> TrainingPose | None:
        """The active training pose (None until captured/set/inherited)."""
        return transport.latest().training_pose

    @app.put("/api/v1/training-pose", response_model=RecordingStatus)
    def set_training_pose(pose: TrainingPose) -> RecordingStatus:
        """Set the active pose from outside — e.g. a pose
        prepared elsewhere."""
        return transport.submit(ControlCommand(type="set_pose", training_pose=pose))

    @app.get("/api/v1/datasets", response_model=list[DatasetSummary])
    def list_recorded_datasets() -> list[DatasetSummary]:
        """Datasets on this host, newest first — pick a dataset_id here to
        APPEND to an existing campaign (pass it to /recordings/start)."""
        if transport._storage_root is None:
            raise HTTPException(status_code=503, detail="storage root not configured")
        return list_datasets(transport._storage_root)

    @app.get("/api/v1/training-pose/from-dataset", response_model=TrainingPose)
    def training_pose_from_dataset(dataset_id: str) -> TrainingPose:
        """Read the pose stored in an existing dataset on this host — the
        'resume the campaign with the same pose' path."""
        if transport._storage_root is None:
            raise HTTPException(status_code=503, detail="storage root not configured")
        try:
            # same entry-point validation as every other dataset_id input —
            # an id like '../other' must not read info.json outside storage_root
            check_dataset_id(dataset_id)
        except UnsafeDatasetId as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        root = Path(transport._storage_root) / dataset_id
        if not (root / "meta" / "info.json").exists():
            raise HTTPException(status_code=404, detail=f"no dataset '{dataset_id}'")
        pose = read_training_pose(root)
        if pose is None:
            raise HTTPException(
                status_code=404, detail=f"dataset '{dataset_id}' has no training pose"
            )
        return pose

    @app.websocket("/api/v1/status/stream")
    async def status_stream(ws: WebSocket) -> None:
        await transport._stream(ws)

    return app
