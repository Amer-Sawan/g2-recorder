#!/usr/bin/env python3
"""Interactive keyboard-driven CLI to record teleop episodes with g2-recorder.

Drives a *running* recorder dataflow over its HTTP control API. Start the
dataflow first:

    dataflows/run.sh                 # on the robot (source /home/agi/app/env.sh first)
    G2_REC__MOCK=1 dataflows/run.sh   # hardware-free dev

then run this and drive recording from the keyboard while you teleop the G2:

    uv run python scripts/teleop_record.py --task-id pick_box \
        --task "pick the box and place it on the shelf" --dataset-id teleop_session

Designed to be read from across the room: each state paints a big coloured banner.

    ● RECORDING   (purple)  — an episode is being captured; teleop now
    💾 SAVING…    (orange)  — the episode encodes in the background;
                              [s] starts the next take meanwhile, take-bound keys
                              ([d]/[p]) answer with their onWrongState message
    ✔ READY       (green)   — the save finished; press [s] for the next episode

The CLI derives its state from the live status feed: `recording` first, then
`saving` (the save's end is the `saving` flag flipping back to false, not
`recording`).

Typical loop: [s] start → teleop → [space] save → wait for green → repeat, then
[f] (or [q]) to finalize the whole dataset. Keep the same --dataset-id for the
whole campaign so episodes share one dataset (one stable embodiment fingerprint).

Keys:
    s        start a new episode (records until you save/discard)
    space    stop & SAVE the current episode (then blocks until encoding is done)
    d        discard the current episode (drop it, no save)
    p        set/annotate the current phase (prompts for text)
    f        finalize — close the whole dataset (do this once at the end)
    i        print a full status snapshot
    t        change task id / description for the next episode (when idle)
    o        change the operator name pinned to episodes (when idle)
    c        capture the current joint state as the training pose (when idle)
    h or ?   show this help
    q        finalize the dataset (if open) and quit

The keys, colours and messages here are defined once in recorder/ux.py.

--return-to-start: after every save ([space]) or discard ([d]) the console moves the
robot slowly back to the captured start pose ([c]), after a 3 s countdown that any key
cancels: both arms, then the head (--no-return-head to skip), then the waist (only with
--return-waist). Grippers are not moved. Teleop must be hands-off during the move.
Needs `source /home/agi/app/env.sh` in this terminal (it talks to the GDK).

The operator name is asked for once at startup (or pass --operator) and
is stamped into every saved episode's metadata, so the campaign stays attributable
when operators change shifts.
"""

from __future__ import annotations

import argparse
import contextlib
import select
import sys
import termios
import time
import tty

import httpx

from recorder.ux import (
    DIM,
    GREEN,
    KEYS,
    MESSAGES,
    ORANGE,
    PROMPTS,
    PURPLE,
    RED,
    RESET,
    key_for,
)

DEFAULT_BASE_URL = "http://localhost:8077"
# Keys the shared UX contract allows while an episode encodes in the background
# (everything but the keys acting on a RECORDING episode). Derived,
# never hand-listed — that is how TUI and contract drift apart.
SAVING_KEYS = frozenset(spec.key for spec in KEYS if "saving" in spec.allowed_in)
START_STATES = frozenset(key_for("start").allowed_in)
IDLE_LIKE = frozenset(key_for("set_task").allowed_in)  # idle + background save
STATUS_REFRESH_S = 0.25  # how often to repaint the live status line / poll status
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"  # animated liveness while SAVING (no real encode-% from server)

# Colours/icons/messages come from recorder/ux.py. Do not define ANSI literals here.

# Local UI state machine, reconciled with the server's `recording`/`saving`
# flags every poll (next_ui_state). SAVING = no episode recording, at least one
# encoding in the background — the next one may start meanwhile.
IDLE = "idle"
RECORDING = "recording"
SAVING = "saving"


class RecorderError(RuntimeError):
    """The control API was unreachable or returned an error."""


# A command sent while an episode is encoding waits in the writer's queue: the
# server holds the request until the encode acks (the server grants up to
# _SAVE_TIMEOUT_S = 600 s) rather than answering stale. A 10 s client timeout
# therefore ReadTimeouts on a `finalize` sent right after a `stop` — the dataset
# finalizes anyway (the command was already queued) but the TUI reports an error
# and stays in RECORDING. Commands wait the server out; reads keep the short one.
COMMAND_TIMEOUT_S = 620.0


class Recorder:
    """Thin synchronous wrapper over the recorder control API."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self.base_url = base_url

    def _request(
        self, method: str, path: str, body: dict | None = None, *, timeout: float | None = None
    ) -> dict:
        try:
            kwargs = {"timeout": timeout} if timeout is not None else {}
            resp = self._client.request(method, path, json=body, **kwargs)
            resp.raise_for_status()
        except httpx.HTTPError as error:
            raise RecorderError(f"{error} (is the dataflow running on {self.base_url}?)") from error
        return resp.json()

    def healthz(self) -> bool:
        try:
            resp = self._client.get("/healthz")
        except httpx.HTTPError:
            return False
        return resp.status_code == 200 and resp.json().get("ok") is True

    def status(self) -> dict:
        return self._request("GET", "/api/v1/status")

    def start(
        self,
        task_id: str,
        task: str,
        dataset_id: str | None,
        phase: str | None,
        operator: str | None = None,
    ) -> dict:
        return self._request(
            "POST",
            "/api/v1/recordings/start",
            {
                "task_id": task_id,
                "task_description": task,
                "phase": phase,
                "dataset_id": dataset_id,
                "operator": operator,
            },
            timeout=COMMAND_TIMEOUT_S,
        )

    def set_operator(self, name: str) -> dict:
        return self._request("POST", "/api/v1/operator", {"name": name})

    def capture_pose(self, pose_id: str, note: str = "") -> dict:
        return self._request("POST", "/api/v1/training-pose/capture", {"id": pose_id, "note": note})

    def stop(self, reason: str = "completed") -> dict:
        return self._request(
            "POST", "/api/v1/recordings/stop", {"reason": reason}, timeout=COMMAND_TIMEOUT_S
        )

    def discard(self) -> dict:
        return self._request("POST", "/api/v1/recordings/discard", None, timeout=COMMAND_TIMEOUT_S)

    def set_phase(self, phase: str) -> dict:
        return self._request(
            "POST", "/api/v1/recordings/set-phase", {"phase": phase}, timeout=COMMAND_TIMEOUT_S
        )

    def finalize(self) -> dict:
        return self._request("POST", "/api/v1/recordings/finalize", None, timeout=COMMAND_TIMEOUT_S)

    def close(self) -> None:
        self._client.close()


def _banner(text: str) -> None:
    """Print a one-shot, full-width coloured message above the live status line."""
    print(f"\r\033[K{text}{RESET}")


def next_ui_state(state: str, status: dict) -> str:
    """Reconcile the local UI state with the recorder's status — both ways.

    The poll used to sync IDLE→RECORDING (an episode started from another
    panel) and SAVING→IDLE (the encode finished), but never RECORDING→IDLE: an
    episode stopped, discarded or finalized from anywhere else left the TUI
    stuck in RECORDING, refusing [s], [u] and [c] until it was restarted.

    `recording` outranks `saving`: the encode runs in the
    background and the next episode may already be recording while the
    previous one saves — the keys must follow the episode, not the encoder.
    SAVING is what is left when nothing records but saves are pending.
    """
    if bool(status.get("recording")):
        return RECORDING
    if bool(status.get("saving")):
        return SAVING
    return IDLE


def _fmt_status_line(status: dict, state: str, *, elapsed: float = 0.0, spin: int = 0) -> str:
    """The live, repainting bottom line — colour tells the operator the state."""
    if state == SAVING:
        # The server reports no encode-%; show a spinner + ticking elapsed time +
        # the pending count, so a long save reads as "working", not "hung".
        line = MESSAGES["saving_live"].format(
            spinner=SPINNER[spin % len(SPINNER)],
            elapsed=elapsed,
            pending=status.get("saves_pending") or 1,
        )
        return f"\r\033[K{ORANGE}{line}{RESET}   "
    if state == RECORDING or status.get("recording"):
        if not status.get("frame_count") and status.get("stall_reason"):
            # recording but nothing lands on disk — a dead camera looks exactly
            # like a healthy take without this line (2026-08-18: 7 empty episodes)
            line = MESSAGES["recording_stalled_live"].format(
                episode=status.get("episode_index", "?"),
                reason=status["stall_reason"],
                warmup=status.get("warmup_dropped", 0),
            )
            return f"\r\033[K{RED}{line}{RESET}   "
        line = MESSAGES["recording_live"].format(
            episode=status.get("episode_index", "?"),
            frames=status.get("frame_count", 0),
            seconds=status.get("recording_seconds", 0.0),
            dropped=status.get("dropped_frames", 0),
        )
        return f"\r\033[K{PURPLE}{line}{RESET}   "
    ds = status.get("dataset_id") or "—"
    op = status.get("operator") or "—"
    pose = status.get("training_pose") or {}
    pose_txt = f"pose {pose.get('id')} ✔" if pose else "pose —"
    return (
        f"\r\033[K{DIM}○ idle  dataset {ds}  op {op}  {pose_txt}  "
        f"[s] start   [f] finalize   [q] quit   [h] help{RESET}   "
    )


def _print_status_snapshot(status: dict) -> None:
    print("\r\033[K", end="")  # clear the live line
    print("status:")
    for key in (
        "recording",
        "dataset_id",
        "task_id",
        "episode_index",
        "frame_count",
        "recording_seconds",
        "dropped_frames",
        "warmup_dropped",
        "stall_reason",
        "seeded_frames",
        "last_error",
        "command_seq",
        "operator",
        "episode_started_at",
        "last_episode_recorded_at",
    ):
        if key in status:
            print(f"  {key:18} {status[key]}")
    pose = status.get("training_pose")
    if pose:
        print(
            f"  {'training_pose':18} {pose.get('id')} "
            f"(captured by {pose.get('captured_by') or '—'})"
        )


class RawKeyboard:
    """Put the terminal in cbreak mode so we read single keypresses (Ctrl-C still works)."""

    def __init__(self) -> None:
        self._fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(self._fd)

    def __enter__(self) -> RawKeyboard:
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, *_exc: object) -> None:
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

    def read_key(self, timeout: float) -> str | None:
        """Return one character if a key is pressed within `timeout` seconds, else None."""
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.read(1) if ready else None

    def drain(self) -> None:
        """Discard any keystrokes buffered during a blocking operation (e.g. a save)."""
        while select.select([sys.stdin], [], [], 0)[0]:
            sys.stdin.read(1)

    def prompt_line(self, message: str) -> str:
        """Temporarily drop back to cooked mode to read a full line of text."""
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
        try:
            print("\r\033[K", end="")
            return input(message).strip()
        finally:
            tty.setcbreak(self._fd)


HELP = f"""
  {PURPLE}s{RESET}      start a new episode
  {ORANGE}space{RESET}  stop & SAVE the current episode (keys lock until it's done)
  d      discard the current episode (no save)
  p      set/annotate the current phase
  {GREEN}f{RESET}      finalize the whole dataset (once, at the end)
  i      full status snapshot
  t      change task id / description
  o      change the operator name (pinned to saved episodes)
  c      capture the current joint state as the training pose
  h ?    this help
  {GREEN}q{RESET}      finalize the dataset (if open) and quit
"""


def _save_or_discard_prompt(rec: Recorder, kbd: RawKeyboard, then: str) -> bool:
    """An episode is still recording. Ask the operator to save or discard it.

    Returns True if it's now safe to proceed with `then` (e.g. finalize/quit),
    False if the operator cancelled.
    """
    ans = kbd.prompt_line(MESSAGES["still_recording_prompt"].format(then=then))
    if ans.lower() in ("s", "save"):
        rec.stop()  # blocks while the encode runs; fine here, we're tearing down
        _banner(f"{GREEN}✔ episode saved")
        return True
    if ans.lower() in ("d", "discard"):
        rec.discard()
        _banner(f"{RED}✗ episode discarded")
        return True
    _banner(f"{DIM}{then} cancelled")
    return False


def _return_to_start(
    rec: Recorder, kbd: RawKeyboard, homer, delay_s: float, head: bool, waist: bool
) -> None:
    """Countdown (any key cancels), then move the robot to the captured start pose."""
    from recorder.homing import pose_groups

    pose = rec.status().get("training_pose")
    if not pose:
        _banner(f"{RED}! no start pose captured — press [c] in the start pose first")
        return
    try:
        groups = pose_groups(pose, head=head, waist=waist)
    except ValueError as error:
        _banner(f"{RED}! cannot return to start: {error}")
        return
    kbd.drain()
    deadline = time.monotonic() + delay_s
    while (left := deadline - time.monotonic()) > 0:
        print(
            f"\r\033[K{ORANGE}↩ returning to start pose '{pose.get('id')}' in "
            f"{left:3.1f} s — TELEOP HANDS OFF.  Any key cancels.{RESET}",
            end="",
            flush=True,
        )
        if kbd.read_key(timeout=min(0.1, left)) is not None:
            kbd.drain()
            _banner(f"{DIM}return to start cancelled — move the robot back with teleop")
            return
    names = " + ".join(g for g, _ in groups)
    _banner(f"{ORANGE}↩ moving to the start pose ({names}) …")
    try:
        homer.move_groups(groups, lambda msg: _banner(f"{ORANGE}  ↩ {msg}"))
    except Exception as error:  # report any GDK failure, keep the console alive
        _banner(f"{RED}! return to start failed: {error}")
        return
    finally:
        kbd.drain()
    err = rec.status().get("pose_error_rad")
    err_txt = f" (max joint error {err:.3f} rad)" if isinstance(err, (int, float)) else ""
    _banner(f"{GREEN}✔ back at the start pose{err_txt} — reset the object, then [s]")


def run(
    rec: Recorder,
    task_id: str,
    task: str,
    dataset_id: str | None,
    operator: str = "",
    homer=None,
    return_delay_s: float = 3.0,
    return_head: bool = True,
    return_waist: bool = False,
) -> int:
    if not rec.healthz():
        print(f"recorder control API not reachable on {rec.base_url}", file=sys.stderr)
        print("start the dataflow first: dataflows/run.sh", file=sys.stderr)
        return 1

    print(f"connected to {rec.base_url}")
    # Who is recording? Asked before the first [s] — episodes saved
    # under the wrong name are impossible to re-attribute after the fact.
    while not operator.strip():
        operator = input(PROMPTS["operator"]).strip()
    operator = operator.strip()
    try:
        rec.set_operator(operator)
    except RecorderError as error:
        print(f"could not set operator: {error}", file=sys.stderr)
        return 1
    print(
        f"task: {task_id} — {task!r}   dataset: {dataset_id or '(server default)'}   "
        f"operator: {operator}"
    )
    print(HELP)

    last_refresh = 0.0
    state = IDLE  # IDLE / RECORDING / SAVING — drives keys, colours and key gating
    saving_since = 0.0  # monotonic time the current save started (for the elapsed clock)
    last_saved_index = None  # episode_index last seen — a background save advances it
    spin = 0  # spinner frame, advanced every repaint while SAVING
    with RawKeyboard() as kbd:
        while True:
            key = kbd.read_key(timeout=STATUS_REFRESH_S)

            # ── While SAVING (background encode) the keys that act on
            # a recording episode (stop/discard/phase) are swallowed;
            # everything the UX contract allows in "saving" — including [s] for
            # the next episode — works.
            if state == SAVING and key is not None and key not in SAVING_KEYS:
                kbd.drain()
                key = None

            now = time.monotonic()
            if key is None and now - last_refresh < STATUS_REFRESH_S:
                continue

            try:
                if key == "q":
                    if state == RECORDING and not _save_or_discard_prompt(rec, kbd, "quit"):
                        pass  # cancelled — fall through to repaint, stay recording
                    else:
                        # Finalizing is NOT implied by quitting: it closes the
                        # campaign — a single
                        # unconfirmed keypress must not do that. [y] finalizes,
                        # anything else leaves the dataset open for resuming.
                        open_ds = None
                        with contextlib.suppress(RecorderError):
                            open_ds = rec.status().get("dataset_id")
                        if open_ds:
                            confirm = kbd.prompt_line(PROMPTS["confirm_finalize"])
                            if confirm.lower() == "y":
                                rec.finalize()
                                _banner(f"{GREEN}{key_for('quit').on_success}")
                            else:
                                _banner(
                                    f"{DIM}dataset '{open_ds}' left open — quitting "
                                    "without finalize (start with the same dataset "
                                    "id to keep appending)"
                                )
                        return 0
                elif key in ("h", "?"):
                    print("\r\033[K", end="")
                    print(HELP)
                elif key == "s":
                    if state not in START_STATES:
                        _banner(f"{RED}{key_for('start').on_wrong_state}")
                    else:
                        rec.start(task_id, task, dataset_id, phase=None, operator=operator)
                        state = RECORDING
                        _banner(f"{PURPLE}{key_for('start').on_success}")
                elif key == " ":
                    if state != RECORDING:
                        _banner(f"{RED}{key_for('stop_save').on_wrong_state}")
                    else:
                        # Flip to SAVING and paint orange *before* the stop call so
                        # the operator sees it immediately. The encode runs on the
                        # recorder's saver thread; the status poll flips us to READY
                        # when it lands — or to RECORDING if [s] is pressed first.
                        state = SAVING
                        saving_since = time.monotonic()
                        _banner(f"{ORANGE}{key_for('stop_save').on_success}")
                        try:
                            rec.stop()  # returns the saving=true ack immediately
                            if homer is not None:
                                _return_to_start(
                                    rec, kbd, homer, return_delay_s, return_head, return_waist
                                )
                        except RecorderError as error:
                            # the server never got the stop: staying in SAVING
                            # would lock every key on an episode that is still
                            # recording (next_ui_state holds SAVING on purpose)
                            state = RECORDING
                            _banner(
                                f"{RED}! stop failed: {error} — still "
                                "RECORDING, press [space] to retry"
                            )
                elif key == "d":
                    if state != RECORDING:
                        _banner(f"{RED}{key_for('discard').on_wrong_state}")
                    else:
                        rec.discard()
                        state = IDLE
                        _banner(f"{RED}{key_for('discard').on_success}")
                        if homer is not None:
                            _return_to_start(
                                rec, kbd, homer, return_delay_s, return_head, return_waist
                            )
                elif key == "p":
                    if state != RECORDING:
                        _banner(f"{RED}{key_for('set_phase').on_wrong_state}")
                    else:
                        phase = kbd.prompt_line(PROMPTS["phase"])
                        if phase:
                            rec.set_phase(phase)
                            _banner(key_for("set_phase").on_success.format(phase=phase))
                elif key == "f":
                    if state == RECORDING and not _save_or_discard_prompt(rec, kbd, "finalize"):
                        pass  # cancelled — stay recording
                    else:
                        confirm = kbd.prompt_line(PROMPTS["confirm_finalize"])
                        if confirm.lower() == "y":
                            rec.finalize()
                            state = IDLE
                            _banner(f"{GREEN}{key_for('finalize').on_success}")
                elif key == "i":
                    _print_status_snapshot(rec.status())
                elif key == "t":
                    if state not in IDLE_LIKE:
                        _banner(f"{RED}{key_for('set_task').on_wrong_state}")
                    else:
                        new_id = kbd.prompt_line(f"task id [{task_id}]> ") or task_id
                        new_task = kbd.prompt_line(f"task description [{task}]> ") or task
                        task_id, task = new_id, new_task
                        _banner(f"task: {task_id} — {task!r}")
                elif key == "o":
                    if state not in IDLE_LIKE:
                        _banner(f"{RED}{key_for('set_operator').on_wrong_state}")
                    else:
                        new_op = kbd.prompt_line(f"operator [{operator}]> ").strip()
                        if new_op:
                            operator = new_op
                            rec.set_operator(operator)
                            _banner(f"operator: {operator}")
                elif key == "c":
                    if state not in IDLE_LIKE:
                        _banner(f"{RED}{key_for('capture_pose').on_wrong_state}")
                    else:
                        current = rec.status().get("training_pose")
                        if current:
                            replace = kbd.prompt_line(
                                f"replace active pose '{current.get('id')}'? [y/N] "
                            )
                            if replace.lower() != "y":
                                _banner(f"{DIM}capture cancelled")
                                continue
                        pose_id = kbd.prompt_line("pose id [training_pose]> ") or "training_pose"
                        note = kbd.prompt_line("note (optional)> ")
                        pose = rec.capture_pose(pose_id, note)
                        joints = pose.get("joints", [])
                        preview = "  ".join(f"{j:+.3f}" for j in joints[:8])
                        _banner(
                            f"{GREEN}✔ pose '{pose.get('id')}' captured "
                            f"({len(joints)} DOF)  [{preview} …]"
                        )
            except RecorderError as error:
                _banner(f"{RED}! error: {error}")

            # ── Live status poll: the server is the source of truth for the
            # state, in BOTH directions (see next_ui_state).
            try:
                status = rec.status()
                new_state = next_ui_state(state, status)
                saved_index = status.get("episode_index")
                if (
                    last_saved_index is not None
                    and saved_index is not None
                    and saved_index > last_saved_index
                    and not (state == SAVING and new_state == IDLE)
                ):
                    # a background save landed while we record/idle
                    _banner(
                        f"{GREEN}"
                        + MESSAGES["saved_background"].format(
                            episode=saved_index, seconds=status.get("last_save_s") or 0.0
                        )
                    )
                last_saved_index = saved_index
                if new_state != state:
                    if state == SAVING and new_state == IDLE:
                        if status.get("last_error"):
                            # the stop discarded the take (0 frames) — the server
                            # never actually entered SAVING; do not claim a save
                            _banner(
                                f"{RED}"
                                + MESSAGES["stop_nothing_saved"].format(reason=status["last_error"])
                            )
                        else:
                            took = time.monotonic() - saving_since
                            _banner(
                                f"{GREEN}"
                                + MESSAGES["saved_ready"].format(
                                    episode=status.get("episode_index", "?"), seconds=took
                                )
                            )
                    elif state == RECORDING and new_state == IDLE:
                        _banner(f"{DIM}{MESSAGES['external_stop']}")
                    elif new_state == SAVING:
                        saving_since = time.monotonic()
                    state = new_state
                spin += 1
                elapsed = time.monotonic() - saving_since if state == SAVING else 0.0
                print(
                    _fmt_status_line(status, state, elapsed=elapsed, spin=spin), end="", flush=True
                )
            except RecorderError:
                print(f"\r\033[K{RED}{MESSAGES['lost_connection']}{RESET}", end="", flush=True)
            last_refresh = time.monotonic()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive keyboard CLI to record teleop episodes with g2-recorder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="recorder control API URL")
    parser.add_argument("--task-id", default="teleop", help="task id for episodes")
    parser.add_argument("--task", default="teleop episode", help="task / language instruction")
    parser.add_argument(
        "--dataset-id",
        default=None,
        help="dataset id; keep it stable across the whole campaign (one fingerprint)",
    )
    parser.add_argument(
        "--operator",
        default="",
        help="operator name stamped into every episode (prompted at startup if omitted)",
    )
    parser.add_argument(
        "--return-to-start",
        action="store_true",
        help="after every save/discard, move arms + head back to the captured start pose "
        "(3 s countdown, any key cancels; needs `source /home/agi/app/env.sh`)",
    )
    parser.add_argument(
        "--no-return-head",
        dest="return_head",
        action="store_false",
        help="do not move the head back (default: move it)",
    )
    parser.add_argument(
        "--return-waist",
        action="store_true",
        help="also move the waist/lift back (slow, max 0.1 rad/s; default: off)",
    )
    parser.add_argument(
        "--return-velocity", type=float, default=0.3, help="arm speed for the return, rad/s"
    )
    parser.add_argument(
        "--return-delay", type=float, default=3.0, help="countdown before the return, s"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not sys.stdin.isatty():
        print("this CLI needs an interactive terminal (a TTY)", file=sys.stderr)
        return 1
    homer = None
    if args.return_to_start:
        from recorder.homing import make_homer

        print("connecting to the robot arms (return to start pose enabled) …")
        try:
            homer = make_homer(args.return_velocity)
        except (RuntimeError, ValueError) as error:
            print(f"cannot enable --return-to-start: {error}", file=sys.stderr)
            return 1
    rec = Recorder(args.base_url)
    try:
        return run(
            rec,
            args.task_id,
            args.task,
            args.dataset_id,
            args.operator,
            homer,
            args.return_delay,
            args.return_head,
            args.return_waist,
        )
    except KeyboardInterrupt:
        print("\r\033[Kinterrupted")
        return 130
    finally:
        rec.close()
        if homer is not None:
            homer.close()


if __name__ == "__main__":
    raise SystemExit(main())
