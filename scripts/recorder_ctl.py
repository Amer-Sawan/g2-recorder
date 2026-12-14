#!/usr/bin/env python3
"""CLI to drive a running g2-recorder dataflow.

By default it speaks the recorder's HTTP control API and prints the returned
RecordingStatus. Pass
`--transport fifo` to write a JSON command line to the control FIFO instead (the
local/dev fallback). Scriptable: proper exit codes and a --json output mode.

    uv run python scripts/recorder_ctl.py start --task-id t1 --task "pick the brick" \
        --operator anna
    uv run python scripts/recorder_ctl.py stop
    uv run python scripts/recorder_ctl.py status
    uv run python scripts/recorder_ctl.py set-operator anna
    uv run python scripts/recorder_ctl.py capture-pose --id box_pick_home
    uv run python scripts/recorder_ctl.py get-pose
    uv run python scripts/recorder_ctl.py set-pose --file pose.json      # '-' = stdin
    uv run python scripts/recorder_ctl.py pose-from-dataset --dataset-id camp --adopt
    uv run python scripts/recorder_ctl.py finalize
    uv run python scripts/recorder_ctl.py --transport fifo stop   # local fallback
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

import httpx

from recorder.control import ControlCommand
from recorder.models import TrainingPose

DEFAULT_FIFO = "/tmp/g2-recorder.ctl"
DEFAULT_BASE_URL = "http://localhost:8077"


def _read_pose(args: argparse.Namespace) -> dict:
    """Load a TrainingPose JSON from --file ('-' = stdin) and validate it locally,
    so a malformed pose fails here with a message instead of a server 422."""
    raw = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()
    return TrainingPose.model_validate_json(raw).model_dump()


# command -> (HTTP method, path, body-builder from args)
_ROUTES = {
    "start": lambda a: (
        "POST",
        "/api/v1/recordings/start",
        {
            "task_id": a.task_id,
            "task_description": a.task,
            "phase": a.phase,
            "dataset_id": a.dataset_id,
            "operator": a.operator,
            "training_pose_policy": a.pose_policy,
        },
    ),
    "stop": lambda a: ("POST", "/api/v1/recordings/stop", {"reason": a.reason}),
    "discard": lambda a: ("POST", "/api/v1/recordings/discard", None),
    "set-phase": lambda a: ("POST", "/api/v1/recordings/set-phase", {"phase": a.phase}),
    "finalize": lambda a: ("POST", "/api/v1/recordings/finalize", None),
    "status": lambda a: ("GET", "/api/v1/status", None),
    "set-operator": lambda a: ("POST", "/api/v1/operator", {"name": a.name}),
    "capture-pose": lambda a: (
        "POST",
        "/api/v1/training-pose/capture",
        {"id": a.id, "note": a.note},
    ),
    "get-pose": lambda a: ("GET", "/api/v1/training-pose", None),
    "set-pose": lambda a: ("PUT", "/api/v1/training-pose", _read_pose(a)),
    "pose-from-dataset": lambda a: (
        "GET",
        f"/api/v1/training-pose/from-dataset?dataset_id={quote(a.dataset_id)}",
        None,
    ),
}

# Endpoints beyond the writer's command set: impossible over the write-only FIFO.
_HTTP_ONLY = (
    "status",
    "get-pose",
    "pose-from-dataset",
)


def _fail(message: str, as_json: bool) -> int:
    print(json.dumps({"ok": False, "error": message}) if as_json else message, file=sys.stderr)
    return 2


def build_command(args: argparse.Namespace) -> ControlCommand:
    pose = getattr(args, "file", None) and TrainingPose.model_validate(_read_pose(args))
    return ControlCommand(
        type=args.command.replace("-", "_"),  # type: ignore[arg-type]
        task_id=getattr(args, "task_id", None),
        task_description=getattr(args, "task", None),
        phase=getattr(args, "phase", None),
        stop_reason=getattr(args, "reason", "completed"),
        dataset_id=getattr(args, "dataset_id", None),
        operator=getattr(args, "operator", None) or getattr(args, "name", None),
        pose_id=getattr(args, "id", None),
        pose_note=getattr(args, "note", None),
        training_pose=pose or None,
        training_pose_policy=getattr(args, "pose_policy", None),
    )


COMMAND_TIMEOUT_S = 620.0  # outlast a server-side save wait


def run_http(args: argparse.Namespace) -> int:
    method, path, body = _ROUTES[args.command](args)
    # A command sent while an episode is encoding waits in the writer's queue and
    # the recorder holds the request until it is acked (up to 600 s)
    # rather than answering stale — a scriptable CLI must not fail on that.
    timeout = COMMAND_TIMEOUT_S if method == "POST" else 10.0
    try:
        resp = httpx.request(method, args.base_url + path, json=body, timeout=timeout)
        resp.raise_for_status()
        result = resp.json() if resp.content else {}  # a 204 has no body
        if args.command == "pose-from-dataset" and args.adopt:
            # make the fetched pose the recorder's active one (PUT), so the next
            # start records the resumed campaign under the same pose
            resp = httpx.put(args.base_url + "/api/v1/training-pose", json=result, timeout=10.0)
            resp.raise_for_status()
            result = resp.json()
    except httpx.HTTPStatusError as error:
        detail = error.response.text[:300]
        return _fail(f"control API error: {error} — {detail}", args.json)
    except httpx.HTTPError as error:
        hint = f"is the dataflow running on {args.base_url}?"
        return _fail(f"control API error: {error} ({hint})", args.json)
    print(json.dumps({"ok": True, "status": result}) if args.json else json.dumps(result, indent=2))
    return 0


def run_fifo(args: argparse.Namespace) -> int:
    if args.command in _HTTP_ONLY:
        print(f"{args.command} is not available over the FIFO transport", file=sys.stderr)
        return 2
    cmd = build_command(args)
    try:
        with open(args.fifo, "w") as fifo:
            fifo.write(cmd.model_dump_json() + "\n")
    except FileNotFoundError:
        return _fail(f"control FIFO not found: {args.fifo} (is the dataflow running?)", args.json)
    print(json.dumps({"ok": True, "sent": cmd.model_dump()}) if args.json else f"sent {cmd.type}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Control a running g2-recorder dataflow.")
    parser.add_argument("--transport", choices=("http", "fifo"), default="http")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="control API base URL (http)")
    parser.add_argument("--fifo", default=DEFAULT_FIFO, help="control FIFO path (fifo)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    subparsers = parser.add_subparsers(dest="command", required=True)

    start = subparsers.add_parser("start", help="begin recording an episode")
    start.add_argument("--task-id", required=True)
    start.add_argument("--task", required=True, help="task / language instruction")
    start.add_argument("--phase", default=None)
    start.add_argument("--dataset-id", default=None)
    start.add_argument(
        "--operator",
        default=None,
        help="operator pinned to the episodes; omit to keep the current one",
    )
    start.add_argument(
        "--pose-policy",
        choices=("keep", "override"),
        default=None,
        help="resolve a training-pose conflict when resuming a dataset",
    )

    stop = subparsers.add_parser("stop", help="save the current episode")
    stop.add_argument("--reason", default="completed")

    subparsers.add_parser("discard", help="drop the current episode")

    set_phase = subparsers.add_parser("set-phase", help="annotate the current phase")
    set_phase.add_argument("--phase", required=True)

    subparsers.add_parser("finalize", help="close the dataset")
    subparsers.add_parser("status", help="print the current recorder status (http only)")

    set_operator = subparsers.add_parser(
        "set-operator", help="pin the operator to upcoming episodes (sticky)"
    )
    set_operator.add_argument("name", help="operator name (prefer initials/employee id)")

    capture_pose = subparsers.add_parser(
        "capture-pose", help="snapshot the live joint state as the training pose"
    )
    capture_pose.add_argument("--id", required=True, help="pose id, e.g. box_pick_home")
    capture_pose.add_argument("--note", default="", help="free-text note")

    subparsers.add_parser("get-pose", help="print the active training pose (http only)")

    set_pose = subparsers.add_parser(
        "set-pose", help="set the active pose from a TrainingPose JSON file"
    )
    set_pose.add_argument("--file", required=True, help="path to the pose JSON ('-' = stdin)")

    pose_from_dataset = subparsers.add_parser(
        "pose-from-dataset",
        help="read the pose stored in an existing dataset on the recorder host (http only)",
    )
    pose_from_dataset.add_argument("--dataset-id", required=True)
    pose_from_dataset.add_argument(
        "--adopt", action="store_true", help="also make it the recorder's active pose (PUT it back)"
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_fifo(args) if args.transport == "fifo" else run_http(args)


if __name__ == "__main__":
    raise SystemExit(main())
