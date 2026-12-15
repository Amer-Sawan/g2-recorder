# Dataflows

The recorder runs as a [dora-rs](https://dora-rs.ai) dataflow: every node is its own
OS process, so a blocking SDK call or a slow camera in one node cannot stall the others.

## Graph (`record.yml`)

```
bus_reader ──state, action, wrench──┐
cam_reader ──head_color,           ─┼──► writer ──status──► control ──► HTTP REST + WS API (:8077)
            hand_left/right_color  ─┘      ▲                   │
                                           └──── control ───────┘
```

- `bus_reader` subscribes to the robot's DDS bus (joint state, grippers, teleop target, wrist wrench).
- `cam_reader` reads the three colour cameras through the vendor SDK.
- `writer` samples everything at 30 Hz and writes the LeRobot dataset (`recorder/control.py`
  owns the episode lifecycle).
- `control` serves the control API: commands in, live status out.

`record_viz.yml` adds a `viz` node that mirrors the bus into Rerun
(`uv sync --extra viz`, then `G2_REC__VIZ=1 dataflows/run.sh`).

## Run

```bash
source /home/agi/app/env.sh        # on the robot: exposes agibot_gdk
dataflows/run.sh                   # start
dataflows/stop.sh                  # stop

G2_REC__MOCK=1 dataflows/run.sh    # no robot: synthetic bus + cameras
```

Each node is launched as `uv run python -m nodes.<name>`, so the project venv is
active in every node; `agibot_gdk` comes from `env.sh`.

## Control API

```bash
curl -X POST localhost:8077/api/v1/operator -H 'content-type: application/json' -d '{"name":"anna"}'
curl -X POST localhost:8077/api/v1/recordings/start -H 'content-type: application/json' \
     -d '{"task_id":"pick-cube","task_description":"pick the cube","dataset_id":"pick-cube-v1"}'
curl -X POST localhost:8077/api/v1/recordings/stop -H 'content-type: application/json' -d '{}'
curl -X POST localhost:8077/api/v1/recordings/discard
curl -X POST localhost:8077/api/v1/recordings/finalize
curl      localhost:8077/api/v1/status
curl      localhost:8077/api/v1/datasets
```

Live status is streamed on `ws://localhost:8077/api/v1/status/stream`.
`scripts/recorder_ctl.py` and `scripts/teleop_record.py` are clients of this API.
FIFO fallback: `G2_REC__CONTROL_TRANSPORT=fifo dataflows/run.sh`, then
`uv run python scripts/recorder_ctl.py --transport fifo stop`.

## Settings (`G2_REC__*`, see `recorder/models.py`)

- `G2_REC__MOCK=1` — mock readers (no robot).
- `G2_REC__STORAGE_ROOT` — default `/data/g2-recorder/datasets`, created if missing.
- `G2_REC__DATASET_FORMAT` — `v2.1` (default, what GR00T reads) or `v3.0`.
- `G2_REC__CAMERA_KEYS` — default `head_color,hand_left_color,hand_right_color`. A key must
  also be declared in `record.yml`, or it is never delivered.
- `G2_REC__FPS` (30), `G2_REC__MAX_SENSOR_SKEW_MS` (250).
- `G2_REC__OPERATOR` — default operator name.
- `G2_REC__CONTROL_TRANSPORT` (`http`|`fifo`), `G2_REC__API_HOST` (default `0.0.0.0`, all interfaces;
  `127.0.0.1` = robot only), `G2_REC__API_PORT` (8077). Interactive API page: `http://<robot-ip>:8077/docs`.
- `G2_REC__VIZ=1`, `G2_REC__RERUN_ADDR` — Rerun live view.
- `G2_REC__DATAFLOW_NAME` — dora dataflow name (default `g2-recorder`).
