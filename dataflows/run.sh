#!/usr/bin/env bash
# Launch the g2-recorder dora dataflow.
#
# Setup once:     uv sync                       # deps + the recorder/nodes package
#   On the robot: source ~/.cache/agibot/app/env.sh   # exposes agibot_gdk; then `uv sync`
#
# Run:            dataflows/run.sh
#   Hardware-free dev:    G2_REC__MOCK=1 dataflows/run.sh
#   With the Rerun tap:   G2_REC__VIZ=1  dataflows/run.sh   (needs `uv sync --extra viz`)
#
# The dataflow runs each node via `uv run` (record.yml), so the project venv is
# active in every node — no PYTHONPATH wrangling. agibot_gdk still comes from
# env.sh on the robot (it's the vendor SDK, not a pip dep); uv run preserves it.
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root
NAME="${G2_REC__DATAFLOW_NAME:-g2-recorder}"
PORT="${G2_REC__API_PORT:-8077}"

# The `dora` CLI lives in the project venv (dora-rs-cli). Invoke it via uv so no
# `source .venv/bin/activate` is needed — only `source env.sh` (the vendor SDK's
# native libs) is required. --no-sync: don't re-resolve here (would strip the
# optional `viz` extra synced below), just run the already-installed CLI.
DORA="uv run --no-sync dora"

# Pick the dataflow: explicit DATAFLOW_FILE wins; else VIZ=1 selects the Rerun
# variant; else the plain recorder.
_viz="${G2_REC__VIZ:-}"
if [ -n "${G2_REC__DATAFLOW_FILE:-}" ]; then
  FILE="$G2_REC__DATAFLOW_FILE"
elif [ -n "$_viz" ] && [ "$_viz" != "0" ] && [ "$_viz" != "false" ]; then
  FILE="dataflows/record_viz.yml"
else
  FILE="dataflows/record.yml"
fi

# The viz node needs the optional `viz` extra (rerun-sdk); any plain `uv run`/
# `uv sync` strips it, and the nodes run with --no-sync so they won't reinstall it.
# Ensure it's present for the Rerun variant.
if [ "$FILE" = "dataflows/record_viz.yml" ]; then
  uv sync --extra viz
fi

# Restart the daemon so G2_REC__* env (MOCK/WEBCAM/VIZ/...) set on this command
# line actually reaches the node processes — a stale daemon spawns nodes with its
# own (old) environment, which silently breaks mock/webcam selection.
$DORA destroy >/dev/null 2>&1 || true
$DORA up
$DORA start "$FILE" --name "$NAME" --detach

cat <<EOF

dataflow '$NAME' started ($FILE). Control plane: HTTP API on :$PORT.
Drive it:
  curl -X POST localhost:$PORT/api/v1/recordings/start \\
       -H 'content-type: application/json' \\
       -d '{"task_id":"t1","task_description":"pick the brick"}'
  uv run python scripts/recorder_ctl.py stop          # saves the episode
  uv run python scripts/recorder_ctl.py finalize       # closes the dataset
Live status: websocket ws://localhost:$PORT/api/v1/status/stream  (or GET /api/v1/status)
Logs:  uv run dora logs $NAME writer
Stop:  dataflows/stop.sh
EOF
