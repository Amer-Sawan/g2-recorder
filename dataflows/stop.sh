#!/usr/bin/env bash
# Stop and tear down the g2-recorder dora dataflow.
# `dora` via uv (dora-rs-cli in the venv) — no venv activation needed.
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root, so `uv run` finds the project venv
NAME="${G2_REC__DATAFLOW_NAME:-g2-recorder}"
DORA="uv run --no-sync dora"
$DORA stop --name "$NAME" || true
$DORA destroy || true
