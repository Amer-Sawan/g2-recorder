# g2-recorder — record teleoperation episodes on the AgiBot G2

Records what the robot does while an operator drives it with the **G2's built-in VR
teleop**, and writes a **LeRobot v2.1** dataset ready for GR00T fine-tuning (see the
g2-groot repo).

The recorder only **reads** the robot bus. It never moves the robot.

Per frame, at 30 fps:

| Key | Content |
|---|---|
| `observation.state` | 24 joint positions (rad): waist 5, head 3, left arm 7, left gripper, right arm 7, right gripper |
| `action` | 24 commanded joint targets from the teleop retargeter (same order) |
| `observation.images.head_color` | head camera, 640×400, H.264 |
| `observation.images.hand_left_color` / `hand_right_color` | wrist cameras, 1280×1056, H.264 |
| `observation.joint_effort`, `observation.wrench.*` | joint torques and wrist force/torque (recorded, not used for training) |

Each sensor reader and the dataset writer run as separate processes (a
[dora-rs](https://dora-rs.ai) dataflow), so a slow camera or a blocking SDK call cannot
drop frames elsewhere.

---

## Setup (once, on the robot)

```bash
# as user agi; any folder with ~free space works, /data is recommended
cd /data/workspace && git clone <this repo> g2-recorder && cd g2-recorder
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
source /home/agi/app/env.sh                         # vendor SDK (agibot_gdk)
uv venv --python /usr/bin/python3                   # the robot's Python, which the GDK is built for
uv sync
```

The venv Python must match the GDK's Python module (`agibot_gdk.cpython-3XX-*.so`). On the
robot that is its system Python. Check after sourcing env.sh:
`/usr/bin/python3 -c 'import agibot_gdk, sys; print(sys.version)'` must succeed.
`~/.cache/agibot/app/env.sh` is the GDK installed on a developer PC (hybrid mode), not the robot.

## Recording a campaign

**Terminal 1: start the recorder**

```bash
cd /data/workspace/g2-recorder
source /home/agi/app/env.sh
dataflows/run.sh                 # control API on :8077
```

**Terminal 2: operator console**

```bash
cd /data/workspace/g2-recorder
uv run python scripts/teleop_record.py \
    --task-id pick-cube --task "pick the cube and place it in the box" \
    --operator anna --dataset-id pick-cube-v1
```

| Key | Action |
|---|---|
| `s` | start an episode |
| `space` | stop **and save** the episode |
| `d` | discard the current episode (failed demo) |
| `c` | capture the current pose as the training start pose |
| `o` / `t` | change operator / task |
| `i` | status (frames, dropped frames, …) |
| `f` | finalize the dataset (at the very end) |
| `q` | quit (dataset stays open; restart with the same `--dataset-id` to add more episodes) |

**Return to the start pose automatically (optional).** Start the console with
`--return-to-start`, in a terminal where `source /home/agi/app/env.sh` was run. After every
save (`space`) or discard (`d`) it counts down 3 s (any key cancels) and moves the robot slowly
back to the pose captured with `c`: both arms (0.3 rad/s, `--return-velocity`), then the head
(`--no-return-head` to skip), then the waist only with `--return-waist` (max 0.1 rad/s).
Grippers are not moved. Head/waist moves over 1 rad are refused as a likely bad reading.
Teleop must be hands-off during the move; keep the emergency stop at hand.

After the session:

```bash
dataflows/stop.sh
```

Datasets are written to `/data/g2-recorder/datasets/<dataset-id>/` (change with
`G2_REC__STORAGE_ROOT`).

### Rules for good training data

- **One `--dataset-id` and one task text per campaign.** Reusing the id appends.
- **Same start pose for every episode**: put the robot back (arms, body height, head)
  before pressing `s`. The policy will expect to start from this pose.
- **Discard (`d`) every failed or hesitant demonstration.** What is saved is what the policy learns.
- Vary the object position a little between episodes. Keep lighting and background stable.
- Do not change the camera settings during a campaign.
- 50–100 good episodes per task is a reasonable first target.

### Scriptable control (instead of the console)

```bash
uv run python scripts/recorder_ctl.py start --task-id pick-cube --task "pick the cube" \
    --operator anna --dataset-id pick-cube-v1
uv run python scripts/recorder_ctl.py stop        # save
uv run python scripts/recorder_ctl.py discard
uv run python scripts/recorder_ctl.py --json status
uv run python scripts/recorder_ctl.py finalize
```

Or HTTP: `POST localhost:8077/api/v1/recordings/{start,stop,discard,finalize}`,
`GET localhost:8077/api/v1/status`.

### Copy the dataset to the training workstation

```bash
rsync -a agi@<robot-ip>:/data/g2-recorder/datasets/pick-cube-v1 /data/datasets/
```

Then continue with the g2-groot README (prepare → train → serve → run).

## Settings

All settings are environment variables (`G2_REC__*`), set before `dataflows/run.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `G2_REC__STORAGE_ROOT` | `/data/g2-recorder/datasets` | where datasets go |
| `G2_REC__DATASET_FORMAT` | `v2.1` | keep `v2.1` for GR00T |
| `G2_REC__CAMERA_KEYS` | `head_color,hand_left_color,hand_right_color` | do not change for GR00T |
| `G2_REC__FPS` | `30` | do not change |
| `G2_REC__API_HOST` | `0.0.0.0` | control API on all interfaces (browser: `http://<robot-ip>:8077/docs`); `127.0.0.1` = robot only |
| `G2_REC__VIZ` | off | `1` = live view in Rerun (`uv sync --extra viz` first) |
| `G2_REC__MOCK` | off | `1` = synthetic robot, for trying the workflow on a laptop |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `agibot_gdk` import error | `source /home/agi/app/env.sh` in that terminal |
| `:8077` already in use | `dataflows/stop.sh`, then `fuser -k 8077/tcp` |
| Saving takes long, dropped frames | The vendor image limits user processes to 3 CPU cores. With sudo: `sudo systemctl set-property --runtime user.slice AllowedCPUs=5-7,9-13` |
| Node logs | `uv run dora logs g2-recorder writer` (also `bus_reader`, `cam_reader`, `control`) |
| Check the bus | `uv run python scripts/probe_bus.py` |

Try it without a robot:

```bash
G2_REC__MOCK=1 G2_REC__STORAGE_ROOT=/tmp/datasets dataflows/run.sh
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Includes modified
code from [LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0). The AgiBot
GDK used on the robot is vendor software and not part of this repository.
