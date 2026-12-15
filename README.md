# g2-recorder — record teleoperation episodes on the AgiBot G2

Records what the robot does while an operator drives it with the **G2's built-in VR
teleop**, and writes a **LeRobot v2.1** dataset ready for GR00T fine-tuning (see the
g2-groot repo).

The recorder only **reads** the robot bus. The one exception is the operator console's
optional `--return-to-start`, which moves the robot back to the start pose between episodes.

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

Three terminals, each an SSH session on the robot (`ssh agi@<robot-ip>`):

| Terminal | Runs | `source env.sh`? |
|---|---|---|
| 1 | starts/stops the recorder (it then runs in the background; control API on `:8077`) | yes |
| 2 | the operator console (keys `s`, `space`, `d`, …) | yes with `--return-to-start` (it moves the arms), otherwise optional |
| 3 | checks: status, logs, files | **no**: env.sh breaks the system `curl`/`git`; if already sourced, prefix them with `env -u LD_LIBRARY_PATH` |

### Before the first session (once)

Terminal 3:

```bash
# dataset folder, owned by agi (otherwise every episode stops at once: Permission denied)
sudo mkdir -p /data/g2-recorder/datasets && sudo chown -R agi:agi /data/g2-recorder
ls -ld /data/g2-recorder/datasets          # owner: agi

```

Check that the VR glasses drive both arms before recording.

### 1. Terminal 1: start the recorder

```bash
cd /data/workspace/g2-recorder
dataflows/stop.sh                          # clean up a previous run (harmless if none)
source /home/agi/app/env.sh
dataflows/run.sh
```

After ~10 s, check it in terminal 3:

```bash
ss -ltn | grep 8077                        # 0.0.0.0:8077
curl -s localhost:8077/api/v1/status       # "last_error":"" ; while teleop moves, action_age_ms ≈ 10–50
```

Or open the recorder page in a browser: `http://<robot-ip>:8077/` from any computer on the
same network, or `http://localhost:8077/` on the robot or through an SSH tunnel
(`ssh -L 8077:localhost:8077 agi@<robot-ip>`). See [Web page](#web-page-instead-of-the-console).

### 2. Terminal 2: start the operator console

```bash
cd /data/workspace/g2-recorder
source /home/agi/app/env.sh
uv run python scripts/teleop_record.py \
    --task-id pick-cube --task "pick the cube and place it in the box" \
    --operator anna --dataset-id pick-cube-v1 \
    --return-to-start
```

It prints `connected to http://localhost:8077` and the key list. Leave out
`--return-to-start` if you bring the robot back with teleop yourself.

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

### Web page (instead of the console)

`http://localhost:8077/` (or `http://<robot-ip>:8077/`) is served by the recorder itself and
does the same as the console: live state and timer, **Start / Save / Discard** (keys `s`,
`space`, `d`), capture the start pose (`c`), finalize (`f`), the task/operator/dataset
fields (remembered by the browser), the live health (teleop signal, distance to the start
pose, frames, dropped frames), the datasets on the robot (click one to continue it) and a
log. A *training pose conflict* is shown with a button to continue with the dataset's pose.

The automatic **return to the start pose is only in the console** (`--return-to-start`):
it moves the robot, the recorder and its page never do. Use either the page or the console
for one session; the API docs stay at `/docs`.

### 3. Capture the start pose (once per dataset)

Drive the robot into the start pose with teleop, press **`c`** in terminal 2, type a pose
id (e.g. `start`), press Enter at the note. Expect `✔ pose 'start' captured (24 DOF)`.

Capture it **once, before the first episode** of a dataset. The dataset stores this pose;
capturing a different pose later makes `s` fail with *training pose conflict*. A new start
pose means a new `--dataset-id`.

### 4. Record episodes (repeat)

1. Reset the scene: object in place (vary its position a little), robot in the start pose.
2. Press **`s`**. The console shows `● RECORDING`.
3. Do the task with teleop.
4. Press **`space`** if the demonstration was good, **`d`** if it failed or hesitated.
5. With `--return-to-start`: **hands off the teleop controllers.** After a 3 s countdown
   (any key cancels) the robot moves back to the start pose; wait for
   `✔ back at the start pose`.

**Return to the start pose, details.** After every save or discard the console moves, one
after the other: both arms (0.3 rad/s, `--return-velocity`), the head (`--no-return-head`
to skip), and the waist only with `--return-waist` (max 0.1 rad/s). Grippers are not moved.
Groups already within 0.01 rad get no command; head/waist moves over 1 rad are refused as a
likely bad reading. Keep the emergency stop at hand; for the first try use
`--return-velocity 0.2` and small movements.

Check progress at any time in terminal 3 (or with `i` in the console):

```bash
curl -s localhost:8077/api/v1/status
# recording, episode_index, frame_count, dropped_frames (≈ 0), saving, last_error ("")
```

### 5. End of the session

1. Terminal 2: **`f`** then `y` to finalize the dataset (only when the dataset is complete;
   to add more episodes another day, just `q` and restart with the same `--dataset-id`).
2. Terminal 2: **`q`**.
3. Terminal 1: `dataflows/stop.sh` (the recorder runs in the background, so closing the
   terminal does not stop it).

Check the files (terminal 3):

```bash
cd /data/g2-recorder/datasets/pick-cube-v1
wc -l meta/episodes.jsonl        # number of saved episodes
ls data/chunk-000/ videos/chunk-000/
```

Datasets are written to `/data/g2-recorder/datasets/<dataset-id>/` (change with
`G2_REC__STORAGE_ROOT`).

### Rules for good training data

- **One `--dataset-id` and one task text per campaign.** Reusing the id appends.
- **Same start pose for every episode**: capture it once with `c`; the robot goes back to it
  after each episode (`--return-to-start`) or you put it back with teleop before `s`. Keep
  the head and body height fixed. The policy will expect to start from this pose.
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
| `curl`/`git`: *symbol lookup error* | env.sh was sourced in that terminal: `env -u LD_LIBRARY_PATH curl …` |
| `s` → `RECORDING`, then at once *episode ended elsewhere* | read `last_error` in `curl -s localhost:8077/api/v1/status` |
| `last_error`: *Permission denied: '/data/g2-recorder'* | `sudo mkdir -p /data/g2-recorder/datasets && sudo chown -R agi:agi /data/g2-recorder` |
| `last_error`: *training pose conflict* | a different pose was captured after the dataset started: use a new `--dataset-id` |
| `! return to start failed: …` | bring the robot back with teleop; check teleop was hands-off, see the message |
| Browser cannot open `:8077/` | recorder not running, or `G2_REC__API_HOST=127.0.0.1`: use the SSH tunnel |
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
