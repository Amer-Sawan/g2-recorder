"""dora node: tap the bus and visualize it live in Rerun.

Subscribes to the same bus_reader (state/action) and cam_reader (camera) outputs as
the writer and logs them to Rerun: encoded frames as images, joints as per-name
scalar series. Depth (head_depth) is colour-mapped for display — that happens here
and nowhere else, so the recorded stream stays metric uint16. Opt-in and
process-isolated — it never touches the writer or control plane, and degrades
gracefully if `rerun-sdk` (the `viz` extra) is not installed.

    uv sync --extra viz
    G2_REC__RERUN_ADDR=rerun+http://HOST:9876/proxy  # connect to a remote viewer
                                                        # (unset -> spawn a local one)
"""

from __future__ import annotations

import os

import numpy as np
from dora import Node

from recorder.arrow_codec import decode_camera, decode_joint
from recorder.config import load_config
from recorder.joints import CANONICAL_JOINTS

_STATE_TIMELINE = "robot_time"


def _init_rerun():
    try:
        import rerun as rr
    except ImportError:
        print("[viz] rerun-sdk not installed; run `uv sync --extra viz`. Node idle.", flush=True)
        return None
    rr.init("g2-recorder")
    addr = os.environ.get("G2_REC__RERUN_ADDR")
    if addr:
        rr.connect_grpc(addr)
        print(f"[viz] connected to Rerun viewer at {addr}", flush=True)
    else:
        rr.spawn()
        print("[viz] spawned local Rerun viewer", flush=True)
    return rr


def _log_joints(rr, prefix: str, sample) -> None:
    rr.set_time(_STATE_TIMELINE, timestamp=sample.ts_ns / 1e9)
    for name, value in zip(CANONICAL_JOINTS, sample.joints, strict=True):
        rr.log(f"{prefix}/{name}", rr.Scalars(value))


def _depth_as_viewable_png(frame) -> bytes | None:
    """Colour-map a metric depth frame so it is legible in Rerun.

    Depth is uint16 millimetres with 0 meaning "no return". A viewer handed that
    PNG directly renders it near-black, which looks like a broken camera rather
    than a working one, so the viz rescales and colormaps it. DISPLAY ONLY — the
    recorder never sees this function, so the dataset stays metric uint16.
    Returns None if the frame cannot be decoded (caller keeps it alive).
    """
    import cv2

    raw = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        return None
    valid = raw[raw > 0]
    if valid.size == 0:
        return None  # nothing returned this tick; an empty frame is honest
    low, high = np.percentile(valid, (2, 98))
    span = max(int(high) - int(low), 1)
    scaled = np.clip((raw.astype(np.float32) - low) * (255.0 / span), 0, 255)
    scaled[raw == 0] = 0  # keep no-return black, distinct from a near reading
    coloured = cv2.applyColorMap(scaled.astype(np.uint8), cv2.COLORMAP_TURBO)
    ok, buf = cv2.imencode(".png", coloured)
    return buf.tobytes() if ok else None


def main() -> None:
    rr = _init_rerun()
    cfg = load_config()
    camera_keys = cfg.camera_keys
    node = Node()

    for event in node:
        if event["type"] != "INPUT":
            continue
        if rr is None:
            continue  # stay alive so the dataflow isn't torn down, but do nothing
        input_id = event["id"]
        if input_id in ("state", "action"):
            _log_joints(rr, input_id, decode_joint(event["value"]))
        elif input_id in camera_keys:
            frame = decode_camera(event["value"], key=input_id)
            rr.set_time(_STATE_TIMELINE, timestamp=frame.ts_ns / 1e9)
            # Never let a bad frame tear the node down — this is a debugging tap.
            if frame.encoding == "jpeg":
                media_type, contents = "image/jpeg", frame.data
            else:
                media_type = "image/png"
                try:
                    contents = _depth_as_viewable_png(frame) or frame.data
                except Exception as exc:  # noqa: BLE001 - a tap must not die on a frame
                    print(f"[viz] depth frame not displayable ({exc}); logging raw", flush=True)
                    contents = frame.data
            rr.log(f"camera/{input_id}", rr.EncodedImage(contents=contents, media_type=media_type))


if __name__ == "__main__":
    main()
