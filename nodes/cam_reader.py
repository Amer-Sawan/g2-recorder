"""dora node: publish encoded camera frames onto the bus.

Driven by a `tick` timer input. Each camera is polled on its own thread
(ParallelCameraSource); on each tick the node emits one Arrow output per key
for every camera that produced a new frame since the last tick. Set
G2_REC__CAMERA_READ_PARALLEL=0 for the old serial read-on-tick loop.
"""

from __future__ import annotations

from dora import Node

from recorder.arrow_codec import encode_camera
from recorder.config import load_config
from recorder.factory import make_camera_reader, use_mock
from recorder.readers.parallel import ParallelCameraSource


def main() -> None:
    cfg = load_config()
    reader = make_camera_reader(cfg)
    node = Node()
    print(f"[cam_reader] started keys={reader.keys} (mock={use_mock()})", flush=True)

    if cfg.camera_read_parallel:
        # one thread per camera: a stalled camera cannot starve the others
        source = ParallelCameraSource(reader)
        for event in node:
            if event["type"] != "INPUT" or event["id"] != "tick":
                continue
            for frame in source.take_fresh():
                node.send_output(frame.key, encode_camera(frame))
        source.close()
        return

    for event in node:
        if event["type"] != "INPUT" or event["id"] != "tick":
            continue
        for key in reader.keys:
            frame = reader.read_frame(key)
            if frame is not None:
                node.send_output(key, encode_camera(frame))

    reader.close()


if __name__ == "__main__":
    main()
