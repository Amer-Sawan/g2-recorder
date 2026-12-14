"""Encode and decode node payloads as Apache Arrow for the dora bus.

Encodings are explicit and symmetric so the writer decodes exactly what the readers
emit:
    Joint sample  -> struct<ts_ns:int64, joints:list<float32>, is_commanded:bool,
                           effort:list<float32>>
    Camera frame  -> struct<ts_ns:int64, width:int32, height:int32,
                          encoding:string, data:binary>
    Wrench sample -> struct<ts_ns:int64, mode:uint8, left:list<float32>,
                          right:list<float32>, left_valid:bool, right_valid:bool>

`encoding` says how to interpret `data` ("jpeg" for colour, "png16" for 16-bit
depth); the writer needs it to pick the file suffix and the video codec, so it has
to survive the bus rather than be re-derived from the key.

The wrench travels as its own output rather than being folded into the joint sample:
it has its own source, its own timestamp and its own staleness, so the sampler must
be able to gate it independently of the state vector.
"""

from __future__ import annotations

import pyarrow as pa

from recorder.models import WRENCH_DIM, CameraFrame, JointSample, WrenchSample

_JOINT_TYPE = pa.struct(
    [
        ("ts_ns", pa.int64()),
        ("joints", pa.list_(pa.float32())),
        # True = real commanded target; False = pre-command state seed (action only).
        ("is_commanded", pa.bool_()),
        # Per-joint motor torque (N·m), state only; null on action samples.
        ("effort", pa.list_(pa.float32())),
    ]
)

_CAMERA_TYPE = pa.struct(
    [
        ("ts_ns", pa.int64()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("encoding", pa.string()),
        ("data", pa.binary()),
    ]
)

_WRENCH_TYPE = pa.struct(
    [
        ("ts_ns", pa.int64()),
        ("mode", pa.uint8()),
        ("left", pa.list_(pa.float32())),
        ("right", pa.list_(pa.float32())),
        ("left_valid", pa.bool_()),
        ("right_valid", pa.bool_()),
    ]
)


def encode_joint(sample: JointSample) -> pa.Array:
    return pa.array(
        [
            {
                "ts_ns": sample.ts_ns,
                "joints": sample.joints,
                "is_commanded": sample.is_commanded,
                "effort": sample.effort,
            }
        ],
        type=_JOINT_TYPE,
    )


def decode_joint(arr: pa.Array) -> JointSample:
    row = arr.to_pylist()[0]
    return JointSample(
        ts_ns=row["ts_ns"],
        joints=row["joints"],
        is_commanded=row["is_commanded"],
        # Older bus_reader builds omit the column; absent effort simply means the
        # sample carries none (action samples never do).
        effort=row.get("effort"),
    )


def encode_camera(frame: CameraFrame) -> pa.Array:
    row = {
        "ts_ns": frame.ts_ns,
        "width": frame.width,
        "height": frame.height,
        "encoding": frame.encoding,
        "data": frame.data,
    }
    return pa.array([row], type=_CAMERA_TYPE)


def decode_camera(arr: pa.Array, key: str) -> CameraFrame:
    row = arr.to_pylist()[0]
    return CameraFrame(
        ts_ns=row["ts_ns"],
        key=key,
        width=row["width"],
        height=row["height"],
        # Older cam_reader builds (and hand-built test payloads) omit the column;
        # the only encoding that ever existed was JPEG.
        encoding=row.get("encoding") or "jpeg",
        data=row["data"] if "data" in row else row["jpeg"],
    )


def encode_wrench(sample: WrenchSample) -> pa.Array:
    return pa.array(
        [
            {
                "ts_ns": sample.ts_ns,
                "mode": sample.mode,
                "left": sample.left,
                "right": sample.right,
                "left_valid": sample.left_valid,
                "right_valid": sample.right_valid,
            }
        ],
        type=_WRENCH_TYPE,
    )


def decode_wrench(arr: pa.Array) -> WrenchSample:
    row = arr.to_pylist()[0]
    left = row["left"] or [0.0] * WRENCH_DIM
    right = row["right"] or [0.0] * WRENCH_DIM
    return WrenchSample(
        ts_ns=row["ts_ns"],
        mode=int(row.get("mode") or 0),
        left=list(left),
        right=list(right),
        left_valid=bool(row["left_valid"]),
        right_valid=bool(row["right_valid"]),
    )
