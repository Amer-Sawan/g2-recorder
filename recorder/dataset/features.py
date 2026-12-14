"""Build the LeRobot v3 `features` dict for the G2 embodiment.

`action` and `observation.state` are float32 vectors in CANONICAL_JOINTS order;
each camera is a channels-first (C, H, W) video feature. Depth streams are
1-channel, not 3, and carry a `metric` block describing the unit — the only place
the unit can be stated, since `meta/info.json` travels with the dataset.
"""

from __future__ import annotations

from recorder.joints import CANONICAL_JOINTS, NUM_JOINTS
from recorder.models import WRENCH_DIM

CAMERA_RESOLUTIONS: dict[str, tuple[int, int]] = {  # (width, height)
    "head_color": (640, 400),
    "hand_left_color": (1280, 1056),
    "hand_right_color": (1280, 1056),
}

# Channels per camera. Colour is RGB; depth is a single 16-bit greyscale plane.
# Not a detail: a (1, H, W) tensor does not stack with (3, H, W) ones, so the
# depth feature has to be declared honestly or it breaks the policy input stage.
CAMERA_CHANNELS: dict[str, int] = {
    "head_color": 3,
    "hand_left_color": 3,
    "hand_right_color": 3,
}

# Per-key metric depth semantics, written into info.json so a consumer knows what
# the numbers mean. `zeros: invalid` is the load-bearing part: GDK reports 0 for
# no-return pixels, and a policy trained on "0 mm" instead of "no reading" learns
# a phantom obstacle at every invalid pixel.
# No metric-depth keys are registered: depth recording is switched off.
# The map and the helpers below stay because the vendored writers call them; with
# nothing registered they are unreachable, so this is dormant, not live.
CAMERA_METRIC: dict[str, dict] = {}

CAMERA_KEY_PREFIX = "observation.images."

# Force/torque columns. Flat `observation.wrench.*` names, NOT `observation.images.*`
# and NOT dtype video: downstream tools derive the camera set and the embodiment fingerprint
# from video-typed observation.images keys, so a wrench must not look like a camera.
WRENCH_PREFIX = "observation.wrench."
WRENCH_LEFT_KEY = f"{WRENCH_PREFIX}left"
WRENCH_RIGHT_KEY = f"{WRENCH_PREFIX}right"
WRENCH_MODE_KEY = f"{WRENCH_PREFIX}mode"
WRENCH_VALID_KEY = f"{WRENCH_PREFIX}valid"
JOINT_EFFORT_KEY = "observation.joint_effort"

# force x/y/z in N, then torque x/y/z in N·m.
WRENCH_NAMES: list[str] = [
    "force_x",
    "force_y",
    "force_z",
    "torque_x",
    "torque_y",
    "torque_z",
]

# Video codec for metric depth. `png` is the only lossless 16-bit combination that
# stays inside an .mp4 container, which downstream readers and the review
# previews assume. ffv1 is also lossless and 16-bit-capable but MP4 refuses it,
# and a depth stream in .mkv would need downstream changes. Verified exact
# round-trip on the pinned PyAV build.
DEPTH_VIDEO_CODEC = "png"


def _bare_key(key: str) -> str:
    """Accept either a bare camera key ('head_depth') or a full feature key
    ('observation.images.head_depth') — the writers pass the latter, the readers
    the former."""
    return key.removeprefix(CAMERA_KEY_PREFIX)


def is_metric_depth_key(key: str) -> bool:
    """True for camera keys holding metric depth (needs a lossless codec)."""
    return _bare_key(key) in CAMERA_METRIC


def frame_suffix_for_key(key: str) -> str:
    """On-disk suffix for a camera key's frames.

    Driven by the feature registration, not by the payload's Python type: the
    writers receive opaque bytes and cannot tell a 16-bit depth PNG from a JPEG
    without looking at the key. Getting this wrong writes depth into .jpg files
    (and, for the v3 writer, straight into the video encoder as if it were JPEG).
    """
    return ".png" if is_metric_depth_key(key) else ".jpg"


def video_codec_for_key(key: str, default: str) -> str:
    """Video codec for a camera key — depth cannot use the lossy colour codec.

    `yuv420p`/crf=30 quantises 16-bit depth to 8 bits and chroma-subsamples it,
    destroying the millimetre values, so depth gets a lossless intra codec.
    """
    return DEPTH_VIDEO_CODEC if is_metric_depth_key(key) else default


def build_features(camera_keys: tuple[str, ...]) -> dict:
    joint_names = list(CANONICAL_JOINTS)
    features: dict = {
        "action": {"dtype": "float32", "shape": (NUM_JOINTS,), "names": joint_names},
        "observation.state": {"dtype": "float32", "shape": (NUM_JOINTS,), "names": joint_names},
        # Per-joint motor torque (N·m) on the same 24 joints as the state: the
        # cheapest force signal available, because /hal/joint_state and the two
        # /hal/*_ee_data topics are already subscribed for `observation.state`.
        JOINT_EFFORT_KEY: {
            "dtype": "float32",
            "shape": (NUM_JOINTS,),
            "names": joint_names,
            "metric": {"unit": "newton_metre"},
        },
        # Cartesian wrist force/torque from /wbc/motion_control_status. Model-fused
        # and gravity-compensated against a payload that does not survive a reboot,
        # so these are estimates — `valid` and `mode` travel with them (see models.WrenchSample).
        WRENCH_LEFT_KEY: {
            "dtype": "float32",
            "shape": (WRENCH_DIM,),
            "names": list(WRENCH_NAMES),
            "metric": {"force_unit": "newton", "torque_unit": "newton_metre"},
        },
        WRENCH_RIGHT_KEY: {
            "dtype": "float32",
            "shape": (WRENCH_DIM,),
            "names": list(WRENCH_NAMES),
            "metric": {"force_unit": "newton", "torque_unit": "newton_metre"},
        },
        # Publisher motion-control mode: 1 = joint position control (the robot's
        # startup default), 2 = Cartesian impedance, 3 = joint impedance
        # (agibot-gdk docs, "About motion control modes"). Recorded for context.
        # ⚠️ NOT a validity filter: measured on the robot 2026-10-06, mode was 1
        # with the wrenches fully populated and stable (drift 0.014 N). An earlier
        # note claiming only mode 5 was live came from a teleop snapshot and was
        # wrong — filtering on it would have discarded every frame.
        WRENCH_MODE_KEY: {"dtype": "uint8", "shape": (1,), "names": None},
        # Per-arm "this arm reported a wrench" flags, [left, right] uint8.
        WRENCH_VALID_KEY: {
            "dtype": "uint8",
            "shape": (2,),
            "names": ["left", "right"],
            "meaning": "1 = a wrench for that arm was present in the message",
        },
        # Host wall clock (s) of the sampled state reading. Downstream RL labeling
        # aligns cell sensor events against this anchor.
        "timestamp_unix": {"dtype": "float64", "shape": (1,), "names": None},
    }
    for key in camera_keys:
        if key not in CAMERA_RESOLUTIONS:
            raise ValueError(f"unknown camera key '{key}' (no resolution registered)")
        width, height = CAMERA_RESOLUTIONS[key]
        feature = {
            "dtype": "video",
            "shape": (CAMERA_CHANNELS.get(key, 3), height, width),
            "names": ["channels", "height", "width"],
        }
        if key in CAMERA_METRIC:
            feature["metric"] = CAMERA_METRIC[key]
        features[f"{CAMERA_KEY_PREFIX}{key}"] = feature
    return features
