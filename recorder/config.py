"""Recording configuration with environment-variable overrides.

Any RecordingConfig field can be overridden with G2_REC__<FIELD> (upper-case),
e.g. G2_REC__FPS=30, G2_REC__STORAGE_ROOT=/tmp/rec.
"""

from __future__ import annotations

import os

from recorder.models import RecordingConfig

_PREFIX = "G2_REC__"


def load_config() -> RecordingConfig:
    overrides: dict[str, object] = {}
    for env_name, value in os.environ.items():
        if not env_name.startswith(_PREFIX):
            continue
        field = env_name[len(_PREFIX) :].lower()
        if field == "camera_keys":
            overrides[field] = tuple(part.strip() for part in value.split(",") if part.strip())
        else:
            overrides[field] = value
    return RecordingConfig(**overrides)
