"""Constants used by the vendored LeRobot write path.

Mirrors values from lerobot.utils.constants that are needed for dataset creation.
"""

from pathlib import Path

HF_LEROBOT_HOME = Path.home() / ".cache" / "huggingface" / "lerobot"

# Feature key prefixes used by LeRobot convention
OBS_STR = "observation"
ACTION = "action"
OBS_ENV_STATE = "observation.environment_state"
