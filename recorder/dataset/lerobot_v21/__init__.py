"""Native LeRobot v2.1 write path.

Our own implementation — deliberately NOT a modification of the vendored v3 code
under ``recorder/dataset/lerobot`` (that stays upstream-verbatim). It reuses the
vendored pieces that are format-independent: video encoding (``video_utils``),
image IO (``image_writer``) and statistics (``compute_stats``).
"""

from recorder.dataset.lerobot_v21.writer import LeRobotV21DatasetWriter

__all__ = ["LeRobotV21DatasetWriter"]
