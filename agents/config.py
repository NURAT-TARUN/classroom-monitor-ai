"""
Configuration settings for Classroom Monitor agents.
"""

from dataclasses import dataclass
from typing import Tuple, Optional
from datetime import time


@dataclass
class AgentConfig:
    """Configuration for classroom monitor agents."""

    # Database
    DB_NAME: str = "attendance.db"

    # Face Recognition
    FACE_TOLERANCE: float = 0.6
    FACE_MODEL: str = "hog"  # or "cnn" for GPU

    # Video Processing
    FRAME_WIDTH: int = 1920
    FRAME_HEIGHT: int = 1080
    FRAME_FPS: int = 30
    FRAMES_TO_SKIP: int = 6
    DOWNSAMPLE_FACTOR: float = 0.25

    # YOLO Detection
    YOLO_MODEL: str = "yolov8n.pt"
    PHONE_CLASS_ID: int = 67  # COCO class for mobile phone
    YOLO_CONFIDENCE: float = 0.4

    # Attendance Windows
    MORNING_START: Tuple[int, int] = (9, 30)
    MORNING_END: Tuple[int, int] = (10, 30)
    AFTERNOON_START: Tuple[int, int] = (14, 0)
    AFTERNOON_END: Tuple[int, int] = (15, 0)

    # Processing
    MAX_ITERATIONS: int = 1000
    CAMERA_DEVICE_ID: int = 0

    # Logging
    LOG_LEVEL: str = "INFO"

    def get_morning_window(self) -> Tuple[time, time]:
        """Get morning attendance window."""
        return time(*self.MORNING_START), time(*self.MORNING_END)

    def get_afternoon_window(self) -> Tuple[time, time]:
        """Get afternoon attendance window."""
        return time(*self.AFTERNOON_START), time(*self.AFTERNOON_END)
