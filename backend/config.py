"""
LabRakshak AI - Phase 2 Vision Backend Configuration
Target: HP Victus (Windows, NVIDIA RTX 4050 6GB VRAM, Python 3.11+)
"""

import os
from typing import Union

# Raspberry Pi Edge Bridge API
PI_BASE_URL: str = os.getenv("PI_BASE_URL", "http://10.179.75.70:5000").rstrip("/")
PI_TIMEOUT_SEC: float = float(os.getenv("PI_TIMEOUT_SEC", "2.0"))

# Video Input Source:
#   "0"                             -> Local laptop webcam
#   "http://<phone-ip>:8080/video"  -> Android IP Webcam stream
#   "demo_backup.mp4"               -> Local stage fallback video
VIDEO_SOURCE: str = os.getenv("VIDEO_SOURCE", "0")

# YOLOv8-Pose & Object Detection Models
MODEL_NAME: str = os.getenv("MODEL_NAME", "yolov8n-pose.pt")
OBJECT_MODEL_NAME: str = os.getenv("OBJECT_MODEL_NAME", "yolov8n.pt")
CONF_THRESHOLD: float = float(os.getenv("CONF_THRESHOLD", "0.70"))
PERSON_MIN_KEYPOINTS: int = int(os.getenv("PERSON_MIN_KEYPOINTS", "3"))
PERSON_KP_CONF_MIN: float = float(os.getenv("PERSON_KP_CONF_MIN", "0.45"))

# Object Detection (COCO: 24=backpack, 26=handbag, 28=suitcase, 73=book)
OBJ_DETECT_EVERY_N_FRAMES: int = int(os.getenv("OBJ_DETECT_EVERY_N_FRAMES", "10"))
OBJ_CONF_THRESHOLD: float = float(os.getenv("OBJ_CONF_THRESHOLD", "0.35"))
TARGET_OBJECT_CLASSES = (24, 26, 28, 73)

# Bag Mode & Suspicious Activity Thresholds
ABANDONED_BAG_SEC: float = float(os.getenv("ABANDONED_BAG_SEC", "10.0"))
SUSPICIOUS_LINGER_SEC: float = float(os.getenv("SUSPICIOUS_LINGER_SEC", "3.0"))
SUSPICIOUS_SPEED_RATIO: float = float(os.getenv("SUSPICIOUS_SPEED_RATIO", "0.35"))

# Fall / Collapse Detection Heuristics
FALL_ASPECT_RATIO: float = float(os.getenv("FALL_ASPECT_RATIO", "1.35"))
FALL_KP_CONF_MIN: float = float(os.getenv("FALL_KP_CONF_MIN", "0.35"))
FALL_TORSO_VERTICAL_RATIO: float = float(os.getenv("FALL_TORSO_VERTICAL_RATIO", "0.45"))
FALL_DEBOUNCE_SEC: float = float(os.getenv("FALL_DEBOUNCE_SEC", "1.0"))

# Streaming & Reconnect Settings
RECONNECT_DELAY_SEC: float = float(os.getenv("RECONNECT_DELAY_SEC", "1.5"))
FRAME_WIDTH: int = int(os.getenv("FRAME_WIDTH", "640"))
FRAME_HEIGHT: int = int(os.getenv("FRAME_HEIGHT", "480"))
JPEG_QUALITY: int = int(os.getenv("JPEG_QUALITY", "70"))

# FastAPI Server
SERVER_HOST: str = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT: int = int(os.getenv("SERVER_PORT", "8000"))

# Phase 3: Multi-Modal Sensor Fusion & Kannada Voice Brain
FUSION_POLL_INTERVAL_SEC: float = float(os.getenv("FUSION_POLL_INTERVAL_SEC", "0.5"))
FUSION_COOLDOWN_SEC: float = float(os.getenv("FUSION_COOLDOWN_SEC", "1.0"))
EVENT_HISTORY_MAX: int = int(os.getenv("EVENT_HISTORY_MAX", "30"))

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_LIVE_MODEL: str = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")


def parse_video_source(source: str) -> Union[int, str]:
    """Convert numeric strings like '0' to int for OpenCV webcam index; keep URLs/paths as str."""
    cleaned = str(source).strip()
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def is_local_video_file(source: str) -> bool:
    """Return True if source appears to be a local video file path rather than a live stream or webcam."""
    cleaned = str(source).strip()
    if cleaned.isdigit():
        return False
    lower = cleaned.lower()
    if lower.startswith(("http://", "https://", "rtsp://", "rtmp://")):
        return False
    return os.path.isfile(cleaned)
