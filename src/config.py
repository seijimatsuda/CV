"""
Configuration and constants for football analysis.
"""

import os
from pathlib import Path
from typing import Dict, Any

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Create outputs directory if it doesn't exist
OUTPUTS_DIR.mkdir(exist_ok=True)

# Video processing settings
DEFAULT_FPS = 30
DEFAULT_FRAME_WIDTH = 1920
DEFAULT_FRAME_HEIGHT = 1080

# YOLO settings
YOLO_MODEL = "yolov8n.pt"  # Default model
YOLO_CONFIDENCE_THRESHOLD = 0.5
YOLO_IOU_THRESHOLD = 0.45

# Tracking settings
TRACKER_MAX_AGE = 30  # Maximum frames to keep lost tracks
TRACKER_MIN_HITS = 3  # Minimum detections to start tracking
TRACKER_IOU_THRESHOLD = 0.3

# Team color analysis
TEAM_COLORS_N_CLUSTERS = 2  # Home vs Away teams
TEAM_COLORS_MIN_SAMPLES = 10  # Minimum samples per cluster

# Ball detection
BALL_DETECTION_CONFIDENCE = 0.7
BALL_POSSESSION_THRESHOLD = 50  # pixels

# Homography settings
PITCH_WIDTH_METERS = 105.0
PITCH_HEIGHT_METERS = 68.0
HOMOGRAPHY_POINTS = 4  # Number of calibration points

# Speed and distance analysis
SPEED_SMOOTHING_WINDOW = 5  # frames for smoothing
DISTANCE_UNIT = "meters"
SPEED_UNIT = "m/s"

# Output settings
OUTPUT_VIDEO_CODEC = "mp4v"
OUTPUT_VIDEO_QUALITY = 95
CSV_DELIMITER = ","

# Colors for visualization (BGR format for OpenCV)
COLORS = {
    "home_team": (0, 255, 0),      # Green
    "away_team": (0, 0, 255),      # Red
    "ball": (255, 255, 0),         # Cyan
    "referee": (128, 128, 128),    # Gray
    "bounding_box": (255, 255, 255), # White
    "tracking_line": (0, 255, 255),  # Yellow
    "possession_line": (255, 0, 255), # Magenta
}

# Class names for YOLO detection
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

# Football-specific class mapping
FOOTBALL_CLASSES = {
    "person": "player",
    "sports ball": "ball",
}

def get_config() -> Dict[str, Any]:
    """Get the current configuration as a dictionary."""
    return {
        "project_root": str(PROJECT_ROOT),
        "outputs_dir": str(OUTPUTS_DIR),
        "yolo_model": YOLO_MODEL,
        "yolo_confidence": YOLO_CONFIDENCE_THRESHOLD,
        "tracker_max_age": TRACKER_MAX_AGE,
        "team_colors_n_clusters": TEAM_COLORS_N_CLUSTERS,
        "ball_confidence": BALL_DETECTION_CONFIDENCE,
        "pitch_dimensions": (PITCH_WIDTH_METERS, PITCH_HEIGHT_METERS),
    }
