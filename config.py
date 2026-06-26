"""Configuration constants for Handstand50."""

# Camera / OpenCV
MAX_CAMERAS = 10
OUTPUT_VIDEO_NAME = "handstand.avi"
VIDEO_FPS = 24

# Pose model
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Handstand analysis
BUFFER_SIZE = 30
DEVIATION_THRESHOLD = 0.015
VISIBILITY_THRESHOLD = 0.5

# GUI / layout
APP_TITLE = "Handstand50"
DEFAULT_VIEWPORT_WIDTH = 1280
DEFAULT_VIEWPORT_HEIGHT = 720
MIN_VIEWPORT_WIDTH = 900
MIN_VIEWPORT_HEIGHT = 560
CAMERA_COLUMN_RATIO = 0.62
GRAPH_HEIGHT_RATIO = 0.45
GUI_FONT_SCALE = 2
BUTTON_WIDTH = 150
BUTTON_HEIGHT = 64
WINDOW_PADDING = 20

# OpenCV overlay text settings for labels drawn directly on the camera/video.
VIDEO_TEXT_SCALE_LARGE = 1.25
VIDEO_TEXT_SCALE_SMALL = 0.8
VIDEO_TEXT_THICKNESS_LARGE = 3
VIDEO_TEXT_THICKNESS_SMALL = 2

ADVICE = {
    "shoulders": [
        "Shoulders aren't fully opened. Push the floor away, squeeze your abs and your legs.",
        "Shoulders are fully opened.",
    ],
    "arms": [
        "Arms aren't fully locked out. Actively push the floor down.",
        "Arms are locked out.",
    ],
    "feet": [
        "Feet aren't fully pointed. Point your feet up and squeeze your legs.",
        "Feet are pointed.",
    ],
    "lean": [
        "Leaning left. Point your feet, squeeze your abs and legs.",
        "Leaning right. Point your feet, squeeze your abs and legs.",
        "Centered",
    ],
}
