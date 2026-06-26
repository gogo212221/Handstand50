"""Pose and handstand-analysis helpers."""

from __future__ import annotations

import numpy as np
import mediapipe.python.solutions.pose as mp_pose
import mediapipe.python.solutions.drawing_utils as mp_drawing

from config import MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE, VISIBILITY_THRESHOLD


def create_pose_model():
    """Create the legacy MediaPipe Pose model used by this project."""
    return mp_pose.Pose(
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )


def draw_landmarks(image, results) -> None:
    """Draw pose landmarks onto an OpenCV image in-place."""
    mp_drawing.draw_landmarks(
        image,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(37, 37, 37), thickness=2, circle_radius=2),
        mp_drawing.DrawingSpec(color=(135, 86, 15), thickness=2, circle_radius=2),
    )


def get_landmarks(landmarks, side: str) -> dict[str, list]:
    """Return selected pose landmarks for one body side in the original app format."""
    keypoints = ["SHOULDER", "ELBOW", "WRIST", "HIP", "KNEE", "ANKLE", "FOOT_INDEX"]
    side = side.upper()

    return {
        point.lower(): [
            landmarks[getattr(mp_pose.PoseLandmark, f"{side}_{point}")],
            landmarks[getattr(mp_pose.PoseLandmark, f"{side}_{point}").value].x,
            landmarks[getattr(mp_pose.PoseLandmark, f"{side}_{point}").value].y,
        ]
        for point in keypoints
    }


def visible(landmark) -> bool:
    """Return True when a MediaPipe landmark is visible enough to trust."""
    return landmark.visibility >= VISIBILITY_THRESHOLD


def is_higher(a, b, c) -> bool | None:
    """Return whether three landmarks are vertically stacked for handstand detection."""
    for point in [a, b, c]:
        if not visible(point[0]):
            return None
    return a[2] < b[2] < c[2]


def angle(a, b, c) -> int:
    """Calculate the angle in degrees between three landmark points."""
    radians = np.arctan2(c[2] - b[2], c[1] - b[1]) - np.arctan2(a[2] - b[2], a[1] - b[1])
    degrees = abs(radians * 180.0 / np.pi)
    if degrees > 180.0:
        degrees = 360 - degrees
    return int(degrees)


def is_within(value1: float, value2: float, threshold: float) -> bool:
    """Return True when value1 is within threshold of value2."""
    return abs(value1 - value2) <= threshold


def mean_attempt_deviation(x_data: list[float], y_data: list[float], y1_data: list[float]) -> list | None:
    """Build the summary entry for one attempt, if the plotted data is valid."""
    if len(x_data) == len(y_data) == len(y1_data) and x_data:
        return [x_data.copy(), [np.mean([y[0], y[1]]) for y in zip(y_data, y1_data)]]
    return None
