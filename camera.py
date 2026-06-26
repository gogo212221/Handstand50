"""Camera helpers for Handstand50."""

from __future__ import annotations

import cv2


def open_camera(index: int) -> cv2.VideoCapture:
    """Open a camera with the Linux-friendly V4L2 backend when available."""
    return cv2.VideoCapture(index, cv2.CAP_V4L2)


def get_available_cameras(max_cameras: int) -> list[int]:
    """Return camera indices that can be opened and read."""
    available: list[int] = []

    for index in range(max_cameras):
        cap = open_camera(index)
        ok, _ = cap.read()
        if ok:
            available.append(index)
        cap.release()

    return available


def read_frame(cap: cv2.VideoCapture):
    """Read one frame from a VideoCapture and normalize failed reads."""
    ok, frame = cap.read()
    if not ok or frame is None:
        return False, None
    return True, frame


def get_frame_size(cap: cv2.VideoCapture) -> tuple[int, int]:
    """Return current camera frame size as (width, height)."""
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return width, height
