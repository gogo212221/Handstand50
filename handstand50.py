"""Handstand50 entry point.

Run with:
    python handstand50.py
"""

from __future__ import annotations

from collections import deque
import time

import cv2
import numpy as np

from analysis import (
    angle,
    create_pose_model,
    draw_landmarks,
    get_landmarks,
    is_higher,
    is_within,
    mean_attempt_deviation,
)
from camera import get_available_cameras, get_frame_size, open_camera, read_frame
from config import (
    ADVICE,
    BUFFER_SIZE,
    DEVIATION_THRESHOLD,
    MAX_CAMERAS,
    OUTPUT_VIDEO_NAME,
    VIDEO_FPS,
    VIDEO_TEXT_SCALE_LARGE,
    VIDEO_TEXT_SCALE_SMALL,
    VIDEO_TEXT_THICKNESS_LARGE,
    VIDEO_TEXT_THICKNESS_SMALL,
)
from ui import HandstandUI


class HandstandApp:
    """Coordinates camera input, pose analysis, session state and the UI."""

    def __init__(self) -> None:
        self.cams = get_available_cameras(MAX_CAMERAS)
        if not self.cams:
            raise SystemExit("No usable camera found. Check /dev/video* permissions or camera availability.")

        self.camera_index = self.cams[0]
        self.cap = open_camera(self.camera_index)
        self.frame_width, self.frame_height = get_frame_size(self.cap)
        self.size = (self.frame_width, self.frame_height)

        ok, first_frame = read_frame(self.cap)
        if not ok:
            self.cap.release()
            raise SystemExit("Camera opened, but no frame could be read.")

        self.mode: int | None = None  # 0 front, 1 left, 2 right, 3 summary
        self.landmark_found = False
        self.handstand = False
        self.record = False
        self.already_executed = False

        self.start = 0.0
        self.end = 0.0
        self.attempt_number = 0
        self.shoulder_angle = 0
        self.arm_angle = 0
        self.foot_angle = 0

        self.ankle_position = deque(maxlen=BUFFER_SIZE)
        self.x_data: list[float] = []
        self.y_data: list[float] = []
        self.y1_data: list[float] = []
        self.summary: list = []
        self.videosave: list = []

        self.check_advice = {"shoulders": False, "arms": False, "feet": False, "lean": False}

        self.ui = HandstandUI(
            cameras=self.cams,
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            first_frame=first_frame,
            on_mode_selected=self.set_mode,
            on_camera_selected=self.change_camera,
            on_download=self.download_video,
        )

    def set_mode(self, view: int) -> None:
        if self.mode != 3:
            self.ui.update_layout()
        self.mode = view
        print(f"mode: {self.mode}")

    def change_camera(self, selected_camera: int) -> None:
        if selected_camera != self.camera_index:
            self.cap.release()
            self.camera_index = selected_camera
            self.cap = open_camera(self.camera_index)
            self.frame_width, self.frame_height = get_frame_size(self.cap)
            self.size = (self.frame_width, self.frame_height)
            self.ui.frame_width = self.frame_width
            self.ui.frame_height = self.frame_height
            self.ui.update_layout()

    def download_video(self) -> None:
        output = cv2.VideoWriter(OUTPUT_VIDEO_NAME, cv2.VideoWriter_fourcc(*"MJPG"), VIDEO_FPS, self.size)
        for frame in self.videosave:
            output.write(frame)
        output.release()
        print(f"Saved video to {OUTPUT_VIDEO_NAME}")

    def run(self) -> None:
        self.ui.setup()
        try:
            with create_pose_model() as pose:
                while self.ui.is_running():
                    if self.cap.isOpened() and self.mode is not None and self.mode != 3:
                        self._process_live_frame(pose)
                    elif self.mode == 3:
                        self._process_summary_mode()

                    self.ui.render_frame()
        finally:
            self.cap.release()
            self.ui.cleanup()

    def _process_live_frame(self, pose) -> None:
        self.ui.show_running_windows()

        ok, image = read_frame(self.cap)
        if not ok:
            self.ui.set_text("handstand", "Camera frame not available")
            return

        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True

        try:
            landmarks = results.pose_landmarks.landmark
            self.landmark_found = True
        except AttributeError:
            self.handstand = False
            self.landmark_found = False
            landmarks = None

        if self.landmark_found and landmarks is not None:
            draw_landmarks(image, results)
            frame = image.copy()

            if self.mode == 0:
                frame = self._process_front_view(landmarks, frame)
            elif self.mode == 1:
                frame = self._process_side_view(landmarks, frame, side="left")
            elif self.mode == 2:
                frame = self._process_side_view(landmarks, frame, side="right")

            if self.record:
                self.videosave.append(frame)

        self.ui.update_texture(image)

    def _process_front_view(self, landmarks, frame):
        self.ui.show_side_advice_fields(False)
        landmarks_left = get_landmarks(landmarks, "left")
        landmarks_right = get_landmarks(landmarks, "right")

        if is_higher(landmarks_right["ankle"], landmarks_right["hip"], landmarks_right["shoulder"]) and is_higher(landmarks_left["ankle"], landmarks_left["hip"], landmarks_left["shoulder"]):
            if not self.handstand:
                self.start = time.perf_counter()
                self.handstand = True
                self.record = True
                if self.check_advice["lean"]:
                    self.check_advice["lean"] = False
                    self.ui.set_text("feet", "Evaluating...")
            self.ui.set_text("handstand", "Handstand found")
            frame = cv2.putText(frame, "handstand found", (200, 50), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_LARGE, (125, 246, 55), VIDEO_TEXT_THICKNESS_LARGE)
        else:
            self._finish_handstand_if_needed()
            self.ui.set_text("handstand", "Handstand not found")

        if self.handstand:
            frame = self._process_front_feedback(landmarks_left, landmarks_right, frame)

        return frame

    def _process_side_view(self, landmarks, frame, side: str):
        self.ui.show_side_advice_fields(True)
        landmarks_side = get_landmarks(landmarks, side)

        if is_higher(landmarks_side["ankle"], landmarks_side["hip"], landmarks_side["shoulder"]):
            if not self.handstand:
                self.start = time.perf_counter()
                self.handstand = True
                self.record = True
                for key in ["shoulders", "arms", "feet"]:
                    if self.check_advice[key]:
                        self.check_advice[key] = False
                        self.ui.set_text(key, "Evaluating...")
            self.ui.set_text("handstand", "Handstand found")
            frame = cv2.putText(frame, "handstand found", (200, 50), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_LARGE, (125, 246, 55), VIDEO_TEXT_THICKNESS_LARGE)
            self.shoulder_angle = angle(landmarks_side["wrist"], landmarks_side["shoulder"], landmarks_side["hip"])
            self.arm_angle = angle(landmarks_side["wrist"], landmarks_side["elbow"], landmarks_side["shoulder"])
            self.foot_angle = angle(landmarks_side["knee"], landmarks_side["ankle"], landmarks_side["foot_index"])
        else:
            if self.handstand:
                for key in ["shoulders", "arms", "feet"]:
                    if not self.check_advice[key]:
                        self.ui.set_text(key, ADVICE[key][0])
            self._finish_handstand_if_needed()
            self.ui.set_text("handstand", "Handstand not found")

        if self.handstand:
            frame = self._process_side_feedback(landmarks_side, frame)

        return frame

    def _process_front_feedback(self, landmarks_left, landmarks_right, frame):
        if landmarks_right["ankle"][1] > landmarks_right["hip"][1] and landmarks_left["ankle"][1] > landmarks_left["hip"][1]:
            text = f"leaning right {round(landmarks_left['ankle'][1] - landmarks_left['hip'][1], 3)} {round(landmarks_right['hip'][1] - landmarks_right['ankle'][1], 3)}"
            frame = cv2.putText(frame, text, (0, 50), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 0, 255), VIDEO_TEXT_THICKNESS_SMALL)
            self.ui.set_text("feet", ADVICE["lean"][1])
            self.check_advice["lean"] = False
        elif landmarks_right["ankle"][1] < landmarks_right["hip"][1] and landmarks_left["ankle"][1] < landmarks_left["hip"][1]:
            text = f"leaning left {round(landmarks_left['ankle'][1] - landmarks_left['hip'][1], 3)} {round(landmarks_right['hip'][1] - landmarks_right['ankle'][1], 3)}"
            frame = cv2.putText(frame, text, (0, 50), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 0, 255), VIDEO_TEXT_THICKNESS_SMALL)
            self.ui.set_text("feet", ADVICE["lean"][0])
            self.check_advice["lean"] = False
        else:
            text = f"centered {round(landmarks_left['ankle'][1] - landmarks_left['hip'][1], 3)} {round(landmarks_right['hip'][1] - landmarks_right['ankle'][1], 3)}"
            frame = cv2.putText(frame, text, (0, 50), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 255, 0), VIDEO_TEXT_THICKNESS_SMALL)
            self.ui.set_text("feet", ADVICE["lean"][2])
            self.check_advice["lean"] = True

        self.ankle_position.append([
            landmarks_left["ankle"][1],
            landmarks_left["ankle"][2],
            landmarks_right["ankle"][1],
            landmarks_right["ankle"][2],
        ])

        if len(self.ankle_position) == BUFFER_SIZE:
            xleft = [position[0] for position in self.ankle_position]
            yleft = [position[1] for position in self.ankle_position]
            xright = [position[2] for position in self.ankle_position]
            yright = [position[3] for position in self.ankle_position]

            deviation_x = round(np.mean([np.std(xleft), np.std(xright)]), 3)
            deviation_y = round(np.mean([np.std(yleft), np.std(yright)]), 3)
            frame = self._append_deviation_and_draw_stability(frame, deviation_x, deviation_y)

        return frame

    def _process_side_feedback(self, landmarks_side, frame):
        if is_within(self.shoulder_angle, 180, 10):
            frame = cv2.putText(frame, f"shoulders opened {self.shoulder_angle}", (0, 50), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 255, 0), VIDEO_TEXT_THICKNESS_SMALL)
            self.ui.set_text("shoulders", ADVICE["shoulders"][1])
            self.check_advice["shoulders"] = True
        else:
            frame = cv2.putText(frame, f"shoulders not opened {self.shoulder_angle}", (0, 50), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 0, 255), VIDEO_TEXT_THICKNESS_SMALL)

        if is_within(self.arm_angle, 180, 15):
            frame = cv2.putText(frame, f"arms are straight {self.arm_angle}", (0, 100), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 255, 0), VIDEO_TEXT_THICKNESS_SMALL)
            self.ui.set_text("arms", ADVICE["arms"][1])
            self.check_advice["arms"] = True
        else:
            frame = cv2.putText(frame, f"arms not straight {self.arm_angle}", (0, 100), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 0, 255), VIDEO_TEXT_THICKNESS_SMALL)

        if is_within(self.foot_angle, 180, 15):
            frame = cv2.putText(frame, f"feet pointed {self.foot_angle}", (0, 150), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 255, 0), VIDEO_TEXT_THICKNESS_SMALL)
            self.ui.set_text("feet", ADVICE["feet"][1])
            self.check_advice["feet"] = True
        else:
            frame = cv2.putText(frame, f"feet not pointed {self.foot_angle}", (0, 150), cv2.FONT_HERSHEY_DUPLEX, VIDEO_TEXT_SCALE_SMALL, (0, 0, 255), VIDEO_TEXT_THICKNESS_SMALL)

        self.ankle_position.append([landmarks_side["ankle"][1], landmarks_side["ankle"][2]])

        if len(self.ankle_position) == BUFFER_SIZE:
            x_values = [position[0] for position in self.ankle_position]
            y_values = [position[1] for position in self.ankle_position]
            deviation_x = round(np.std(x_values), 3)
            deviation_y = round(np.std(y_values), 3)
            frame = self._append_deviation_and_draw_stability(frame, deviation_x, deviation_y)

        return frame

    def _append_deviation_and_draw_stability(self, frame, deviation_x: float, deviation_y: float):
        current_time = round(time.perf_counter() - self.start, 2)
        self.x_data.append(current_time)
        self.y_data.append(deviation_x)
        self.y1_data.append(deviation_y)
        self.ui.update_graph(self.x_data, self.y_data, self.y1_data)

        stable = deviation_x <= DEVIATION_THRESHOLD and deviation_y <= DEVIATION_THRESHOLD
        label = "stable handstand" if stable else "unstable handstand"
        color = (0, 255, 0) if stable else (0, 0, 255)
        return cv2.putText(
            frame,
            f"{label} {deviation_x} {deviation_y}",
            (0, 450),
            cv2.FONT_HERSHEY_DUPLEX,
            VIDEO_TEXT_SCALE_SMALL,
            color,
            VIDEO_TEXT_THICKNESS_SMALL,
        )

    def _finish_handstand_if_needed(self) -> None:
        if not self.handstand:
            return

        self.end = time.perf_counter()
        self.handstand = False
        self.ankle_position.clear()

        attempt_summary = mean_attempt_deviation(self.x_data, self.y_data, self.y1_data)
        if attempt_summary is not None:
            self.summary.append(attempt_summary)

        self.x_data.clear()
        self.y_data.clear()
        self.y1_data.clear()

        length = round(self.end - self.start, 1)
        if length >= 0.5:
            self.attempt_number += 1
            self.ui.add_attempt_time(self.attempt_number, length)
            print(f"handstand length: {length} seconds")

    def _process_summary_mode(self) -> None:
        if self.videosave and not self.already_executed:
            self.already_executed = True
            self.ui.show_summary(self.summary)
        elif not self.already_executed:
            self.already_executed = True
            self.cap.release()
            self.ui.stop()


def main() -> None:
    app = HandstandApp()
    app.run()


if __name__ == "__main__":
    main()
