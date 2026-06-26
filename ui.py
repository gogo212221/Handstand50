"""Dear PyGUI UI and layout helpers for Handstand50."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

from config import (
    APP_TITLE,
    BUTTON_HEIGHT,
    BUTTON_WIDTH,
    CAMERA_COLUMN_RATIO,
    DEFAULT_VIEWPORT_HEIGHT,
    DEFAULT_VIEWPORT_WIDTH,
    GRAPH_HEIGHT_RATIO,
    GUI_FONT_SCALE,
    MIN_VIEWPORT_HEIGHT,
    MIN_VIEWPORT_WIDTH,
    WINDOW_PADDING,
)


@dataclass
class Layout:
    viewport_width: int
    viewport_height: int
    camera_width: int
    camera_height: int
    plot_width: int
    plot_height: int
    advice_width: int
    advice_height: int
    choice_width: int
    choice_height: int
    summary_width: int
    summary_height: int


def center(object_height: int, object_width: int, parent_height: int, parent_width: int, offset: int = 0, offsety: int = 0) -> list[int]:
    """Return a [x, y] position that centers an object inside a parent box."""
    return [int((parent_width - object_width) / 2 + offset), int((parent_height - object_height) / 2 + offsety)]


def fit_aspect(src_w: int, src_h: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Fit an image inside a box without stretching it."""
    if src_w <= 0 or src_h <= 0 or max_w <= 0 or max_h <= 0:
        return max(1, max_w), max(1, max_h)

    src_ratio = src_w / src_h
    box_ratio = max_w / max_h

    if box_ratio > src_ratio:
        height = max_h
        width = int(height * src_ratio)
    else:
        width = max_w
        height = int(width / src_ratio)

    return max(1, int(width)), max(1, int(height))


def calculate_layout(width: int = DEFAULT_VIEWPORT_WIDTH, height: int = DEFAULT_VIEWPORT_HEIGHT) -> Layout:
    """Calculate a responsive two-column layout from a viewport size."""
    viewport_width = max(MIN_VIEWPORT_WIDTH, int(width))
    viewport_height = max(MIN_VIEWPORT_HEIGHT, int(height))

    camera_width = int(viewport_width * CAMERA_COLUMN_RATIO)
    camera_height = viewport_height
    plot_width = viewport_width - camera_width
    plot_height = int(viewport_height * GRAPH_HEIGHT_RATIO)
    advice_width = plot_width
    advice_height = viewport_height - plot_height
    choice_width = min(680, int(viewport_width * 0.86))
    choice_height = min(300, int(viewport_height * 0.58))
    summary_width = int(viewport_width * 0.8)
    summary_height = int(viewport_height * 0.8)

    return Layout(
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        camera_width=camera_width,
        camera_height=camera_height,
        plot_width=plot_width,
        plot_height=plot_height,
        advice_width=advice_width,
        advice_height=advice_height,
        choice_width=choice_width,
        choice_height=choice_height,
        summary_width=summary_width,
        summary_height=summary_height,
    )


def frame_to_texture_data(image) -> np.ndarray:
    """Convert an OpenCV BGR frame into normalized RGB float data for Dear PyGUI."""
    data = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    data = data.ravel()
    data = np.asarray(data, dtype=np.float32)
    return np.true_divide(data, 255.0)


class HandstandUI:
    """Small wrapper around Dear PyGUI widgets used by the app."""

    def __init__(
        self,
        cameras: list[int],
        frame_width: int,
        frame_height: int,
        first_frame,
        on_mode_selected: Callable[[int], None],
        on_camera_selected: Callable[[int], None],
        on_download: Callable[[], None],
    ) -> None:
        self.cameras = cameras
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.on_mode_selected = on_mode_selected
        self.on_camera_selected = on_camera_selected
        self.on_download = on_download
        self.layout = calculate_layout()
        self.pastmaxx = 0
        self.pastmaxy = 0

        dpg.create_context()
        self._create_mode_window()
        self._create_texture(first_frame)
        self._create_camera_window()
        self._create_graph_window()
        self._create_summary_window()
        self._create_advice_window()

    def setup(self) -> None:
        dpg.setup_dearpygui()
        if hasattr(dpg, "set_global_font_scale"):
            dpg.set_global_font_scale(GUI_FONT_SCALE)
        dpg.create_viewport(
            title=APP_TITLE,
            width=self.layout.viewport_width,
            height=self.layout.viewport_height,
            resizable=True,
            small_icon="icon.ico",
        )
        dpg.show_viewport()
        self._register_resize_handler()
        self.update_layout()

    def cleanup(self) -> None:
        if dpg.is_dearpygui_running():
            dpg.stop_dearpygui()
        dpg.destroy_context()

    def is_running(self) -> bool:
        return dpg.is_dearpygui_running()

    def render_frame(self) -> None:
        dpg.render_dearpygui_frame()

    def stop(self) -> None:
        dpg.stop_dearpygui()

    def show_running_windows(self) -> None:
        dpg.configure_item("camera", show=True)
        dpg.configure_item("graph", show=True)
        dpg.configure_item("advice", show=True)
        dpg.configure_item("mode", show=False)

    def show_summary(self, summary: list) -> None:
        dpg.configure_item("camera", show=False)
        dpg.configure_item("graph", show=False)
        dpg.configure_item("advice", show=False)
        dpg.configure_item("summary", show=True)
        dpg.configure_item("download", show=True)
        self.add_summary_lines(summary)

    def set_text(self, tag: str, value: str) -> None:
        if dpg.does_item_exist(tag):
            dpg.set_value(tag, value)

    def show_side_advice_fields(self, show: bool) -> None:
        for tag in ["shoulders", "arms"]:
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, show=show)

    def add_attempt_time(self, attempt_number: int, length: float) -> None:
        dpg.add_text(
            f"Handstand #{attempt_number} length: {length} seconds",
            parent="advice",
            wrap=max(180, self.layout.advice_width - WINDOW_PADDING),
        )

    def update_graph(self, x_data: list[float], y_data: list[float], y1_data: list[float]) -> None:
        dpg.set_value("line_series", [x_data, y_data])
        dpg.set_value("line_series1", [x_data, y1_data])

    def update_texture(self, image) -> None:
        dpg.set_value("texture_tag", frame_to_texture_data(image))

    def add_summary_lines(self, summary: list) -> None:
        for index, attempt in enumerate(summary):
            if not attempt[0] or not attempt[1]:
                continue
            if self.pastmaxy < max(attempt[1]):
                dpg.set_axis_limits("summary_y_axis", 0, max(attempt[1]))
                self.pastmaxy = max(attempt[1])
            if self.pastmaxx < max(attempt[0]):
                dpg.set_axis_limits("summary_x_axis", 0, max(attempt[0]))
                self.pastmaxx = max(attempt[0])
            tag = f"line_summary_{index}"
            if not dpg.does_item_exist(tag):
                dpg.add_line_series(
                    attempt[0],
                    attempt[1],
                    label=f"Attempt {index + 1}",
                    tag=tag,
                    parent="summary_y_axis",
                )

    def update_layout(self) -> None:
        try:
            width = dpg.get_viewport_client_width()
            height = dpg.get_viewport_client_height()
        except Exception:
            width = self.layout.viewport_width
            height = self.layout.viewport_height

        self.layout = calculate_layout(width, height)
        layout = self.layout

        if dpg.does_item_exist("camera"):
            dpg.configure_item("camera", width=layout.camera_width, height=layout.camera_height, pos=[0, 0])

        if dpg.does_item_exist("camera_image"):
            image_w, image_h = fit_aspect(
                self.frame_width,
                self.frame_height,
                layout.camera_width - WINDOW_PADDING,
                layout.camera_height - 70,
            )
            dpg.configure_item("camera_image", width=image_w, height=image_h)

        if dpg.does_item_exist("graph"):
            dpg.configure_item("graph", width=layout.plot_width, height=layout.plot_height, pos=[layout.camera_width, 0])

        if dpg.does_item_exist("deviation_plot"):
            dpg.configure_item("deviation_plot", width=max(100, layout.plot_width - 10), height=max(100, layout.plot_height - 30))

        if dpg.does_item_exist("advice"):
            dpg.configure_item("advice", width=layout.advice_width, height=layout.advice_height, pos=[layout.camera_width, layout.plot_height])

        for text_tag in ["shoulders", "arms", "feet", "handstand"]:
            if dpg.does_item_exist(text_tag):
                dpg.configure_item(text_tag, wrap=max(180, layout.advice_width - WINDOW_PADDING))

        if dpg.does_item_exist("mode"):
            dpg.configure_item("mode", width=layout.choice_width, height=layout.choice_height, pos=center(layout.choice_height, layout.choice_width, layout.viewport_height, layout.viewport_width))

        if dpg.does_item_exist("front_button"):
            dpg.configure_item("front_button", pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, layout.choice_height, layout.choice_width / 3))
        if dpg.does_item_exist("left_button"):
            dpg.configure_item("left_button", pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, layout.choice_height, layout.choice_width / 3, layout.choice_width / 3))
        if dpg.does_item_exist("right_button"):
            dpg.configure_item("right_button", pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, layout.choice_height, layout.choice_width / 3, layout.choice_width * 2 / 3))
        if dpg.does_item_exist("cameras"):
            dpg.configure_item("cameras", width=max(220, layout.choice_width - (WINDOW_PADDING * 2)), pos=[WINDOW_PADDING, layout.choice_height - 56])

        if dpg.does_item_exist("summary"):
            dpg.configure_item("summary", width=layout.summary_width, height=layout.summary_height, pos=center(layout.summary_height, layout.summary_width, layout.viewport_height, layout.viewport_width))

        if dpg.does_item_exist("summaryplot"):
            dpg.configure_item("summaryplot", width=max(100, layout.summary_width - 20), height=max(100, layout.summary_height - 100))

        if dpg.does_item_exist("download"):
            dpg.configure_item("download", width=BUTTON_WIDTH, height=BUTTON_HEIGHT, pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, BUTTON_HEIGHT, layout.summary_width, 0, layout.summary_height - 80))

    def _create_mode_window(self) -> None:
        layout = self.layout
        with dpg.window(
            label="Select camera and view",
            tag="mode",
            no_close=True,
            no_collapse=True,
            height=layout.choice_height,
            width=layout.choice_width,
            pos=center(layout.choice_height, layout.choice_width, layout.viewport_height, layout.viewport_width),
        ):
            dpg.add_button(label="Front", tag="front_button", height=BUTTON_HEIGHT, width=BUTTON_WIDTH, pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, layout.choice_height, layout.choice_width / 3), callback=lambda: self.on_mode_selected(0))
            dpg.add_button(label="Left", tag="left_button", height=BUTTON_HEIGHT, width=BUTTON_WIDTH, pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, layout.choice_height, layout.choice_width / 3, layout.choice_width / 3), callback=lambda: self.on_mode_selected(1))
            dpg.add_button(label="Right", tag="right_button", height=BUTTON_HEIGHT, width=BUTTON_WIDTH, pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, layout.choice_height, layout.choice_width / 3, layout.choice_width * 2 / 3), callback=lambda: self.on_mode_selected(2))
            dpg.add_combo(self.cameras, tag="cameras", width=max(220, layout.choice_width - (WINDOW_PADDING * 2)), pos=[WINDOW_PADDING, layout.choice_height - 56], callback=lambda sender, value: self.on_camera_selected(int(value)))

    def _create_texture(self, first_frame) -> None:
        texture_data = frame_to_texture_data(first_frame)
        with dpg.texture_registry(show=False):
            dpg.add_raw_texture(first_frame.shape[1], first_frame.shape[0], texture_data, tag="texture_tag", format=dpg.mvFormat_Float_rgb)

    def _create_camera_window(self) -> None:
        layout = self.layout
        with dpg.window(label="Camera feed", no_close=True, no_collapse=True, height=layout.camera_height, width=layout.camera_width, tag="camera", show=False, no_move=True):
            image_w, image_h = fit_aspect(self.frame_width, self.frame_height, layout.camera_width - WINDOW_PADDING, layout.camera_height - 70)
            dpg.add_image("texture_tag", tag="camera_image", width=image_w, height=image_h)

    def _create_graph_window(self) -> None:
        layout = self.layout
        with dpg.window(label="Stability graph", no_close=True, no_collapse=True, height=layout.plot_height, width=layout.plot_width, no_move=True, no_scrollbar=True, no_scroll_with_mouse=True, pos=[layout.camera_width, 0], tag="graph", show=False):
            with dpg.plot(label="Deviation graph", tag="deviation_plot", height=layout.plot_height - 30, width=layout.plot_width - 10, pos=[0, 0]):
                dpg.add_plot_legend()
                dpg.add_plot_axis(dpg.mvXAxis, label="time", auto_fit=True)
                y_axis = dpg.add_plot_axis(dpg.mvYAxis, label="deviation", auto_fit=True, tag="deviation_y_axis")
                dpg.add_line_series([], [], label="deviation-x", tag="line_series", parent=y_axis)
                dpg.add_line_series([], [], label="deviation-y", tag="line_series1", parent=y_axis)

    def _create_summary_window(self) -> None:
        layout = self.layout
        with dpg.window(label="Summary", no_close=True, no_collapse=True, height=layout.summary_height, width=layout.summary_width, pos=center(layout.summary_height, layout.summary_width, layout.viewport_height, layout.viewport_width), no_move=True, no_scrollbar=True, no_scroll_with_mouse=True, tag="summary", show=False):
            with dpg.plot(label="Summary plot", tag="summaryplot", height=layout.summary_height - 100, width=layout.summary_width - 20, pos=center(layout.summary_height - 100, layout.summary_width - 20, layout.summary_height, layout.summary_width, 0, -20)):
                dpg.add_plot_legend()
                dpg.add_plot_axis(dpg.mvXAxis, label="time", tag="summary_x_axis")
                dpg.set_axis_limits("summary_x_axis", 0, 1)
                dpg.add_plot_axis(dpg.mvYAxis, label="deviation", tag="summary_y_axis")
                dpg.set_axis_limits("summary_y_axis", 0, 1)

            dpg.add_button(label="Save video", height=BUTTON_HEIGHT, width=BUTTON_WIDTH, pos=center(BUTTON_HEIGHT, BUTTON_WIDTH, BUTTON_HEIGHT, layout.summary_width, 0, layout.summary_height - 80), tag="download", show=False, callback=lambda: self.on_download())

    def _create_advice_window(self) -> None:
        layout = self.layout
        with dpg.window(label="Advice", no_close=True, no_collapse=True, height=layout.advice_height, width=layout.advice_width, no_move=True, pos=[layout.camera_width, layout.plot_height], tag="advice", show=False):
            dpg.add_text("Evaluating...", tag="shoulders", wrap=layout.advice_width - WINDOW_PADDING)
            dpg.add_text("Evaluating...", tag="arms", wrap=layout.advice_width - WINDOW_PADDING)
            dpg.add_text("Evaluating...", tag="feet", wrap=layout.advice_width - WINDOW_PADDING)
            dpg.add_text("Handstand not found", tag="handstand", wrap=layout.advice_width - WINDOW_PADDING)
            dpg.add_button(label="End session", height=BUTTON_HEIGHT, width=BUTTON_WIDTH, callback=lambda: self.on_mode_selected(3))

    def _register_resize_handler(self) -> None:
        if hasattr(dpg, "add_viewport_resize_handler"):
            with dpg.handler_registry():
                dpg.add_viewport_resize_handler(callback=lambda *args: self.update_layout())
        elif hasattr(dpg, "set_viewport_resize_callback"):
            dpg.set_viewport_resize_callback(lambda *args: self.update_layout())
