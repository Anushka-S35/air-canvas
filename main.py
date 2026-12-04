#!/usr/bin/env python3
"""
AIR CANVAS
----------
A real-time hand-gesture and mouse drawing application built with
OpenCV, MediaPipe, and NumPy featuring a dark-purple UI.

Gestures:
    * Index finger only raised   -> DRAW mode (draw / place shapes)
    * Index + Middle raised      -> SELECT mode (hover UI buttons & palette)
    * Open palm (4 fingers up)   -> CLEAR the canvas

Keyboard:
    1-6       -> Select tool (Colour, Pen, Pencil, Brush Size, Shapes, Eraser)
    c         -> Clear canvas
    z / u     -> Undo
    y / r     -> Redo
    v         -> Toggle camera feed on/off
    Tab       -> Toggle sidebar
    + / -     -> Increase / decrease brush thickness
    q / ESC   -> Quit
"""

import sys
import time

import cv2
import mediapipe as mp
import numpy as np

# Theme colors (BGR)
THEME_BG = (16, 13, 29)
THEME_SIDEBAR = (25, 20, 42)
THEME_PANEL = (36, 27, 57)
THEME_PRIMARY = (155, 123, 255)
THEME_LIGHT = (197, 179, 255)
THEME_ACCENT = (117, 82, 199)
THEME_BUTTON_HOVER = (145, 105, 235)
THEME_TEXT = (240, 235, 255)
THEME_SUCCESS = (0, 255, 0)
THEME_WARNING = (0, 165, 255)
THEME_DANGER = (107, 107, 255)

NAV_HEIGHT = 60
HUD_HEIGHT = 36
SIDEBAR_WIDTH_EXPANDED = 220
SIDEBAR_WIDTH_COLLAPSED = 60
GESTURE_COOLDOWN = 0.55
CLEAR_COOLDOWN = 1.0
MAX_BRUSH = 100
MAX_HISTORY = 20
WINDOW_NAME = "Air Canvas"


class AirCanvas:
    def __init__(self, camera_id: int = 0, width: int = 1280, height: int = 800):
        self.camera_id = camera_id
        self.width = width
        self.height = height

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Webcam (graceful fallback to mouse canvas if camera is unavailable)
        self.cap = cv2.VideoCapture(camera_id)
        self.camera_available = self.cap.isOpened()
        self.camera_on = False
        if self.camera_available:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            for _ in range(10):
                ret, _ = self.cap.read()
                if ret:
                    self.camera_on = True
                    break
                time.sleep(0.05)
            if not self.camera_on:
                self.cap.release()
                self.camera_available = False

        # Canvas & history state
        self.canvas = None
        self.canvas_mask = None
        self.undo_stack = []
        self.redo_stack = []
        self.prev_point = None
        self.stroke_active = False

        # Tool & color state
        self.palette = self._init_palette()
        self.palette_r = 18
        self.draw_color = (255, 0, 0)  # Blue (BGR)
        self.brush_thickness = 6
        self.pencil_thickness = 2
        self.selected_tool = "pen"
        self.selected_shape = "triangle"
        self.shape_start = None
        self.shape_end = None
        self.show_palette = True

        # UI layout state
        self.sidebar_expanded = True
        self.sidebar_width = SIDEBAR_WIDTH_EXPANDED
        self.nav_hover = None
        self.toggle_hover = False
        self.tool_hover = None
        self.palette_hover = None
        self.subbar_hover = None

        # Hitbox caches updated on draw
        self._nav_hitboxes = []
        self._toggle_hitbox = None
        self._tool_hitboxes = []
        self._palette_hitboxes = []
        self._subbar_hitboxes = []

        # Detection throttling
        self.detect_every_n = 2
        self.frame_counter = 0
        self.cached_landmarks = None
        self.cached_handedness = None

        # Cooldowns & HUD
        self.prev_time = 0.0
        self.fps = 0.0
        self.last_clear_time = 0.0
        self.last_ui_action_time = 0.0
        if self.camera_available:
            self.status = "No hand detected"
            self.status_color = THEME_DANGER
        else:
            self.status = "Camera unavailable - Mouse draw mode"
            self.status_color = THEME_WARNING

        # Mouse state
        self.mouse_down = False
        self.mouse_pos = None

    @staticmethod
    def _init_palette():
        return [
            ("R", (0, 0, 255)),
            ("B", (255, 0, 0)),
            ("G", (0, 255, 0)),
            ("Y", (0, 255, 255)),
            ("P", (255, 0, 255)),
            ("PK", (203, 192, 255)),
            ("O", (0, 165, 255)),
            ("W", (255, 255, 255)),
            ("Bl", (0, 0, 0)),
        ]

    @staticmethod
    def _colors_equal(c1, c2):
        return (
            abs(c1[0] - c2[0]) <= 5
            and abs(c1[1] - c2[1]) <= 5
            and abs(c1[2] - c2[2]) <= 5
        )

    @staticmethod
    def _is_light(color):
        return sum(color) > 350

    def _ensure_canvas(self, h: int, w: int):
        if self.canvas is None or self.canvas.shape[:2] != (h, w):
            self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
            self.canvas_mask = np.zeros((h, w), dtype=np.uint8)
            self.undo_stack.clear()
            self.redo_stack.clear()

    def _save_undo_state(self):
        if self.canvas is None or self.canvas_mask is None:
            return
        self.undo_stack.append((self.canvas.copy(), self.canvas_mask.copy()))
        if len(self.undo_stack) > MAX_HISTORY:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self):
        if not self.undo_stack:
            self.status = "Nothing to undo"
            self.status_color = THEME_WARNING
            return
        self.redo_stack.append((self.canvas.copy(), self.canvas_mask.copy()))
        self.canvas, self.canvas_mask = self.undo_stack.pop()
        self.prev_point = None
        self.status = "Undo"
        self.status_color = THEME_LIGHT

    def redo(self):
        if not self.redo_stack:
            self.status = "Nothing to redo"
            self.status_color = THEME_WARNING
            return
        self.undo_stack.append((self.canvas.copy(), self.canvas_mask.copy()))
        self.canvas, self.canvas_mask = self.redo_stack.pop()
        self.prev_point = None
        self.status = "Redo"
        self.status_color = THEME_LIGHT

    def clear_canvas(self):
        if self.canvas is None:
            return
        self._save_undo_state()
        self.canvas[:] = 0
        self.canvas_mask[:] = 0
        self.prev_point = None
        self.shape_start = None
        self.shape_end = None
        self.status = "Canvas cleared"
        self.status_color = THEME_SUCCESS

    def toggle_camera(self):
        if not self.camera_available:
            self.cap = cv2.VideoCapture(self.camera_id)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                ret, _ = self.cap.read()
                if ret:
                    self.camera_available = True
                    self.camera_on = True
                    self.status = "Camera ON"
                    self.status_color = THEME_SUCCESS
                    return
                self.cap.release()
            self.camera_on = False
            self.status = "Camera unavailable (check permissions)"
            self.status_color = THEME_DANGER
            return

        self.camera_on = not self.camera_on
        self.status = "Camera ON" if self.camera_on else "Camera OFF (canvas mode)"
        self.status_color = THEME_SUCCESS if self.camera_on else THEME_LIGHT

    def toggle_sidebar(self):
        self.sidebar_expanded = not self.sidebar_expanded
        self.sidebar_width = (
            SIDEBAR_WIDTH_EXPANDED if self.sidebar_expanded else SIDEBAR_WIDTH_COLLAPSED
        )

    def _active_thickness(self) -> int:
        if self.selected_tool == "pencil":
            return self.pencil_thickness
        if self.selected_tool == "eraser":
            return max(12, self.brush_thickness * 2)
        return self.brush_thickness

    def _draw_segment(self, p1, p2):
        thickness = self._active_thickness()
        if self.selected_tool == "eraser":
            cv2.line(self.canvas, p1, p2, (0, 0, 0), thickness, cv2.LINE_AA)
            cv2.line(self.canvas_mask, p1, p2, 0, thickness, cv2.LINE_AA)
        else:
            cv2.line(self.canvas, p1, p2, self.draw_color, thickness, cv2.LINE_AA)
            cv2.line(self.canvas_mask, p1, p2, 255, thickness, cv2.LINE_AA)

    def _draw_shape_on(self, img, mask, p1, p2, color, thickness):
        if p1 is None or p2 is None:
            return
        if self.selected_shape == "triangle":
            x_min, x_max = min(p1[0], p2[0]), max(p1[0], p2[0])
            y_min, y_max = min(p1[1], p2[1]), max(p1[1], p2[1])
            pts = np.array(
                [
                    [(x_min + x_max) // 2, y_min],
                    [x_min, y_max],
                    [x_max, y_max],
                ],
                dtype=np.int32,
            )
            cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)
            if mask is not None:
                cv2.polylines(mask, [pts], True, 255, thickness, cv2.LINE_AA)
        elif self.selected_shape == "square":
            side = max(abs(p2[0] - p1[0]), abs(p2[1] - p1[1]))
            sx = 1 if p2[0] >= p1[0] else -1
            sy = 1 if p2[1] >= p1[1] else -1
            q2 = (p1[0] + sx * side, p1[1] + sy * side)
            cv2.rectangle(img, p1, q2, color, thickness, cv2.LINE_AA)
            if mask is not None:
                cv2.rectangle(mask, p1, q2, 255, thickness, cv2.LINE_AA)
        elif self.selected_shape == "rect":
            cv2.rectangle(img, p1, p2, color, thickness, cv2.LINE_AA)
            if mask is not None:
                cv2.rectangle(mask, p1, p2, 255, thickness, cv2.LINE_AA)
        elif self.selected_shape == "circle":
            radius = int(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            if radius > 1:
                cv2.circle(img, p1, radius, color, thickness, cv2.LINE_AA)
                if mask is not None:
                    cv2.circle(mask, p1, radius, 255, thickness, cv2.LINE_AA)

    def _commit_shape(self):
        if self.shape_start is not None and self.shape_end is not None:
            self._save_undo_state()
            self._draw_shape_on(
                self.canvas,
                self.canvas_mask,
                self.shape_start,
                self.shape_end,
                self.draw_color,
                self.brush_thickness,
            )
            self.status = f"Drew {self.selected_shape}"
            self.status_color = THEME_SUCCESS
        self.shape_start = None
        self.shape_end = None

    def _in_canvas_area(self, point) -> bool:
        if point is None:
            return False
        x, y = point
        top_limit = NAV_HEIGHT + (55 if self.show_palette else 8)
        if self.selected_tool in ("shapes", "brush size"):
            top_limit += 44
        return x > self.sidebar_width and top_limit < y < (self.height - HUD_HEIGHT)

    # ------------------------------------------------------------------ #
    # UI Rendering
    # ------------------------------------------------------------------ #
    def draw_top_nav(self, frame):
        h, w = frame.shape[:2]
        sw = self.sidebar_width
        cv2.rectangle(frame, (sw, 0), (w, NAV_HEIGHT), THEME_PANEL, -1)
        cv2.rectangle(frame, (sw, NAV_HEIGHT - 2), (w, NAV_HEIGHT), THEME_PRIMARY, -1)

        title_x = sw + 20
        title_font = cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC
        if w - sw > 580:
            # Subtle shadow + crisp title in light maroon header bar
            cv2.putText(
                frame,
                "Air Canvas",
                (title_x + 2, 41),
                title_font,
                0.95,
                THEME_BG,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Air Canvas",
                (title_x, 39),
                title_font,
                0.95,
                THEME_LIGHT,
                2,
                cv2.LINE_AA,
            )
            start_x = title_x + 205
        else:
            start_x = title_x

        btn_w = 74
        gap = 10
        y1, y2 = 12, NAV_HEIGHT - 12
        buttons = [
            ("Undo", "undo"),
            ("Redo", "redo"),
            ("Clear", "clear"),
            ("Cam", "cam"),
        ]
        self._nav_hitboxes = []
        for i, (label, action) in enumerate(buttons):
            x1 = start_x + i * (btn_w + gap)
            x2 = x1 + btn_w
            if x2 > w - 85:
                break
            nav_id = f"nav_{i}"
            is_hover = self.nav_hover == nav_id
            fill = THEME_BUTTON_HOVER if is_hover else THEME_SIDEBAR
            cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), THEME_PRIMARY if is_hover else THEME_ACCENT, 1)
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            tx = x1 + (btn_w - text_size[0]) // 2
            ty = y1 + ((y2 - y1) + text_size[1]) // 2
            cv2.putText(
                frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, THEME_TEXT, 1, cv2.LINE_AA
            )
            self._nav_hitboxes.append((x1, y1, x2, y2, nav_id, action))

        cam_x = min(w - 60, start_x + len(self._nav_hitboxes) * (btn_w + gap) + 14)
        cam_color = THEME_SUCCESS if self.camera_on else THEME_DANGER
        cv2.circle(frame, (cam_x, NAV_HEIGHT // 2), 7, cam_color, -1)
        cv2.putText(
            frame,
            "ON" if self.camera_on else "OFF",
            (cam_x + 14, NAV_HEIGHT // 2 + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            THEME_TEXT,
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_tool_icon(frame, tool_key: str, cx: int, cy: int, color):
        """Draw a crisp vector symbol for each sidebar tool centered at (cx, cy)."""
        if tool_key == "colour":
            cv2.circle(frame, (cx, cy), 10, color, 1, cv2.LINE_AA)
            cv2.circle(frame, (cx - 4, cy - 2), 3, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + 4, cy - 2), 3, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy + 4), 3, (255, 165, 0), -1, cv2.LINE_AA)
        elif tool_key == "pen":
            # Diagonal fountain-pen nib + body
            cv2.line(frame, (cx - 7, cy + 7), (cx + 7, cy - 7), color, 3, cv2.LINE_AA)
            nib = np.array(
                [[cx - 9, cy + 9], [cx - 8, cy + 3], [cx - 3, cy + 8]], dtype=np.int32
            )
            cv2.fillPoly(frame, [nib], color)
        elif tool_key == "pencil":
            # Thin diagonal pencil shaft with triangular wood tip & cap
            cv2.line(frame, (cx - 5, cy + 5), (cx + 6, cy - 6), color, 2, cv2.LINE_AA)
            cv2.line(frame, (cx + 5, cy - 5), (cx + 8, cy - 8), (180, 130, 255), 3, cv2.LINE_AA)
            tip = np.array(
                [[cx - 9, cy + 9], [cx - 7, cy + 3], [cx - 3, cy + 7]], dtype=np.int32
            )
            cv2.polylines(frame, [tip], True, color, 1, cv2.LINE_AA)
        elif tool_key == "brush size":
            # Increasing dot sizes from left to right
            cv2.circle(frame, (cx - 8, cy + 2), 2, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx - 1, cy + 1), 4, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + 8, cy), 6, color, -1, cv2.LINE_AA)
        elif tool_key == "shapes":
            # Overlapping triangle and square
            tri = np.array(
                [[cx - 3, cy - 9], [cx - 10, cy + 4], [cx + 4, cy + 4]], dtype=np.int32
            )
            cv2.polylines(frame, [tri], True, color, 2, cv2.LINE_AA)
            cv2.rectangle(frame, (cx, cy - 1), (cx + 10, cy + 9), color, 2, cv2.LINE_AA)
        elif tool_key == "eraser":
            # Tilted rectangular eraser block with divider
            pts = np.array(
                [
                    [cx - 8, cy + 3],
                    [cx + 1, cy - 7],
                    [cx + 9, cy - 1],
                    [cx, cy + 9],
                ],
                dtype=np.int32,
            )
            cv2.polylines(frame, [pts], True, color, 2, cv2.LINE_AA)
            cv2.line(frame, (cx - 4, cy - 2), (cx + 4, cy + 4), color, 1, cv2.LINE_AA)

    def draw_sidebar(self, frame):
        h, _ = frame.shape[:2]
        w = self.sidebar_width
        cv2.rectangle(frame, (0, 0), (w, h), THEME_SIDEBAR, -1)
        cv2.rectangle(frame, (w - 3, 0), (w, h), THEME_PRIMARY, -1)
        cv2.rectangle(frame, (0, 0), (w - 3, NAV_HEIGHT), THEME_PANEL, -1)
        cv2.rectangle(frame, (0, NAV_HEIGHT - 2), (w - 3, NAV_HEIGHT), THEME_PRIMARY, -1)

        if self.sidebar_expanded:
            cv2.putText(
                frame,
                "TOOLS",
                (16, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                THEME_TEXT,
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "TLS",
                (11, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                THEME_TEXT,
                2,
                cv2.LINE_AA,
            )

        # Minimize / Maximize toggle button above the Colour menu
        toggle_h = 36
        ty1 = NAV_HEIGHT + 10
        ty2 = ty1 + toggle_h
        tx1, tx2 = 6, w - 8
        bg_color = THEME_BUTTON_HOVER if self.toggle_hover else THEME_ACCENT
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), bg_color, -1)
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), THEME_TEXT, 1)
        toggle_label = "<< Minimize" if self.sidebar_expanded else ">>"
        ts = cv2.getTextSize(toggle_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        lx = tx1 + ((tx2 - tx1) - ts[0]) // 2
        ly = ty1 + ((ty2 - ty1) + ts[1]) // 2
        cv2.putText(
            frame,
            toggle_label,
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            THEME_TEXT,
            1,
            cv2.LINE_AA,
        )
        self._toggle_hitbox = (tx1, ty1, tx2, ty2)

        tools = [
            ("Colour", THEME_LIGHT),
            ("Pen", THEME_PRIMARY),
            ("Pencil", THEME_ACCENT),
            ("Brush Size", THEME_LIGHT),
            ("Shapes", THEME_LIGHT),
            ("Eraser", THEME_WARNING),
        ]
        y_start = ty2 + 12
        gap = 52
        max_tool_y = h - 10
        self._tool_hitboxes = []
        for i, (name, accent_color) in enumerate(tools):
            y1 = y_start + i * gap
            y2 = y1 + 42
            if y2 > max_tool_y:
                break
            tool_key = name.lower()
            is_selected = self.selected_tool == tool_key
            is_hover = self.tool_hover == tool_key

            if is_selected:
                cv2.rectangle(frame, (6, y1), (w - 8, y2), THEME_LIGHT, -1)
                cv2.rectangle(frame, (6, y1), (w - 8, y2), accent_color, 2)
                txt_color = THEME_BG
            elif is_hover:
                cv2.rectangle(frame, (6, y1), (w - 8, y2), THEME_BUTTON_HOVER, -1)
                cv2.rectangle(frame, (6, y1), (w - 8, y2), THEME_LIGHT, 1)
                txt_color = THEME_TEXT
            else:
                cv2.rectangle(frame, (6, y1), (w - 8, y2), THEME_PANEL, -1)
                cv2.rectangle(frame, (6, y1), (w - 8, y2), THEME_ACCENT, 1)
                txt_color = THEME_TEXT

            icon_cy = (y1 + y2) // 2
            if self.sidebar_expanded:
                self._draw_tool_icon(frame, tool_key, 26, icon_cy, txt_color)
                cv2.putText(
                    frame, name, (50, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1, cv2.LINE_AA
                )
            else:
                self._draw_tool_icon(frame, tool_key, (w - 2) // 2, icon_cy, txt_color)
            self._tool_hitboxes.append((6, y1, w - 8, y2, tool_key))

    def draw_color_palette(self, frame):
        self._palette_hitboxes = []
        if not self.show_palette:
            return
        _, w = frame.shape[:2]
        y = NAV_HEIGHT + 12
        x_start = self.sidebar_width + 18
        r = self.palette_r

        for i, (label, color) in enumerate(self.palette):
            cx = x_start + i * (r * 2 + 10) + r
            cy = y + r
            if cx + r > w - 16:
                break
            is_selected = (
                self.selected_tool != "eraser" and self._colors_equal(self.draw_color, color)
            )
            is_hover = self.palette_hover == i

            cv2.circle(frame, (cx, cy), r, color, -1)
            if is_selected:
                cv2.circle(frame, (cx, cy), r + 4, THEME_PRIMARY, 3)
            elif is_hover:
                cv2.circle(frame, (cx, cy), r + 3, THEME_LIGHT, 2)
            else:
                cv2.circle(frame, (cx, cy), r, THEME_PANEL, 1)

            txt_color = (0, 0, 0) if self._is_light(color) else (255, 255, 255)
            ts = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
            cv2.putText(
                frame,
                label,
                (cx - ts[0] // 2, cy + ts[1] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                txt_color,
                1,
                cv2.LINE_AA,
            )
            self._palette_hitboxes.append((cx, cy, r + 4, i))

    def draw_contextual_subbar(self, frame):
        self._subbar_hitboxes = []
        x_start = self.sidebar_width + 18
        y1 = NAV_HEIGHT + (56 if self.show_palette else 12)
        y2 = y1 + 32

        if self.selected_tool == "shapes":
            items = [
                ("Triangle", "shape:triangle"),
                ("Square", "shape:square"),
                ("Circle", "shape:circle"),
                ("Rect", "shape:rect"),
            ]
            x = x_start
            for label, action in items:
                bw = 84
                is_active = self.selected_shape == action.split(":")[1]
                is_hover = self.subbar_hover == action
                fill = THEME_PRIMARY if is_active else (THEME_BUTTON_HOVER if is_hover else THEME_PANEL)
                cv2.rectangle(frame, (x, y1), (x + bw, y2), fill, -1)
                cv2.rectangle(frame, (x, y1), (x + bw, y2), THEME_ACCENT, 1)
                txt_col = THEME_BG if is_active else THEME_TEXT
                ts = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
                tx = x + (bw - ts[0]) // 2
                cv2.putText(
                    frame, label, (tx, y1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_col, 1, cv2.LINE_AA
                )
                self._subbar_hitboxes.append((x, y1, x + bw, y2, action))
                x += bw + 10

        elif self.selected_tool == "brush size":
            items = [
                ("-", "brush:dec"),
                ("+", "brush:inc"),
                ("3px", "brush:3"),
                ("8px", "brush:8"),
                ("16px", "brush:16"),
                ("32px", "brush:32"),
            ]
            x = x_start
            for label, action in items:
                bw = 54
                is_hover = self.subbar_hover == action
                fill = THEME_BUTTON_HOVER if is_hover else THEME_PANEL
                cv2.rectangle(frame, (x, y1), (x + bw, y2), fill, -1)
                cv2.rectangle(frame, (x, y1), (x + bw, y2), THEME_ACCENT, 1)
                cv2.putText(
                    frame, label, (x + 10, y1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, THEME_TEXT, 1, cv2.LINE_AA
                )
                self._subbar_hitboxes.append((x, y1, x + bw, y2, action))
                x += bw + 8
            cv2.putText(
                frame,
                f"Current: {self.brush_thickness}px",
                (x + 8, y1 + 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                THEME_LIGHT,
                1,
                cv2.LINE_AA,
            )

    def draw_hud(self, frame, mode: str):
        h, w = frame.shape[:2]
        sw = self.sidebar_width
        cv2.rectangle(frame, (sw, h - HUD_HEIGHT), (w, h), THEME_BG, -1)
        cv2.rectangle(frame, (sw, h - HUD_HEIGHT), (w, h - HUD_HEIGHT + 2), THEME_PRIMARY, -1)

        info = (
            f"FPS: {self.fps:4.1f}  |  Mode: {mode}  |  Tool: {self.selected_tool.title()}  |  "
            f"Brush: {self._active_thickness()}px  |  {self.status}"
        )
        cv2.putText(
            frame,
            info,
            (sw + 14, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            THEME_TEXT,
            1,
            cv2.LINE_AA,
        )

    # ------------------------------------------------------------------ #
    # Hit Testing & Actions
    # ------------------------------------------------------------------ #
    def _update_hover_state(self, point):
        self.nav_hover = None
        self.toggle_hover = False
        self.tool_hover = None
        self.palette_hover = None
        self.subbar_hover = None
        if point is None:
            return None

        px, py = point
        if self._toggle_hitbox:
            x1, y1, x2, y2 = self._toggle_hitbox
            if x1 <= px <= x2 and y1 <= py <= y2:
                self.toggle_hover = True
                return ("toggle", None)

        for x1, y1, x2, y2, nav_id, action in self._nav_hitboxes:
            if x1 <= px <= x2 and y1 <= py <= y2:
                self.nav_hover = nav_id
                return ("nav", action)

        for x1, y1, x2, y2, tool_key in self._tool_hitboxes:
            if x1 <= px <= x2 and y1 <= py <= y2:
                self.tool_hover = tool_key
                return ("tool", tool_key)

        for cx, cy, r, idx in self._palette_hitboxes:
            if (px - cx) ** 2 + (py - cy) ** 2 <= r ** 2:
                self.palette_hover = idx
                return ("palette", idx)

        for x1, y1, x2, y2, action in self._subbar_hitboxes:
            if x1 <= px <= x2 and y1 <= py <= y2:
                self.subbar_hover = action
                return ("subbar", action)

        return None

    def _trigger_ui_target(self, target):
        if target is None:
            return False
        kind, payload = target
        if kind == "toggle":
            self.toggle_sidebar()
            return True
        if kind == "nav":
            if payload == "undo":
                self.undo()
            elif payload == "redo":
                self.redo()
            elif payload == "clear":
                self.clear_canvas()
            elif payload == "cam":
                self.toggle_camera()
            return True
        if kind == "tool":
            if payload == "colour":
                self.show_palette = not self.show_palette
                self.status = "Palette shown" if self.show_palette else "Palette hidden"
                self.status_color = THEME_LIGHT
            else:
                self.selected_tool = payload
                self.status = f"Tool: {payload.title()}"
                self.status_color = THEME_PRIMARY
            return True
        if kind == "palette":
            label, color = self.palette[payload]
            self.draw_color = color
            if self.selected_tool == "eraser":
                self.selected_tool = "pen"
            self.status = f"Color: {label}"
            self.status_color = color
            return True
        if kind == "subbar":
            if payload.startswith("shape:"):
                self.selected_shape = payload.split(":")[1]
                self.status = f"Shape: {self.selected_shape}"
                self.status_color = THEME_LIGHT
            elif payload == "brush:dec":
                self.brush_thickness = max(1, self.brush_thickness - 2)
            elif payload == "brush:inc":
                self.brush_thickness = min(MAX_BRUSH, self.brush_thickness + 2)
            elif payload.startswith("brush:"):
                self.brush_thickness = int(payload.split(":")[1])
            return True
        return False

    # ------------------------------------------------------------------ #
    # Mouse & Hand Tracking
    # ------------------------------------------------------------------ #
    def _on_mouse(self, event, x, y, flags, param):
        self.mouse_pos = (x, y)
        self._update_hover_state(self.mouse_pos)

        if event == cv2.EVENT_LBUTTONDOWN:
            target = self._update_hover_state((x, y))
            if target is not None:
                self._trigger_ui_target(target)
                return
            if self._in_canvas_area((x, y)):
                self.mouse_down = True
                if self.selected_tool == "shapes":
                    self.shape_start = (x, y)
                    self.shape_end = (x, y)
                else:
                    self._save_undo_state()
                    self.prev_point = (x, y)
                    self._draw_segment((x, y), (x, y))

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.mouse_down:
                if self.selected_tool == "shapes":
                    self.shape_end = (x, y)
                elif self._in_canvas_area((x, y)):
                    if self.prev_point is not None:
                        self._draw_segment(self.prev_point, (x, y))
                    self.prev_point = (x, y)
                else:
                    self.prev_point = None

        elif event == cv2.EVENT_LBUTTONUP:
            if self.mouse_down:
                if self.selected_tool == "shapes":
                    self.shape_end = (x, y)
                    self._commit_shape()
                self.mouse_down = False
                self.prev_point = None

    @staticmethod
    def fingers_up(hand_landmarks, handedness) -> list:
        """Return [thumb, index, middle, ring, pinky] booleans."""
        lm = hand_landmarks.landmark
        fingers = []

        thumb_tip_x = lm[4].x
        thumb_ip_x = lm[3].x
        label = handedness.classification[0].label
        if label == "Right":
            fingers.append(thumb_tip_x < thumb_ip_x)
        else:
            fingers.append(thumb_tip_x > thumb_ip_x)

        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            fingers.append(lm[tip].y < lm[pip].y)
        return fingers

    @staticmethod
    def _fit_frame(img, target_w: int, target_h: int):
        ih, iw = img.shape[:2]
        if (iw, ih) == (target_w, target_h):
            return img
        scale = max(target_w / iw, target_h / ih)
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = (nw - target_w) // 2
        y0 = (nh - target_h) // 2
        return resized[y0 : y0 + target_h, x0 : x0 + target_w]

    # ------------------------------------------------------------------ #
    # Main Loop
    # ------------------------------------------------------------------ #
    def run(self):
        print("[INFO] Air Canvas started. Press 'q' or ESC to quit.")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
        cv2.resizeWindow(WINDOW_NAME, self.width, self.height)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)

        try:
            while True:
                if self.camera_available and self.cap is not None and self.cap.isOpened():
                    ret, cam_frame = self.cap.read()
                    if not ret:
                        cam_frame = None
                else:
                    cam_frame = None

                h, w = self.height, self.width
                if cam_frame is not None:
                    cam_frame = cv2.flip(cam_frame, 1)
                    cam_frame = self._fit_frame(cam_frame, w, h)
                    frame = (
                        cam_frame.copy()
                        if self.camera_on
                        else np.full((h, w, 3), THEME_BG, dtype=np.uint8)
                    )
                else:
                    frame = np.full((h, w, 3), THEME_BG, dtype=np.uint8)

                self._ensure_canvas(h, w)

                index_tip = None
                mode = "MOUSE" if not self.camera_available else "IDLE"

                if cam_frame is not None:
                    self.frame_counter += 1
                    if self.frame_counter % self.detect_every_n == 0:
                        rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
                        rgb.flags.writeable = False
                        results = self.hands.process(rgb)
                        rgb.flags.writeable = True
                        if results.multi_hand_landmarks and results.multi_handedness:
                            self.cached_landmarks = results.multi_hand_landmarks
                            self.cached_handedness = results.multi_handedness
                        else:
                            self.cached_landmarks = None
                            self.cached_handedness = None

                    if self.cached_landmarks and self.cached_handedness:
                        hand_landmarks = self.cached_landmarks[0]
                        handedness = self.cached_handedness[0]
                        fingers = self.fingers_up(hand_landmarks, handedness)
                        index_tip = (
                            int(hand_landmarks.landmark[8].x * w),
                            int(hand_landmarks.landmark[8].y * h),
                        )

                        if self.camera_on:
                            self.mp_draw.draw_landmarks(
                                frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                            )

                        four_fingers = all(fingers[1:])
                        now = time.time()

                        if four_fingers:
                            mode = "CLEAR"
                            if self.stroke_active:
                                self.stroke_active = False
                            if self.selected_tool == "shapes" and self.shape_start is not None:
                                self._commit_shape()
                            self.prev_point = None
                            if now - self.last_clear_time > CLEAR_COOLDOWN:
                                self.clear_canvas()
                                self.last_clear_time = now
                        elif fingers[1] and fingers[2]:
                            mode = "SELECT"
                            if self.stroke_active:
                                self.stroke_active = False
                            if self.selected_tool == "shapes" and self.shape_start is not None:
                                self._commit_shape()
                            self.prev_point = None
                            self.status = "SELECT MODE"
                            self.status_color = THEME_LIGHT
                            target = self._update_hover_state(index_tip)
                            if target is not None and (now - self.last_ui_action_time) > GESTURE_COOLDOWN:
                                if self._trigger_ui_target(target):
                                    self.last_ui_action_time = now
                        elif fingers[1] and not fingers[2]:
                            mode = "DRAW"
                            self.status = "DRAW MODE"
                            self.status_color = THEME_SUCCESS
                            if self._in_canvas_area(index_tip):
                                if self.selected_tool == "shapes":
                                    if self.shape_start is None:
                                        self.shape_start = index_tip
                                    self.shape_end = index_tip
                                else:
                                    if not self.stroke_active:
                                        self._save_undo_state()
                                        self.stroke_active = True
                                    if self.prev_point is not None:
                                        self._draw_segment(self.prev_point, index_tip)
                                    else:
                                        self._draw_segment(index_tip, index_tip)
                                    self.prev_point = index_tip
                            else:
                                self.prev_point = None
                        else:
                            mode = "IDLE"
                            if self.stroke_active:
                                self.stroke_active = False
                            if self.selected_tool == "shapes" and self.shape_start is not None:
                                self._commit_shape()
                            self.prev_point = None
                            self.status = "Hand detected"
                            self.status_color = THEME_SUCCESS
                    else:
                        if self.stroke_active:
                            self.stroke_active = False
                        if self.selected_tool == "shapes" and self.shape_start is not None:
                            self._commit_shape()
                        self.prev_point = None
                        if not self.mouse_down:
                            self.status = "No hand detected"
                            self.status_color = THEME_DANGER

                # Blend persistent canvas onto display frame
                fg = self.canvas_mask > 0
                frame[fg] = self.canvas[fg]

                # Live shape preview
                if self.selected_tool == "shapes" and self.shape_start and self.shape_end:
                    self._draw_shape_on(
                        frame, None, self.shape_start, self.shape_end, self.draw_color, self.brush_thickness
                    )

                # FPS
                curr_time = time.time()
                self.fps = 1.0 / (curr_time - self.prev_time) if self.prev_time else 0.0
                self.prev_time = curr_time

                # Draw UI chrome
                self.draw_top_nav(frame)
                self.draw_sidebar(frame)
                self.draw_color_palette(frame)
                self.draw_contextual_subbar(frame)
                self.draw_hud(frame, mode)

                # Cursor indicator
                cursor_pt = index_tip if index_tip is not None else self.mouse_pos
                if cursor_pt is not None:
                    cursor_col = THEME_WARNING if self.selected_tool == "eraser" else self.draw_color
                    cv2.circle(frame, cursor_pt, 8, cursor_col, cv2.FILLED)
                    cv2.circle(frame, cursor_pt, 13, THEME_TEXT, 2)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    self.clear_canvas()
                elif key in (ord("z"), ord("u")):
                    self.undo()
                elif key in (ord("y"), ord("r")):
                    self.redo()
                elif key == ord("v"):
                    self.toggle_camera()
                elif key == 9:  # Tab
                    self.toggle_sidebar()
                elif key in (ord("+"), ord("=")):
                    self.brush_thickness = min(MAX_BRUSH, self.brush_thickness + 2)
                elif key in (ord("-"), ord("_")):
                    self.brush_thickness = max(1, self.brush_thickness - 2)
                elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6")):
                    idx = int(chr(key)) - 1
                    if idx < len(self._tool_hitboxes):
                        self._trigger_ui_target(("tool", self._tool_hitboxes[idx][4]))

                # Exit cleanly if user closes the window via titlebar button
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()
            print("[INFO] Application closed.")


def main():
    try:
        app = AirCanvas()
        app.run()
    except RuntimeError as err:
        print(f"[FATAL] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
