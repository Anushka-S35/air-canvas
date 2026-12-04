#!/usr/bin/env python3
import sys
import time
import cv2
import mediapipe as mp
import numpy as np

# Theme colors
THEME_BG = (16, 13, 29)
THEME_SIDEBAR = (25, 20, 42)
THEME_PANEL = (36, 27, 57)
THEME_PRIMARY = (155, 123, 255)
THEME_LIGHT = (197, 179, 255)
THEME_ACCENT = (117, 82, 199)
THEME_TEXT = (240, 235, 255)
THEME_SUCCESS = (0, 255, 0)
THEME_WARNING = (0, 165, 255)
THEME_DANGER = (255, 107, 107)

NAV_HEIGHT = 50
SIDEBAR_WIDTH_EXPANDED = 220
SIDEBAR_WIDTH_COLLAPSED = 60
GESTURE_COOLDOWN = 0.3
CLEAR_COOLDOWN = 1.0
MAX_BRUSH = 100


class AirCanvas:
    def _init_palette(self):
        return [
            ("R", (0, 0, 255)),
            ("B", (255, 0, 0)),
            ("G", (0, 255, 0)),
            ("Y", (0, 255, 255)),
            ("P", (255, 0, 255)),
            ("PK", (255, 192, 203)),
            ("O", (0, 165, 255)),
            ("W", (255, 255, 255)),
            ("Bl", (0, 0, 0)),
        ]

    def _colors_equal(self, c1, c2):
        return abs(c1[0] - c2[0]) <= 5 and abs(c1[1] - c2[1]) <= 5 and abs(c1[2] - c2[2]) <= 5

    def _is_light(self, color):
        return sum(color) > 350

    def draw_top_nav(self, frame, expanded_width):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, NAV_HEIGHT), THEME_BG, -1)
        cv2.rectangle(frame, (0, NAV_HEIGHT), (w, NAV_HEIGHT + 2), THEME_PRIMARY, -1)
        cv2.putText(frame, "AIR CANVAS", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, THEME_TEXT, 2)
        btn_w = 40
        btn_h = 36
        start_x = expanded_width + 15
        y_center = NAV_HEIGHT // 2
        buttons = [
            ("\u2196", "Undo", start_x),
            ("\u2197", "Redo", start_x + btn_w + 8),
            ("C", "Clear", start_x + 2 * (btn_w + 8)),
            ("DL", "Download", start_x + 3 * (btn_w + 8)),
            ("Cam", "Cam", start_x + 4 * (btn_w + 8)),
        ]
        for i, (icon, label, x_start) in enumerate(buttons):
            x = x_start
            hit_x = x - 8
            hit_w = btn_w + 16
            is_hover = (self.nav_hover == f"nav_{i}" if self.nav_hover else False)
            if is_hover:
                cv2.rectangle(frame, (hit_x, 8), (hit_x + hit_w, NAV_HEIGHT - 8), THEME_BUTTON_HOVER, -1)
            else:
                cv2.rectangle(frame, (hit_x, 8), (hit_x + hit_w, NAV_HEIGHT - 8), THEME_PANEL, -1)
                cv2.rectangle(frame, (hit_x, 8), (hit_x + hit_w, NAV_HEIGHT - 8), THEME_ACCENT, 1)
            txt_color = THEME_TEXT
            cv2.putText(frame, icon, (hit_x + 12, y_center + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1)
            if i < 3:
                cv2.putText(frame, label, (hit_x + 22, y_center + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, txt_color, 1)
        cam_x = expanded_width + 15 + 5 * (btn_w + 8) + 10
        cam_color = (0, 255, 0) if self.camera_on else (0, 0, 255)
        cv2.circle(frame, (cam_x, NAV_HEIGHT // 2), 8, cam_color, -1)
        cv2.putText(frame, "ON" if self.camera_on else "OFF", (cam_x + 15, y_center + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, THEME_TEXT, 1)
        return buttons

    def draw_sidebar(self, frame, expanded_width, h):
        w = self.sidebar_width
        cv2.rectangle(frame, (0, 0), (w, h), THEME_SIDEBAR, -1)
        cv2.rectangle(frame, (w - 4, 0), (w, h), THEME_PRIMARY, 3)
        cv2.rectangle(frame, (0, 0), (w, 50), THEME_PANEL, -1)
        cv2.putText(frame, "TOOLS", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, THEME_TEXT, 1)
        toggle_x = w - 40
        is_toggle_hover = self.toggle_hover and self.nav_hover == "sidebar_toggle"
        bg_color = THEME_BUTTON_HOVER if is_toggle_hover else THEME_ACCENT
        cv2.rectangle(frame, (toggle_x, 10), (w - 10, 45), bg_color, -1)
        cv2.rectangle(frame, (toggle_x, 10), (w - 10, 45), THEME_TEXT, 1)
        arrow_dir = "\u2190" if self.sidebar_expanded else "\u2192"
        cv2.putText(frame, f" {arrow_dir} ", (toggle_x + 5, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, THEME_TEXT, 2)
        tools = [
            ("1", "Colour", THEME_LIGHT),
            ("2", "Pen", THEME_PRIMARY),
            ("3", "Shapes", THEME_LIGHT),
            ("4", "Pencil", THEME_ACCENT),
            ("5", "Brush Size", THEME_LIGHT),
            ("6", "Eraser", THEME_WARNING),
        ]
        y_start = 65
        gap = 55
        for i, (num, name, accent_color) in enumerate(tools):
            y = y_start + i * gap
            is_selected = (self.selected_tool == name.lower())
            if is_selected:
                cv2.rectangle(frame, (5, y), (w - 5, y + 45), THEME_LIGHT, -1)
                cv2.rectangle(frame, (5, y), (w - 5, y + 45), accent_color, 2)
            else:
                cv2.rectangle(frame, (5, y), (w - 5, y + 45), THEME_PANEL, -1)
                cv2.rectangle(frame, (5, y), (w - 5, y + 45), THEME_ACCENT, 1)
            txt_color = accent_color if is_selected else THEME_TEXT
            cv2.putText(frame, num, (20, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, txt_color, 2)
            cv2.putText(frame, name, (40, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1)
        available_w = expanded_width - w if expanded_width > w else 0
        return w, available_w

    def draw_color_palette(self, frame, expanded_width):
        h, w = frame.shape[:2]
        y = NAV_HEIGHT + 15
        x_start = 20
        if self.sidebar_expanded:
            x_start = expanded_width + 20
        colors = [clr for _, clr in self.palette]
        for i, color in enumerate(colors):
            x = x_start + i * (self.palette_r * 2 + 8)
            if x + self.palette_r * 2 > w - 20:
                break
            is_selected = self._colors_equal(self.draw_color, color)
            cv2.circle(frame, (x + self.palette_r, y + self.palette_r), self.palette_r, color, -1)
            if is_selected:
                cv2.circle(frame, (x + self.palette_r, y + self.palette_r), self.palette_r + 4, THEME_PRIMARY, 3)
            else:
                cv2.circle(frame, (x + self.palette_r, y + self.palette_r), self.palette_r, THEME_PANEL, 1)
            txt_color = (0, 0, 0) if self._is_light(color) else (255, 255, 255)
            label = self.palette[i][0]
            cv2.putText(frame, label, (x + 5, y + self.palette_r + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, txt_color, 1)
        num_shown = min(len(self.palette), max(1, (w - 40) // (self.palette_r * 2 + 8)))
        return x_start + num_shown * (self.palette_r * 2 + 8) + 20

    @staticmethod
    def _colors_equal(c1, c2):
        return abs(c1[0] - c2[0]) <= 5 and abs(c1[1] - c2[1]) <= 5 and abs(c1[2] - c2[2]) <= 5

    @staticmethod
    def _is_light(color):
        return sum(color) > 350

    def run(self):
        print("[INFO] Air Canvas started. Press 'q' or ESC to quit.")


def main():
    try:
        app = AirCanvas()
        app.run()
    except RuntimeError as err:
        print(f"[FATAL] {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()