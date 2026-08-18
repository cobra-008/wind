"""
vision/roi_selector.py
=======================
Interactive ROI selection and management.

Usage
-----
The ROI selector renders a semi-transparent overlay on the live frame and
allows the user to:
  * Click-drag to draw a new ROI.
  * Press R  to reset to the default ROI.
  * Press Enter/Space to confirm and return to live mode.

The ROI is stored as fractional coordinates (x_frac, y_frac, w_frac, h_frac)
so it remains valid if the frame resolution changes.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Optional


class ROISelector:
    """
    Interactive ROI selector that overlays on a live video frame.

    Parameters
    ----------
    frame_w, frame_h    Frame dimensions in pixels.
    default_roi_frac    Default ROI as (x_frac, y_frac, w_frac, h_frac).
    window_name         OpenCV window name.
    """

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        default_roi_frac: tuple[float, float, float, float] = (0.1, 0.1, 0.8, 0.8),
        window_name: str = "ROI Selector",
    ) -> None:
        self._fw = frame_w
        self._fh = frame_h
        self._window = window_name
        self._default_frac = default_roi_frac
        self._roi_frac = default_roi_frac

        # Mouse state
        self._drawing = False
        self._p1: Optional[tuple[int, int]] = None
        self._p2: Optional[tuple[int, int]] = None
        self._temp_rect: Optional[tuple[int, int, int, int]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(self, initial_frame: np.ndarray) -> tuple[int, int, int, int]:
        """
        Open an interactive ROI selection window.

        The user drags to define the ROI, then presses Enter or Space to
        confirm.  Press Esc to cancel and keep the existing ROI.

        Returns the ROI in pixel coordinates (x, y, w, h).
        """
        cv2.namedWindow(self._window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self._window, self._mouse_callback)

        instructions = [
            "Drag to select ROI",
            "R = reset to default",
            "Enter/Space = confirm",
            "Esc = cancel",
        ]

        while True:
            display = initial_frame.copy()
            self._draw_overlay(display, instructions)
            cv2.imshow(self._window, display)
            key = cv2.waitKey(30) & 0xFF

            if key in (13, 32):    # Enter or Space → confirm
                break
            elif key == ord("r"):  # Reset
                self._roi_frac = self._default_frac
                self._temp_rect = None
            elif key == 27:        # Esc → cancel
                break

        cv2.destroyWindow(self._window)
        return self.roi_px

    @property
    def roi_px(self) -> tuple[int, int, int, int]:
        """Current ROI in full-resolution pixel coordinates (x, y, w, h)."""
        xf, yf, wf, hf = self._roi_frac
        x = int(xf * self._fw)
        y = int(yf * self._fh)
        w = max(4, int(wf * self._fw))
        h = max(4, int(hf * self._fh))
        # Clamp to frame
        x = max(0, min(x, self._fw - 4))
        y = max(0, min(y, self._fh - 4))
        w = min(w, self._fw - x)
        h = min(h, self._fh - y)
        return x, y, w, h

    @property
    def roi_frac(self) -> tuple[float, float, float, float]:
        return self._roi_frac

    def set_roi_frac(self, roi_frac: tuple[float, float, float, float]) -> None:
        self._roi_frac = roi_frac

    def update_frame_size(self, frame_w: int, frame_h: int) -> None:
        """Update frame size (e.g., if the camera resolution changes)."""
        self._fw = frame_w
        self._fh = frame_h

    # ------------------------------------------------------------------
    # Mouse callback
    # ------------------------------------------------------------------

    def _mouse_callback(
        self,
        event: int,
        x: int,
        y: int,
        flags: int,
        param: object,
    ) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drawing = True
            self._p1 = (x, y)
            self._p2 = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE and self._drawing:
            self._p2 = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and self._drawing:
            self._drawing = False
            self._p2 = (x, y)
            if self._p1 and self._p2:
                x1, y1 = self._p1
                x2, y2 = self._p2
                rx = min(x1, x2)
                ry = min(y1, y2)
                rw = abs(x2 - x1)
                rh = abs(y2 - y1)
                if rw > 10 and rh > 10:
                    self._roi_frac = (
                        rx / self._fw,
                        ry / self._fh,
                        rw / self._fw,
                        rh / self._fh,
                    )

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _draw_overlay(
        self,
        frame: np.ndarray,
        instructions: list[str],
    ) -> None:
        """Draw the current ROI and instructions on the frame."""
        x, y, w, h = self.roi_px

        # Semi-transparent ROI fill
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 120, 255), -1)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)

        # ROI border
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 255), 2)

        # Live drag preview
        if self._drawing and self._p1 and self._p2:
            cv2.rectangle(frame, self._p1, self._p2, (0, 255, 100), 1)

        # Instructions panel
        panel_h = 20 + len(instructions) * 22
        cv2.rectangle(frame, (8, 8), (280, panel_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (8, 8), (280, panel_h), (100, 100, 100), 1)
        for i, line in enumerate(instructions):
            cv2.putText(
                frame, line,
                (14, 28 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (220, 220, 220), 1, cv2.LINE_AA,
            )
