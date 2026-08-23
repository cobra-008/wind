"""
fcs_tracker.py
==============
Manual click-to-lock target tracker for the FCS camera window.

Usage
-----
  tracker = TargetTracker(frame_w, frame_h)
  tracker.register_mouse_callback(window_name)   # call once after cv2.namedWindow

  # Inside the frame loop:
  result = tracker.update(frame)
  if result.locked:
      cx, cy = result.centroid
      draw_box(result.bbox)

Lock / Unlock behaviour
-----------------------
  Left-click  → if NOT locked: start lock on target under cursor (5 % of frame width)
                if locked     : re-lock on new position (track reset)
  Right-click → always release lock

Keyboard shortcut 'L' is handled externally in main.py (calls tracker.release()).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class TrackResult:
    locked: bool = False
    bbox: Optional[Tuple[int, int, int, int]] = None   # (x, y, w, h)
    centroid: Optional[Tuple[int, int]] = None          # (cx, cy)
    age_s: float = 0.0              # seconds since lock acquired
    lost_frames: int = 0            # consecutive failed-track frames


class TargetTracker:
    """
    Wraps OpenCV CSRT tracker with click-to-lock behaviour.

    Parameters
    ----------
    frame_w, frame_h    Camera frame dimensions.
    init_box_fraction   Initial lock-box half-size as fraction of min(w,h).
    max_lost_frames     Number of consecutive track-failures before auto-release.
    """

    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        init_box_fraction: float = 0.06,
        max_lost_frames: int     = 30,
    ) -> None:
        self._fw = frame_w
        self._fh = frame_h
        self._box_half = int(min(frame_w, frame_h) * init_box_fraction)
        self._max_lost = max_lost_frames

        self._tracker: Optional[cv2.Tracker] = None
        self._locked   = False
        self._lock_time = 0.0
        self._lost_frames = 0
        self._pending_click: Optional[Tuple[int, int]] = None   # thread-safe via GIL
        self._last_bbox: Optional[Tuple[int, int, int, int]] = None

    # ------------------------------------------------------------------
    # Mouse callback — registered on the display window
    # ------------------------------------------------------------------

    def register_mouse_callback(self, window_name: str) -> None:
        cv2.setMouseCallback(window_name, self._on_mouse)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.release()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def release(self) -> None:
        """Release the current track lock."""
        self._tracker     = None
        self._locked      = False
        self._lost_frames = 0
        self._last_bbox   = None
        self._pending_click = None

    def update(self, frame: np.ndarray) -> TrackResult:
        """
        Process one frame. Call every frame in the main loop.

        Returns
        -------
        TrackResult with current lock state.
        """
        # Handle pending click from mouse callback
        if self._pending_click is not None:
            cx_click, cy_click = self._pending_click
            self._pending_click = None
            self._init_tracker(frame, cx_click, cy_click)

        if not self._locked or self._tracker is None:
            return TrackResult(locked=False)

        # Run CSRT update
        ok, bbox = self._tracker.update(frame)

        if ok:
            self._lost_frames = 0
            x, y, w, h = (int(v) for v in bbox)
            self._last_bbox = (x, y, w, h)
            cx = x + w // 2
            cy = y + h // 2
            age = time.monotonic() - self._lock_time
            return TrackResult(
                locked=True,
                bbox=self._last_bbox,
                centroid=(cx, cy),
                age_s=age,
            )
        else:
            self._lost_frames += 1
            if self._lost_frames > self._max_lost:
                self.release()
                return TrackResult(locked=False)
            # Return last known position while searching
            if self._last_bbox:
                x, y, w, h = self._last_bbox
                return TrackResult(
                    locked=True,
                    bbox=self._last_bbox,
                    centroid=(x + w//2, y + h//2),
                    age_s=time.monotonic() - self._lock_time,
                    lost_frames=self._lost_frames,
                )
            return TrackResult(locked=False)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _init_tracker(self, frame: np.ndarray, cx: int, cy: int) -> None:
        """Initialise a fresh CSRT tracker centred on (cx, cy)."""
        bh = self._box_half
        x = max(0, cx - bh)
        y = max(0, cy - bh)
        w = min(frame.shape[1] - x, bh * 2)
        h = min(frame.shape[0] - y, bh * 2)
        if w < 4 or h < 4:
            return

        try:
            self._tracker = cv2.TrackerCSRT_create()
        except AttributeError:
            # Fallback to KCF if CSRT not available in older OpenCV builds
            self._tracker = cv2.TrackerKCF_create()

        self._tracker.init(frame, (x, y, w, h))
        self._locked      = True
        self._lost_frames = 0
        self._lock_time   = time.monotonic()
        self._last_bbox   = (x, y, w, h)
