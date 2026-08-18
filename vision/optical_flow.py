"""
vision/optical_flow.py
=======================
Core optical-flow engine for camera-based wind estimation.

Algorithm
---------
1. Capture frame from the webcam (or replay source).
2. Convert to grayscale and optionally equalise histogram.
3. Crop to the configured ROI.
4. Compute Farneback dense optical flow between the previous and current
   frame within the ROI.
5. Mask out low-magnitude vectors (below noise floor) and extremely large
   vectors (tracking errors or camera shake).
6. Compute the mean Cartesian flow components (x, y) from the surviving
   vectors.
7. Compute coverage (fraction of valid-flow pixels).
8. Return a FrameFlowResult for downstream processing.

Why dense flow instead of sparse (Lucas-Kanade)?
-------------------------------------------------
Dense flow gives a mean over the entire ROI rather than only pre-selected
feature points.  For wind estimation from ambient scene motion (leaves, dust,
grass, smoke), there is no reliable way to pre-select stable feature points
across varying conditions.  Dense flow is more robust to scene changes.

Farneback parameters
--------------------
See OpenCV documentation and the comments in settings.py for tuning guidance.
Typical outdoor scene: winsize=15, levels=3, poly_n=5 gives a good balance
of sensitivity and noise rejection.

Speed limitation: Farneback at 1080p is compute-intensive.
For >20 FPS on CPU, process at half or quarter resolution and scale the
flow values accordingly.

Camera shake detection
----------------------
If the global mean flow is high but highly uniform (every pixel moves by
approximately the same vector), this is likely camera motion rather than
wind.  The uniformity heuristic is: if the standard deviation of flow
magnitudes across the ROI is low relative to the mean magnitude, the scene
is moving as a rigid body.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional

import cv2
import numpy as np

from models.measurement import DiagnosticCode, FrameFlowResult, utcnow
from vision.calibration import CameraCalibration

logger = logging.getLogger(__name__)


class OpticalFlowEngine:
    """
    Frame-to-frame optical flow wind estimator.

    Parameters
    ----------
    calibration         CameraCalibration object with all sensor parameters.
    processing_scale    Resize frame to this fraction before running flow.
                        0.5 = half resolution (4× faster, less precision).
                        1.0 = full resolution.
    """

    def __init__(
        self,
        calibration: CameraCalibration,
        processing_scale: float = 0.5,
    ) -> None:
        self._cal = calibration
        self._scale = max(0.1, min(1.0, processing_scale))
        self._prev_gray: Optional[np.ndarray] = None
        self._last_frame_time: Optional[float] = None
        self._fps_estimate: float = float(calibration.capture_fps)

        # Farneback parameters — tuned for outdoor scene at ~3 m
        self._fb_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )

    def update_calibration(self, calibration: CameraCalibration) -> None:
        """Hot-swap calibration without restarting the engine."""
        self._cal = calibration
        self._fps_estimate = float(calibration.capture_fps)

    # ------------------------------------------------------------------
    # Main processing method
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
        roi: tuple[int, int, int, int],  # (x, y, w, h) in full-res pixels
    ) -> FrameFlowResult:
        """
        Process a single raw BGR frame and return a FrameFlowResult.

        Parameters
        ----------
        frame       Full-resolution BGR image from OpenCV.
        roi         (x, y, w, h) crop region in full-resolution pixels.

        Returns
        -------
        FrameFlowResult with all flow statistics for this frame.
        """
        now = utcnow()
        now_mono = time.monotonic()

        # --- FPS estimation (rolling) ---
        if self._last_frame_time is not None:
            dt = now_mono - self._last_frame_time
            if dt > 0:
                instant_fps = 1.0 / dt
                # Smooth FPS estimate with EMA
                self._fps_estimate = 0.05 * instant_fps + 0.95 * self._fps_estimate
        self._last_frame_time = now_mono

        diagnostics: set[DiagnosticCode] = set()

        # --- Validate ROI ---
        x, y, w, h = roi
        fh, fw = frame.shape[:2]
        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = max(1, min(w, fw - x))
        h = max(1, min(h, fh - y))

        # --- Crop ROI ---
        roi_frame = frame[y:y+h, x:x+w]

        # --- Convert to grayscale ---
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)

        # --- Histogram equalisation (improves flow in low-contrast scenes) ---
        gray = cv2.equalizeHist(gray)

        # --- Resize for processing ---
        if self._scale < 1.0:
            proc_w = max(4, int(w * self._scale))
            proc_h = max(4, int(h * self._scale))
            gray_small = cv2.resize(gray, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
        else:
            gray_small = gray

        # --- First frame: no flow possible ---
        if self._prev_gray is None:
            self._prev_gray = gray_small
            return FrameFlowResult(
                timestamp=now,
                mean_flow_x=0.0,
                mean_flow_y=0.0,
                magnitude_px_s=0.0,
                coverage=0.0,
                valid=False,
                fps=self._fps_estimate,
                diagnostics={DiagnosticCode.FRAME_DROP},
            )

        # --- Resize check (dimensions may change if ROI or scale changed) ---
        if gray_small.shape != self._prev_gray.shape:
            self._prev_gray = gray_small
            return FrameFlowResult(
                timestamp=now,
                mean_flow_x=0.0,
                mean_flow_y=0.0,
                magnitude_px_s=0.0,
                coverage=0.0,
                valid=False,
                fps=self._fps_estimate,
                diagnostics={DiagnosticCode.FRAME_DROP},
            )

        # --- Compute Farneback dense optical flow ---
        try:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray,
                gray_small,
                None,
                **self._fb_params,
            )
        except cv2.error as exc:
            logger.error("Optical flow computation failed: %s", exc)
            self._prev_gray = gray_small
            return FrameFlowResult(
                timestamp=now,
                mean_flow_x=0.0,
                mean_flow_y=0.0,
                magnitude_px_s=0.0,
                coverage=0.0,
                valid=False,
                fps=self._fps_estimate,
                diagnostics={DiagnosticCode.FRAME_DROP},
            )

        self._prev_gray = gray_small

        # flow shape: (H, W, 2)  where [:,:,0]=dx, [:,:,1]=dy (px/frame)
        fx = flow[:, :, 0]  # horizontal component (px/frame at processing scale)
        fy = flow[:, :, 1]  # vertical component

        # Scale flow back to full-resolution pixel units
        if self._scale < 1.0:
            fx = fx / self._scale
            fy = fy / self._scale

        # --- Compute magnitude for masking ---
        magnitude_per_frame = np.sqrt(fx**2 + fy**2)

        # Convert to px/s using current FPS estimate
        fps = self._fps_estimate
        magnitude_px_s_map = magnitude_per_frame * fps

        # --- Noise floor mask ---
        noise_floor = self._cal.noise_floor_px_per_s
        valid_mask = magnitude_px_s_map > noise_floor

        # --- Max magnitude mask (tracking errors / camera shake) ---
        max_mag_px_s = 80.0 * fps  # 80 px/frame at 30 FPS = unrealistic
        # Actually, limit in px/s:
        max_mag_px_s = 80.0  # px/s absolute cap
        # Using px/s directly:
        valid_mask &= magnitude_px_s_map < max_mag_px_s

        total_pixels = fx.size
        valid_pixels = int(np.count_nonzero(valid_mask))
        coverage = valid_pixels / total_pixels if total_pixels > 0 else 0.0

        # --- Coverage check ---
        if coverage < self._cal.min_coverage:
            diagnostics.add(DiagnosticCode.LOW_COVERAGE)

        # --- Camera shake detection ---
        # If the valid-flow standard deviation is very low relative to mean,
        # the entire scene is moving uniformly — likely camera motion.
        if valid_pixels > 10:
            valid_mags = magnitude_per_frame[valid_mask]
            mag_std = float(np.std(valid_mags))
            mag_mean = float(np.mean(valid_mags))
            if mag_mean > 0 and (mag_std / mag_mean) < 0.15:
                # Highly uniform motion: 80% chance this is camera shake
                diagnostics.add(DiagnosticCode.CAMERA_MOTION)
                logger.debug("Camera shake suspected (uniformity=%.3f)", mag_std / mag_mean)

        # --- Compute mean flow components from valid pixels ---
        if valid_pixels > 0:
            mean_fx = float(np.mean(fx[valid_mask]))
            mean_fy = float(np.mean(fy[valid_mask]))
        else:
            mean_fx = 0.0
            mean_fy = 0.0
            diagnostics.add(DiagnosticCode.NOISE_FLOOR)

        # Convert to px/s
        mean_fx_pxs = mean_fx * fps
        mean_fy_pxs = mean_fy * fps
        magnitude_pxs = math.hypot(mean_fx_pxs, mean_fy_pxs)

        # After subtracting noise floor (for the scalar magnitude):
        magnitude_pxs_corrected = max(0.0, magnitude_pxs - noise_floor)

        is_valid = (
            coverage >= self._cal.min_coverage
            and DiagnosticCode.CAMERA_MOTION not in diagnostics
            and DiagnosticCode.FRAME_DROP not in diagnostics
        )

        return FrameFlowResult(
            timestamp=now,
            mean_flow_x=mean_fx_pxs,        # px/s (corrected for scale)
            mean_flow_y=mean_fy_pxs,         # px/s
            magnitude_px_s=magnitude_pxs_corrected,
            coverage=coverage,
            valid=is_valid,
            fps=fps,
            diagnostics=diagnostics,
        )

    def get_flow_for_display(
        self,
        frame: np.ndarray,
        roi: tuple[int, int, int, int],
        step: int = 16,
    ) -> Optional[np.ndarray]:
        """
        Compute and return the optical flow field for visualisation purposes.
        Returns None if there is no previous frame to compare against.
        This runs a SEPARATE flow computation for display — do not call this
        every frame in production; it doubles the compute cost.
        The main process_frame() result should be used for wind estimation.

        Returns the flow array (H, W, 2) in ROI coordinates at processing scale.
        """
        if self._prev_gray is None:
            return None
        x, y, w, h = roi
        fh, fw = frame.shape[:2]
        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = max(1, min(w, fw - x))
        h = max(1, min(h, fh - y))
        roi_frame = frame[y:y+h, x:x+w]
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        if self._scale < 1.0:
            proc_w = max(4, int(w * self._scale))
            proc_h = max(4, int(h * self._scale))
            gray_small = cv2.resize(gray, (proc_w, proc_h))
        else:
            gray_small = gray
        if gray_small.shape != self._prev_gray.shape:
            return None
        try:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray_small, None, **self._fb_params
            )
        except cv2.error:
            return None
        return flow

    def reset(self) -> None:
        """Reset state — call when the camera source changes or is reconnected."""
        self._prev_gray = None
        self._last_frame_time = None
        self._fps_estimate = float(self._cal.capture_fps)
