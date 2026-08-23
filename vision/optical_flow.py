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
5. Mask out low-magnitude vectors (below adaptive noise floor) and
   extremely large vectors (tracking errors).
6. Apply a SPATIAL VARIANCE gate for camera-shake detection — only
   genuinely rigid-body camera motion is suppressed.  Wind-blown scenes
   with tree branches, grass, or leaves have HIGH spatial variance even
   when the mean flow is large.
7. Compute the mean Cartesian flow components (x, y) from the surviving
   vectors.
8. Compute coverage (fraction of valid-flow pixels).
9. Return a FrameFlowResult for downstream processing.

Camera-shake detection fix
--------------------------
The old uniformity threshold (std/mean < 0.15) incorrectly classifies real
wind as camera shake when observing dense foliage or grass where every
pixel moves similarly.

New approach — two-pass:
  1. RIGID TEST: std/mean < RIGID_THRESH *AND* dominant direction occupies
     > DOM_THRESH fraction of all valid pixels.  True camera rotation/pan
     fails the direction dominance test because the left/right edges have
     opposite angular flow.  Real wind passes because it rarely fills > 90 %
     of the frame with a perfectly uniform direction.
  2. TEMPORAL VARIANCE test: we keep a short ring-buffer of recent mean
     magnitudes.  If the temporal coefficient-of-variation is > MIN_CV_WIND
     the scene is oscillating (wind) not drifting (camera pan), so we never
     classify it as camera motion.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

from models.measurement import DiagnosticCode, FrameFlowResult, utcnow
from vision.calibration import CameraCalibration

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Camera-shake detection constants
# ---------------------------------------------------------------------------
# A rigid body pan/tilt produces std/mean < RIGID_THRESH AND the direction
# of the dominant flow bin covers > DOMINANT_DIR_THRESH of valid pixels.
# Wind rarely satisfies BOTH conditions simultaneously.
RIGID_THRESH        = 0.08   # old code used 0.15 — was FAR too aggressive
DOMINANT_DIR_THRESH = 0.80   # > 80 % of pixels in same 45° sector → rigid

# Temporal wind oscillation: if recent frames show high coefficient-of-variation
# the signal is oscillating (wind), not drifting (camera pan).
TEMPORAL_CV_WIND_MIN = 0.08  # CV > 8 % → assume oscillating wind, not camera

# Ring-buffer length for temporal variance check (frames)
TEMPORAL_WINDOW = 12

# Minimum number of valid pixels before we attempt the camera-shake test
SHAKE_MIN_PIXELS = 80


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
        self._fps_estimate: float = max(15.0, float(calibration.capture_fps))

        # Temporal ring-buffer for camera-shake temporal test
        self._mag_history: deque[float] = deque(maxlen=TEMPORAL_WINDOW)

        # Farneback parameters — tuned for outdoor scenes with foliage
        # Larger winsize (21) captures broader motion patterns (trees/grass)
        # More levels (5) handle large slow displacements from wind
        self._fb_params = dict(
            pyr_scale=0.5,
            levels=5,
            winsize=21,
            iterations=3,
            poly_n=7,
            poly_sigma=1.5,
            flags=0,
        )

    def update_calibration(self, calibration: CameraCalibration) -> None:
        """Hot-swap calibration without restarting the engine."""
        self._cal = calibration
        self._fps_estimate = max(15.0, float(calibration.capture_fps))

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
            if 0 < dt < 1.0:  # guard against spurious large dt
                instant_fps = 1.0 / dt
                # Smooth FPS estimate with EMA
                self._fps_estimate = 0.05 * instant_fps + 0.95 * self._fps_estimate
        self._last_frame_time = now_mono
        fps = max(10.0, self._fps_estimate)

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

        # --- CLAHE instead of global histogram equalisation ---
        # CLAHE (Contrast Limited Adaptive HE) preserves local contrast better,
        # reducing false flow from histogram stretch artifacts.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # --- Resize for processing ---
        if self._scale < 1.0:
            proc_w = max(8, int(w * self._scale))
            proc_h = max(8, int(h * self._scale))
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
                fps=fps,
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
                fps=fps,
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
                fps=fps,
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
        magnitude_px_s_map = magnitude_per_frame * fps

        # --- Adaptive noise floor ---
        # Use the calibration noise floor, but clip to a sane minimum so
        # a badly-calibrated noise floor doesn't suppress everything.
        # The raw noise floor from calibration is in px/s.
        noise_floor = max(0.5, self._cal.noise_floor_px_per_s * 0.5)
        # We use half the calibrated noise floor because Farneback with CLAHE
        # has better SNR than the simple equaliseHist used during calibration.

        valid_mask = magnitude_px_s_map > noise_floor

        # --- Max magnitude mask (tracking errors) ---
        # 500 px/s is roughly 500/fps px/frame; at 30 FPS that's ~16 px/frame
        # which is unrealistically fast for wind-induced motion.
        max_mag_px_s = 500.0
        valid_mask &= magnitude_px_s_map < max_mag_px_s

        total_pixels = fx.size
        valid_pixels = int(np.count_nonzero(valid_mask))
        coverage = valid_pixels / total_pixels if total_pixels > 0 else 0.0

        # --- Coverage check ---
        if coverage < self._cal.min_coverage:
            diagnostics.add(DiagnosticCode.LOW_COVERAGE)

        # ---------------------------------------------------------------
        # Camera shake detection — FIXED
        # ---------------------------------------------------------------
        # Old code: std/mean < 0.15 → CAMERA_MOTION (too aggressive)
        # New code: only flag CAMERA_MOTION when BOTH:
        #   (a) spatial uniformity is very high (std/mean < RIGID_THRESH)
        #   (b) the dominant flow direction covers > 80 % of valid pixels
        #   (c) temporal CV is LOW (not oscillating like wind)
        camera_shake_detected = False
        if valid_pixels >= SHAKE_MIN_PIXELS:
            valid_mags = magnitude_per_frame[valid_mask]
            mag_std  = float(np.std(valid_mags))
            mag_mean = float(np.mean(valid_mags))

            if mag_mean > 1e-6:
                spatial_cv = mag_std / mag_mean

                # (a) spatial uniformity gate
                if spatial_cv < RIGID_THRESH:
                    # (b) directional dominance gate
                    angles = np.arctan2(fy[valid_mask], fx[valid_mask])
                    # Bin into 8 × 45° sectors
                    bins = np.round(angles / (np.pi / 4)).astype(int) % 8
                    counts = np.bincount(bins, minlength=8)
                    dominant_fraction = float(counts.max()) / max(valid_pixels, 1)

                    if dominant_fraction > DOMINANT_DIR_THRESH:
                        # (c) temporal CV gate — if oscillating, it's wind
                        self._mag_history.append(mag_mean)
                        if len(self._mag_history) >= 4:
                            hist = list(self._mag_history)
                            t_mean = sum(hist) / len(hist)
                            t_std = math.sqrt(
                                sum((v - t_mean)**2 for v in hist) / len(hist)
                            )
                            t_cv = t_std / max(t_mean, 1e-6)
                            if t_cv < TEMPORAL_CV_WIND_MIN:
                                # All three conditions met → real camera shake
                                camera_shake_detected = True
                        else:
                            # Not enough history — give benefit of the doubt
                            pass
                else:
                    # High spatial variance → definitely not rigid camera motion
                    self._mag_history.append(mag_mean)
            else:
                self._mag_history.append(0.0)
        else:
            self._mag_history.append(0.0)

        if camera_shake_detected:
            diagnostics.add(DiagnosticCode.CAMERA_MOTION)
            logger.debug(
                "Camera shake confirmed (spatial_cv=%.3f, dominance=%.2f, temporal_cv=%.3f)",
                spatial_cv if camera_shake_detected else 0.0,
                dominant_fraction if camera_shake_detected else 0.0,
                t_cv if camera_shake_detected and len(self._mag_history) >= 4 else 0.0,
            )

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

        # Subtract the noise floor from the SCALAR magnitude only
        # (preserves direction information in the vector components)
        magnitude_pxs_corrected = max(0.0, magnitude_pxs - noise_floor)

        # A frame is valid if:
        # - We have sufficient coverage
        # - It is NOT confirmed camera motion (CAMERA_MOTION present only when
        #   all three rigidity tests pass)
        # - No frame-drop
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
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        if self._scale < 1.0:
            proc_w = max(8, int(w * self._scale))
            proc_h = max(8, int(h * self._scale))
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
        self._fps_estimate = max(15.0, float(self._cal.capture_fps))
        self._mag_history.clear()
