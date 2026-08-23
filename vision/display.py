"""
vision/display.py
==================
Real-time HUD (heads-up display) renderer for wind estimation results.

Layout
------
+--------------------------------------------------------------+
|  Live camera feed with optional flow-vector overlay          |
|  ROI boundary drawn                                          |
|                                                              |
|  ┌─────────────────────────────────────────────────────┐    |
|  │  WIND ESTIMATION                  [timestamp]        │    |
|  │  Speed:   6.42 m/s  ±0.37        Quality: GOOD       │    |
|  │  Dir:     243.7° W  (True North) Gust:   NO          │    |
|  │  TI:      0.17   LOW             Coverage: 72%       │    |
|  │  Active: camera_1    [COMPASS]  [SPEED BAR]          │    |
|  └─────────────────────────────────────────────────────┘    |
+--------------------------------------------------------------+

Flow vector overlay
-------------------
A sub-sampled grid of flow arrows is drawn on the ROI region.
Arrow colour encodes direction; length encodes magnitude.

Compass rose
------------
A circular compass rose with a direction arrow is drawn in the HUD panel.
The arrow points FROM the wind origin — e.g., westerly wind has the arrow
pointing left (towards the West side of the compass).

Speed bar
---------
A horizontal bar shows instantaneous speed relative to the configured maximum.
A separate marker shows the long-term average.

Colour coding
-------------
Quality GOOD    →  green accents
Quality SUSPECT →  amber/orange accents
Quality FAILED  →  red accents
Gust ACTIVE     →  pulsing amber border
"""

from __future__ import annotations

import math
import time
from typing import Optional

import cv2
import numpy as np

from models.measurement import DiagnosticCode, TurbulenceLevel
from models.output import WindEstimate, QualityFlag


# ---------------------------------------------------------------------------
# Colours (BGR tuples for OpenCV)
# ---------------------------------------------------------------------------
_C_BG         = (15, 15, 20)        # Near-black background
_C_PANEL      = (25, 25, 35)        # Dark panel background
_C_BORDER     = (60, 60, 80)        # Panel border
_C_GREEN      = (60, 220, 100)
_C_AMBER      = (40, 170, 255)
_C_RED        = (60, 60, 230)
_C_CYAN       = (220, 200, 40)
_C_WHITE      = (240, 240, 240)
_C_GREY       = (140, 140, 150)
_C_ROI_BORDER = (80, 180, 255)
_C_FLOW_ARROW = (0, 220, 180)


def _quality_color(q: QualityFlag) -> tuple[int, int, int]:
    if q == QualityFlag.GOOD:
        return _C_GREEN
    if q == QualityFlag.SUSPECT:
        return _C_AMBER
    return _C_RED


def _turb_color(level: Optional[TurbulenceLevel]) -> tuple[int, int, int]:
    if level == TurbulenceLevel.LOW:
        return _C_GREEN
    if level == TurbulenceLevel.MODERATE:
        return _C_AMBER
    return _C_RED


# ---------------------------------------------------------------------------
# HUD Renderer
# ---------------------------------------------------------------------------

class HUDRenderer:
    """
    Renders a wind-data HUD overlay on a live video frame.

    Parameters
    ----------
    max_speed_ms        Maximum speed for the speed bar (m/s).
    show_flow_overlay   Whether to draw the flow-vector grid.
    flow_step           Grid step for flow arrows (pixels at full resolution).
    """

    def __init__(
        self,
        max_speed_ms: float = 30.0,
        show_flow_overlay: bool = True,
        flow_step: int = 20,
    ) -> None:
        self._max_speed = max_speed_ms
        self._show_flow = show_flow_overlay
        self._flow_step = flow_step
        self._gust_blink_phase = 0.0
        self._last_blink_time = time.monotonic()

    # ------------------------------------------------------------------
    # Main render method
    # ------------------------------------------------------------------

    def render(
        self,
        frame: np.ndarray,
        estimate: Optional[WindEstimate],
        roi: tuple[int, int, int, int],
        flow_field: Optional[np.ndarray] = None,  # (H, W, 2) px/frame at proc scale
        processing_scale: float = 0.5,
        calibration_factor: float = 0.00207,
    ) -> np.ndarray:
        """
        Render the HUD onto a copy of `frame` and return the result.

        Parameters
        ----------
        frame               BGR frame from OpenCV.
        estimate            Latest WindEstimate (None during warm-up).
        roi                 (x, y, w, h) in full-res pixel coordinates.
        flow_field          Optional dense flow array for arrow overlay.
        processing_scale    Scale factor used in optical flow processing.
        """
        output = frame.copy()
        fh, fw = output.shape[:2]

        # --- ROI boundary ---
        rx, ry, rw, rh = roi
        cv2.rectangle(output, (rx, ry), (rx + rw, ry + rh), _C_ROI_BORDER, 1)

        # --- Flow vector overlay ---
        if self._show_flow and flow_field is not None:
            self._draw_flow_overlay(output, flow_field, roi, processing_scale)

        # --- HUD panel ---
        panel_h = 180
        panel_y = fh - panel_h - 10
        panel_x = 10
        panel_w = min(fw - 20, 700)
        self._draw_hud_panel(output, estimate, panel_x, panel_y, panel_w, panel_h)

        # --- Gust pulsing border ---
        if estimate and estimate.gust_detected:
            self._draw_gust_border(output, fh, fw)

        # --- FPS / status bar (top-right) ---
        if estimate:
            self._draw_status_bar(output, estimate, fw)

        return output

    # ------------------------------------------------------------------
    # Panel rendering
    # ------------------------------------------------------------------

    def _draw_hud_panel(
        self,
        img: np.ndarray,
        est: Optional[WindEstimate],
        px: int, py: int, pw: int, ph: int,
    ) -> None:
        # Background
        overlay = img.copy()
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), _C_PANEL, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
        cv2.rectangle(img, (px, py), (px + pw, py + ph), _C_BORDER, 1)

        if est is None:
            cv2.putText(img, "Warming up — waiting for first valid frame...",
                        (px + 12, py + ph // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, _C_GREY, 1, cv2.LINE_AA)
            return

        qc = _quality_color(est.quality_flag)

        # -- Title row --
        ts_str = est.timestamp.strftime("%H:%M:%S.%f")[:-3]
        cv2.putText(img, "WIND ESTIMATION",
                    (px + 12, py + 24),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, _C_CYAN, 1, cv2.LINE_AA)
        cv2.putText(img, ts_str,
                    (px + pw - 160, py + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, _C_GREY, 1, cv2.LINE_AA)

        # Divider
        cv2.line(img, (px + 8, py + 30), (px + pw - 8, py + 30), _C_BORDER, 1)

        # -- Speed row --
        is_calm = est.wind_speed_ms < 0.1
        
        if is_calm:
            spd_str = f"0.00 {est.wind_speed_unit}"
            unc_str = ""
        else:
            spd_str = f"{est.wind_speed:.2f} {est.wind_speed_unit}"
            unc_str = f"±{est.speed_uncertainty.sigma:.2f}"
            
        cv2.putText(img, "SPEED", (px + 12, py + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _C_GREY, 1, cv2.LINE_AA)
        cv2.putText(img, spd_str, (px + 80, py + 52),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, qc, 1, cv2.LINE_AA)
        if not is_calm:
            cv2.putText(img, unc_str, (px + 230, py + 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _C_GREY, 1, cv2.LINE_AA)

        # Quality badge
        q_label = est.quality_flag.value.upper()
        cv2.putText(img, f"QTY: {q_label}", (px + pw - 160, py + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, qc, 1, cv2.LINE_AA)

        # -- Direction row --
        cv2.putText(img, "DIR  ", (px + 12, py + 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _C_GREY, 1, cv2.LINE_AA)

        if is_calm:
            cv2.putText(img, "CALM", (px + 80, py + 78),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, _C_GREY, 1, cv2.LINE_AA)
        else:
            compass_name = _deg_to_compass(est.wind_direction)
            ref_str = "TN" if "true" in est.direction_reference.value else "MN"
            dir_str = f"{est.wind_direction:05.1f}° {compass_name}"
            cv2.putText(img, dir_str, (px + 80, py + 78),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, _C_WHITE, 1, cv2.LINE_AA)
            cv2.putText(img, f"[{ref_str}]  ±{est.direction_uncertainty_deg:.1f}°",
                        (px + 80, py + 98),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, _C_GREY, 1, cv2.LINE_AA)

        # Gust badge
        gust_col = _C_AMBER if est.gust_detected else _C_GREY
        gust_label = "GUST: YES" if est.gust_detected else "GUST: no"
        if est.gust_detected and est.gust_peak_speed:
            gust_label += f"  {est.gust_peak_speed:.1f}"
        cv2.putText(img, gust_label, (px + pw - 160, py + 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, gust_col, 1, cv2.LINE_AA)

        # -- Turbulence row --
        if est.turbulence_index is not None:
            tc = _turb_color(est.turbulence_level)
            lv = est.turbulence_level.value.upper() if est.turbulence_level else "—"
            cv2.putText(img, "TURB ", (px + 12, py + 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, _C_GREY, 1, cv2.LINE_AA)
            cv2.putText(img, f"TI={est.turbulence_index:.3f}  {lv}",
                        (px + 80, py + 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, tc, 1, cv2.LINE_AA)

        # Coverage
        if DiagnosticCode.LOW_COVERAGE in est.diagnostics:
            cv2.putText(img, "LOW COVERAGE", (px + pw - 160, py + 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, _C_AMBER, 1, cv2.LINE_AA)

        # Diagnostics flags
        diag_strs = [d.value for d in est.diagnostics if d != DiagnosticCode.LOW_COVERAGE]
        if diag_strs:
            flag_str = " | ".join(diag_strs[:3])
            cv2.putText(img, flag_str, (px + 12, py + 138),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, _C_AMBER, 1, cv2.LINE_AA)

        # -- Speed bar --
        self._draw_speed_bar(
            img, est.wind_speed_ms,
            est.short_term_avg_ms or 0.0,
            est.long_term_avg_ms or 0.0,
            px + 12, py + ph - 30, pw - 24, 14,
        )

        # -- Compass rose --
        cx = px + pw - 56
        cy = py + ph // 2 - 10
        self._draw_compass(img, est.wind_direction, cx, cy, 44, is_calm)

    # ------------------------------------------------------------------
    # Speed bar
    # ------------------------------------------------------------------

    def _draw_speed_bar(
        self,
        img: np.ndarray,
        speed_ms: float,
        short_avg: float,
        long_avg: float,
        bx: int, by: int, bw: int, bh: int,
    ) -> None:
        # Background
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (40, 40, 50), -1)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), _C_BORDER, 1)

        # Speed fill
        frac = min(1.0, max(0.0, speed_ms / self._max_speed))
        fill_w = int(bw * frac)
        if fill_w > 0:
            # Colour shifts from green → amber → red with speed
            r = int(min(255, frac * 2 * 255))
            g = int(min(255, (1 - frac) * 2 * 255))
            color = (0, g, r)
            cv2.rectangle(img, (bx, by), (bx + fill_w, by + bh), color, -1)

        # Short-term average marker
        if short_avg > 0:
            sx = bx + int(bw * min(1.0, short_avg / self._max_speed))
            cv2.line(img, (sx, by - 2), (sx, by + bh + 2), _C_AMBER, 2)

        # Long-term average marker
        if long_avg > 0:
            lx = bx + int(bw * min(1.0, long_avg / self._max_speed))
            cv2.line(img, (lx, by - 2), (lx, by + bh + 2), _C_CYAN, 2)

        # Labels
        cv2.putText(img, "0", (bx, by - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, _C_GREY, 1, cv2.LINE_AA)
        cv2.putText(img, f"{self._max_speed:.0f}", (bx + bw - 20, by - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, _C_GREY, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Compass rose
    # ------------------------------------------------------------------

    def _draw_compass(
        self,
        img: np.ndarray,
        direction_deg: float,
        cx: int, cy: int, radius: int,
        is_calm: bool = False,
    ) -> None:
        """Draw a simple compass rose with a FROM-direction arrow."""
        # Background circle
        cv2.circle(img, (cx, cy), radius, (40, 40, 50), -1)
        cv2.circle(img, (cx, cy), radius, _C_BORDER, 1)

        # Cardinal labels
        labels = {0: "N", 90: "E", 180: "S", 270: "W"}
        for deg, label in labels.items():
            rad = math.radians(deg - 90)  # 0° = North = up
            lx = int(cx + (radius - 10) * math.cos(rad))
            ly = int(cy + (radius - 10) * math.sin(rad))
            cv2.putText(img, label, (lx - 4, ly + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, _C_GREY, 1, cv2.LINE_AA)

        # Tick marks
        for deg in range(0, 360, 45):
            rad_outer = math.radians(deg - 90)
            rad_inner = rad_outer
            inner_r = radius - 5 if deg % 90 == 0 else radius - 3
            x1 = int(cx + radius * math.cos(rad_outer))
            y1 = int(cy + radius * math.sin(rad_outer))
            x2 = int(cx + inner_r * math.cos(rad_inner))
            y2 = int(cy + inner_r * math.sin(rad_inner))
            cv2.line(img, (x1, y1), (x2, y2), _C_GREY, 1)

        # Wind direction arrow (FROM direction)
        if not is_calm:
            # Arrow base points toward the origin of the wind (FROM direction).
            # Compass convention: 0°=N up, 90°=E right → subtract 90° for math angle.
            from_rad = math.radians(direction_deg - 90.0)
            arrow_len = radius - 8
            # Arrow tip points FROM (wind source direction)
            tip_x = int(cx + arrow_len * math.cos(from_rad))
            tip_y = int(cy + arrow_len * math.sin(from_rad))
            tail_x = int(cx - (arrow_len * 0.5) * math.cos(from_rad))
            tail_y = int(cy - (arrow_len * 0.5) * math.sin(from_rad))
            cv2.arrowedLine(img, (tail_x, tail_y), (tip_x, tip_y),
                            _C_GREEN, 2, cv2.LINE_AA, tipLength=0.3)

        # Centre dot
        cv2.circle(img, (cx, cy), 3, _C_WHITE, -1)

    # ------------------------------------------------------------------
    # Flow overlay
    # ------------------------------------------------------------------

    def _draw_flow_overlay(
        self,
        img: np.ndarray,
        flow: np.ndarray,
        roi: tuple[int, int, int, int],
        processing_scale: float,
    ) -> None:
        """Draw a sparse grid of flow arrows on the ROI region."""
        rx, ry, rw, rh = roi
        fh_proc, fw_proc = flow.shape[:2]
        step = max(4, self._flow_step)

        scale_x = rw / fw_proc
        scale_y = rh / fh_proc

        for py in range(0, fh_proc, step):
            for px in range(0, fw_proc, step):
                dx = flow[py, px, 0]
                dy = flow[py, px, 1]
                mag = math.hypot(dx, dy)
                if mag < 0.3:  # Skip near-zero vectors
                    continue

                # Map from processing-scale coordinates to full-res display
                sx = int(rx + px * scale_x)
                sy = int(ry + py * scale_y)
                # Scale arrow length for display (amplify for visibility)
                display_scale = 5.0 / processing_scale
                ex = int(sx + dx * display_scale)
                ey = int(sy + dy * display_scale)

                # Colour by magnitude (green=low, red=high)
                intensity = min(1.0, mag / 5.0)
                color = (
                    int(20 + 200 * intensity),
                    int(220 - 180 * intensity),
                    int(20 + 40 * intensity),
                )
                cv2.arrowedLine(img, (sx, sy), (ex, ey),
                                color, 1, cv2.LINE_AA, tipLength=0.4)

    # ------------------------------------------------------------------
    # Gust border
    # ------------------------------------------------------------------

    def _draw_gust_border(
        self, img: np.ndarray, fh: int, fw: int,
    ) -> None:
        """Draw a pulsing amber border when a gust is active."""
        now = time.monotonic()
        dt = now - self._last_blink_time
        self._gust_blink_phase = (self._gust_blink_phase + dt * 3.0) % (2 * math.pi)
        self._last_blink_time = now
        alpha = (math.sin(self._gust_blink_phase) + 1.0) / 2.0  # [0, 1]
        thickness = max(1, int(4 * alpha))
        color = (
            int(40 * alpha),
            int(150 * alpha),
            int(255 * alpha),
        )
        if thickness > 0:
            cv2.rectangle(img, (0, 0), (fw - 1, fh - 1), color, thickness)

    # ------------------------------------------------------------------
    # Status bar (top-right corner)
    # ------------------------------------------------------------------

    def _draw_status_bar(
        self, img: np.ndarray, est: WindEstimate, fw: int,
    ) -> None:
        status = f"Sensor: {', '.join(est.active_sensors) or 'none'}"
        cv2.putText(img, status, (fw - 280, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _C_GREY, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Utility: degrees → 16-point compass name
# ---------------------------------------------------------------------------

_COMPASS_POINTS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]


def _deg_to_compass(deg: float) -> str:
    """Convert a bearing in degrees to a 16-point compass name."""
    idx = round(deg / 22.5) % 16
    return _COMPASS_POINTS[idx]
