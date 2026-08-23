"""
fcs_hud.py
==========
Fire Control System HUD renderer.

Extends the existing wind HUDRenderer to add:
  - Fixed crosshair     (white + at frame center — barrel point-of-aim)
  - Corrected crosshair (red/green + shifted by ballistic drop + drift)
  - Target lock box     (cyan rectangle around CSRT-tracked target)
  - Ballistic panel     (right-side panel: range, drop, drift, TOF, preset)
  - Projectile dropdown (on-screen selector, cycled with P key)
  - Range adjustment    ([ / ] keys, displayed in ballistic panel)

Layout
------
  Full frame:
    ├── ROI boundary (existing)
    ├── Flow-vector overlay (existing, optional)
    ├── Fixed crosshair (center)
    ├── Corrected crosshair (center + offset)
    ├── Target lock box + distance-to-target indicator
    ├── Wind HUD panel (bottom-left, existing)
    └── Ballistic panel (bottom-right)
"""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from fcs_ballistic import BallisticResult, ProjectilePreset, PRESETS
from fcs_tracker import TrackResult
from models.output import WindEstimate, QualityFlag
from vision.display import HUDRenderer   # re-use existing colours / helpers

# ---------------------------------------------------------------------------
# Colour palette  (BGR)
# ---------------------------------------------------------------------------
_C_FIXED_XH   = (240, 240, 240)   # white  — fixed crosshair
_C_CORR_XH    = (40,  220, 80)    # green  — corrected crosshair (good quality)
_C_CORR_BAD   = (60,  80,  230)   # red    — corrected crosshair (bad wind quality)
_C_LOCK_BOX   = (220, 200, 40)    # cyan
_C_LOST_BOX   = (60,  130, 200)   # amber  — tracker lost
_C_PANEL_BG   = (20,  20,  28)
_C_PANEL_BD   = (70,  70,  90)
_C_CYAN       = (220, 200, 40)
_C_WHITE      = (240, 240, 240)
_C_GREY       = (140, 140, 150)
_C_GREEN      = (60,  220, 100)
_C_AMBER      = (40,  170, 255)
_C_RED        = (60,  60,  230)
_C_HIGHLIGHT  = (180, 255, 180)   # bright green text
_C_DIM        = (90,  90,  100)

_FONT   = cv2.FONT_HERSHEY_SIMPLEX
_FONT_D = cv2.FONT_HERSHEY_DUPLEX

# Pixels-per-meter at reference range for crosshair offset scaling.
# Updated each frame based on actual frame size.
_REF_PPM = 1.0   # will be set in render()


def _sign_str(v: float) -> str:
    return f"+{v:.1f}" if v >= 0 else f"{v:.1f}"


def _moa_str(moa: float, negative: bool = False) -> str:
    sign = "-" if negative else "+"
    return f"{sign}{moa:.1f} MOA"


class FCSHUDRenderer:
    """
    Full Fire Control HUD.

    Parameters
    ----------
    base_hud            Existing HUDRenderer from wind project (for flow overlay
                        and wind panel).
    frame_w, frame_h    Camera frame dimensions.
    fov_deg             Camera horizontal FOV [degrees] — for px/m calculation.
    presets             List of ProjectilePreset objects (default: fcs_ballistic.PRESETS).
    """

    def __init__(
        self,
        base_hud: HUDRenderer,
        frame_w: int,
        frame_h: int,
        fov_deg: float = 67.0,
        presets: Optional[list[ProjectilePreset]] = None,
    ) -> None:
        self._base = base_hud
        self._fw   = frame_w
        self._fh   = frame_h
        self._fov  = fov_deg
        self._cx   = frame_w // 2
        self._cy   = frame_h // 2

        self._presets: list[ProjectilePreset] = presets if presets else list(PRESETS)
        self._preset_idx: int = 0

        self._range_m: float = 300.0          # default range
        self._range_step: float = 10.0        # step per keypress
        self._range_min: float = 0.5
        self._range_max: float = 5000.0
        self._auto_range: bool = False        # True = driven by depth estimator

        self._show_dropdown: bool = False      # P toggles
        self._dropdown_flash: float = 0.0     # fade-out timer
        self._show_depth_overlay: bool = False # D key toggles
        self._last_result: Optional[BallisticResult] = None

        # px/m at current range (recomputed each frame)
        self._ppm: float = 1.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def current_preset(self) -> ProjectilePreset:
        return self._presets[self._preset_idx]

    @property
    def range_m(self) -> float:
        return self._range_m

    def next_preset(self) -> ProjectilePreset:
        self._preset_idx = (self._preset_idx + 1) % len(self._presets)
        self._show_dropdown = True
        self._dropdown_flash = time.monotonic()
        return self.current_preset

    def prev_preset(self) -> ProjectilePreset:
        self._preset_idx = (self._preset_idx - 1) % len(self._presets)
        self._show_dropdown = True
        self._dropdown_flash = time.monotonic()
        return self.current_preset

    def increase_range(self) -> float:
        self._auto_range = False
        self._range_m = min(self._range_max, self._range_m + self._range_step)
        return self._range_m

    def decrease_range(self) -> float:
        self._auto_range = False
        self._range_m = max(self._range_min, self._range_m - self._range_step)
        return self._range_m

    def set_auto_range(self, range_m: float) -> None:
        """Called by main loop when depth estimator has a new range estimate."""
        if range_m is not None:
            self._range_m = float(range_m)
            self._auto_range = True

    def toggle_depth_overlay(self) -> bool:
        self._show_depth_overlay = not self._show_depth_overlay
        return self._show_depth_overlay

    def toggle_dropdown(self) -> bool:
        self._show_dropdown = not self._show_dropdown
        if self._show_dropdown:
            self._dropdown_flash = time.monotonic()
        return self._show_dropdown

    # ------------------------------------------------------------------
    # Main render method
    # ------------------------------------------------------------------

    def render(
        self,
        frame: np.ndarray,
        wind_estimate: Optional[WindEstimate],
        roi: Tuple[int, int, int, int],
        track_result: TrackResult,
        ballistic_result: Optional[BallisticResult],
        flow_field: Optional[np.ndarray] = None,
        processing_scale: float = 0.5,
        depth_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compose the full FCS HUD on top of the camera frame.
        """
        self._last_result = ballistic_result

        # Recompute pixels-per-metre at current range for crosshair offset
        # Using angular projection: 1m at range R subtends atan(1/R) radians
        # In frame: pixels = (frame_w / (2 * tan(fov/2))) * (1/range)
        f_px = self._fw / (2.0 * math.tan(math.radians(self._fov / 2.0)))
        self._ppm = f_px / max(self._range_m, 1.0)

        out = frame.copy()

        # 1. Depth map overlay (if active)
        if self._show_depth_overlay and depth_map is not None:
            # Blend the depth map over the full frame at low opacity
            depth_resized = cv2.resize(depth_map, (self._fw, self._fh))
            cv2.addWeighted(out, 0.55, depth_resized, 0.45, 0, out)
            cv2.putText(out, "DEPTH VIEW [D]", (10, 30),
                        _FONT_D, 0.60, _C_CYAN, 1, cv2.LINE_AA)

        # 2. ROI boundary
        rx, ry, rw, rh = roi
        cv2.rectangle(out, (rx, ry), (rx+rw, ry+rh), (80, 180, 255), 1)

        # 3. Flow overlay (delegate to base)
        if self._base._show_flow and flow_field is not None:
            self._base._draw_flow_overlay(out, flow_field, roi, processing_scale)

        # 4. Target lock box
        self._draw_target_lock(out, track_result)

        # 5. Fixed crosshair (always at frame center)
        self._draw_fixed_crosshair(out)

        # 6. Corrected crosshair (offset by ballistic result)
        self._draw_corrected_crosshair(out, ballistic_result, wind_estimate)

        # 7. Wind HUD panel (bottom-left, existing)
        pw = min(self._fw - 20, 620)
        ph = 180
        py = self._fh - ph - 10
        self._base._draw_hud_panel(out, wind_estimate, 10, py, pw, ph)
        if wind_estimate and wind_estimate.gust_detected:
            self._base._draw_gust_border(out, self._fh, self._fw)
        if wind_estimate:
            self._base._draw_status_bar(out, wind_estimate, self._fw)

        # 8. Ballistic panel (bottom-right)
        self._draw_ballistic_panel(out, ballistic_result, wind_estimate)

        # 9. Projectile dropdown (if visible)
        if self._show_dropdown:
            elapsed = time.monotonic() - self._dropdown_flash
            if elapsed < 4.0:
                self._draw_preset_dropdown(out)
            else:
                self._show_dropdown = False

        # 10. Wind quality warning banner
        if wind_estimate is not None and wind_estimate.wind_speed_ms == 0.0:
            self._draw_calm_banner(out)

        return out

    # ------------------------------------------------------------------
    # Fixed crosshair
    # ------------------------------------------------------------------

    def _draw_fixed_crosshair(self, img: np.ndarray) -> None:
        cx, cy = self._cx, self._cy
        arm  = 22
        gap  = 6
        thick = 1

        # Horizontal arms
        cv2.line(img, (cx - arm, cy), (cx - gap, cy), _C_FIXED_XH, thick, cv2.LINE_AA)
        cv2.line(img, (cx + gap, cy), (cx + arm, cy), _C_FIXED_XH, thick, cv2.LINE_AA)
        # Vertical arms
        cv2.line(img, (cx, cy - arm), (cx, cy - gap), _C_FIXED_XH, thick, cv2.LINE_AA)
        cv2.line(img, (cx, cy + gap), (cx, cy + arm), _C_FIXED_XH, thick, cv2.LINE_AA)
        # Center dot
        cv2.circle(img, (cx, cy), 2, _C_FIXED_XH, -1, cv2.LINE_AA)

        # Subtle tick marks at 45°
        d = 14
        cv2.line(img, (cx-d, cy-d), (cx-d+4, cy-d+4), _C_DIM, 1, cv2.LINE_AA)
        cv2.line(img, (cx+d, cy-d), (cx+d-4, cy-d+4), _C_DIM, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Corrected crosshair
    # ------------------------------------------------------------------

    def _draw_corrected_crosshair(
        self,
        img: np.ndarray,
        br: Optional[BallisticResult],
        we: Optional[WindEstimate],
    ) -> None:
        if br is None:
            return

        # drop_m < 0 (low), drift_m > 0 (right)
        # Crosshair shift: to HIT the target we aim UP by |drop| and LEFT by drift
        # So corrected crosshair is at:  cx - drift_px,  cy + drop_px
        drop_px  = int(br.drop_m  * self._ppm)   # negative → shift up
        drift_px = int(br.drift_m * self._ppm)   # positive → shift right

        # Aim-point is where we should place barrel to compensate:
        #   Aim UP   by |drop_px| → subtract from cy
        #   Aim LEFT by drift_px → subtract from cx
        cx_c = self._cx - drift_px
        cy_c = self._cy + drop_px   # drop_m is negative so +drop_px shifts up

        cx_c = int(np.clip(cx_c, 20, self._fw - 20))
        cy_c = int(np.clip(cy_c, 20, self._fh - 20))

        # Colour: green when wind quality good, red otherwise
        if we and we.quality_flag == QualityFlag.GOOD:
            col = _C_CORR_XH
        elif we and we.quality_flag == QualityFlag.SUSPECT:
            col = _C_AMBER
        else:
            col = _C_CORR_BAD

        arm  = 18
        gap  = 5
        thick = 2

        cv2.line(img, (cx_c - arm, cy_c), (cx_c - gap, cy_c), col, thick, cv2.LINE_AA)
        cv2.line(img, (cx_c + gap, cy_c), (cx_c + arm, cy_c), col, thick, cv2.LINE_AA)
        cv2.line(img, (cx_c, cy_c - arm), (cx_c, cy_c - gap), col, thick, cv2.LINE_AA)
        cv2.line(img, (cx_c, cy_c + gap), (cx_c, cy_c + arm), col, thick, cv2.LINE_AA)
        cv2.circle(img, (cx_c, cy_c), 3, col, -1, cv2.LINE_AA)

        # Line from fixed → corrected (shows offset visually)
        if abs(cx_c - self._cx) > 4 or abs(cy_c - self._cy) > 4:
            cv2.line(img, (self._cx, self._cy), (cx_c, cy_c),
                     (*col[:2], max(0, col[2]-60)), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Target lock box
    # ------------------------------------------------------------------

    def _draw_target_lock(self, img: np.ndarray, tr: TrackResult) -> None:
        if not tr.locked or tr.bbox is None:
            return

        x, y, w, h = tr.bbox
        col = _C_LOCK_BOX if tr.lost_frames == 0 else _C_LOST_BOX
        corner = min(w, h) // 4

        # Corner brackets (tactical style)
        pts = [
            ((x, y),         (x+corner, y),     (x, y+corner)),
            ((x+w, y),       (x+w-corner, y),   (x+w, y+corner)),
            ((x, y+h),       (x+corner, y+h),   (x, y+h-corner)),
            ((x+w, y+h),     (x+w-corner, y+h), (x+w, y+h-corner)),
        ]
        for apex, p1, p2 in pts:
            cv2.line(img, apex, p1, col, 2, cv2.LINE_AA)
            cv2.line(img, apex, p2, col, 2, cv2.LINE_AA)

        # Centroid dot
        if tr.centroid:
            cv2.circle(img, tr.centroid, 3, col, -1, cv2.LINE_AA)

        # Lock status label
        status = "TRACKING" if tr.lost_frames == 0 else f"SEARCHING [{tr.lost_frames}]"
        cv2.putText(img, status, (x, y - 8), _FONT, 0.42, col, 1, cv2.LINE_AA)

        # Age label
        age_str = f"{tr.age_s:.1f}s"
        cv2.putText(img, age_str, (x + w - 36, y - 8), _FONT, 0.38, _C_GREY, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Ballistic panel (bottom-right)
    # ------------------------------------------------------------------

    def _draw_ballistic_panel(
        self,
        img: np.ndarray,
        br: Optional[BallisticResult],
        we: Optional[WindEstimate],
    ) -> None:
        pw = 280
        ph = 200
        px = self._fw - pw - 10
        py = self._fh - ph - 10

        # Semi-transparent background
        overlay = img.copy()
        cv2.rectangle(overlay, (px, py), (px+pw, py+ph), _C_PANEL_BG, -1)
        cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)
        cv2.rectangle(img, (px, py), (px+pw, py+ph), _C_PANEL_BD, 1)

        # Title
        cv2.putText(img, "BALLISTIC FCS", (px+10, py+20),
                    _FONT_D, 0.55, _C_CYAN, 1, cv2.LINE_AA)

        # Separator
        cv2.line(img, (px+8, py+27), (px+pw-8, py+27), _C_PANEL_BD, 1)

        lx, ly = px + 12, py + 44
        ls = 22   # line step

        def row(label: str, value: str, col=_C_WHITE) -> None:
            nonlocal ly
            cv2.putText(img, label, (lx, ly), _FONT, 0.40, _C_GREY, 1, cv2.LINE_AA)
            cv2.putText(img, value, (lx + 95, ly), _FONT, 0.42, col, 1, cv2.LINE_AA)
            ly += ls

        # Range row (with +/- hint and AUTO/MANUAL indicator)
        cv2.putText(img, "RANGE", (lx, ly), _FONT, 0.40, _C_GREY, 1, cv2.LINE_AA)
        range_col = _C_CYAN if self._auto_range else _C_AMBER
        range_mode_str = "AUTO" if self._auto_range else "MAN"
        cv2.putText(img, f"{self._range_m:.0f} m", (lx+95, ly), _FONT, 0.46, range_col, 1, cv2.LINE_AA)
        cv2.putText(img, f"[{range_mode_str}]", (lx+175, ly), _FONT, 0.32, _C_DIM, 1, cv2.LINE_AA)
        cv2.putText(img, "[ / ]", (lx+220, ly), _FONT, 0.28, _C_DIM, 1, cv2.LINE_AA)
        ly += ls

        if br is not None:
            drop_sign = "-" if br.drop_m < 0 else "+"
            drift_sign = "+" if br.drift_m >= 0 else "-"
            row("DROP",
                f"{drop_sign}{abs(br.drop_cm):.1f}cm  {_moa_str(br.drop_moa, br.drop_m<0)}",
                _C_CORR_XH)
            row("DRIFT",
                f"{drift_sign}{abs(br.drift_cm):.1f}cm  {_moa_str(br.drift_moa, br.drift_m<0)}",
                _C_CORR_XH)
            row("TOF", f"{br.tof_s:.3f} s")
            row("V-IMPACT", f"{br.impact_vel_mps:.0f} m/s")

            # Wind source row
            wind_src = f"{br.wind_speed_ms:.1f} m/s  {br.wind_dir_deg:.0f}°"
            row("WIND", wind_src, _C_AMBER if br.wind_speed_ms > 0.5 else _C_GREY)
        else:
            row("DROP",     "-- solving --", _C_GREY)
            row("DRIFT",    "-- solving --", _C_GREY)
            row("TOF",      "---", _C_GREY)
            row("V-IMPACT", "---", _C_GREY)
            row("WIND",     "--- no data ---", _C_GREY)

        # Separator
        cv2.line(img, (px+8, ly), (px+pw-8, ly), _C_PANEL_BD, 1)
        ly += 6

        # Projectile preset row
        cv2.putText(img, "PROJ", (lx, ly), _FONT, 0.40, _C_GREY, 1, cv2.LINE_AA)
        preset_name = self.current_preset.name
        # Truncate if too long
        if len(preset_name) > 20:
            preset_name = preset_name[:19] + "…"
        cv2.putText(img, preset_name, (lx+50, ly), _FONT, 0.38, _C_HIGHLIGHT, 1, cv2.LINE_AA)
        cv2.putText(img, "[P]", (lx+pw-50, ly), _FONT, 0.30, _C_DIM, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Preset dropdown overlay
    # ------------------------------------------------------------------

    def _draw_preset_dropdown(self, img: np.ndarray) -> None:
        n = len(self._presets)
        iw = 320
        ih = 22 * n + 30
        ix = self._fw - iw - 10
        iy = self._fh - 200 - ih - 20

        overlay = img.copy()
        cv2.rectangle(overlay, (ix, iy), (ix+iw, iy+ih), (15, 15, 22), -1)
        cv2.addWeighted(overlay, 0.90, img, 0.10, 0, img)
        cv2.rectangle(img, (ix, iy), (ix+iw, iy+ih), _C_PANEL_BD, 1)

        cv2.putText(img, "SELECT PROJECTILE  [P]", (ix+10, iy+18),
                    _FONT, 0.42, _C_CYAN, 1, cv2.LINE_AA)
        cv2.line(img, (ix+8, iy+24), (ix+iw-8, iy+24), _C_PANEL_BD, 1)

        for i, preset in enumerate(self._presets):
            y_row = iy + 26 + (i+1) * 22
            if i == self._preset_idx:
                cv2.rectangle(img, (ix+4, y_row-14), (ix+iw-4, y_row+4),
                              (40, 80, 40), -1)
                col = _C_HIGHLIGHT
            else:
                col = _C_WHITE
            label = f"  {i+1}. {preset.name}  ({preset.muzzle_vel_mps:.0f} m/s)"
            cv2.putText(img, label, (ix+8, y_row), _FONT, 0.38, col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Wind calm / quality warning banner
    # ------------------------------------------------------------------

    def _draw_calm_banner(self, img: np.ndarray) -> None:
        """Draw a subtle top-centre banner when wind reads 0 m/s."""
        bw, bh = 340, 26
        bx = (self._fw - bw) // 2
        by = 8
        overlay = img.copy()
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (20, 20, 60), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), _C_PANEL_BD, 1)
        cv2.putText(
            img,
            "WIND: CALM / LOW FLOW  — adjust ROI or recalibrate",
            (bx + 6, by + 17),
            _FONT, 0.35, _C_AMBER, 1, cv2.LINE_AA,
        )
