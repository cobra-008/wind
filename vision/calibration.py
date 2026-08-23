"""
vision/calibration.py
======================
Camera calibration management for optical-flow-based wind estimation.

What calibration does
---------------------
Optical flow gives us a flow field in units of PIXELS PER FRAME.
What we want is METRES PER SECOND.

The key calibration parameter is `calibration_factor`:

    wind_speed_ms = flow_magnitude_px_per_s × calibration_factor

where `flow_magnitude_px_per_s` = flow_magnitude_px_per_frame × FPS.

The calibration factor encodes:
  * Scene geometry (distance from camera to the observed medium)
  * Camera lens field of view
  * Sensor resolution

Calibration modes
-----------------
1. Geometric (automatic estimation):
   Given approximate scene distance and camera HFOV, compute:
       calibration_factor = scene_width_m / (pixel_width × fps)
   where scene_width_m = 2 × distance × tan(HFOV/2).

2. Static noise floor measurement:
   Record the camera aimed at a completely static scene.
   The mean flow magnitude is the noise floor.
   Subtract this from all subsequent measurements.

3. Reference speed entry (manual):
   The operator knows the current wind speed (e.g., from a handheld
   anemometer) and provides it.  The system adjusts the calibration
   factor so the current flow matches that reference speed.

Calibration persistence
-----------------------
Calibration data is saved to and loaded from a JSON file.
Schema is validated on load.

Mounting offset
---------------
The camera mounting_offset_deg describes how the camera's +x image
axis maps to compass directions.  See circular_statistics.py for the
coordinate convention.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Calibration data container
# ---------------------------------------------------------------------------

@dataclass
class CameraCalibration:
    """
    All calibration parameters for one camera-based wind sensor.

    Fields
    ------
    calibration_factor      (m/s) / (px/s)  core conversion factor.
    noise_floor_px_per_s    Optical-flow magnitude (px/s) below which readings
                            are treated as noise rather than real motion.
    mounting_offset_deg     See circular_statistics.flow_vector_to_met_direction.
    min_coverage            Minimum fraction of ROI pixels exhibiting detectable
                            motion for the frame to be considered valid.
    calibration_version     Semantic version string.
    created_at              ISO-8601 UTC timestamp of calibration.
    valid_from / valid_until Validity period; engine flags CALIBRATION_STALE if
                            beyond valid_until.
    operator                Free-text field for audit trail.
    camera_index / width / height / fps  Capture settings used during calibration.
    roi                     ROI used during calibration (fractions of frame).
    """
    calibration_factor: float = 0.00207     # m/s per px/s
    noise_floor_px_per_s: float = 5.0       # px/s
    mounting_offset_deg: float = 0.0
    min_coverage: float = 0.05
    calibration_version: str = "1.0"
    created_at: str = ""
    valid_from: str = ""
    valid_until: str = ""
    operator: str = "auto"
    sensor_id: str = "camera_1"
    sensor_type: str = "camera_optical_flow"
    camera_index: int = 0
    capture_width: int = 1920
    capture_height: int = 1080
    capture_fps: int = 30
    roi: dict = field(default_factory=lambda: {
        "x_frac": 0.1, "y_frac": 0.1, "w_frac": 0.8, "h_frac": 0.8
    })

    @property
    def is_valid(self) -> bool:
        """True if the calibration is within its stated validity period."""
        if not self.valid_until:
            return True   # No expiry set → always valid
        try:
            expiry = datetime.fromisoformat(self.valid_until.replace("Z", "+00:00"))
            return datetime.now(timezone.utc) <= expiry
        except ValueError:
            return True


# ---------------------------------------------------------------------------
# Calibration manager
# ---------------------------------------------------------------------------

class CalibrationManager:
    """
    Loads, saves, and updates camera calibration data.

    Parameters
    ----------
    calibration_path    Path to the JSON calibration file.
    """

    _REQUIRED_KEYS = {"calibration_factor", "noise_floor_px_per_s"}

    def __init__(self, calibration_path: str) -> None:
        self._path = Path(calibration_path)
        self._calibration: Optional[CameraCalibration] = None

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def load(self) -> CameraCalibration:
        """
        Load calibration from the JSON file.

        Raises
        ------
        FileNotFoundError   If the file does not exist.
        ValueError          If required keys are missing or values invalid.
        """
        if not self._path.exists():
            raise FileNotFoundError(
                f"Calibration file not found: {self._path}\n"
                "Run  python main.py --calibrate  to create one."
            )

        with self._path.open("r") as fh:
            data = json.load(fh)

        # Strip comment keys (leading underscore)
        clean = {k: v for k, v in data.items() if not k.startswith("_")}

        missing = self._REQUIRED_KEYS - set(clean.keys())
        if missing:
            raise ValueError(f"Calibration file missing required keys: {missing}")

        if clean.get("calibration_factor", 0) <= 0:
            raise ValueError("calibration_factor must be positive.")
        if clean.get("noise_floor_px_per_s", -1) < 0:
            raise ValueError("noise_floor_px_per_s must be ≥ 0.")

        # Build calibration object from stored dict
        cal = CameraCalibration()
        for k, v in clean.items():
            if hasattr(cal, k):
                setattr(cal, k, v)

        # Sanitize values that can break downstream calculations
        if cal.capture_fps <= 0:
            logger.warning(
                "Calibration has invalid capture_fps=%d — defaulting to 30.", cal.capture_fps
            )
            cal.capture_fps = 30

        # Cap noise floor: an extremely high noise floor will suppress all real wind.
        # If the stored value is > 20 px/s it was likely measured in a very noisy/dark
        # scene; cap it so real wind signals can pass through.
        MAX_STORED_NOISE_FLOOR = 20.0
        if cal.noise_floor_px_per_s > MAX_STORED_NOISE_FLOOR:
            logger.warning(
                "Calibration noise_floor=%.2f px/s exceeds cap of %.1f — clamping.",
                cal.noise_floor_px_per_s, MAX_STORED_NOISE_FLOOR,
            )
            cal.noise_floor_px_per_s = MAX_STORED_NOISE_FLOOR

        if not cal.is_valid:
            logger.warning(
                "Calibration '%s' has passed its valid_until date (%s). "
                "Re-run --calibrate to refresh.",
                self._path.name, cal.valid_until,
            )

        self._calibration = cal
        logger.info(
            "Calibration loaded: factor=%.5f, noise_floor=%.2f px/s",
            cal.calibration_factor, cal.noise_floor_px_per_s,
        )
        return cal

    def save(self, cal: CameraCalibration) -> None:
        """Save calibration to the JSON file, creating directories if needed."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w") as fh:
            json.dump(asdict(cal), fh, indent=2)
        logger.info("Calibration saved to %s", self._path)
        self._calibration = cal

    @property
    def calibration(self) -> Optional[CameraCalibration]:
        return self._calibration

    # ------------------------------------------------------------------
    # Calibration estimation methods
    # ------------------------------------------------------------------

    @staticmethod
    def estimate_from_geometry(
        frame_width_px: int,
        scene_distance_m: float,
        hfov_deg: float,
        fps: float,
    ) -> float:
        """
        Estimate calibration_factor from camera geometry.

        Parameters
        ----------
        frame_width_px      Horizontal resolution (pixels).
        scene_distance_m    Approximate distance from camera to observed scene (m).
        hfov_deg            Camera horizontal field of view (degrees).
        fps                 Frame rate.

        Returns
        -------
        calibration_factor  (m/s) per (px/s).
        """
        half_fov_rad = math.radians(hfov_deg / 2.0)
        scene_width_m = 2.0 * scene_distance_m * math.tan(half_fov_rad)
        px_per_m = frame_width_px / scene_width_m
        # 1 px/frame → fps px/s → 1/px_per_m m/s per px/s
        factor = 1.0 / (px_per_m)  # This gives m/px → divide by fps later? No:
        # wind_speed = flow_px_per_s × factor
        # flow_px_per_s = flow_px_per_frame × fps
        # wind_speed = flow_px_per_frame × fps × factor
        # We want factor such that wind_speed = flow_px_per_s × factor
        # px_per_m = frame_width / scene_width  →  m per px = 1/px_per_m
        # So factor = m_per_px = 1 / px_per_m
        factor = 1.0 / px_per_m
        logger.info(
            "Geometric calibration: scene_width=%.2fm, px_per_m=%.1f, factor=%.6f",
            scene_width_m, px_per_m, factor,
        )
        return factor

    @staticmethod
    def measure_noise_floor(
        flow_magnitudes_px_s: list[float],
        percentile: float = 90.0,
    ) -> float:
        """
        Estimate the noise floor from a sequence of flow magnitudes captured
        on a completely static scene (no wind, no motion).

        Uses the specified percentile to set a conservative noise floor.

        Parameters
        ----------
        flow_magnitudes_px_s    List of mean flow magnitudes (px/s) from
                                frames captured with no real motion.
        percentile              Percentile to use for the noise floor estimate.
                                90th percentile is a conservative choice.

        Returns
        -------
        noise_floor_px_s        Flow magnitude (px/s) below which readings are
                                considered noise.
        """
        if not flow_magnitudes_px_s:
            return 5.0  # Default fallback

        sorted_mags = sorted(flow_magnitudes_px_s)
        idx = int(len(sorted_mags) * percentile / 100.0)
        idx = min(idx, len(sorted_mags) - 1)
        noise_floor = sorted_mags[idx]
        logger.info(
            "Noise floor measured: %.2f px/s (at %.0f-th percentile of %d frames)",
            noise_floor, percentile, len(sorted_mags),
        )
        return noise_floor

    @staticmethod
    def calibrate_from_reference_speed(
        reference_speed_ms: float,
        observed_flow_px_s: float,
    ) -> float:
        """
        Compute calibration_factor from a known reference speed.

        The operator provides the current wind speed (e.g., from a handheld
        anemometer) and the system computes the factor that makes the
        optical-flow magnitude match.

        Parameters
        ----------
        reference_speed_ms      Known wind speed (m/s).
        observed_flow_px_s      Current mean optical-flow magnitude (px/s).

        Returns
        -------
        calibration_factor

        Raises
        ------
        ValueError if observed_flow_px_s ≤ 0 or reference_speed_ms ≤ 0.
        """
        if observed_flow_px_s <= 0:
            raise ValueError("Observed flow must be positive for reference calibration.")
        if reference_speed_ms <= 0:
            raise ValueError("Reference speed must be positive.")
        factor = reference_speed_ms / observed_flow_px_s
        logger.info(
            "Reference calibration: %.2f m/s / %.2f px/s = factor %.6f",
            reference_speed_ms, observed_flow_px_s, factor,
        )
        return factor

    def build_calibration(
        self,
        calibration_factor: float,
        noise_floor_px_s: float,
        camera_index: int,
        frame_width: int,
        frame_height: int,
        fps: float,
        mounting_offset_deg: float = 0.0,
        roi: Optional[dict] = None,
        operator: str = "auto",
    ) -> CameraCalibration:
        """Build and return a CameraCalibration object ready to be saved."""
        now = datetime.now(timezone.utc).isoformat()
        cal = CameraCalibration(
            calibration_factor=calibration_factor,
            noise_floor_px_per_s=noise_floor_px_s,
            mounting_offset_deg=mounting_offset_deg,
            calibration_version="1.0",
            created_at=now,
            valid_from=now,
            valid_until="",     # No expiry — operator can set manually
            operator=operator,
            camera_index=camera_index,
            capture_width=frame_width,
            capture_height=frame_height,
            capture_fps=int(fps),
            roi=roi or {"x_frac": 0.1, "y_frac": 0.1, "w_frac": 0.8, "h_frac": 0.8},
        )
        return cal
