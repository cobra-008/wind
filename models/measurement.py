"""
models/measurement.py
=====================
Typed data-model classes used throughout the pipeline.

Design rationale
----------------
* All speeds are stored in SI units (m/s).  Conversion happens only at
  input/output boundaries — never inside processing logic.
* Every directional value carries an explicit DirectionReference to prevent
  accidental mixing of magnetic and true-north bearings.
* Timestamps are Python datetime objects (UTC) — never bare floats — to
  prevent clock-drift and timezone confusion.
* Separation of 'confidence' (0–1 subjective quality) from 'uncertainty'
  (physically meaningful ±σ in m/s or degrees) is intentional.  The fusion
  engine uses uncertainty for mathematically rigorous inverse-variance
  weighting; confidence is supplementary metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class DirectionReference(str, Enum):
    """Explicit label for every directional measurement."""
    TRUE_NORTH = "true_north"
    MAGNETIC_NORTH = "magnetic_north"
    UNKNOWN = "unknown"


class QualityFlag(str, Enum):
    """High-level quality classification for the final wind estimate."""
    GOOD = "good"
    SUSPECT = "suspect"
    FAILED = "failed"


class SensorStatus(str, Enum):
    """Operational state of a sensor."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"     # Occasional errors but still usable
    STALE = "stale"           # No update within SENSOR_STALE_AFTER_SECONDS
    FAILED = "failed"         # Timeout or critical error


class TurbulenceLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class DiagnosticCode(str, Enum):
    """Fine-grained diagnostic flags that may be combined on a single output."""
    SENSOR_TIMEOUT = "SENSOR_TIMEOUT"
    SENSOR_STALE = "SENSOR_STALE"
    OUTLIER_REJECTED = "OUTLIER_REJECTED"
    SENSOR_DISAGREEMENT = "SENSOR_DISAGREEMENT"
    HIGH_UNCERTAINTY = "HIGH_UNCERTAINTY"
    STALE_DATA = "STALE_DATA"
    GUST_ACTIVE = "GUST_ACTIVE"
    HIGH_TURBULENCE = "HIGH_TURBULENCE"
    CALIBRATION_MISSING = "CALIBRATION_MISSING"
    CALIBRATION_STALE = "CALIBRATION_STALE"
    LOW_COVERAGE = "LOW_COVERAGE"          # Insufficient moving pixels in ROI
    LOW_TEXTURE = "LOW_TEXTURE"            # ROI lacks optical-flow texture
    CAMERA_MOTION = "CAMERA_MOTION"        # Detected camera shake
    CAMERA_OCCLUDED = "CAMERA_OCCLUDED"
    NOISE_FLOOR = "NOISE_FLOOR"            # Flow magnitude below noise floor
    FRAME_DROP = "FRAME_DROP"


# ---------------------------------------------------------------------------
# Frame-level optical flow result
# ---------------------------------------------------------------------------

@dataclass
class FrameFlowResult:
    """
    Raw result from a single optical-flow computation on one video frame.

    Attributes
    ----------
    timestamp       UTC time of frame capture.
    mean_flow_x     Mean horizontal optical-flow component (px/frame).
                    Positive = rightward motion of features in frame.
    mean_flow_y     Mean vertical optical-flow component (px/frame).
                    Positive = downward motion (OpenCV image coordinates).
    magnitude_px_s  Mean flow magnitude (px/second) = sqrt(x²+y²) * FPS.
    coverage        Fraction of ROI pixels with detectable motion (0–1).
    valid           True if frame passed all quality checks.
    diagnostics     Set of diagnostic codes for this frame.
    fps             Effective frame-rate used to convert px/frame → px/s.
    """
    timestamp: datetime
    mean_flow_x: float          # px/frame
    mean_flow_y: float          # px/frame
    magnitude_px_s: float       # px/s  (= sqrt(x²+y²) * fps)
    coverage: float             # [0, 1]
    valid: bool
    fps: float
    diagnostics: set[DiagnosticCode] = field(default_factory=set)

    # Derived: direction of motion in image coordinates (degrees, 0=right, CCW+)
    @property
    def flow_angle_deg(self) -> float:
        """
        Angle of the mean flow vector in standard math convention
        (0° = right/East, counter-clockwise positive).
        """
        import math
        return math.degrees(math.atan2(-self.mean_flow_y, self.mean_flow_x))


# ---------------------------------------------------------------------------
# Single calibrated wind measurement
# ---------------------------------------------------------------------------

@dataclass
class WindMeasurement:
    """
    Calibrated wind measurement derived from one or more processed frames.

    speed_ms            Estimated wind speed in m/s (SI; convert at output).
    direction_deg       Meteorological FROM direction, referenced to
                        direction_reference.  Range [0, 360).
    speed_uncertainty   ±1-sigma uncertainty in m/s.
    direction_uncertainty_deg  ±1-sigma circular uncertainty in degrees.
    confidence          Subjective quality score in [0, 1].  Higher = more
                        reliable.  Used for display; NOT used for weighting.
    direction_reference Explicit north reference (always set, never UNKNOWN
                        in a valid measurement).
    status              Sensor operational status.
    diagnostics         Any active diagnostic codes.
    """
    timestamp: datetime
    speed_ms: float
    direction_deg: float
    speed_uncertainty: float
    direction_uncertainty_deg: float
    confidence: float
    direction_reference: DirectionReference
    status: SensorStatus
    sensor_id: str = "camera_1"
    diagnostics: set[DiagnosticCode] = field(default_factory=set)

    # Mean resultant length from circular statistics (1 = perfect agreement)
    resultant_length: float = 1.0


# ---------------------------------------------------------------------------
# Gust state
# ---------------------------------------------------------------------------

@dataclass
class GustEvent:
    """
    Represents a detected wind-gust event.

    Attributes
    ----------
    gust_start      UTC time when gust criterion was first met.
    gust_peak_ms    Peak gust speed (m/s) observed during the event.
    gust_end        UTC time when gust criterion was no longer met (None if ongoing).
    gust_duration_s Elapsed duration (seconds) of the gust so far.
    peak_direction  Estimated direction at peak gust (degrees).
    """
    gust_start: datetime
    gust_peak_ms: float
    peak_direction: float
    gust_end: Optional[datetime] = None
    gust_duration_s: float = 0.0

    @property
    def active(self) -> bool:
        return self.gust_end is None


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def utcnow() -> datetime:
    """Return the current UTC time (timezone-aware)."""
    return datetime.now(tz=timezone.utc)
