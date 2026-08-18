"""
models/output.py
================
Final output data model — the structured result returned by the wind engine
after every processing cycle.

The WindEstimate is the single public contract between the core engine and
any consumer (display, API, CSV logger, JSON formatter).  No consumer should
reach into internal processing structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from models.measurement import (
    DiagnosticCode,
    DirectionReference,
    GustEvent,
    QualityFlag,
    SensorStatus,
    TurbulenceLevel,
)


@dataclass
class SpeedUncertainty:
    """
    Asymmetric or symmetric speed uncertainty interval.

    lower   Estimated lower bound (m/s).
    upper   Estimated upper bound (m/s).
    sigma   ±1-sigma value (m/s); used when the interval is symmetric.
    """
    lower: float
    upper: float
    sigma: float


@dataclass
class WindEstimate:
    """
    Final typed wind estimate produced by the processing engine.

    Fields are grouped by category to make serialisation and display easy.

    Unit handling
    -------------
    * `wind_speed` is in the configured output unit (e.g. m/s, km/h, knots).
    * `wind_speed_ms` always holds the SI value for internal use.
    * `speed_uncertainty` is in the same unit as `wind_speed`.

    Direction convention
    --------------------
    Meteorological FROM direction: the bearing from which the wind is blowing.
    E.g., wind_direction=270 means wind comes from the west.

    Direction reference
    -------------------
    Always explicitly TRUE_NORTH or MAGNETIC_NORTH — never unlabelled.
    """

    # ---- Core result -------------------------------------------------------
    timestamp: datetime
    wind_speed: float               # Output unit (converted from m/s)
    wind_speed_ms: float            # Always m/s (internal reference)
    wind_speed_unit: str
    wind_direction: float           # Degrees [0, 360) — FROM direction
    direction_reference: DirectionReference

    # ---- Uncertainty -------------------------------------------------------
    speed_uncertainty: SpeedUncertainty
    direction_uncertainty_deg: float

    # ---- Quality -----------------------------------------------------------
    quality_flag: QualityFlag
    confidence: float               # [0, 1] subjective confidence

    # ---- Gust --------------------------------------------------------------
    gust_detected: bool
    gust_peak_speed: Optional[float]   # Output unit; None if no gust
    active_gust: Optional[GustEvent] = None

    # ---- Turbulence --------------------------------------------------------
    turbulence_index: Optional[float] = None    # TI = σ/μ
    turbulence_level: Optional[TurbulenceLevel] = None

    # ---- Sensor info -------------------------------------------------------
    active_sensors: list[str] = field(default_factory=list)
    rejected_sensors: list[str] = field(default_factory=list)

    # ---- Diagnostics -------------------------------------------------------
    diagnostics: set[DiagnosticCode] = field(default_factory=set)
    sensor_status: SensorStatus = SensorStatus.HEALTHY
    calibration_valid: bool = True

    # ---- Short-/long-term averages (informational) -------------------------
    short_term_avg_ms: Optional[float] = None   # m/s
    long_term_avg_ms: Optional[float] = None    # m/s

    def to_dict(self) -> dict:
        """
        Serialise to a plain Python dict suitable for JSON output.
        All enums are converted to their string values.
        """
        return {
            "timestamp": self.timestamp.isoformat(),
            "wind_speed": round(self.wind_speed, 2),
            "wind_speed_unit": self.wind_speed_unit,
            "wind_speed_ms": round(self.wind_speed_ms, 3),
            "wind_direction": round(self.wind_direction, 1),
            "direction_reference": self.direction_reference.value,
            "speed_uncertainty": {
                "lower": round(self.speed_uncertainty.lower, 2),
                "upper": round(self.speed_uncertainty.upper, 2),
                "sigma": round(self.speed_uncertainty.sigma, 3),
            },
            "direction_uncertainty_deg": round(self.direction_uncertainty_deg, 1),
            "quality_flag": self.quality_flag.value,
            "confidence": round(self.confidence, 3),
            "gust_detected": self.gust_detected,
            "gust_peak_speed": (
                round(self.gust_peak_speed, 2)
                if self.gust_peak_speed is not None else None
            ),
            "turbulence_index": (
                round(self.turbulence_index, 3)
                if self.turbulence_index is not None else None
            ),
            "turbulence_level": (
                self.turbulence_level.value
                if self.turbulence_level is not None else None
            ),
            "active_sensors": self.active_sensors,
            "rejected_sensors": self.rejected_sensors,
            "diagnostics": [d.value for d in self.diagnostics],
            "sensor_status": self.sensor_status.value,
            "calibration_valid": self.calibration_valid,
            "short_term_avg_ms": (
                round(self.short_term_avg_ms, 3)
                if self.short_term_avg_ms is not None else None
            ),
            "long_term_avg_ms": (
                round(self.long_term_avg_ms, 3)
                if self.long_term_avg_ms is not None else None
            ),
        }
