"""
config/settings.py
==================
Centralised configuration for the CV-based wind measurement system.

All operating parameters live here. Never hard-code site-specific constants
anywhere else in the codebase.  A YAML config file (--config path) overrides
these defaults; environment variables prefixed WIND_ override everything.

Sign convention for declination
--------------------------------
  MAGNETIC_DECLINATION_DEG = +2.4  →  true = magnetic + 2.4
  Positive value means magnetic north is west of true north (East declination).
  Normalise result to [0, 360).

Direction convention
--------------------
  Meteorological "FROM" direction: the compass bearing FROM WHICH the wind
  is coming.  If optical-flow vectors point rightward (east), the wind is
  coming from the west, so reported direction = 270°.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml  # PyYAML; gracefully handled if absent

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent.parent
CALIBRATION_DIR = ROOT_DIR / "config" / "calibration"
DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "logs"

# ---------------------------------------------------------------------------
# Camera / capture
# ---------------------------------------------------------------------------
CAMERA_INDEX: int = 0              # OpenCV capture index (0 = default webcam)
CAMERA_WIDTH: int = 1920           # Requested capture width  (pixels)
CAMERA_HEIGHT: int = 1080          # Requested capture height (pixels)
CAMERA_FPS: int = 30               # Requested capture frame-rate

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
CALIBRATION_FILE: str = str(CALIBRATION_DIR / "camera_1.json")

# Pixels-per-second → m/s conversion factor.
# Determined during calibration; used as fallback before first calibration run.
#
# Derivation of default:
#   Typical 1080p webcam with 78° diagonal FOV aimed at a scene ~3 m away.
#   Horizontal FOV ≈ 67°, scene width ≈ 2 * 3 * tan(33.5°) ≈ 3.97 m.
#   Pixels per metre ≈ 1920 / 3.97 ≈ 484 px/m.
#   At 30 FPS, 1 px/frame = 30 px/s.
#   1 px/s ≈ 1/484 m/s ≈ 0.00207 m/s.
#
# This is a conservative default; the calibration routine refines it.
DEFAULT_CALIBRATION_FACTOR: float = 0.00207   # (m/s) / (px/s)

# Scale factor applied to the pixel/second flow magnitude to convert
# to estimated m/s (before calibration is run this uses DEFAULT_CALIBRATION_FACTOR).
# Post-calibration, this is overwritten by the value stored in CALIBRATION_FILE.
CALIBRATION_FACTOR: float = DEFAULT_CALIBRATION_FACTOR

# ---------------------------------------------------------------------------
# Direction
# ---------------------------------------------------------------------------
MAGNETIC_DECLINATION_DEG: float = 0.0   # Degrees; set to local value.
DIRECTION_REFERENCE: str = "true_north"  # "true_north" or "magnetic_north"
SENSOR_MOUNTING_OFFSET_DEG: float = 0.0  # Camera pointing offset from north.

# ---------------------------------------------------------------------------
# Speed limits
# ---------------------------------------------------------------------------
MAX_VALID_WIND_SPEED: float = 75.0   # m/s  (~hurricane force)
MIN_VALID_WIND_SPEED: float = 0.0    # m/s  (calm)
CALM_THRESHOLD_MS: float = 0.3       # m/s; below this, wind is considered CALM
SPEED_UNIT: str = "m/s"             # Output unit: m/s | km/h | knots | mph

UNIT_CONVERSIONS: dict[str, float] = {
    "m/s":   1.0,
    "km/h":  3.6,
    "knots": 1.94384,
    "mph":   2.23694,
}

# ---------------------------------------------------------------------------
# Optical flow
# ---------------------------------------------------------------------------
# Farneback dense optical flow parameters (cv2.calcOpticalFlowFarneback)
OF_PYR_SCALE: float = 0.5
OF_LEVELS: int = 3
OF_WINSIZE: int = 15
OF_ITERATIONS: int = 3
OF_POLY_N: int = 5
OF_POLY_SIGMA: float = 1.2
OF_FLAGS: int = 0

# Minimum flow magnitude (px/frame) to include a vector in wind estimation.
# Vectors below this are treated as stationary noise.
OF_MIN_MAGNITUDE_PX: float = 0.5

# Fraction of pixels in ROI that must have flow > OF_MIN_MAGNITUDE_PX
# for the frame to be considered valid.
OF_MIN_COVERAGE: float = 0.05   # 5% of ROI pixels must be moving

# Maximum allowed flow magnitude (px/frame).  Prevents tracking errors.
OF_MAX_MAGNITUDE_PX: float = 80.0

# ---------------------------------------------------------------------------
# ROI (region of interest)
# ---------------------------------------------------------------------------
# Default ROI as fraction of frame: (x, y, w, h) all in [0, 1].
# Actual pixel coordinates are computed at runtime from frame dimensions.
ROI_DEFAULT_XFRAC: float = 0.1
ROI_DEFAULT_YFRAC: float = 0.1
ROI_DEFAULT_WFRAC: float = 0.8
ROI_DEFAULT_HFRAC: float = 0.8

# ---------------------------------------------------------------------------
# Signal processing windows
# ---------------------------------------------------------------------------
SAMPLING_RATE_HZ: float = 30.0         # Effective output rate
AVERAGING_WINDOW_SECONDS: float = 3.0  # General smoothing window
SHORT_TERM_WINDOW_SECONDS: float = 2.0 # Short-term average (gust baseline)
LONG_TERM_WINDOW_SECONDS: float = 10.0 # Long-term average (mean wind)

# EMA smoothing factor (0 < alpha <= 1; higher = less smoothing).
EMA_ALPHA_SPEED: float = 0.15
EMA_ALPHA_DIRECTION: float = 0.10

# ---------------------------------------------------------------------------
# Outlier rejection
# ---------------------------------------------------------------------------
MAD_MULTIPLIER: float = 3.5          # |x - median| > K * 1.4826 * MAD → reject
OUTLIER_HISTORY_FRAMES: int = 30     # Frames held for MAD calculation

# ---------------------------------------------------------------------------
# Gust detection
# ---------------------------------------------------------------------------
GUST_THRESHOLD_MS: float = 1.5      # Absolute m/s above baseline
GUST_RELATIVE_FACTOR: float = 1.5   # speed > baseline * factor → gust candidate
GUST_DURATION_SECONDS: float = 1.0  # Min sustained duration to confirm gust
GUST_LOOKBACK_SECONDS: float = 3.0  # Baseline window for gust comparison

# ---------------------------------------------------------------------------
# Turbulence
# ---------------------------------------------------------------------------
TURBULENCE_LOW_THRESHOLD: float = 0.10    # TI < 0.10 → LOW
TURBULENCE_HIGH_THRESHOLD: float = 0.25   # TI > 0.25 → HIGH
TURBULENCE_WINDOW_SECONDS: float = 5.0

# ---------------------------------------------------------------------------
# Quality / uncertainty
# ---------------------------------------------------------------------------
MAX_DIRECTION_UNCERTAINTY_DEG: float = 45.0
MAX_SPEED_UNCERTAINTY: float = 5.0   # m/s; above this → SUSPECT

# Mean-resultant-length below this → low directional confidence.
MIN_RESULTANT_LENGTH: float = 0.3

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
DISPLAY_WINDOW_NAME: str = "Wind Estimation — Live"
DISPLAY_SCALE: float = 1.0          # Scale factor for the output window
SHOW_FLOW_OVERLAY: bool = True       # Draw flow vectors on frame
FLOW_STEP: int = 16                  # Grid step for drawing flow vectors (px)
COMPASS_RADIUS: int = 80            # Compass rose radius (px)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"             # DEBUG | INFO | WARNING | ERROR | CRITICAL
LOG_FILE: str = str(LOG_DIR / "wind.log")

# ---------------------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------------------
CSV_OUTPUT_FILE: str = str(DATA_DIR / "wind_log.csv")
CSV_ENABLED: bool = True

# ---------------------------------------------------------------------------
# Loader — YAML + environment variable overrides
# ---------------------------------------------------------------------------

def load_from_yaml(path: str) -> None:
    """
    Override module-level settings from a YAML file.
    Keys in the YAML must match settings names exactly (case-insensitive).
    Only scalar, list, and dict values supported.
    """
    import importlib
    import sys

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with p.open("r") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}

    module = sys.modules[__name__]
    for key, value in data.items():
        attr = key.upper()
        if hasattr(module, attr):
            setattr(module, attr, value)
        else:
            logging.getLogger(__name__).warning(
                "Unknown config key '%s' in %s — ignored.", key, path
            )


def apply_env_overrides() -> None:
    """
    Override settings via environment variables prefixed WIND_.
    Example: WIND_CAMERA_INDEX=1 overrides CAMERA_INDEX.
    Only existing settings are overridden; unknown WIND_ vars are logged.
    """
    import sys

    module = sys.modules[__name__]
    prefix = "WIND_"
    for env_key, raw_value in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        attr = env_key[len(prefix):]
        if not hasattr(module, attr):
            logging.getLogger(__name__).debug(
                "Unknown env var %s — ignored.", env_key
            )
            continue
        current = getattr(module, attr)
        try:
            if isinstance(current, bool):
                setattr(module, attr, raw_value.lower() in ("1", "true", "yes"))
            elif isinstance(current, int):
                setattr(module, attr, int(raw_value))
            elif isinstance(current, float):
                setattr(module, attr, float(raw_value))
            else:
                setattr(module, attr, raw_value)
        except ValueError:
            logging.getLogger(__name__).warning(
                "Cannot parse env var %s=%s as %s — ignored.",
                env_key, raw_value, type(current).__name__,
            )


def configure_logging() -> None:
    """Set up root logger with level and optional file handler."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        handlers.append(logging.FileHandler(LOG_FILE, encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
        force=True,
    )
