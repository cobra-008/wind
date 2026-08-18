"""
processing/turbulence.py
=========================
Turbulence intensity estimator for a streaming wind-speed signal.

Turbulence Intensity (TI) definition
--------------------------------------
    TI = σ_u / ū

where:
    σ_u  =  standard deviation of wind speed over the analysis window
    ū    =  mean wind speed over the same window

This is the standard surface-layer turbulence intensity metric used in
wind-energy assessment and atmospheric boundary-layer studies (IEC 61400-1).

IMPORTANT limitations
----------------------
* TI from a single point sensor does not characterise the full turbulence
  spectrum.  It only captures temporal variability at the measurement point.
* Optical-flow-based speed estimates have their own noise floor that
  artificially inflates the computed TI.  The `noise_floor_ms` parameter
  subtracts a baseline variance to partially compensate.
* This metric should be treated as INDICATIVE rather than a rigorous
  atmospheric turbulence measurement.

Threshold classification
------------------------
    TI < LOW_THRESHOLD   →  LOW
    LOW ≤ TI < HIGH      →  MODERATE
    TI ≥ HIGH_THRESHOLD  →  HIGH

These thresholds are configurable and have no universal physical meaning.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Optional

from models.measurement import TurbulenceLevel


class TurbulenceEstimator:
    """
    Streaming turbulence intensity estimator using a sliding window.

    Parameters
    ----------
    window_s            Analysis window duration (seconds).
    fps                 Expected call rate (Hz) — used to size the deque.
    low_threshold       TI below this → LOW turbulence.
    high_threshold      TI above this → HIGH turbulence.
    noise_floor_ms      Subtract this from σ_u to compensate for instrument
                        noise floor (m/s).  Set to 0 to disable.
    min_mean_ms         If mean speed < this value, TI is undefined (avoid
                        division by near-zero mean).  Returns None.
    """

    def __init__(
        self,
        window_s: float = 5.0,
        fps: float = 30.0,
        low_threshold: float = 0.10,
        high_threshold: float = 0.25,
        noise_floor_ms: float = 0.0,
        min_mean_ms: float = 0.05,
    ) -> None:
        count = max(2, int(window_s * fps))
        self._buf: deque[float] = deque(maxlen=count)
        self._low = low_threshold
        self._high = high_threshold
        self._noise_floor = noise_floor_ms
        self._min_mean = min_mean_ms

    def update(self, speed_ms: float) -> tuple[Optional[float], Optional[TurbulenceLevel]]:
        """
        Add a speed sample and return (TI, TurbulenceLevel).

        Returns (None, None) if the window does not yet have enough data or
        the mean speed is too low for TI to be meaningful.
        """
        self._buf.append(speed_ms)

        if len(self._buf) < 2:
            return None, None

        buf_list = list(self._buf)
        mean_u = statistics.mean(buf_list)

        if mean_u < self._min_mean:
            # Near-calm conditions: TI is mathematically undefined (0/0 territory).
            return None, None

        sigma_u = statistics.stdev(buf_list)

        # Subtract noise floor (never allow negative σ)
        sigma_corrected = max(0.0, sigma_u - self._noise_floor)

        ti = sigma_corrected / mean_u
        level = self._classify(ti)
        return ti, level

    def _classify(self, ti: float) -> TurbulenceLevel:
        if ti < self._low:
            return TurbulenceLevel.LOW
        if ti < self._high:
            return TurbulenceLevel.MODERATE
        return TurbulenceLevel.HIGH

    @property
    def current_std(self) -> Optional[float]:
        if len(self._buf) < 2:
            return None
        return statistics.stdev(self._buf)

    @property
    def current_mean(self) -> Optional[float]:
        if not self._buf:
            return None
        return statistics.mean(self._buf)

    def reset(self) -> None:
        self._buf.clear()
