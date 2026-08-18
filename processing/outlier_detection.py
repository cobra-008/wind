"""
processing/outlier_detection.py
================================
Robust outlier rejection for wind speed and direction streams.

Two complementary methods are provided:

MAD-based rejection (primary, recommended)
------------------------------------------
Median Absolute Deviation is a robust scale estimator that is far less
sensitive to extreme outliers than the standard deviation.

    MAD = median(|x_i - median(x)|)

The scaled MAD (× 1.4826) is a consistent estimator of the population
standard deviation under a Gaussian distribution.  We use the scaled form
so the multiplier K has the same interpretation as "number of sigma".

Reject if:
    |x - median| > K × 1.4826 × MAD

Chauvenet's Criterion (optional, Gaussian assumption)
------------------------------------------------------
Assumes the data are approximately normally distributed.  For each point:
  1. Compute z = |x - mean| / std.
  2. Compute p = probability of observing |Z| ≥ z under N(0,1).
  3. Reject if  N × p < chauvenet_threshold  (commonly 0.5).

IMPORTANT: Chauvenet's criterion is NOT robust to non-Gaussian tails.
For wind sensor streams (which can have genuine physical spikes from gusts,
sensor glitches, or mechanical resonance) prefer MAD-based rejection.
Chauvenet is available as an opt-in diagnostic aid.

Rate-of-change validation
--------------------------
Catches physically impossible transitions (e.g., 2 m/s → 40 m/s in one
frame).  These are labelled SUSPECT rather than silently discarded, because
a genuine gust could cause a large — but not arbitrarily large — jump.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Optional


# ---------------------------------------------------------------------------
# MAD-based outlier detector
# ---------------------------------------------------------------------------

class MADOutlierDetector:
    """
    Streaming Median Absolute Deviation outlier detector.

    Maintains a sliding window of recent values.  Each new value is tested
    against the window's median ± K × 1.4826 × MAD.

    Parameters
    ----------
    window_size     Number of recent samples used for MAD calculation.
    k               Rejection multiplier (default 3.5 ≈ 3.5-sigma for Gaussian).
    min_samples     Minimum samples in window before rejecting anything.
                    Below this, all values are accepted (insufficient history).
    """

    # Consistency factor: makes scaled MAD a consistent estimator of σ
    # under a Gaussian distribution.
    _CONSISTENCY_FACTOR: float = 1.4826

    def __init__(
        self,
        window_size: int = 30,
        k: float = 3.5,
        min_samples: int = 5,
    ) -> None:
        self._buf: deque[float] = deque(maxlen=window_size)
        self._k = k
        self._min_samples = min_samples

    def is_outlier(self, value: float) -> bool:
        """
        Return True if `value` is an outlier relative to the current window.
        Updates the window regardless of the result.
        """
        result = self._check(value)
        self._buf.append(value)
        return result

    def _check(self, value: float) -> bool:
        if len(self._buf) < self._min_samples:
            return False  # Not enough history to judge.

        buf_list = list(self._buf)
        med = statistics.median(buf_list)
        mad = statistics.median([abs(x - med) for x in buf_list])

        if mad == 0.0:
            # All values identical — any deviation is suspicious.
            return value != med

        scaled_mad = self._CONSISTENCY_FACTOR * mad
        return abs(value - med) > self._k * scaled_mad

    def reset(self) -> None:
        self._buf.clear()

    @property
    def current_median(self) -> Optional[float]:
        if not self._buf:
            return None
        return statistics.median(self._buf)

    @property
    def current_mad(self) -> Optional[float]:
        if len(self._buf) < 2:
            return None
        med = statistics.median(self._buf)
        return statistics.median([abs(x - med) for x in self._buf])


# ---------------------------------------------------------------------------
# Chauvenet's Criterion (optional, Gaussian assumption)
# ---------------------------------------------------------------------------

class ChauvenetDetector:
    """
    Chauvenet's criterion for outlier detection.

    Assumes measurements come from a normal distribution.  Reject a point if
    the expected number of occurrences at its deviation is less than
    `threshold` (default 0.5) in a dataset of size N.

    Limitations
    -----------
    * Assumes Gaussian distribution — NOT appropriate for sensor streams with
      genuine non-Gaussian tails.
    * Should be used only as a secondary, diagnostic filter alongside MAD.
    * As samples are added the mean and std shift, which can mask outliers
      (masking effect); prefer MAD for production use.

    Parameters
    ----------
    window_size     Sliding window size.
    threshold       Chauvenet threshold (commonly 0.5).
    min_samples     Minimum samples before applying the criterion.
    """

    def __init__(
        self,
        window_size: int = 30,
        threshold: float = 0.5,
        min_samples: int = 8,
    ) -> None:
        self._buf: deque[float] = deque(maxlen=window_size)
        self._threshold = threshold
        self._min_samples = min_samples

    def is_outlier(self, value: float) -> bool:
        result = self._check(value)
        self._buf.append(value)
        return result

    def _check(self, value: float) -> bool:
        if len(self._buf) < self._min_samples:
            return False

        buf_list = list(self._buf)
        try:
            mean = statistics.mean(buf_list)
            std = statistics.stdev(buf_list)
        except statistics.StatisticsError:
            return False

        if std == 0.0:
            return value != mean

        z = abs(value - mean) / std
        # Probability that a standard normal RV has |Z| >= z
        # Using erfc: P(|Z| >= z) = erfc(z / sqrt(2))
        p_tail = math.erfc(z / math.sqrt(2.0))
        n = len(buf_list)
        # Chauvenet: reject if expected occurrences < threshold
        return n * p_tail < self._threshold

    def reset(self) -> None:
        self._buf.clear()


# ---------------------------------------------------------------------------
# Rate-of-change validator
# ---------------------------------------------------------------------------

class RateOfChangeValidator:
    """
    Detects physically impossible step changes between consecutive readings.

    If the change per second exceeds `max_rate`, the reading is flagged as
    SUSPECT.  It is NOT automatically rejected — a genuine gust can cause
    large transients, but there are physical limits to how fast wind speed
    can change (limited by atmospheric dynamics).

    Parameters
    ----------
    max_rate_per_second     Maximum believable rate of change (m/s per second
                            for speed, degrees per second for direction).
    """

    def __init__(self, max_rate_per_second: float = 20.0) -> None:
        self._max_rate = max_rate_per_second
        self._last_value: Optional[float] = None
        self._last_timestamp: Optional[float] = None  # seconds

    def is_suspect(self, value: float, timestamp_s: float) -> bool:
        """
        Return True if the rate of change to this value is physically suspect.
        Always updates internal state.
        """
        result = False
        if self._last_value is not None and self._last_timestamp is not None:
            dt = timestamp_s - self._last_timestamp
            if dt > 0:
                rate = abs(value - self._last_value) / dt
                result = rate > self._max_rate

        self._last_value = value
        self._last_timestamp = timestamp_s
        return result

    def reset(self) -> None:
        self._last_value = None
        self._last_timestamp = None
