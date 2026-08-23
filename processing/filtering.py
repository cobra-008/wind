"""
processing/filtering.py
========================
Signal-conditioning filters for wind speed and direction streams.

Filters provided
----------------
MovingAverage       Simple unweighted sliding window.
MedianFilter        Order-statistics spike suppressor.
EMAFilter           Exponential moving average (recursive IIR).
CircularEMAFilter   EMA for circular quantities (wind direction).
                    Operates on the (cos, sin) vector to avoid wrap-around.

All filters are stateful objects that accept one sample at a time, making
them compatible with a real-time streaming architecture without requiring
the entire history to be loaded into memory.  Internal buffers use
collections.deque with a fixed maxlen for bounded memory.

WHY SEPARATE CIRCULAR EMA FOR DIRECTION?
-----------------------------------------
A regular scalar EMA applied to degrees fails at the 0°/360° wrap-around.
For example, smoothing from 350° towards 10° would transiently pass through
175° — which is 175° away from the correct answer.

The CircularEMAFilter maintains an EMA of (cos θ, sin θ) separately and
recovers the smoothed angle via atan2.  This is numerically correct for any
angular distance.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional


# ---------------------------------------------------------------------------
# Moving Average
# ---------------------------------------------------------------------------

class MovingAverage:
    """
    Unweighted sliding-window moving average.

    Memory:  O(window_size).
    Update:  O(1) amortised (deque pop/push).

    Parameters
    ----------
    window_size     Number of samples to average over.  Must be ≥ 1.
    """

    def __init__(self, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be ≥ 1.")
        self._buf: deque[float] = deque(maxlen=window_size)
        self._total: float = 0.0

    def update(self, value: float) -> float:
        """Add a sample and return the current mean."""
        if len(self._buf) == self._buf.maxlen:
            # Oldest sample is about to be evicted.
            self._total -= self._buf[0]
        self._buf.append(value)
        self._total += value
        return self._total / len(self._buf)

    @property
    def value(self) -> Optional[float]:
        """Current mean; None if no samples have been added."""
        return self._total / len(self._buf) if self._buf else None

    @property
    def filled(self) -> bool:
        """True once the window is full."""
        return len(self._buf) == self._buf.maxlen

    def reset(self) -> None:
        self._buf.clear()
        self._total = 0.0


# ---------------------------------------------------------------------------
# Median Filter
# ---------------------------------------------------------------------------

class MedianFilter:
    """
    Sliding-window median filter for impulsive-noise suppression.

    Use this before the moving average when the sensor occasionally produces
    sharp spike outliers.  The median is robust to those spikes.

    Memory:  O(window_size).
    Update:  O(window_size log window_size) — sort on every call.
             Acceptable for window sizes < 100 at typical wind-sensor rates.
    """

    def __init__(self, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be ≥ 1.")
        self._buf: deque[float] = deque(maxlen=window_size)

    def update(self, value: float) -> float:
        """Add a sample and return the current median."""
        self._buf.append(value)
        sorted_buf = sorted(self._buf)
        n = len(sorted_buf)
        mid = n // 2
        if n % 2 == 1:
            return sorted_buf[mid]
        return (sorted_buf[mid - 1] + sorted_buf[mid]) / 2.0

    @property
    def value(self) -> Optional[float]:
        if not self._buf:
            return None
        s = sorted(self._buf)
        n = len(s)
        mid = n // 2
        return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0

    def reset(self) -> None:
        self._buf.clear()


# ---------------------------------------------------------------------------
# Exponential Moving Average (scalar)
# ---------------------------------------------------------------------------

class EMAFilter:
    """
    Exponential Moving Average for scalar quantities.

    filtered_t = alpha * x_t + (1 - alpha) * filtered_(t-1)

    Parameters
    ----------
    alpha   Smoothing factor ∈ (0, 1].
            alpha → 1  :  no smoothing (output = input).
            alpha → 0  :  heavy smoothing (slow response).
    seed    Initial value.  If None, the first input is used as seed.
    """

    def __init__(self, alpha: float, seed: Optional[float] = None) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        self._alpha = alpha
        self._value: Optional[float] = seed
        self._initialised = seed is not None

    def update(self, value: float) -> float:
        """Apply one EMA step and return the filtered value."""
        if not self._initialised:
            self._value = value
            self._initialised = True
        else:
            self._value = self._alpha * value + (1.0 - self._alpha) * self._value  # type: ignore[operator]
        return self._value  # type: ignore[return-value]

    @property
    def value(self) -> Optional[float]:
        return self._value

    def reset(self, seed: Optional[float] = None) -> None:
        self._value = seed
        self._initialised = seed is not None


# ---------------------------------------------------------------------------
# Circular EMA (for wind direction)
# ---------------------------------------------------------------------------

class CircularEMAFilter:
    """
    EMA applied to circular (angular) quantities such as wind direction.

    Maintains separate EMA trackers for cos(θ) and sin(θ), then recovers
    the smoothed angle via atan2.

    This is the correct approach for direction smoothing because it naturally
    handles the 0°/360° wrap-around without any special-case logic.

    Parameters
    ----------
    alpha   Smoothing factor ∈ (0, 1].  Same semantics as EMAFilter.
    """

    def __init__(self, alpha: float) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        self._alpha = alpha
        self._ema_cos = EMAFilter(alpha)
        self._ema_sin = EMAFilter(alpha)

    @property  # type: ignore[override]
    def _alpha(self) -> float:  # type: ignore[override]
        return self.__alpha

    @_alpha.setter
    def _alpha(self, value: float) -> None:
        self.__alpha = value
        # Propagate to child filters if they already exist
        if hasattr(self, '_ema_cos'):
            self._ema_cos._alpha = value
        if hasattr(self, '_ema_sin'):
            self._ema_sin._alpha = value

    def update(self, angle_deg: float) -> float:
        """
        Feed one directional sample and return the smoothed direction (degrees).
        """
        rad = math.radians(angle_deg)
        c = self._ema_cos.update(math.cos(rad))
        s = self._ema_sin.update(math.sin(rad))
        smoothed = math.degrees(math.atan2(s, c)) % 360.0
        return smoothed

    @property
    def value(self) -> Optional[float]:
        c = self._ema_cos.value
        s = self._ema_sin.value
        if c is None or s is None:
            return None
        return math.degrees(math.atan2(s, c)) % 360.0

    @property
    def resultant_length(self) -> float:
        """
        Magnitude of the EMA'd unit vector — proxy for directional consistency.
        Drops toward 0 if the direction is rapidly changing.
        """
        c = self._ema_cos.value or 0.0
        s = self._ema_sin.value or 0.0
        return math.hypot(c, s)

    def reset(self) -> None:
        self._ema_cos.reset()
        self._ema_sin.reset()
