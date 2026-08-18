"""
processing/gust_detection.py
==============================
Gust detection state machine.

Meteorological distinction
---------------------------
A GUST is a short-duration, high-speed event superimposed on the mean wind.
It is NOT simply a high instantaneous reading — it must be sustained for a
minimum duration to be considered a true gust rather than sensor noise.

WMO / surface-station convention (adapted for this system)
-----------------------------------------------------------
A gust is detected when the instantaneous speed exceeds the short-term
average by at least GUST_THRESHOLD_MS AND/OR the relative factor.

States
------
IDLE        →  CANDIDATE  when gust criterion is first met
CANDIDATE   →  ACTIVE     when the criterion holds for GUST_DURATION_SECONDS
ACTIVE      →  IDLE       when the criterion is no longer met

Outputs
-------
gust_detected   True during ACTIVE state.
gust_peak_ms    Peak speed (m/s) observed during the current gust event.
gust_event      GustEvent dataclass with timing and peak data.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Optional


from models.measurement import GustEvent, utcnow

logger = logging.getLogger(__name__)


class GustDetector:
    """
    State-machine gust detector for a streaming wind-speed signal.

    Parameters
    ----------
    gust_threshold_ms       Absolute m/s above baseline to qualify as a gust.
    gust_relative_factor    Speed relative to baseline (e.g. 1.5 = 50% above).
    min_duration_s          Minimum sustained duration (seconds) to confirm gust.
    short_term_window_s     Window for computing short-term (baseline) average.
    long_term_window_s      Window for long-term average (informational).
    fps                     Expected call rate (used to convert windows to counts).
    """

    class _State:
        IDLE = "idle"
        CANDIDATE = "candidate"
        ACTIVE = "active"

    def __init__(
        self,
        gust_threshold_ms: float = 1.5,
        gust_relative_factor: float = 1.5,
        min_duration_s: float = 1.0,
        short_term_window_s: float = 3.0,
        long_term_window_s: float = 10.0,
        fps: float = 30.0,
    ) -> None:
        self._threshold = gust_threshold_ms
        self._rel_factor = gust_relative_factor
        self._fps = fps
        # Convert minimum gust duration from seconds to frame count.
        # Frame-count tracking is deterministic and testable — it doesn't
        # depend on wall-clock speed (which fails in tight unit-test loops).
        self._min_frames: int = max(1, int(min_duration_s * fps))

        short_count = max(2, int(short_term_window_s * fps))
        long_count = max(2, int(long_term_window_s * fps))

        self._short_buf: deque[float] = deque(maxlen=short_count)
        self._long_buf: deque[float] = deque(maxlen=long_count)

        self._state = self._State.IDLE
        self._candidate_frames: int = 0   # frames elapsed in CANDIDATE state
        self._active_frames: int = 0      # frames elapsed in ACTIVE state
        self._current_gust: Optional[GustEvent] = None
        self._last_gust: Optional[GustEvent] = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(self, speed_ms: float, direction_deg: float = 0.0) -> Optional[GustEvent]:
        """
        Feed the latest speed measurement (m/s) and return the active
        GustEvent if a gust is currently confirmed, else None.

        `direction_deg` is recorded for the peak-direction field.
        """
        self._short_buf.append(speed_ms)
        self._long_buf.append(speed_ms)

        baseline = self._short_term_avg()
        gust_criterion = self._is_gust(speed_ms, baseline)

        if self._state == self._State.IDLE:
            if gust_criterion:
                self._state = self._State.CANDIDATE
                self._candidate_frames = 1
                logger.debug("Gust CANDIDATE: %.2f m/s (baseline %.2f)", speed_ms, baseline)

        elif self._state == self._State.CANDIDATE:
            if not gust_criterion:
                # Criterion not sustained long enough — reset to IDLE
                self._state = self._State.IDLE
                self._candidate_frames = 0
                logger.debug("Gust candidate dismissed (not sustained).")
            else:
                self._candidate_frames += 1
                if self._candidate_frames >= self._min_frames:
                    # Gust has been sustained for the minimum required duration.
                    self._state = self._State.ACTIVE
                    self._active_frames = 0
                    self._current_gust = GustEvent(
                        gust_start=utcnow(),
                        gust_peak_ms=speed_ms,
                        peak_direction=direction_deg,
                    )
                    logger.info(
                        "Gust CONFIRMED: peak=%.2f m/s dir=%.1f° (after %d frames)",
                        speed_ms, direction_deg, self._candidate_frames,
                    )

        elif self._state == self._State.ACTIVE:
            self._active_frames += 1
            if self._current_gust and speed_ms > self._current_gust.gust_peak_ms:
                self._current_gust.gust_peak_ms = speed_ms
                self._current_gust.peak_direction = direction_deg

            if not gust_criterion:
                # Gust ended — record it
                if self._current_gust:
                    self._current_gust.gust_end = utcnow()
                    self._current_gust.gust_duration_s = self._active_frames / self._fps
                    logger.info(
                        "Gust ENDED: peak=%.2f m/s duration=%.1fs (%d frames)",
                        self._current_gust.gust_peak_ms,
                        self._current_gust.gust_duration_s,
                        self._active_frames,
                    )
                    self._last_gust = self._current_gust
                    self._current_gust = None
                self._state = self._State.IDLE
                self._candidate_frames = 0

        # Keep live duration updated (in seconds) while gust is active
        if self._current_gust:
            self._current_gust.gust_duration_s = self._active_frames / self._fps

        return self._current_gust

    @property
    def gust_active(self) -> bool:
        return self._state == self._State.ACTIVE

    @property
    def last_gust(self) -> Optional[GustEvent]:
        return self._last_gust

    def short_term_avg(self) -> float:
        return self._short_term_avg()

    def long_term_avg(self) -> float:
        return self._long_term_avg()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _short_term_avg(self) -> float:
        if not self._short_buf:
            return 0.0
        return sum(self._short_buf) / len(self._short_buf)

    def _long_term_avg(self) -> float:
        if not self._long_buf:
            return 0.0
        return sum(self._long_buf) / len(self._long_buf)

    def _is_gust(self, speed: float, baseline: float) -> bool:
        """True if the speed satisfies either the absolute or relative gust criterion."""
        if baseline <= 0:
            # No baseline yet; use absolute threshold only.
            return speed > self._threshold

        absolute_ok = (speed - baseline) >= self._threshold
        relative_ok = speed >= baseline * self._rel_factor
        return absolute_ok or relative_ok
