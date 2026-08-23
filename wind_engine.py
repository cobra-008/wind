"""
wind_engine.py
==============
Central wind estimation engine.

This module owns the full processing pipeline:
  FrameFlowResult (raw optical flow)
        │
        ▼
  Validation (range, coverage, camera shake)
        │
        ▼
  Outlier rejection (MAD on speed history)
        │
        ▼
  Calibrated speed & direction (m/s, met direction)
        │
        ▼
  EMA smoothing (speed + circular direction EMA)
        │
        ▼
  Gust detection (state machine)
        │
        ▼
  Turbulence estimation (TI = σ/μ)
        │
        ▼
  Uncertainty estimation
        │
        ▼
  WindEstimate (final typed output)

Thread safety
-------------
This class is NOT thread-safe.  All calls must come from the same thread
(typically the main video-capture loop).

Separation of concerns
-----------------------
This class does NOT interact with OpenCV directly.  It receives processed
FrameFlowResult objects.  The camera capture and optical flow computation
happen in main.py / OpticalFlowEngine.  This keeps the engine independently
testable without a camera.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import config.settings as cfg
from models.measurement import (
    DiagnosticCode,
    DirectionReference,
    FrameFlowResult,
    SensorStatus,
    WindMeasurement,
    utcnow,
)
from models.output import QualityFlag, SpeedUncertainty, WindEstimate
from processing.circular_statistics import (
    circular_std,
    flow_vector_to_met_direction,
    mean_resultant_length,
)
from processing.filtering import CircularEMAFilter, EMAFilter, MovingAverage
from processing.gust_detection import GustDetector
from processing.outlier_detection import MADOutlierDetector, RateOfChangeValidator
from processing.turbulence import TurbulenceEstimator
from vision.calibration import CameraCalibration

logger = logging.getLogger(__name__)


class WindEngine:
    """
    Main wind processing engine.

    Parameters
    ----------
    calibration         CameraCalibration object.
    speed_unit          Output speed unit string.
    direction_reference DirectionReference for the final output.
    magnetic_declination_deg  Applied when converting magnetic → true north.
    mounting_offset_deg Camera mounting offset (degrees CW from true north to
                        the camera's +x direction).
    """

    def __init__(
        self,
        calibration: CameraCalibration,
        speed_unit: str = "m/s",
        direction_reference: DirectionReference = DirectionReference.TRUE_NORTH,
        magnetic_declination_deg: float = 0.0,
        mounting_offset_deg: float = 0.0,
    ) -> None:
        self._cal = calibration
        self._speed_unit = speed_unit
        self._direction_ref = direction_reference
        self._declination = magnetic_declination_deg
        self._mounting_offset = mounting_offset_deg

        # Use a sane FPS regardless of what calibration stored.
        fps = max(15.0, float(calibration.capture_fps))

        # --- Signal processing ---
        window_samples = max(2, int(cfg.AVERAGING_WINDOW_SECONDS * fps))
        short_samples = max(2, int(cfg.SHORT_TERM_WINDOW_SECONDS * fps))
        long_samples = max(2, int(cfg.LONG_TERM_WINDOW_SECONDS * fps))

        # Adaptive EMA: start fast (alpha=0.4) for quick response on startup,
        # ramp down to the configured alpha after WARMUP_FRAMES frames.
        self._warmup_frames = 60
        self._speed_ema = EMAFilter(0.4)          # will be updated post-warmup
        self._dir_ema = CircularEMAFilter(0.4)    # will be updated post-warmup
        self._speed_ma = MovingAverage(window_samples)
        self._short_ma = MovingAverage(short_samples)
        self._long_ma = MovingAverage(long_samples)

        # --- Outlier detection ---
        self._mad = MADOutlierDetector(
            window_size=cfg.OUTLIER_HISTORY_FRAMES,
            k=cfg.MAD_MULTIPLIER,
        )
        self._roc = RateOfChangeValidator(max_rate_per_second=15.0)

        # --- Direction history for circular stats ---
        from collections import deque
        dir_count = max(2, int(cfg.AVERAGING_WINDOW_SECONDS * fps))
        self._dir_history: deque[float] = deque(maxlen=dir_count)
        self._last_valid_direction: float = 0.0

        # --- Gust detection ---
        self._gust = GustDetector(
            gust_threshold_ms=cfg.GUST_THRESHOLD_MS,
            gust_relative_factor=cfg.GUST_RELATIVE_FACTOR,
            min_duration_s=cfg.GUST_DURATION_SECONDS,
            short_term_window_s=cfg.SHORT_TERM_WINDOW_SECONDS,
            long_term_window_s=cfg.LONG_TERM_WINDOW_SECONDS,
            fps=fps,
        )

        # --- Turbulence ---
        self._turbulence = TurbulenceEstimator(
            window_s=cfg.TURBULENCE_WINDOW_SECONDS,
            fps=fps,
            low_threshold=cfg.TURBULENCE_LOW_THRESHOLD,
            high_threshold=cfg.TURBULENCE_HIGH_THRESHOLD,
        )

        # --- State ---
        self._last_estimate: Optional[WindEstimate] = None
        self._consecutive_invalid = 0
        self._sensor_status = SensorStatus.HEALTHY
        self._frames_processed = 0
        self._frame_timestamp_s: float = 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def process(self, flow: FrameFlowResult) -> Optional[WindEstimate]:
        """
        Process a FrameFlowResult and return a WindEstimate.

        Returns None only during initial warm-up (first frame with no flow).
        On invalid frames, returns a degraded estimate rather than None
        so that the display always has something to show.
        """
        self._frames_processed += 1
        self._frame_timestamp_s = flow.timestamp.timestamp()

        # --- Adaptive EMA warmup ---
        # After WARMUP_FRAMES, switch to the configured (slower) alpha so the
        # display responds instantly on startup but remains stable long-term.
        if self._frames_processed == self._warmup_frames:
            self._speed_ema._alpha = cfg.EMA_ALPHA_SPEED
            self._dir_ema._alpha   = cfg.EMA_ALPHA_DIRECTION

        diagnostics: set[DiagnosticCode] = set(flow.diagnostics)
        is_valid = flow.valid

        # CAMERA_MOTION is now a quality-suspect flag, not a discard flag.
        # We pass measurements through with degraded quality so the user
        # sees a SUSPECT reading rather than a stuck 0 m/s reading.
        camera_motion_suspected = DiagnosticCode.CAMERA_MOTION in diagnostics

        # --- Validate speed range ---
        speed_raw_ms = flow.magnitude_px_s * self._cal.calibration_factor

        if not is_valid and not camera_motion_suspected:
            self._consecutive_invalid += 1
            if self._consecutive_invalid > 5:
                self._sensor_status = SensorStatus.DEGRADED
            diagnostics.add(DiagnosticCode.LOW_COVERAGE)
        else:
            self._consecutive_invalid = max(0, self._consecutive_invalid - 1)
            self._sensor_status = SensorStatus.HEALTHY

        if math.isnan(speed_raw_ms) or math.isinf(speed_raw_ms):
            logger.warning("Invalid speed (NaN/Inf) — skipping frame.")
            return self._failed_estimate(diagnostics, flow.timestamp)

        speed_raw_ms = max(cfg.MIN_VALID_WIND_SPEED, min(speed_raw_ms, cfg.MAX_VALID_WIND_SPEED))

        # --- Outlier rejection (MAD) on speed ---
        # IMPORTANT: We check outlier status but do NOT replace with median for large
        # rapid increases — those could be genuine gusts.  Instead, we only replace
        # with the median if the value also fails the rate-of-change check (i.e., it
        # is both statistically anomalous AND physically impossible given the sensor
        # rate).  Genuine gusts are fast but not instantaneously infinite.
        outlier = self._mad.is_outlier(speed_raw_ms)

        # --- Rate-of-change check ---
        roc_suspect = self._roc.is_suspect(speed_raw_ms, self._frame_timestamp_s)

        if outlier and roc_suspect:
            # Both statistically outlier AND rate-of-change impossible → likely sensor error.
            diagnostics.add(DiagnosticCode.OUTLIER_REJECTED)
            logger.debug("Speed sensor error (outlier+ROC): %.3f m/s → replacing with median", speed_raw_ms)
            speed_raw_ms = self._mad.current_median or speed_raw_ms
        elif outlier:
            # Statistically unusual but plausible rate → could be a real gust.
            # Flag it, but pass the value through.
            diagnostics.add(DiagnosticCode.OUTLIER_REJECTED)
            logger.debug("Speed outlier flagged (possible gust): %.3f m/s", speed_raw_ms)

        # --- Calm threshold (lowered from 0.3 to 0.15 m/s) ---
        calm_threshold = getattr(cfg, 'CALM_THRESHOLD_MS', 0.15)
        calm_threshold = min(calm_threshold, 0.15)  # never exceed 0.15 regardless of config
        if speed_raw_ms < calm_threshold:
            speed_raw_ms = 0.0
            # Keep last valid direction rather than resetting to EMA value
            direction_raw_deg = self._last_valid_direction
        else:
            # --- Convert flow vectors to meteorological direction ---
            direction_raw_deg = flow_vector_to_met_direction(
                flow.mean_flow_x,
                flow.mean_flow_y,
                self._mounting_offset,
            )
            self._last_valid_direction = direction_raw_deg

            # --- Magnetic → True North correction ---
            if self._direction_ref == DirectionReference.TRUE_NORTH:
                direction_raw_deg = (direction_raw_deg + self._declination) % 360.0

        # --- EMA smoothing ---
        speed_smooth = self._speed_ema.update(speed_raw_ms)
        direction_smooth = self._dir_ema.update(direction_raw_deg)

        # --- Moving averages (for gust and turbulence) ---
        self._speed_ma.update(speed_smooth)
        short_avg = self._short_ma.update(speed_smooth)
        long_avg = self._long_ma.update(speed_smooth)

        # --- Direction history for uncertainty ---
        if is_valid:
            self._dir_history.append(direction_raw_deg)

        # --- Gust detection ---
        active_gust = self._gust.update(speed_smooth, direction_smooth)
        gust_detected = self._gust.gust_active

        # --- Turbulence ---
        ti, turb_level = self._turbulence.update(speed_smooth)

        # --- Uncertainty estimation ---
        speed_uncertainty = self._estimate_speed_uncertainty(speed_smooth)
        dir_uncertainty = self._estimate_direction_uncertainty()

        # --- Quality flag ---
        quality = self._compute_quality(
            is_valid=is_valid,
            diagnostics=diagnostics,
            speed_ms=speed_smooth,
            speed_uncertainty=speed_uncertainty.sigma,
            dir_uncertainty=dir_uncertainty,
        )

        # --- Confidence score ---
        confidence = self._compute_confidence(
            is_valid=is_valid,
            coverage=flow.coverage,
            resultant_length=self._dir_ema.resultant_length,
            diagnostics=diagnostics,
        )

        # --- Unit conversion ---
        conversion = cfg.UNIT_CONVERSIONS.get(self._speed_unit, 1.0)
        speed_output = speed_smooth * conversion
        speed_unc_converted = SpeedUncertainty(
            lower=(speed_smooth - speed_uncertainty.sigma) * conversion,
            upper=(speed_smooth + speed_uncertainty.sigma) * conversion,
            sigma=speed_uncertainty.sigma * conversion,
        )
        gust_peak_output: Optional[float] = None
        if active_gust:
            gust_peak_output = active_gust.gust_peak_ms * conversion

        estimate = WindEstimate(
            timestamp=flow.timestamp,
            wind_speed=round(speed_output, 3),
            wind_speed_ms=round(speed_smooth, 4),
            wind_speed_unit=self._speed_unit,
            wind_direction=round(direction_smooth, 2),
            direction_reference=self._direction_ref,
            speed_uncertainty=speed_unc_converted,
            direction_uncertainty_deg=round(dir_uncertainty, 2),
            quality_flag=quality,
            confidence=round(confidence, 3),
            gust_detected=gust_detected,
            gust_peak_speed=gust_peak_output,
            active_gust=active_gust,
            turbulence_index=round(ti, 4) if ti is not None else None,
            turbulence_level=turb_level,
            active_sensors=["camera_1"],
            rejected_sensors=[],
            diagnostics=diagnostics,
            sensor_status=self._sensor_status,
            calibration_valid=self._cal.is_valid,
            short_term_avg_ms=round(short_avg, 4),
            long_term_avg_ms=round(long_avg, 4),
        )

        if DiagnosticCode.HIGH_UNCERTAINTY in diagnostics:
            estimate.rejected_sensors = []

        self._last_estimate = estimate
        return estimate

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _estimate_speed_uncertainty(self, speed_ms: float) -> SpeedUncertainty:
        """
        Estimate speed uncertainty combining:
        * Calibration model uncertainty (± fraction of calibration factor)
        * Current MAD of the speed signal
        * Minimum instrument floor

        This is a defensible heuristic; exact propagation would require
        knowledge of the camera sensor's noise model and scene characteristics.
        """
        # Calibration uncertainty: ±20% of reading is conservative for
        # optical-flow-derived wind speed.
        calibration_sigma = speed_ms * 0.20

        # Signal noise from MAD (current window)
        mad_val = self._mad.current_mad
        if mad_val is not None:
            signal_sigma = 1.4826 * mad_val
        else:
            signal_sigma = 0.0

        # Combined (root sum of squares)
        combined = math.sqrt(calibration_sigma**2 + signal_sigma**2 + 0.05**2)
        combined = min(combined, cfg.MAX_SPEED_UNCERTAINTY)

        return SpeedUncertainty(
            lower=max(0.0, speed_ms - combined),
            upper=speed_ms + combined,
            sigma=combined,
        )

    def _estimate_direction_uncertainty(self) -> float:
        """
        Estimate directional uncertainty (degrees) from the circular standard
        deviation of the recent direction history.

        A mean resultant length R close to 1 → low dispersion → low uncertainty.
        R close to 0 → highly variable direction → high uncertainty.
        """
        if len(self._dir_history) < 2:
            return cfg.MAX_DIRECTION_UNCERTAINTY_DEG

        cstd = circular_std(list(self._dir_history))
        return min(cstd, cfg.MAX_DIRECTION_UNCERTAINTY_DEG)

    def _compute_quality(
        self,
        is_valid: bool,
        diagnostics: set[DiagnosticCode],
        speed_ms: float,
        speed_uncertainty: float,
        dir_uncertainty: float,
    ) -> QualityFlag:
        if not is_valid and self._consecutive_invalid > 10:
            return QualityFlag.FAILED

        suspect_codes = {
            DiagnosticCode.CAMERA_MOTION,
            DiagnosticCode.OUTLIER_REJECTED,
            DiagnosticCode.NOISE_FLOOR,
        }
        if suspect_codes & diagnostics:
            return QualityFlag.SUSPECT

        if speed_uncertainty > cfg.MAX_SPEED_UNCERTAINTY * 0.7:
            diagnostics.add(DiagnosticCode.HIGH_UNCERTAINTY)
            return QualityFlag.SUSPECT

        if dir_uncertainty > cfg.MAX_DIRECTION_UNCERTAINTY_DEG * 0.7:
            return QualityFlag.SUSPECT

        return QualityFlag.GOOD

    def _compute_confidence(
        self,
        is_valid: bool,
        coverage: float,
        resultant_length: float,
        diagnostics: set[DiagnosticCode],
    ) -> float:
        """Combine coverage and directional consistency into [0, 1] confidence."""
        base = 1.0

        if not is_valid:
            base *= 0.3

        # Coverage contribution
        base *= min(1.0, coverage / max(self._cal.min_coverage, 0.01))

        # Directional consistency (resultant length)
        base *= max(0.1, resultant_length)

        # Penalty per diagnostic
        penalty_per_diag = 0.15
        for code in diagnostics:
            base = max(0.0, base - penalty_per_diag)

        return max(0.0, min(1.0, base))

    def _failed_estimate(
        self,
        diagnostics: set[DiagnosticCode],
        timestamp=None,
    ) -> Optional[WindEstimate]:
        """Return a FAILED quality estimate when measurement is completely invalid."""
        if timestamp is None:
            timestamp = utcnow()
        last = self._last_estimate
        return WindEstimate(
            timestamp=timestamp,
            wind_speed=last.wind_speed if last else 0.0,
            wind_speed_ms=last.wind_speed_ms if last else 0.0,
            wind_speed_unit=self._speed_unit,
            wind_direction=last.wind_direction if last else 0.0,
            direction_reference=self._direction_ref,
            speed_uncertainty=SpeedUncertainty(0.0, 0.0, 0.0),
            direction_uncertainty_deg=cfg.MAX_DIRECTION_UNCERTAINTY_DEG,
            quality_flag=QualityFlag.FAILED,
            confidence=0.0,
            gust_detected=False,
            gust_peak_speed=None,
            active_sensors=[],
            rejected_sensors=["camera_1"],
            diagnostics=diagnostics,
            sensor_status=SensorStatus.FAILED,
            calibration_valid=self._cal.is_valid,
        )

    def update_calibration(self, calibration: CameraCalibration) -> None:
        """Hot-swap calibration."""
        self._cal = calibration
        logger.info("WindEngine calibration updated.")

    @property
    def last_estimate(self) -> Optional[WindEstimate]:
        return self._last_estimate

    @property
    def frames_processed(self) -> int:
        return self._frames_processed
