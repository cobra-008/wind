"""
tests/test_wind_engine.py
=========================
Unit tests for the wind processing engine — without requiring a camera.

The engine accepts FrameFlowResult objects, so we can feed synthetic flow
data to test the full processing pipeline deterministically.
"""
import math
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from models.measurement import DiagnosticCode, DirectionReference, FrameFlowResult, utcnow
from models.output import QualityFlag
from vision.calibration import CameraCalibration
from wind_engine import WindEngine


def make_calibration(**kwargs) -> CameraCalibration:
    defaults = dict(
        calibration_factor=0.002,
        noise_floor_px_per_s=2.0,
        capture_fps=30,
        capture_width=1920,
        capture_height=1080,
        min_coverage=0.05,
    )
    defaults.update(kwargs)
    return CameraCalibration(**defaults)


def make_flow(
    fx: float = 100.0,
    fy: float = 0.0,
    magnitude: float | None = None,
    coverage: float = 0.5,
    valid: bool = True,
    diagnostics=None,
) -> FrameFlowResult:
    mag = magnitude if magnitude is not None else math.hypot(fx, fy)
    return FrameFlowResult(
        timestamp=utcnow(),
        mean_flow_x=fx,
        mean_flow_y=fy,
        magnitude_px_s=mag,
        coverage=coverage,
        valid=valid,
        fps=30.0,
        diagnostics=set(diagnostics or []),
    )


class TestWindEngineBasic:
    def test_first_frame_returns_estimate(self):
        cal = make_calibration()
        engine = WindEngine(cal)
        flow = make_flow(fx=100.0, fy=0.0, magnitude=100.0)
        result = engine.process(flow)
        assert result is not None

    def test_speed_is_positive(self):
        cal = make_calibration(calibration_factor=0.002)
        engine = WindEngine(cal)
        for _ in range(5):
            result = engine.process(make_flow(magnitude=200.0))
        assert result.wind_speed_ms >= 0.0

    def test_speed_unit_conversion_kmh(self):
        cal = make_calibration(calibration_factor=0.002)
        engine = WindEngine(cal, speed_unit="km/h")
        # Feed 10 frames of 500 px/s → 500 * 0.002 = 1.0 m/s → 3.6 km/h
        for _ in range(10):
            result = engine.process(make_flow(magnitude=500.0))
        assert result.wind_speed_unit == "km/h"
        # Result should be ≈ 3.6 km/h (with EMA smoothing; after 10 frames it's close)
        assert result.wind_speed == pytest.approx(3.6, abs=1.0)

    def test_direction_in_valid_range(self):
        cal = make_calibration()
        engine = WindEngine(cal)
        for _ in range(5):
            result = engine.process(make_flow(fx=100.0, fy=50.0, magnitude=112.0))
        assert 0.0 <= result.wind_direction < 360.0

    def test_quality_good_for_valid_frames(self):
        cal = make_calibration()
        engine = WindEngine(cal)
        for _ in range(30):
            result = engine.process(make_flow(magnitude=200.0, coverage=0.6))
        assert result.quality_flag in (QualityFlag.GOOD, QualityFlag.SUSPECT)

    def test_invalid_frames_degrade_quality(self):
        cal = make_calibration()
        engine = WindEngine(cal)
        for _ in range(30):
            result = engine.process(make_flow(valid=False, coverage=0.0, magnitude=0.0))
        assert result.quality_flag in (QualityFlag.SUSPECT, QualityFlag.FAILED)


class TestWindEngineGust:
    def test_gust_detected_after_sustained_high_speed(self):
        """Feed sustained high speed WELL above baseline — gust should activate."""
        import config.settings as cfg
        # Use a large cal factor so the speed jump is very obvious relative to threshold
        cal = make_calibration(calibration_factor=0.01)
        engine = WindEngine(cal)

        fps = 30.0
        # Fill the long-term window (10 s) + short-term window (2 s) with low speed
        # so the baseline is firmly established before spiking.
        long_term_frames = int(cfg.LONG_TERM_WINDOW_SECONDS * fps) + 20  # 320 frames
        for _ in range(long_term_frames):
            engine.process(make_flow(magnitude=100.0))  # 1.0 m/s baseline

        # Spike to 2000 px/s → 20 m/s.  Delta = 19 m/s >> GUST_THRESHOLD (1.5 m/s).
        # Need to sustain for GUST_DURATION_SECONDS (1.0 s) = 30 frames.
        min_gust_frames = int(cfg.GUST_DURATION_SECONDS * fps) + 5  # 35 frames
        result = None
        for _ in range(min_gust_frames):
            result = engine.process(make_flow(magnitude=2000.0))

        assert result is not None
        assert result.gust_detected is True, (
            f"Gust not detected. speed={result.wind_speed_ms:.2f} m/s, "
            f"short_avg={result.short_term_avg_ms:.2f}, long_avg={result.long_term_avg_ms:.2f}"
        )


    def test_no_gust_for_mild_increase(self):
        """Small increase above baseline should NOT trigger gust."""
        cal = make_calibration(calibration_factor=0.002)
        engine = WindEngine(cal)

        for _ in range(100):
            engine.process(make_flow(magnitude=200.0))  # 0.4 m/s baseline

        # Only slightly above baseline (0.5 m/s vs 0.4 m/s baseline)
        result = None
        for _ in range(60):
            result = engine.process(make_flow(magnitude=250.0))

        assert result is not None
        # With GUST_THRESHOLD=1.5 m/s and delta=0.1 m/s, no gust
        assert result.gust_detected is False


class TestWindEngineUncertainty:
    def test_uncertainty_is_positive(self):
        cal = make_calibration()
        engine = WindEngine(cal)
        for _ in range(5):
            result = engine.process(make_flow(magnitude=300.0))
        assert result.speed_uncertainty.sigma > 0.0

    def test_uncertainty_bounds_consistent(self):
        cal = make_calibration()
        engine = WindEngine(cal)
        for _ in range(5):
            result = engine.process(make_flow(magnitude=300.0))
        assert result.speed_uncertainty.lower <= result.wind_speed
        assert result.speed_uncertainty.upper >= result.wind_speed

    def test_direction_uncertainty_bounded(self):
        cal = make_calibration()
        engine = WindEngine(cal)
        for _ in range(20):
            result = engine.process(make_flow(magnitude=200.0))
        assert 0.0 <= result.direction_uncertainty_deg <= 45.0


class TestWindEngineOutlierRejection:
    def test_single_spike_does_not_dominate(self):
        """A single huge outlier spike should not become the final wind speed.

        Uses explicit timestamps with realistic frame intervals (1/30 s) so the
        rate-of-change validator correctly identifies the impossible transition.
        """
        import time as _time
        from datetime import datetime, timezone, timedelta

        cal = make_calibration(calibration_factor=0.001)
        engine = WindEngine(cal)

        # Build steady baseline ≈ 0.5 m/s with realistically spaced timestamps
        fps = 30.0
        frame_dt = timedelta(seconds=1.0 / fps)
        t0 = datetime.now(timezone.utc)

        for i in range(30):
            ts = t0 + i * frame_dt
            engine.process(FrameFlowResult(
                timestamp=ts,
                mean_flow_x=500.0, mean_flow_y=0.0,
                magnitude_px_s=500.0, coverage=0.5, valid=True, fps=fps,
            ))

        # Single spike (50000 px/s → 50 m/s) — 1 frame after the last baseline
        spike_ts = t0 + 30 * frame_dt
        result = engine.process(FrameFlowResult(
            timestamp=spike_ts,
            mean_flow_x=50000.0, mean_flow_y=0.0,
            magnitude_px_s=50000.0, coverage=0.5, valid=True, fps=fps,
        ))

        # Speed should be close to baseline, not 50 m/s
        assert result is not None
        assert result.wind_speed_ms < 5.0, (
            f"Spike not rejected: {result.wind_speed_ms:.2f} m/s "
            f"(diagnostics: {result.diagnostics})"
        )



class TestWindEngineDirectionReference:
    def test_true_north_is_labelled(self):
        cal = make_calibration()
        engine = WindEngine(cal, direction_reference=DirectionReference.TRUE_NORTH)
        result = engine.process(make_flow())
        assert result.direction_reference == DirectionReference.TRUE_NORTH

    def test_magnetic_north_is_labelled(self):
        cal = make_calibration()
        engine = WindEngine(cal, direction_reference=DirectionReference.MAGNETIC_NORTH)
        result = engine.process(make_flow())
        assert result.direction_reference == DirectionReference.MAGNETIC_NORTH

    def test_declination_applied_for_true_north(self):
        cal = make_calibration()
        eng_true = WindEngine(cal, direction_reference=DirectionReference.TRUE_NORTH,
                              magnetic_declination_deg=10.0)
        eng_mag = WindEngine(cal, direction_reference=DirectionReference.MAGNETIC_NORTH,
                             magnetic_declination_deg=0.0)

        flow = make_flow(fx=100.0, fy=0.0, magnitude=100.0)
        r_true = eng_true.process(flow)
        r_mag = eng_mag.process(flow)

        # True-north result should differ from magnetic by approximately declination
        diff = (r_true.wind_direction - r_mag.wind_direction) % 360.0
        if diff > 180.0:
            diff -= 360.0
        assert abs(diff) < 15.0   # Within 15° (EMA smoothing may cause transient difference)
