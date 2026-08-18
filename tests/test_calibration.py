"""
tests/test_calibration.py
==========================
Unit tests for calibration management and estimation methods.
"""
import sys
import json
import math
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from vision.calibration import CalibrationManager, CameraCalibration


class TestGeometricCalibration:
    def test_known_geometry(self):
        """
        1920px frame, 3m distance, 67° HFOV, 30 FPS.
        scene_width = 2 * 3 * tan(33.5°) ≈ 3.97 m
        px_per_m = 1920 / 3.97 ≈ 484
        factor = 1 / 484 ≈ 0.00207
        """
        factor = CalibrationManager.estimate_from_geometry(1920, 3.0, 67.0, 30.0)
        assert abs(factor - 0.00207) < 0.0003, f"Expected ~0.00207, got {factor:.5f}"

    def test_larger_fov_gives_larger_factor(self):
        """Wider FOV → more scene per pixel → higher factor."""
        f1 = CalibrationManager.estimate_from_geometry(1920, 3.0, 60.0, 30.0)
        f2 = CalibrationManager.estimate_from_geometry(1920, 3.0, 90.0, 30.0)
        assert f2 > f1

    def test_farther_scene_gives_larger_factor(self):
        """Farther scene → more scene per pixel → higher factor."""
        f1 = CalibrationManager.estimate_from_geometry(1920, 2.0, 67.0, 30.0)
        f2 = CalibrationManager.estimate_from_geometry(1920, 5.0, 67.0, 30.0)
        assert f2 > f1

    def test_higher_resolution_gives_smaller_factor(self):
        """More pixels for same scene → lower factor (more precise)."""
        f1 = CalibrationManager.estimate_from_geometry(640, 3.0, 67.0, 30.0)
        f2 = CalibrationManager.estimate_from_geometry(1920, 3.0, 67.0, 30.0)
        assert f2 < f1


class TestNoiseFloor:
    def test_empty_returns_default(self):
        nf = CalibrationManager.measure_noise_floor([])
        assert nf == 5.0

    def test_90th_percentile(self):
        mags = list(range(1, 101))  # 1..100
        nf = CalibrationManager.measure_noise_floor(mags, percentile=90.0)
        assert 88 <= nf <= 92  # 90th percentile of 1..100 ≈ 90

    def test_all_same(self):
        nf = CalibrationManager.measure_noise_floor([3.0] * 50, percentile=90.0)
        assert nf == pytest.approx(3.0, abs=0.1)


class TestReferenceSpeedCalibration:
    def test_basic(self):
        factor = CalibrationManager.calibrate_from_reference_speed(5.0, 2500.0)
        assert factor == pytest.approx(0.002, rel=0.01)

    def test_zero_flow_raises(self):
        with pytest.raises(ValueError):
            CalibrationManager.calibrate_from_reference_speed(5.0, 0.0)

    def test_zero_speed_raises(self):
        with pytest.raises(ValueError):
            CalibrationManager.calibrate_from_reference_speed(0.0, 2500.0)


class TestCalibrationLoadSave:
    def test_round_trip(self, tmp_path):
        path = str(tmp_path / "cal.json")
        mgr = CalibrationManager(path)
        cal = CameraCalibration(
            calibration_factor=0.00300,
            noise_floor_px_per_s=4.5,
            mounting_offset_deg=15.0,
        )
        mgr.save(cal)

        mgr2 = CalibrationManager(path)
        loaded = mgr2.load()
        assert loaded.calibration_factor == pytest.approx(0.003, rel=0.001)
        assert loaded.noise_floor_px_per_s == pytest.approx(4.5, abs=0.01)
        assert loaded.mounting_offset_deg == pytest.approx(15.0, abs=0.01)

    def test_missing_file_raises(self, tmp_path):
        mgr = CalibrationManager(str(tmp_path / "nonexistent.json"))
        with pytest.raises(FileNotFoundError):
            mgr.load()

    def test_invalid_factor_raises(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({
            "calibration_factor": -0.001,
            "noise_floor_px_per_s": 5.0,
        }))
        mgr = CalibrationManager(str(path))
        with pytest.raises(ValueError):
            mgr.load()

    def test_missing_required_key_raises(self, tmp_path):
        path = tmp_path / "incomplete.json"
        path.write_text(json.dumps({"noise_floor_px_per_s": 5.0}))
        mgr = CalibrationManager(str(path))
        with pytest.raises(ValueError):
            mgr.load()
