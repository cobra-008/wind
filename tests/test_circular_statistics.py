"""
tests/test_circular_statistics.py
===================================
Unit tests for the circular statistics module.

The classic failure case for naive direction averaging:
  mean(359°, 1°) = 180°  ← WRONG (arithmetic mean)
  mean(359°, 1°) ≈   0°  ← CORRECT (circular mean)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from processing.circular_statistics import (
    angular_difference,
    angular_distance,
    circular_mad,
    circular_mean,
    circular_std,
    flow_vector_to_met_direction,
    mean_resultant_length,
    normalise_360,
    weighted_circular_mean,
)


# ---------------------------------------------------------------------------
# normalise_360
# ---------------------------------------------------------------------------
class TestNormalise360:
    def test_positive_in_range(self):
        assert normalise_360(180.0) == pytest.approx(180.0)

    def test_zero(self):
        assert normalise_360(0.0) == pytest.approx(0.0)

    def test_360_maps_to_0(self):
        assert normalise_360(360.0) == pytest.approx(0.0)

    def test_negative(self):
        assert normalise_360(-10.0) == pytest.approx(350.0)

    def test_over_360(self):
        assert normalise_360(370.0) == pytest.approx(10.0)

    def test_large_value(self):
        assert normalise_360(720.5) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# angular_difference
# ---------------------------------------------------------------------------
class TestAngularDifference:
    def test_simple(self):
        assert angular_difference(10.0, 5.0) == pytest.approx(5.0)

    def test_wrap_around(self):
        # 1° - 359° = +2° (short path CCW)
        result = angular_difference(1.0, 359.0)
        assert result == pytest.approx(2.0)

    def test_opposite(self):
        result = angular_difference(180.0, 0.0)
        assert result == pytest.approx(180.0)

    def test_negative(self):
        result = angular_difference(0.0, 10.0)
        assert result == pytest.approx(-10.0)


# ---------------------------------------------------------------------------
# circular_mean
# ---------------------------------------------------------------------------
class TestCircularMean:
    def test_empty(self):
        assert circular_mean([]) == pytest.approx(0.0)

    def test_single(self):
        assert circular_mean([45.0]) == pytest.approx(45.0, abs=0.01)

    def test_classic_failure_case(self):
        """The arithmetic mean would give 180° — the circular mean gives 0°."""
        result = circular_mean([359.0, 1.0])
        # Should be ~0° (or ~360°, both correct)
        assert result < 5.0 or result > 355.0, f"Expected ~0°, got {result:.2f}°"

    def test_north_crossing(self):
        """350°, 0°, 10° → mean ≈ 0°"""
        result = circular_mean([350.0, 0.0, 10.0])
        assert result < 10.0 or result > 350.0

    def test_symmetric_east_west(self):
        """90° and 270° are exactly opposite — resultant length = 0, angle undefined."""
        result = circular_mean([90.0, 270.0])
        # Not testing the exact value (undefined), just that it doesn't crash
        assert 0.0 <= result < 360.0

    def test_all_same(self):
        result = circular_mean([135.0, 135.0, 135.0])
        assert result == pytest.approx(135.0, abs=0.1)

    def test_uniform_distribution(self):
        """Evenly spaced angles → resultant length = 0; mean is arbitrary but finite."""
        angles = [i * 45 for i in range(8)]
        result = circular_mean(angles)
        assert 0.0 <= result < 360.0

    def test_south_crossing(self):
        result = circular_mean([175.0, 185.0])
        assert 178.0 <= result <= 182.0


# ---------------------------------------------------------------------------
# weighted_circular_mean
# ---------------------------------------------------------------------------
class TestWeightedCircularMean:
    def test_equal_weights_matches_circular_mean(self):
        angles = [10.0, 20.0, 350.0]
        weights = [1.0, 1.0, 1.0]
        wm, _ = weighted_circular_mean(angles, weights)
        cm = circular_mean(angles)
        assert angular_distance(wm, cm) < 1.0

    def test_single_dominant_weight(self):
        """Heavy weight on 45° should pull the mean close to 45°."""
        wm, R = weighted_circular_mean([45.0, 270.0], [100.0, 1.0])
        assert angular_distance(wm, 45.0) < 5.0

    def test_invalid_lengths(self):
        with pytest.raises(ValueError):
            weighted_circular_mean([1.0, 2.0], [1.0])

    def test_zero_total_weight(self):
        with pytest.raises(ValueError):
            weighted_circular_mean([1.0, 2.0], [0.0, 0.0])

    def test_resultant_length_perfect(self):
        _, R = weighted_circular_mean([90.0, 90.0], [1.0, 1.0])
        assert R == pytest.approx(1.0, abs=0.01)

    def test_resultant_length_opposite(self):
        _, R = weighted_circular_mean([0.0, 180.0], [1.0, 1.0])
        assert R < 0.05   # Near zero — maximum disagreement


# ---------------------------------------------------------------------------
# mean_resultant_length
# ---------------------------------------------------------------------------
class TestMeanResultantLength:
    def test_identical_directions(self):
        R = mean_resultant_length([45.0, 45.0, 45.0])
        assert R == pytest.approx(1.0, abs=0.001)

    def test_opposite_directions(self):
        R = mean_resultant_length([0.0, 180.0])
        assert R < 0.05

    def test_range(self):
        import random
        random.seed(42)
        angles = [random.uniform(0, 360) for _ in range(100)]
        R = mean_resultant_length(angles)
        assert 0.0 <= R <= 1.0


# ---------------------------------------------------------------------------
# circular_std
# ---------------------------------------------------------------------------
class TestCircularStd:
    def test_zero_dispersion(self):
        assert circular_std([45.0, 45.0, 45.0]) == pytest.approx(0.0, abs=0.01)

    def test_small_dispersion(self):
        std = circular_std([0.0, 1.0, 359.0])
        assert std < 5.0

    def test_large_dispersion(self):
        std = circular_std(list(range(0, 360, 36)))
        assert std > 60.0


# ---------------------------------------------------------------------------
# flow_vector_to_met_direction
# ---------------------------------------------------------------------------
class TestFlowVectorToMetDirection:
    def test_rightward_flow_gives_westerly(self):
        """
        If features move rightward (+x), wind is coming from the West (270°).
        mounting_offset = 0 means camera right = East (default).
        """
        direction = flow_vector_to_met_direction(10.0, 0.0, mounting_offset_deg=0.0)
        assert abs(angular_distance(direction, 270.0)) < 5.0, f"Expected ~270°, got {direction:.1f}°"

    def test_upward_flow_gives_southerly(self):
        """
        If features move upward (negative y in image), wind is coming from South (180°).
        """
        direction = flow_vector_to_met_direction(0.0, -10.0, mounting_offset_deg=0.0)
        assert abs(angular_distance(direction, 180.0)) < 5.0, f"Expected ~180°, got {direction:.1f}°"

    def test_zero_flow(self):
        """Zero flow → atan2(0,0) is implementation-defined but should not crash."""
        direction = flow_vector_to_met_direction(0.0, 0.0, mounting_offset_deg=0.0)
        assert 0.0 <= direction < 360.0
