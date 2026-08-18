"""
processing/circular_statistics.py
===================================
Correct circular (directional) statistics for wind-direction processing.

WHY CIRCULAR STATISTICS ARE MANDATORY
--------------------------------------
Ordinary arithmetic on angles fails catastrophically at the 0°/360° boundary.
Example:  mean(359°, 1°) = 180° using arithmetic mean — which is 180° wrong.
The correct answer is 0°.

The solution is to represent each angle as a unit vector on the complex plane:
    x_i = cos(θ_i),  y_i = sin(θ_i)

Then average the Cartesian components and recover the angle:
    θ_mean = atan2(mean_y, mean_x)   →   normalise to [0, 360)

This module also implements:
* Weighted circular mean (for inverse-variance weighted sensor fusion).
* Mean resultant length R ∈ [0, 1] — directional concentration metric.
  R ≈ 1  →  all directions tightly clustered.
  R ≈ 0  →  highly dispersed (no dominant direction).
* Circular standard deviation (Yamartino approximation, good for small σ).
* Circular MAD for outlier detection on angle sequences.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def normalise_360(deg: float) -> float:
    """Map any angle to [0, 360)."""
    return deg % 360.0


def normalise_180(deg: float) -> float:
    """Map any angle to (-180, 180]."""
    deg = deg % 360.0
    return deg - 360.0 if deg > 180.0 else deg


def angular_difference(a: float, b: float) -> float:
    """
    Signed angular difference a - b, result in (-180, 180].
    Accounts for the circular nature of angle subtraction.
    """
    return normalise_180(a - b)


def angular_distance(a: float, b: float) -> float:
    """Absolute angular distance between two angles, in [0, 180]."""
    return abs(angular_difference(a, b))


# ---------------------------------------------------------------------------
# Core circular statistics
# ---------------------------------------------------------------------------

def circular_mean(angles_deg: Sequence[float]) -> float:
    """
    Compute the circular mean of a sequence of angles (degrees).

    Returns the mean angle in [0, 360).  Returns 0.0 for an empty sequence.

    Algorithm
    ---------
    1. Convert each angle to a unit vector: (cos θ, sin θ).
    2. Compute the component-wise arithmetic mean.
    3. Recover the angle with atan2.

    This is unaffected by the 0°/360° wrap-around.
    """
    if not angles_deg:
        return 0.0
    xs = [math.cos(math.radians(a)) for a in angles_deg]
    ys = [math.sin(math.radians(a)) for a in angles_deg]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    return normalise_360(math.degrees(math.atan2(mean_y, mean_x)))


def weighted_circular_mean(
    angles_deg: Sequence[float],
    weights: Sequence[float],
) -> tuple[float, float]:
    """
    Weighted circular mean and mean resultant length.

    Parameters
    ----------
    angles_deg  Sequence of directions (degrees).
    weights     Non-negative weights (do not need to be normalised).

    Returns
    -------
    (mean_angle_deg, R)
        mean_angle_deg  Weighted circular mean in [0, 360).
        R               Mean resultant length in [0, 1].
                        R → 1 means tight directional agreement.
                        R → 0 means no dominant direction.

    Raises
    ------
    ValueError if the sequences have different lengths or total weight ≤ 0.
    """
    if len(angles_deg) != len(weights):
        raise ValueError("angles and weights must have the same length.")

    total_w = sum(weights)
    if total_w <= 0:
        raise ValueError("Total weight must be positive.")

    X = sum(w * math.cos(math.radians(a)) for a, w in zip(angles_deg, weights))
    Y = sum(w * math.sin(math.radians(a)) for a, w in zip(angles_deg, weights))
    X /= total_w
    Y /= total_w

    R = math.hypot(X, Y)
    mean_angle = normalise_360(math.degrees(math.atan2(Y, X)))
    return mean_angle, R


def mean_resultant_length(angles_deg: Sequence[float]) -> float:
    """
    Compute the mean resultant length R for a sequence of angles.

    R = 1 / N * |Σ exp(i θ_k)|

    R ∈ [0, 1].  Use as a directional concentration metric.
    """
    if not angles_deg:
        return 0.0
    xs = [math.cos(math.radians(a)) for a in angles_deg]
    ys = [math.sin(math.radians(a)) for a in angles_deg]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    return math.hypot(mean_x, mean_y)


def circular_std(angles_deg: Sequence[float]) -> float:
    """
    Circular standard deviation (degrees) using the Yamartino approximation.

    σ_circ = arcsin(ε) * (1 + (2/√3 - 1) * ε³)

    where ε = √(1 - R²)  and  R = mean resultant length.

    This approximation is accurate for σ_circ < ~30° and acceptable up to
    ~90°.  For wind-direction scatter this is generally sufficient.

    Returns degrees.
    """
    if not angles_deg:
        return 0.0
    R = mean_resultant_length(angles_deg)
    R = min(R, 1.0)  # guard against floating-point overshoot
    epsilon = math.sqrt(max(0.0, 1.0 - R * R))
    sigma_rad = math.asin(epsilon) * (1.0 + (2.0 / math.sqrt(3.0) - 1.0) * epsilon ** 3)
    return math.degrees(sigma_rad)


def circular_mad(angles_deg: Sequence[float]) -> float:
    """
    Circular Median Absolute Deviation (degrees).

    Compute the circular median, then find the median of angular distances
    from that median.  Used for robust outlier thresholding on direction.

    Returns degrees.
    """
    if not angles_deg:
        return 0.0
    # Circular median via iterative minimisation of circular dispersion.
    # Approximation: use the circular mean as the central tendency, then
    # compute MAD around it.  True circular median requires full search
    # over candidate angles — this approximation is adequate for dense
    # sensor streams where mean ≈ median.
    center = circular_mean(angles_deg)
    deviations = [angular_distance(a, center) for a in angles_deg]
    deviations.sort()
    n = len(deviations)
    if n % 2 == 1:
        return deviations[n // 2]
    return (deviations[n // 2 - 1] + deviations[n // 2]) / 2.0


# ---------------------------------------------------------------------------
# Meteorological direction conversion
# ---------------------------------------------------------------------------

def flow_vector_to_met_direction(
    flow_x: float,
    flow_y: float,
    mounting_offset_deg: float = 0.0,
) -> float:
    """
    Convert optical-flow mean vector to meteorological FROM direction.

    Coordinate convention (OpenCV image space)
    -------------------------------------------
    +x = rightward in the image
    +y = downward  in the image

    Default assumption (mounting_offset_deg = 0):
      Image +x (right) → East (compass bearing 90°)
      Image -y (up)    → North (compass bearing 0°)

    If features move rightward (+x), the air column is moving East.
    Meteorological FROM direction = the direction wind comes FROM
    = opposite of air-motion direction = East-opposite = West = 270°.

    mounting_offset_deg
    -------------------
    Extra clockwise rotation applied AFTER the default East-alignment.
    0° = no extra rotation (camera right = East, default).
    +90° = camera right points South (e.g., camera faces West).

    Steps
    -----
    1. Flip flow_y (image down → north up: negate y).
    2. atan2 gives standard-math angle of the air-motion vector.
    3. Convert to compass bearing: bearing = 90 - math_angle.
    4. Add mounting offset (additional rotation in compass space).
    5. Meteorological FROM = air-motion bearing + 180°.
    """
    # Step 1: flip y-axis (image +y = down → compass +y = north = up)
    compass_y = -flow_y

    # Step 2: standard-math angle of air-motion vector (East=0°, CCW+)
    flow_angle_math = math.degrees(math.atan2(compass_y, flow_x))

    # Step 3: compass bearing of air-motion direction (North=0°, CW+)
    flow_bearing = (90.0 - flow_angle_math) % 360.0

    # Step 4: apply extra mounting offset
    flow_bearing = (flow_bearing + mounting_offset_deg) % 360.0

    # Step 5: meteorological FROM direction = opposite of air-motion direction
    met_direction = (flow_bearing + 180.0) % 360.0
    return met_direction
