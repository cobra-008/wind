"""
fcs_ballistic.py
================
Pure-Python RK4 ballistic solver — faithfully mirrors the C++ engine in
Ballistic/src/*.cpp so that real-time wind data from the Wind project can be
fed directly into the same physics without any subprocess overhead.

Coordinate frame (identical to C++ engine)
-------------------------------------------
  X = downrange   (along azimuth)
  Y = crossrange  (right when facing downrange)
  Z = altitude    (up)

All units SI unless explicitly noted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Constants  (mirrors constants.h)
# ---------------------------------------------------------------------------
G_STANDARD   = 9.80665      # m/s²
OMEGA_EARTH  = 7.2921150e-5 # rad/s
T0_ISA       = 288.15       # K
P0_ISA       = 101325.0     # Pa
RHO0_ISA     = 1.225        # kg/m³
LAPSE_RATE   = 0.0065       # K/m
TROPOPAUSE_H = 11000.0      # m
T_STRATO     = 216.65       # K
R_DRY_AIR    = 287.058      # J/(kg·K)
R_UNIVERSAL  = 8.31446
M_DRY_AIR    = 0.0289644    # kg/mol
M_WATER      = 0.018015     # kg/mol
GAMMA_AIR    = 1.4
EPSILON      = 1e-12
DEG2RAD      = math.pi / 180.0
RAD2DEG      = 180.0 / math.pi
BC_CONV      = 703.07       # lb/in² → kg/m²

# ---------------------------------------------------------------------------
# G7 drag coefficient table  (mirrors drag.cpp)
# ---------------------------------------------------------------------------
_G7_SUB = [
    (0.00, 0.1198), (0.05, 0.1197), (0.10, 0.1196), (0.15, 0.1194),
    (0.20, 0.1193), (0.25, 0.1194), (0.30, 0.1194), (0.35, 0.1194),
    (0.40, 0.1193), (0.45, 0.1193), (0.50, 0.1194), (0.55, 0.1193),
    (0.60, 0.1194), (0.65, 0.1197), (0.70, 0.1202), (0.725,0.1207),
    (0.75, 0.1215), (0.775,0.1226), (0.80, 0.1242), (0.825,0.1266),
    (0.85, 0.1306), (0.875,0.1368), (0.90, 0.1464), (0.925,0.1660),
    (0.95, 0.2054), (0.975,0.2993), (1.00, 0.3803), (1.025,0.4015),
]
_G7_SUP = [
    (1.05, 0.4043), (1.10, 0.4034), (1.15, 0.4014), (1.20, 0.3987),
    (1.30, 0.3955), (1.40, 0.3926), (1.50, 0.3897), (1.60, 0.3861),
    (1.70, 0.3821), (1.80, 0.3783), (1.90, 0.3745), (2.00, 0.3706),
    (2.20, 0.3630), (2.40, 0.3558), (2.60, 0.3482), (2.80, 0.3409),
    (3.00, 0.3342), (3.20, 0.3278), (3.40, 0.3220), (3.60, 0.3168),
    (3.80, 0.3122), (4.00, 0.3084), (4.50, 0.3000), (5.00, 0.2955),
]


def _interp(table, mach: float) -> float:
    if mach <= table[0][0]:
        return table[0][1]
    for i in range(1, len(table)):
        if mach <= table[i][0]:
            t = (mach - table[i-1][0]) / (table[i][0] - table[i-1][0])
            return table[i-1][1] + t * (table[i][1] - table[i-1][1])
    return table[-1][1]


def cd_g7(mach: float) -> float:
    mach = max(0.0, mach)
    if mach <= 1.025:
        return _interp(_G7_SUB, mach)
    if mach <= _G7_SUP[0][0]:
        t = (mach - _G7_SUB[-1][0]) / (_G7_SUP[0][0] - _G7_SUB[-1][0])
        return _G7_SUB[-1][1] + t * (_G7_SUP[0][1] - _G7_SUB[-1][1])
    return _interp(_G7_SUP, mach)


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------
Vec3 = tuple  # (x, y, z)

def _add(a: Vec3, b: Vec3) -> Vec3: return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def _sub(a: Vec3, b: Vec3) -> Vec3: return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def _mul(a: Vec3, s: float) -> Vec3: return (a[0]*s, a[1]*s, a[2]*s)
def _mag(a: Vec3) -> float: return math.sqrt(a[0]**2 + a[1]**2 + a[2]**2)
def _norm(a: Vec3) -> Vec3:
    m = _mag(a)
    return _mul(a, 1.0/m) if m > EPSILON else (0.0, 0.0, 0.0)
def _dot(a: Vec3, b: Vec3) -> float: return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


# ---------------------------------------------------------------------------
# Physics modules
# ---------------------------------------------------------------------------

def _atmosphere(alt_m: float, T_gnd: float, P_gnd: float,
                rh: float, speed: float) -> dict:
    """ISA atmosphere at altitude alt_m above ground."""
    h_msl = max(alt_m, 0.0)
    if h_msl <= TROPOPAUSE_H:
        T_isa = T0_ISA - LAPSE_RATE * h_msl
        exp_ = G_STANDARD * M_DRY_AIR / (R_UNIVERSAL * LAPSE_RATE)
        P_isa = P0_ISA * (T_isa / T0_ISA) ** exp_
    else:
        T_isa = T_STRATO
        T_11 = T0_ISA - LAPSE_RATE * TROPOPAUSE_H
        exp11 = G_STANDARD * M_DRY_AIR / (R_UNIVERSAL * LAPSE_RATE)
        P_11 = P0_ISA * (T_11 / T0_ISA) ** exp11
        P_isa = P_11 * math.exp(-G_STANDARD * M_DRY_AIR * (h_msl - TROPOPAUSE_H)
                                / (R_UNIVERSAL * T_STRATO))

    T_isa_ground = T0_ISA
    T_ratio = T_gnd / T_isa_ground
    P_ratio = P_gnd / P0_ISA
    T = T_isa * T_ratio
    P = P_isa * P_ratio

    # humidity
    T_c = T - 273.15
    e_s = 611.21 * math.exp((18.678 - T_c/234.5) * (T_c / (257.14 + T_c)))
    P_v = max(0.0, min(1.0, rh)) * e_s
    P_d = P - P_v
    R_VAPOR = R_UNIVERSAL / M_WATER
    rho = P_d / (R_DRY_AIR * T) + P_v / (R_VAPOR * T)
    sos = math.sqrt(GAMMA_AIR * R_DRY_AIR * T)
    mach = speed / sos if sos > EPSILON else 0.0
    return {"rho": rho, "sos": sos, "mach": mach}


def _drag_accel(vel: Vec3, wind: Vec3, rho: float,
                bc_g7_si: float, mach: float) -> Vec3:
    v_rel = _sub(vel, wind)
    vm = _mag(v_rel)
    if vm < EPSILON:
        return (0.0, 0.0, 0.0)
    Cd = cd_g7(mach)
    a_mag = rho * Cd * vm * vm / (2.0 * bc_g7_si)
    vh = _norm(v_rel)
    return _mul(vh, -a_mag)


def _coriolis(vel: Vec3, lat_rad: float, az_rad: float) -> Vec3:
    Omega = OMEGA_EARTH
    ox =  Omega * math.cos(lat_rad) * math.cos(az_rad)
    oy = -Omega * math.cos(lat_rad) * math.sin(az_rad)
    oz =  Omega * math.sin(lat_rad)
    omega = (ox, oy, oz)
    c = _cross(omega, vel)
    return _mul(c, -2.0)


def _spin_drift(vel: Vec3, bc_g7_si: float, twist_cal: float,
                diameter_m: float, rh_twist: bool) -> Vec3:
    K_SD = 0.0051
    NOMINAL = 10.0
    twist_m = twist_cal * diameter_m
    nom_m   = NOMINAL   * diameter_m
    twist_scale = (nom_m / twist_m) if twist_m > EPSILON else 1.0
    vm = _mag(vel)
    if vm < EPSILON:
        return (0.0, 0.0, 0.0)
    a_y = K_SD * twist_scale * vel[0] / (bc_g7_si * vm)
    sign = 1.0 if rh_twist else -1.0
    return (0.0, sign * a_y, 0.0)


def _aero_jump(launch_vel: Vec3, wind: Vec3, bc_g7_si: float,
               diameter_m: float, twist_cal: float, rh_twist: bool) -> Vec3:
    K_AJ = 0.0005
    v0m = _mag(launch_vel)
    if v0m < EPSILON:
        return (0.0, 0.0, 0.0)
    spin_dir = _norm(launch_vel)
    w_along = _dot(wind, spin_dir)
    w_trans = _sub(wind, _mul(spin_dir, w_along))
    reaction = _cross(w_trans, spin_dir)
    sign = 1.0 if rh_twist else -1.0
    return _mul(reaction, sign * K_AJ / v0m)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ProjectilePreset:
    name: str
    mass_kg: float
    diameter_m: float
    bc_g7_si: float          # kg/m²  (lb/in² × 703.07)
    twist_cal: float          # calibers per turn
    rh_twist: bool = True
    muzzle_vel_mps: float = 850.0
    elevation_deg: float = 0.0   # zeroing elevation (computed at zero range)


@dataclass
class BallisticResult:
    range_m: float = 0.0
    drop_m: float  = 0.0          # negative = below LoS
    drift_m: float = 0.0          # positive = right
    tof_s: float   = 0.0
    impact_vel_mps: float = 0.0
    drop_moa: float = 0.0
    drift_moa: float = 0.0
    drop_cm: float = 0.0
    drift_cm: float = 0.0
    wind_speed_ms: float = 0.0
    wind_dir_deg: float = 0.0


# ---------------------------------------------------------------------------
# Projectile presets  (mirrored from test_generator.cpp)
# ---------------------------------------------------------------------------

PRESETS: list[ProjectilePreset] = [
    ProjectilePreset(
        name=".308 Win 175gr SMK",
        mass_kg=0.01134, diameter_m=0.00782, bc_g7_si=211.6,
        twist_cal=11.0, muzzle_vel_mps=853.0,
    ),
    ProjectilePreset(
        name=".338 Lapua 300gr",
        mass_kg=0.01944, diameter_m=0.008636, bc_g7_si=376.1,
        twist_cal=10.0, muzzle_vel_mps=915.0,
    ),
    ProjectilePreset(
        name=".50 BMG 750gr",
        mass_kg=0.04860, diameter_m=0.01290, bc_g7_si=556.4,
        twist_cal=15.0, muzzle_vel_mps=900.0,
    ),
    ProjectilePreset(
        name="6.5 Creedmoor 140gr",
        mass_kg=0.00907, diameter_m=0.006705, bc_g7_si=193.4,
        twist_cal=8.0,  muzzle_vel_mps=835.0,
    ),
    ProjectilePreset(
        name="9mm 124gr",
        mass_kg=0.008,   diameter_m=0.009017, bc_g7_si=63.3,
        twist_cal=10.0,  muzzle_vel_mps=375.0,
    ),
    ProjectilePreset(
        name=".45 ACP 230gr",
        mass_kg=0.01490, diameter_m=0.01143,  bc_g7_si=49.2,
        twist_cal=16.0,  muzzle_vel_mps=260.0,
    ),
]


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class BallisticSolver:
    """
    Real-time RK4 ballistic solver for FCS use.

    Parameters
    ----------
    preset          ProjectilePreset to use.
    latitude_deg    Firing-site latitude (for Coriolis).
    azimuth_deg     Fire azimuth from North (for Coriolis).
    T_gnd_K         Ground temperature [K].
    P_gnd_Pa        Ground pressure [Pa].
    rh              Relative humidity [0–1].
    enable_coriolis Enable Coriolis correction.
    enable_spin_drift Enable spin-drift correction.
    enable_aero_jump Enable aerodynamic-jump correction.
    dt              Integration time step [s].
    """

    def __init__(
        self,
        preset: ProjectilePreset,
        latitude_deg: float = 30.0,
        azimuth_deg: float  = 0.0,
        T_gnd_K: float      = 288.15,
        P_gnd_Pa: float     = 101325.0,
        rh: float           = 0.0,
        enable_coriolis: bool    = True,
        enable_spin_drift: bool  = True,
        enable_aero_jump: bool   = True,
        dt: float                = 0.005,
    ) -> None:
        self.preset           = preset
        self.lat_rad          = latitude_deg * DEG2RAD
        self.az_rad           = azimuth_deg  * DEG2RAD
        self.T_gnd            = T_gnd_K
        self.P_gnd            = P_gnd_Pa
        self.rh               = rh
        self.en_coriolis      = enable_coriolis
        self.en_spin_drift    = enable_spin_drift
        self.en_aero_jump     = enable_aero_jump
        self.dt               = dt
        # Cache: (range_m_rounded, wind_speed_rounded, wind_dir_rounded) → elev_rad
        self._zero_cache: dict = {}

    def _deriv(self, pos: Vec3, vel: Vec3, wind: Vec3) -> tuple[Vec3, Vec3]:
        speed = _mag(vel)
        atmo  = _atmosphere(pos[2], self.T_gnd, self.P_gnd, self.rh, speed)
        p     = self.preset

        a_drag = _drag_accel(vel, wind, atmo["rho"], p.bc_g7_si, atmo["mach"])
        a_grav = (0.0, 0.0, -G_STANDARD)
        a_cor  = _coriolis(vel, self.lat_rad, self.az_rad) if self.en_coriolis else (0.0,0.0,0.0)
        a_spin = _spin_drift(vel, p.bc_g7_si, p.twist_cal, p.diameter_m, p.rh_twist) \
                 if self.en_spin_drift else (0.0,0.0,0.0)

        accel = (
            a_drag[0]+a_grav[0]+a_cor[0]+a_spin[0],
            a_drag[1]+a_grav[1]+a_cor[1]+a_spin[1],
            a_drag[2]+a_grav[2]+a_cor[2]+a_spin[2],
        )
        return vel, accel

    def _rk4(self, pos: Vec3, vel: Vec3, wind: Vec3) -> tuple[Vec3, Vec3]:
        dt = self.dt

        def f(p_, v_): return self._deriv(p_, v_, wind)

        dp1, dv1 = f(pos, vel)
        dp2, dv2 = f(_add(pos, _mul(dp1, dt/2)), _add(vel, _mul(dv1, dt/2)))
        dp3, dv3 = f(_add(pos, _mul(dp2, dt/2)), _add(vel, _mul(dv2, dt/2)))
        dp4, dv4 = f(_add(pos, _mul(dp3, dt)),   _add(vel, _mul(dv3, dt)))

        new_pos = _add(pos, _mul(
            _add(_add(_add(dp1, _mul(dp2,2)), _mul(dp3,2)), dp4), dt/6))
        new_vel = _add(vel, _mul(
            _add(_add(_add(dv1, _mul(dv2,2)), _mul(dv3,2)), dv4), dt/6))
        return new_pos, new_vel

    def solve(
        self,
        target_range_m: float,
        wind_speed_ms: float,
        wind_dir_deg: float,
        elevation_deg: float = 0.0,   # launch elevation above horizontal
    ) -> BallisticResult:
        """
        Run a full trajectory to target_range_m and return the BallisticResult.

        Parameters
        ----------
        target_range_m   Slant range to target [m].
        wind_speed_ms    Wind speed [m/s] (from WindEstimate.wind_speed_ms).
        wind_dir_deg     Wind FROM direction (met convention) [deg].
                         0°=N, 90°=E, 180°=S, 270°=W
        elevation_deg    Launch elevation angle [deg] above horizontal.
                         Pass 0 for flat-fire / use auto-solve for drop=0 at range.
        """
        p = self.preset

        # ── Wind vector (met → simulation frame) ──────────────────────────
        # Met convention: FROM direction → wind blows TO (from_dir + 180).
        # Simulation frame: X = downrange (North), Y = right (+East)
        # Wind FROM 270° (West) blows TO East → positive drift.
        to_rad = ((wind_dir_deg + 180.0) % 360.0) * DEG2RAD
        wx = wind_speed_ms * math.cos(to_rad)   # downrange component
        wy = wind_speed_ms * math.sin(to_rad)   # crossrange (+East = right)
        wind: Vec3 = (wx, wy, 0.0)

        # ── Auto-zero elevation ────────────────────────────────────────────
        # When elevation_deg=0 (default), compute the zeroing angle that
        # brings the projectile back to z=0 at target_range_m.
        # This gives a proper ballistic arc and lets us report drop relative
        # to the line-of-sight (LoS) from muzzle to target.
        if elevation_deg == 0.0:
            elev_rad = self._zero_elevation_rad(target_range_m, wind)
        else:
            elev_rad = elevation_deg * DEG2RAD

        # ── Initial velocity ───────────────────────────────────────────────
        v0    = p.muzzle_vel_mps
        vel: Vec3 = (v0 * math.cos(elev_rad), 0.0, v0 * math.sin(elev_rad))

        # Aerodynamic jump
        if self.en_aero_jump:
            dv = _aero_jump(vel, wind, p.bc_g7_si, p.diameter_m, p.twist_cal, p.rh_twist)
            vel = _add(vel, dv)

        pos: Vec3 = (0.0, 0.0, 0.0)
        t = 0.0
        max_t = 300.0

        result = BallisticResult(wind_speed_ms=wind_speed_ms, wind_dir_deg=wind_dir_deg)

        while t < max_t:
            new_pos, new_vel = self._rk4(pos, vel, wind)
            t += self.dt

            if new_pos[2] < -1.0:
                break  # ground impact (matches C++ MIN_ALTITUDE = -1.0)

            # Interpolate ground crossing at target_range_m
            if new_pos[0] >= target_range_m:
                # linear interpolation to exact range
                frac = (target_range_m - pos[0]) / (new_pos[0] - pos[0] + EPSILON)
                z_at_range = pos[2] + frac * (new_pos[2] - pos[2])
                y_at_range = pos[1] + frac * (new_pos[1] - pos[1])
                vm_at_range = _mag(_add(vel, _mul(_sub(new_vel, vel), frac)))
                result.range_m        = target_range_m
                result.drop_m         = z_at_range     # negative = low
                result.drift_m        = y_at_range     # positive = right
                result.tof_s          = t + frac * self.dt
                result.impact_vel_mps = vm_at_range
                break

            pos, vel = new_pos, new_vel

        # ── Convert to MOA and cm ──────────────────────────────────────────
        if result.range_m > EPSILON:
            rad_per_m  = 1.0 / result.range_m
            moa_factor = RAD2DEG * 60.0  # 1 MOA = 1/60 deg
            result.drop_moa  = math.degrees(abs(result.drop_m)  * rad_per_m) * 60.0
            result.drift_moa = math.degrees(abs(result.drift_m) * rad_per_m) * 60.0
            result.drop_cm   = result.drop_m  * 100.0
            result.drift_cm  = result.drift_m * 100.0

        return result

    # ------------------------------------------------------------------
    # Internal: bisection zero-elevation solver
    # ------------------------------------------------------------------
    def _zero_elevation_rad(self, target_range_m: float, wind: Vec3) -> float:
        """
        Use bisection to find the elevation angle [rad] such that z ≈ 0 at target_range_m.
        Result is cached by (range, wind) so repeated calls are O(1).
        """
        # Cache key: round to 5m range steps, 0.2 m/s wind steps
        ck = (round(target_range_m / 5) * 5,
              round(wind[0] * 5) / 5,
              round(wind[1] * 5) / 5)
        if ck in self._zero_cache:
            return self._zero_cache[ck]

        p = self.preset
        v0 = p.muzzle_vel_mps

        def drop_at_range(elev_rad: float) -> float:
            vel = (v0 * math.cos(elev_rad), 0.0, v0 * math.sin(elev_rad))
            pos: Vec3 = (0.0, 0.0, 0.0)
            t = 0.0
            max_t = 300.0
            while t < max_t:
                np_, nv_ = self._rk4(pos, vel, wind)
                t += self.dt
                if np_[2] < -1.0:
                    return np_[2]
                if np_[0] >= target_range_m:
                    frac = (target_range_m - pos[0]) / (np_[0] - pos[0] + EPSILON)
                    return pos[2] + frac * (np_[2] - pos[2])
                pos, vel = np_, nv_
            return pos[2]

        lo_rad, hi_rad = -0.1, math.radians(45.0)
        for _ in range(45):
            mid = (lo_rad + hi_rad) / 2.0
            z = drop_at_range(mid)
            if z > 0:
                hi_rad = mid
            else:
                lo_rad = mid

        result = (lo_rad + hi_rad) / 2.0
        self._zero_cache[ck] = result
        # Prune cache if too large (keep most recent 200 entries)
        if len(self._zero_cache) > 200:
            oldest = next(iter(self._zero_cache))
            del self._zero_cache[oldest]
        return result

    # ------------------------------------------------------------------
    # Convenience: public zero-elevation in degrees
    # ------------------------------------------------------------------
    def zero_elevation(self, zero_range_m: float, wind_speed_ms: float = 0.0,
                       wind_dir_deg: float = 0.0) -> float:
        """Return the elevation angle [deg] that puts the hit at z=0 at zero_range_m."""
        to_rad = ((wind_dir_deg + 180.0) % 360.0) * DEG2RAD
        wind: Vec3 = (wind_speed_ms * math.cos(to_rad),
                      wind_speed_ms * math.sin(to_rad), 0.0)
        return self._zero_elevation_rad(zero_range_m, wind) * RAD2DEG

