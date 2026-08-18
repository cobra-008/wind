"""
output/json_formatter.py
========================
Serialises WindEstimate objects to JSON strings or files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from models.output import WindEstimate


class JSONFormatter:
    """Formats WindEstimate as pretty-printed or compact JSON."""

    def __init__(self, indent: Optional[int] = 2) -> None:
        self._indent = indent

    def to_string(self, estimate: WindEstimate) -> str:
        return json.dumps(estimate.to_dict(), indent=self._indent, ensure_ascii=False)

    def to_file(self, estimate: WindEstimate, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            json.dump(estimate.to_dict(), fh, indent=self._indent, ensure_ascii=False)

    def print_human_readable(self, estimate: WindEstimate) -> None:
        """Print a human-readable terminal summary of the wind estimate."""
        d = estimate.to_dict()
        compass = _deg_to_compass(d["wind_direction"])
        print(
            f"\n{d['timestamp']}\n"
            f"  Wind Speed  : {d['wind_speed']:.2f} {d['wind_speed_unit']}\n"
            f"  Direction   : {d['wind_direction']:.1f}° {compass}  "
            f"({d['direction_reference'].replace('_', ' ').title()})\n"
            f"  Speed ±     : ±{d['speed_uncertainty']['sigma']:.3f} m/s\n"
            f"  Direction ± : ±{d['direction_uncertainty_deg']:.1f}°\n"
            f"  Quality     : {d['quality_flag'].upper()}\n"
            f"  Gust        : {'YES  peak=' + str(d['gust_peak_speed']) if d['gust_detected'] else 'no'}\n"
            f"  Turbulence  : {d['turbulence_index'] or '—'}  "
            f"{(d['turbulence_level'] or '').upper()}\n"
            f"  Sensors     : {', '.join(d['active_sensors']) or 'none'}\n"
            f"  Diagnostics : {', '.join(d['diagnostics']) or 'none'}\n"
        )


_COMPASS_POINTS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]


def _deg_to_compass(deg: float) -> str:
    return _COMPASS_POINTS[round(deg / 22.5) % 16]
