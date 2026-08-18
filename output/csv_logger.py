"""
output/csv_logger.py
=====================
Appends wind estimates to a CSV file for post-processing / replay analysis.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Optional

from models.output import WindEstimate

logger = logging.getLogger(__name__)

_FIELDS = [
    "timestamp",
    "wind_speed_ms",
    "wind_speed",
    "wind_speed_unit",
    "wind_direction",
    "direction_reference",
    "speed_uncertainty_sigma",
    "direction_uncertainty_deg",
    "quality_flag",
    "confidence",
    "gust_detected",
    "gust_peak_speed",
    "turbulence_index",
    "turbulence_level",
    "active_sensors",
    "diagnostics",
    "short_term_avg_ms",
    "long_term_avg_ms",
]


class CSVLogger:
    """
    Streams WindEstimate rows to a CSV file.

    Thread-safety: Not thread-safe; call from a single writer thread.
    """

    def __init__(self, path: str, enabled: bool = True) -> None:
        self._path = Path(path)
        self._enabled = enabled
        self._fh = None
        self._writer: Optional[csv.DictWriter] = None

    def open(self) -> None:
        if not self._enabled:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self._path.exists()
        self._fh = open(self._path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=_FIELDS)
        if not file_exists:
            self._writer.writeheader()
        logger.info("CSV logger opened: %s", self._path)

    def write(self, estimate: WindEstimate) -> None:
        if not self._enabled or self._writer is None:
            return
        d = estimate.to_dict()
        row = {
            "timestamp": d["timestamp"],
            "wind_speed_ms": d["wind_speed_ms"],
            "wind_speed": d["wind_speed"],
            "wind_speed_unit": d["wind_speed_unit"],
            "wind_direction": d["wind_direction"],
            "direction_reference": d["direction_reference"],
            "speed_uncertainty_sigma": d["speed_uncertainty"]["sigma"],
            "direction_uncertainty_deg": d["direction_uncertainty_deg"],
            "quality_flag": d["quality_flag"],
            "confidence": d["confidence"],
            "gust_detected": d["gust_detected"],
            "gust_peak_speed": d["gust_peak_speed"],
            "turbulence_index": d["turbulence_index"],
            "turbulence_level": d["turbulence_level"],
            "active_sensors": "|".join(d["active_sensors"]),
            "diagnostics": "|".join(d["diagnostics"]),
            "short_term_avg_ms": d["short_term_avg_ms"],
            "long_term_avg_ms": d["long_term_avg_ms"],
        }
        self._writer.writerow(row)
        if self._fh:
            self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None
            self._writer = None
            logger.info("CSV logger closed.")

    def __enter__(self) -> "CSVLogger":
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
