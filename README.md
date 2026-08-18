# CV Wind Estimation System

Real-time wind speed and direction estimation from a standard 1080p webcam using **OpenCV Farneback dense optical flow**.

---

## How It Works

```
Webcam frame
    │
    ▼
Grayscale + histogram equalisation
    │
    ▼
Farneback dense optical flow (ROI)
    │
    ▼
Noise-floor masking + camera-shake detection
    │
    ▼
Mean flow vector (px/s)
    │
    ▼  × calibration_factor
Calibrated wind speed (m/s)
    │
    ▼
Circular-statistics direction (meteorological FROM)
    │
    ▼
EMA smoothing + MAD outlier rejection
    │
    ▼
Gust detection + turbulence index
    │
    ▼
WindEstimate (speed, direction, uncertainty, quality)
    │
    ▼
HUD overlay + CSV log + JSON output
```

Wind direction uses the meteorological convention: **the direction FROM which the wind is blowing**.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Calibrate (first time — highly recommended)

```bash
python main.py --calibrate
```

Follow the on-screen wizard:
- Enter approximate distance from camera to the observable scene (e.g. `3.0` metres for a window view of grass/leaves)
- Enter camera HFOV (check your camera spec; typical 1080p webcam ≈ 67°)
- Select ROI by dragging in the window
- Keep the scene still for 5 seconds (noise-floor measurement)
- Optionally enter a reference speed from a handheld anemometer

Calibration is saved to `config/calibration/camera_1.json`.

### 3. Run live estimation

```bash
python main.py
```

A window opens showing the live feed with the wind HUD overlay.

### 4. Self-test

```bash
python main.py --self-test
```

### 5. Run tests

```bash
python -m pytest tests/ -v
```

---

## Keyboard Shortcuts (Live Mode)

| Key | Action |
|-----|--------|
| Q / Esc | Quit |
| R | Re-select ROI interactively |
| F | Toggle flow-vector overlay |
| S | Save current estimate to JSON |
| C | Print calibration info |
| H | Help |

---

## CLI Reference

```
python main.py                          # Live mode (default)
python main.py --calibrate              # Calibration wizard
python main.py --mode replay --input data/wind_log.csv
python main.py --self-test
python main.py --config sample_config.yaml
python main.py --camera 1               # Use camera index 1
python main.py --unit km/h              # Output in km/h
python main.py --no-display             # Headless (CSV/JSON only)
```

---

## Output

### Live HUD
- **Speed** with ±uncertainty
- **Direction** in degrees + 16-point compass (True/Magnetic North labelled)
- **Quality**: GOOD / SUSPECT / FAILED (colour coded)
- **Gust** indicator with pulsing border when active
- **Turbulence index** (TI = σ/μ): LOW / MODERATE / HIGH
- **Speed bar** with short-term (amber) and long-term (cyan) average markers
- **Compass rose** with FROM-direction arrow
- **Flow vector overlay** (coloured arrows on ROI)

### JSON output (saved with `S` key or `--mode single-shot`)

```json
{
  "timestamp": "2026-08-17T22:05:14.284Z",
  "wind_speed": 6.42,
  "wind_speed_unit": "m/s",
  "wind_direction": 243.7,
  "direction_reference": "true_north",
  "speed_uncertainty": {"lower": 6.05, "upper": 6.79, "sigma": 0.37},
  "direction_uncertainty_deg": 4.8,
  "quality_flag": "good",
  "gust_detected": false,
  "gust_peak_speed": null,
  "turbulence_index": 0.17,
  "turbulence_level": "low",
  "active_sensors": ["camera_1"],
  "rejected_sensors": [],
  "diagnostics": [],
  "sensor_status": "healthy",
  "calibration_valid": true
}
```

### CSV log (`data/wind_log.csv`)
Auto-appended every frame. Can be replayed with `--mode replay`.

---

## Configuration

All parameters are in [`config/settings.py`](config/settings.py). Override via:

1. **YAML file**: `python main.py --config your_config.yaml`
2. **Environment variables**: `WIND_CAMERA_INDEX=1 python main.py`

See [`sample_config.yaml`](sample_config.yaml) for all options.

---

## Calibration Details

### Why calibration is needed
Optical flow gives **pixels/second**. To convert to **m/s** we need:

```
wind_speed_ms = flow_px_per_s × calibration_factor
```

The factor depends on:
- Camera lens field-of-view
- Distance from camera to the observed medium (leaves, grass, smoke)
- Sensor resolution

### Default (factory) calibration
Pre-loaded for a typical 1080p webcam at 3 m distance with 67° HFOV:  
`calibration_factor = 0.00207 m/s per px/s`

### Custom calibration
Run `--calibrate` with your specific setup, or use a reference anemometer for a refined factor.

---

## Engineering Notes

### Circular statistics
Direction averaging uses **circular mean** (unit-vector method), never arithmetic mean.  
`mean(359°, 1°) = 0°`, not 180°.

### Gust detection
Three-state machine (IDLE → CANDIDATE → ACTIVE).  
Minimum sustained duration (`GUST_DURATION_SECONDS`) prevents noise spikes from being reported as gusts.

### Outlier rejection
MAD (Median Absolute Deviation) with a 3.5× multiplier — robust to non-Gaussian sensor noise.

### Uncertainty
Speed uncertainty = `√(calibration_error² + signal_MAD²)` — physically motivated, not a made-up percentage.

### Direction convention
**Meteorological FROM direction**: if features move rightward in the frame, wind comes from the left.  
Arrow on the compass rose points **toward the wind source**.

---

## Limitations

- Optical flow estimates wind by tracking ambient scene features (leaves, dust, smoke). A static/featureless scene gives zero useful flow.
- Calibration factor is scene-dependent. Re-calibrate if you significantly change camera position or zoom.
- Camera shake is detected heuristically (uniform-flow criterion) but not perfectly compensated.
- Turbulence intensity (TI) is from a single point and does not capture the full turbulence spectrum.
- Measurement uncertainty is ±20% (calibration model) + signal noise — not a laboratory standard.

---

## Project Structure

```
wind_system/
├── config/
│   ├── settings.py               # All configuration
│   └── calibration/
│       └── camera_1.json         # Calibration data
├── models/
│   ├── measurement.py            # Data types
│   └── output.py                 # WindEstimate
├── processing/
│   ├── circular_statistics.py    # Circular mean/std/MAD
│   ├── filtering.py              # EMA, moving average
│   ├── gust_detection.py         # Gust state machine
│   └── turbulence.py             # TI estimator
├── vision/
│   ├── optical_flow.py           # Farneback engine
│   ├── calibration.py            # Cal manager
│   ├── roi_selector.py           # Interactive ROI
│   └── display.py                # HUD renderer
├── output/
│   ├── json_formatter.py
│   └── csv_logger.py
├── tests/
│   ├── test_circular_statistics.py
│   ├── test_calibration.py
│   └── test_wind_engine.py
├── wind_engine.py                # Core pipeline
├── main.py                       # CLI entry point
├── requirements.txt
└── README.md
```
