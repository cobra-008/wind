# CV-Based Wind Estimation System — Implementation Walkthrough

The CV-based real-time wind estimation system is now fully implemented and successfully running!

## What Was Built

We pivoted from a multi-sensor platform to a pure CV/webcam-centric architecture, using dense optical flow to estimate wind conditions from moving features (like leaves, grass, or smoke) in the live camera feed.

The final system consists of a robust pipeline engineered for real-world deployment:

1.  **Vision Engine (`vision/optical_flow.py`)**: Uses the Farneback algorithm to compute dense optical flow, optimized with image scaling and histogram equalization for outdoor scenes.
2.  **Interactive ROI (`vision/roi_selector.py`)**: Allows the user to select the region of the frame containing wind-responsive elements.
3.  **Calibration Manager (`vision/calibration.py`)**: Handles conversion from pixels/second to m/s based on camera FOV, distance to scene, or reference measurements. It also tracks the static noise floor.
4.  **Robust Statistics (`processing/circular_statistics.py`)**: Uses proper circular math (unit vectors) to handle directional wrapping (e.g., averaging 359° and 1° correctly to 0°).
5.  **Signal Filtering & Outlier Rejection (`processing/outlier_detection.py`, `processing/filtering.py`)**: Rejects noisy frames using a robust Median Absolute Deviation (MAD) filter and a physical rate-of-change validator, then smooths the signal via Exponential Moving Average (EMA).
6.  **Gust & Turbulence Engines (`processing/gust_detection.py`, `processing/turbulence.py`)**: A state-machine detects gusts based on sustained speed deltas, while turbulence is estimated as the coefficient of variation (σ/μ) over a 5-second window.
7.  **Real-Time HUD (`vision/display.py`)**: Renders a comprehensive, visually appealing overlay on the live camera feed, featuring a compass rose, speed bars, turbulence indicators, and flow-vector visualizations.

## Verification

-   **Test Suite**: Wrote comprehensive unit tests (`tests/`). All **62/62 tests passed** (including complex circular math and state-machine timing logic).
-   **Self-Test**: The `python main.py --self-test` command validates all dependencies, configurations, and calibration files, and it passes with flying colors.
-   **Live Mode**: The system is currently running in live mode! You should see the interactive OpenCV window showing your webcam feed with the HUD overlay.

## Key Features to Try

-   **Calibration Wizard**: If you haven't yet, run `python main.py --calibrate` to walk through a setup wizard to calibrate the geometric factor and static noise floor.
-   **Live Interactions**: While the live window is focused, you can:
    -   Press **`R`** to re-select the ROI on the fly.
    -   Press **`F`** to toggle the flow-vector arrow overlay.
    -   Press **`S`** to dump the current wind estimate to a JSON file.
-   **Replay Mode**: The system automatically logs all estimates to a CSV file (`data/wind_log.csv`). You can replay this data later using `python main.py --mode replay --input data/wind_log.csv`.

> [!TIP]
> Make sure to adjust the `CAMERA_INDEX` in your `sample_config.yaml` or run with `--camera 1` if you have multiple cameras and the wrong one opened.

Enjoy your new real-time optical flow wind estimation platform!
