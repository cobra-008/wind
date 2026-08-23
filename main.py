"""
main.py
=======
CLI entry point for the CV-based wind estimation system.

Modes
-----
live        Open webcam and show real-time wind estimation (default).
calibrate   Run the calibration wizard and save calibration data.
replay      Read a CSV file of pre-recorded frames and reprocess.
self-test   Run startup self-test and exit.

Usage
-----
  python main.py                          # live mode (default)
  python main.py --calibrate              # calibration wizard
  python main.py --mode replay --input data/sample_replay.csv
  python main.py --self-test
  python main.py --config custom.yaml
  python main.py --camera 1               # use camera index 1
  python main.py --unit km/h              # output in km/h
  python main.py --no-display             # headless (CSV + JSON only)

Key bindings during live mode
------------------------------
  Q / Esc     Quit
  R           Re-open ROI selector
  F           Toggle flow-vector overlay
  S           Save current estimate to JSON file
  C           Print current calibration to terminal
  H           Print keyboard help
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path when running main.py directly.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

import config.settings as cfg
from models.measurement import DirectionReference, utcnow
from output.csv_logger import CSVLogger
from output.json_formatter import JSONFormatter
from vision.calibration import CalibrationManager
from vision.display import HUDRenderer
from vision.optical_flow import OpticalFlowEngine
from vision.roi_selector import ROISelector
from wind_engine import WindEngine

# ── FCS modules (ballistic solver + tracker + HUD) ──────────────────────────
from fcs_ballistic import BallisticSolver, PRESETS
from fcs_tracker import TargetTracker
from fcs_hud import FCSHUDRenderer
from fcs_depth import DepthEstimator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Calibration wizard
# ---------------------------------------------------------------------------

def run_calibration(args: argparse.Namespace) -> int:
    """
    Interactive calibration wizard.

    Steps
    -----
    1. Ask the user for scene geometry (or use geometric defaults).
    2. Open the webcam.
    3. Let the user select the ROI.
    4. Measure the static noise floor (30 s with no wind — user must keep
       the scene as still as possible / cover lens).
    5. Optionally ask for a reference wind speed from a handheld anemometer.
    6. Save the calibration JSON.
    """
    cfg.configure_logging()
    logger.info("=== Calibration Wizard ===")
    print("\n" + "="*60)
    print("  CV Wind Estimation System — Calibration Wizard")
    print("="*60)

    cam_idx = args.camera if hasattr(args, "camera") and args.camera is not None else cfg.CAMERA_INDEX

    # --- Camera open ---
    cap = _open_camera(cam_idx)
    if cap is None:
        print(f"[ERROR] Cannot open camera index {cam_idx}.")
        return 1

    ret, frame = cap.read()
    if not ret or frame is None:
        print("[ERROR] Cannot read from camera.")
        cap.release()
        return 1

    fh, fw = frame.shape[:2]
    print(f"\nCamera opened: {fw}×{fh} @ {cap.get(cv2.CAP_PROP_FPS):.0f} FPS")

    # --- Geometry inputs ---
    print("\nStep 1: Scene geometry")
    print("  Enter approximate distance from camera to the observed scene (e.g. grass, leaves).")
    try:
        dist_str = input("  Scene distance (metres) [default=3.0]: ").strip()
        scene_dist = float(dist_str) if dist_str else 3.0
    except (ValueError, EOFError):
        scene_dist = 3.0

    try:
        fov_str = input("  Horizontal FOV of camera (degrees) [default=67]: ").strip()
        hfov = float(fov_str) if fov_str else 67.0
    except (ValueError, EOFError):
        hfov = 67.0

    try:
        off_str = input("  Camera mounting offset (degrees CW from North to image-right) [default=0]: ").strip()
        mounting_offset = float(off_str) if off_str else 0.0
    except (ValueError, EOFError):
        mounting_offset = 0.0

    # --- ROI selection ---
    print("\nStep 2: Select Region of Interest")
    print("  A window will open. Drag to select the area containing wind-responsive features.")
    print("  Press Enter to confirm.")
    roi_sel = ROISelector(fw, fh, window_name="Calibration — Select ROI")
    roi = roi_sel.select(frame)
    print(f"  ROI selected: x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}")

    roi_frac = roi_sel.roi_frac

    # --- Compute geometric calibration factor ---
    geo_factor = CalibrationManager.estimate_from_geometry(fw, scene_dist, hfov, cap.get(cv2.CAP_PROP_FPS) or 30.0)
    print(f"\nGeometric calibration factor: {geo_factor:.6f} m/s per px/s")

    # --- Noise floor measurement ---
    print("\nStep 3: Noise floor measurement")
    print("  Point the camera at the scene (or keep it still / cover the lens).")
    print("  Press SPACE to start recording 5 seconds of static flow...")
    print("  (Press any key in the camera window to start)")

    # Dummy optical flow engine for noise measurement
    dummy_cal = CalibrationManager.estimate_from_geometry(fw, scene_dist, hfov, 30.0)
    from vision.calibration import CameraCalibration
    temp_cal = CameraCalibration(
        calibration_factor=geo_factor,
        noise_floor_px_per_s=0.0,
        capture_fps=int(cap.get(cv2.CAP_PROP_FPS) or 30),
        capture_width=fw,
        capture_height=fh,
    )
    of_engine = OpticalFlowEngine(temp_cal, processing_scale=0.5)

    cv2.namedWindow("Calibration — Noise Floor", cv2.WINDOW_NORMAL)
    print("  Showing live feed. Press SPACE to start noise measurement.")

    started = False
    noise_mags: list[float] = []
    start_time = 0.0
    noise_duration = 5.0

    while True:
        ret, f = cap.read()
        if not ret:
            break
        cv2.imshow("Calibration — Noise Floor", f)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" ") and not started:
            started = True
            start_time = time.monotonic()
            of_engine.reset()
            print("  Recording noise floor...")

        if started:
            result = of_engine.process_frame(f, roi)
            noise_mags.append(result.magnitude_px_s)
            elapsed = time.monotonic() - start_time
            pct = min(100, int(elapsed / noise_duration * 100))
            print(f"\r  Progress: {pct}%  frames: {len(noise_mags)}", end="", flush=True)
            if elapsed >= noise_duration:
                break

        if key in (27, ord("q")):
            break

    cv2.destroyWindow("Calibration — Noise Floor")
    print()

    noise_floor = CalibrationManager.measure_noise_floor(noise_mags, percentile=90.0)
    print(f"  Noise floor: {noise_floor:.2f} px/s")

    # --- Optional reference speed ---
    print("\nStep 4: Reference speed (optional)")
    print("  If you have a handheld anemometer reading the current wind speed,")
    print("  enter it now for a refined calibration factor.")
    final_factor = geo_factor
    try:
        ref_str = input("  Current wind speed (m/s) [skip=Enter]: ").strip()
        if ref_str:
            ref_speed = float(ref_str)
            # Use the mean flow we measured during noise-floor phase
            # (corrected for noise)
            valid_mags = [m for m in noise_mags if m > noise_floor]
            if valid_mags:
                mean_flow = sum(valid_mags) / len(valid_mags) - noise_floor
                if mean_flow > 0 and ref_speed > 0:
                    final_factor = CalibrationManager.calibrate_from_reference_speed(ref_speed, mean_flow)
                    print(f"  Reference-speed calibration factor: {final_factor:.6f}")
                else:
                    print("  Insufficient flow for reference calibration — using geometric factor.")
    except (ValueError, EOFError):
        pass

    cap.release()

    # --- Save calibration ---
    cal_mgr = CalibrationManager(cfg.CALIBRATION_FILE)
    from vision.calibration import CameraCalibration
    cal = cal_mgr.build_calibration(
        calibration_factor=final_factor,
        noise_floor_px_s=noise_floor,
        camera_index=cam_idx,
        frame_width=fw,
        frame_height=fh,
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        mounting_offset_deg=mounting_offset,
        roi={"x_frac": roi_frac[0], "y_frac": roi_frac[1],
             "w_frac": roi_frac[2], "h_frac": roi_frac[3]},
        operator="wizard",
    )
    cal_mgr.save(cal)

    print(f"\n[OK] Calibration saved to {cfg.CALIBRATION_FILE}")
    print(f"     factor = {final_factor:.6f} m/s per px/s")
    print(f"     noise_floor = {noise_floor:.2f} px/s")
    print("\nRun  python main.py  to start live wind estimation.\n")
    return 0


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """
    Run startup self-test and print results.
    Returns 0 if all checks pass, 1 if any critical check fails.
    """
    cfg.configure_logging()
    print("\n=== CV Wind System Self-Test ===\n")
    failures = 0

    # 1. Configuration
    print("[1] Configuration")
    try:
        assert cfg.MAX_VALID_WIND_SPEED > 0, "MAX_VALID_WIND_SPEED must be positive"
        assert 0 < cfg.EMA_ALPHA_SPEED <= 1, "EMA_ALPHA_SPEED out of range"
        assert cfg.SAMPLING_RATE_HZ > 0, "SAMPLING_RATE_HZ must be positive"
        assert cfg.SPEED_UNIT in cfg.UNIT_CONVERSIONS, f"Unknown SPEED_UNIT: {cfg.SPEED_UNIT}"
        print("   Config: OK")
    except AssertionError as e:
        print(f"   Config: FAIL — {e}")
        failures += 1

    # 2. Calibration file
    print("[2] Calibration file")
    cal_mgr = CalibrationManager(cfg.CALIBRATION_FILE)
    try:
        cal = cal_mgr.load()
        print(f"   Calibration: OK (factor={cal.calibration_factor:.6f})")
        if not cal.is_valid:
            print("   WARNING: Calibration past valid_until date")
    except FileNotFoundError:
        print("   Calibration: WARNING — file not found (using defaults)")
        print("   Run  python main.py --calibrate  to create one.")
    except ValueError as e:
        print(f"   Calibration: FAIL — {e}")
        failures += 1

    # 3. OpenCV availability
    print("[3] OpenCV")
    try:
        ver = cv2.__version__
        print(f"   OpenCV: OK (version {ver})")
    except Exception as e:
        print(f"   OpenCV: FAIL — {e}")
        failures += 1

    # 4. Camera
    print("[4] Camera")
    cap = _open_camera(cfg.CAMERA_INDEX)
    if cap is not None and cap.isOpened():
        ret, _ = cap.read()
        cap.release()
        if ret:
            print(f"   Camera {cfg.CAMERA_INDEX}: OK")
        else:
            print(f"   Camera {cfg.CAMERA_INDEX}: WARNING — frame read failed")
            failures += 1
    else:
        if cap is not None:
            cap.release()
        print(f"   Camera {cfg.CAMERA_INDEX}: WARNING — not accessible")
        print("   Use --camera N to specify a different camera index.")

    # 5. Circular statistics sanity
    print("[5] Circular statistics")
    from processing.circular_statistics import circular_mean
    result = circular_mean([359.0, 1.0])
    if abs(result) < 5.0 or abs(result - 360.0) < 5.0:
        print(f"   Circular mean(359deg, 1deg) = {result:.1f}deg  [OK] (approx 0deg)")
    else:
        print(f"   Circular mean FAIL: got {result:.1f}deg, expected ~0deg")
        failures += 1

    # 6. Numpy
    print("[6] NumPy")
    try:
        import numpy as np
        a = np.zeros((10, 10, 2), dtype=np.float32)
        print(f"   NumPy: OK (version {np.__version__})")
    except Exception as e:
        print(f"   NumPy: FAIL — {e}")
        failures += 1

    print()
    if failures == 0:
        print("Self-test PASSED -- all checks OK.\n")
    else:
        print(f"Self-test FAILED -- {failures} issue(s) found.\n")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Live mode
# ---------------------------------------------------------------------------

def run_live(args: argparse.Namespace) -> int:
    """
    Main FCS live loop.

    Opens the webcam, runs optical flow + wind engine on every frame, feeds
    live wind data into the ballistic solver, and renders the FCS HUD with
    fixed crosshair, corrected crosshair, target tracker, and ballistic panel.
    """
    cfg.configure_logging()

    # Apply CLI overrides
    if hasattr(args, "unit") and args.unit:
        cfg.SPEED_UNIT = args.unit
    cam_idx = args.camera if hasattr(args, "camera") and args.camera is not None else cfg.CAMERA_INDEX
    show_display = not (hasattr(args, "no_display") and args.no_display)

    logger.info("Starting FCS live mode (camera=%d, unit=%s)", cam_idx, cfg.SPEED_UNIT)

    # ── Load calibration ───────────────────────────────────────────────────────
    cal_mgr = CalibrationManager(cfg.CALIBRATION_FILE)
    try:
        calibration = cal_mgr.load()
    except FileNotFoundError:
        logger.warning("No calibration file found — using factory defaults.")
        print("[WARN] No calibration found. Run  python main.py --calibrate  for accuracy.")
        from vision.calibration import CameraCalibration
        calibration = CameraCalibration()
    except ValueError as e:
        logger.error("Calibration invalid: %s", e)
        print(f"[ERROR] Calibration invalid: {e}")
        return 1

    # ── Open camera ───────────────────────────────────────────────────────────
    cap = _open_camera(cam_idx)
    if cap is None:
        print(f"[ERROR] Cannot open camera {cam_idx}.")
        return 1

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        print("[ERROR] Cannot read first frame from camera.")
        cap.release()
        return 1

    fh, fw = first_frame.shape[:2]
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    logger.info("Camera %d: %dx%d @ %.1f FPS", cam_idx, fw, fh, actual_fps)

    calibration.capture_width  = fw
    calibration.capture_height = fh
    calibration.capture_fps    = int(actual_fps)

    # ── ROI ───────────────────────────────────────────────────────────────────
    roi_sel = ROISelector(fw, fh)
    cal_roi = calibration.roi
    roi_sel.set_roi_frac((
        cal_roi.get("x_frac", 0.1),
        cal_roi.get("y_frac", 0.1),
        cal_roi.get("w_frac", 0.8),
        cal_roi.get("h_frac", 0.8),
    ))
    roi = roi_sel.roi_px

    # ── Wind engine ───────────────────────────────────────────────────────────
    direction_ref = (
        DirectionReference.TRUE_NORTH
        if cfg.DIRECTION_REFERENCE == "true_north"
        else DirectionReference.MAGNETIC_NORTH
    )
    of_engine = OpticalFlowEngine(calibration, processing_scale=0.5)

    # ── Dynamic calibration rescale ────────────────────────────────────────────
    # The stored calibration was done at a specific scene distance.
    # If the user is outdoors with trees/targets at 20-200 m, the stored
    # factor (typically from a 3 m indoor calibration) will be too small by
    # ~7-70×, resulting in tiny wind readings.
    # We recompute the geometric factor from the actual scene distance
    # (seeded from --scene-dist arg, refined later by MiDaS depth).
    scene_dist_m = getattr(args, "scene_dist", None) or 20.0
    hfov_deg = getattr(calibration, "hfov_deg", 67.0)
    geo_factor = CalibrationManager.estimate_from_geometry(
        fw, scene_dist_m, hfov_deg, max(15.0, float(actual_fps))
    )
    if geo_factor > calibration.calibration_factor * 3:
        logger.info(
            "[AutoCal] Stored calibration factor (%.6f) looks too small for a %.0f m scene. "
            "Overriding with geometric estimate (%.6f).",
            calibration.calibration_factor, scene_dist_m, geo_factor,
        )
        print(
            f"[AutoCal] Calibration override: stored={calibration.calibration_factor:.6f}, "
            f"geo@{scene_dist_m:.0f}m={geo_factor:.6f}  (re-run --calibrate outdoors for best results)"
        )
        calibration.calibration_factor = geo_factor

    wind_engine = WindEngine(
        calibration=calibration,
        speed_unit=cfg.SPEED_UNIT,
        direction_reference=direction_ref,
        magnetic_declination_deg=cfg.MAGNETIC_DECLINATION_DEG,
        mounting_offset_deg=calibration.mounting_offset_deg,
    )

    # ── Base HUD (wind panel) ─────────────────────────────────────────────────
    base_hud = HUDRenderer(
        max_speed_ms=cfg.MAX_VALID_WIND_SPEED,
        show_flow_overlay=cfg.SHOW_FLOW_OVERLAY,
        flow_step=cfg.FLOW_STEP,
    )

    # ── FCS HUD (crosshairs + ballistic panel + preset dropdown) ─────────────
    fcs_hud = FCSHUDRenderer(
        base_hud=base_hud,
        frame_w=fw,
        frame_h=fh,
        fov_deg=getattr(calibration, "hfov_deg", 67.0),
    )

    # ── Target tracker ────────────────────────────────────────────────────────
    tracker = TargetTracker(fw, fh)

    # ── Ballistic solver ──────────────────────────────────────────────────────
    solver = BallisticSolver(preset=fcs_hud.current_preset)

    # ── CSV logger + JSON formatter ───────────────────────────────────────────
    formatter = JSONFormatter()
    csv_log   = CSVLogger(cfg.CSV_OUTPUT_FILE, enabled=cfg.CSV_ENABLED)
    csv_log.open()

    # ── Display window ────────────────────────────────────────────────────────
    if show_display:
        cv2.namedWindow(cfg.DISPLAY_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(cfg.DISPLAY_WINDOW_NAME, min(fw, 1280), min(fh, 720))
        tracker.register_mouse_callback(cfg.DISPLAY_WINDOW_NAME)

    print(f"\n[FCS] Running (camera {cam_idx}, {fw}×{fh})")
    print("      Left-click = lock target  |  Right-click = release")
    print("      [ / ]  = range ±10m       |  P = next preset")
    print("      T = toggle auto-depth     |  D = toggle depth overlay")
    print("      Q=quit  R=ROI  F=flow  L=release lock  H=help\n")

    # ── Depth estimator ───────────────────────────────────────────────────────
    depth_est = DepthEstimator(
        hfov_deg=getattr(calibration, "hfov_deg", 67.0),
        ref_dist_m=20.0,   # assume ~20 m to background on startup
    )
    depth_est.start()
    auto_depth_enabled = True   # start in auto-depth mode

    frame_count   = 0
    last_estimate = None
    last_ballistic: "BallisticResult | None" = None
    show_flow     = cfg.SHOW_FLOW_OVERLAY

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("Frame read failed — attempting reconnect.")
                time.sleep(0.1)
                continue

            frame_count += 1

            # ── Optical flow + wind estimation ────────────────────────────────
            flow_result = of_engine.process_frame(frame, roi)
            estimate    = wind_engine.process(flow_result)

            if estimate is not None:
                last_estimate = estimate
                csv_log.write(estimate)
                if frame_count % 30 == 0:
                    _print_console_line(estimate)

            # ── Target tracker update ─────────────────────────────────────────
            track_result = tracker.update(frame)

            # ── Depth estimation (non-blocking; updates every N frames) ────────
            if auto_depth_enabled:
                if track_result.locked and track_result.centroid:
                    # Map centroid to inference space
                    small_centroid = depth_est.map_centroid_to_infer_space(
                        track_result.centroid, fw, fh
                    )
                    depth_est.request_update(frame, centroid=small_centroid)
                else:
                    depth_est.request_update(frame, centroid=None)

                if depth_est.last_range_m is not None:
                    fcs_hud.set_auto_range(depth_est.last_range_m)
            else:
                depth_est.request_update(frame, centroid=None)  # keep depth map fresh for D key

            # ── Ballistic solve (every frame when wind data available) ─────────
            # We run the solver with the latest wind from WindEstimate.
            # The solver is fast (<1 ms for typical ranges) so no caching needed.
            if last_estimate is not None:
                wind_ms  = last_estimate.wind_speed_ms
                wind_dir = last_estimate.wind_direction
            else:
                wind_ms  = 0.0
                wind_dir = 0.0

            try:
                last_ballistic = solver.solve(
                    target_range_m=fcs_hud.range_m,
                    wind_speed_ms=wind_ms,
                    wind_dir_deg=wind_dir,
                    elevation_deg=0.0,
                )
            except Exception as exc:
                logger.debug("Ballistic solve error: %s", exc)
                last_ballistic = None

            # ── Flow field for overlay ────────────────────────────────────────
            flow_field = None
            if show_display and show_flow:
                flow_field = of_engine.get_flow_for_display(frame, roi)

            # ── FCS HUD render ────────────────────────────────────────────────
            if show_display:
                display_frame = fcs_hud.render(
                    frame,
                    wind_estimate=last_estimate,
                    roi=roi,
                    track_result=track_result,
                    ballistic_result=last_ballistic,
                    flow_field=flow_field,
                    processing_scale=0.5,
                    depth_map=depth_est.last_depth_map,
                )
                cv2.imshow(cfg.DISPLAY_WINDOW_NAME, display_frame)

            # ── Key handling ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF if show_display else 0xFF

            if key in (ord("q"), 27):                   # Q / Esc — quit
                logger.info("User quit.")
                break

            elif key == ord("r"):                        # R — re-select ROI
                roi = roi_sel.select(frame)
                of_engine.reset()
                logger.info("ROI updated: %s", roi)

            elif key == ord("f"):                        # F — toggle flow overlay
                show_flow = not show_flow
                base_hud._show_flow = show_flow

            elif key == ord("s"):                        # S — save JSON
                if last_estimate:
                    out_path = cfg.DATA_DIR / f"estimate_{utcnow().strftime('%Y%m%dT%H%M%S')}.json"
                    formatter.to_file(last_estimate, str(out_path))
                    print(f"[SAVED] {out_path}")

            elif key == ord("c"):                        # C — print calibration
                print(f"\nCalibration factor: {calibration.calibration_factor:.6f} m/s per px/s")
                print(f"Noise floor:        {calibration.noise_floor_px_per_s:.2f} px/s")
                print(f"Mounting offset:    {calibration.mounting_offset_deg:.1f}°\n")

            elif key == ord("h"):                        # H — help
                _print_help()

            elif key == ord("l"):                        # L — release target lock
                tracker.release()
                logger.info("Target lock released.")

            elif key == ord("t"):                        # T — toggle auto-depth
                auto_depth_enabled = not auto_depth_enabled
                if not auto_depth_enabled:
                    fcs_hud._auto_range = False
                print(f"[FCS] Auto-depth: {'ON' if auto_depth_enabled else 'OFF'}")

            elif key == ord("d"):                        # D — depth overlay
                on = fcs_hud.toggle_depth_overlay()
                print(f"[FCS] Depth overlay: {'ON' if on else 'OFF'}")

            elif key == ord("p"):                        # P — next projectile preset
                new_preset = fcs_hud.next_preset()
                solver = BallisticSolver(preset=new_preset)
                print(f"[FCS] Preset → {new_preset.name}  (v0={new_preset.muzzle_vel_mps:.0f} m/s)")

            elif key == ord("]"):                        # ] — increase range
                r = fcs_hud.increase_range()
                print(f"[FCS] Range → {r:.0f} m")

            elif key == ord("["):                        # [ — decrease range
                r = fcs_hud.decrease_range()
                print(f"[FCS] Range → {r:.0f} m")

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt — shutting down.")
    finally:
        depth_est.stop()
        cap.release()
        csv_log.close()
        if show_display:
            cv2.destroyAllWindows()
        logger.info("FCS shutdown. %d frames processed.", frame_count)
        print(f"\n[FCS] Shut down. {frame_count} frames processed.")
        if cfg.CSV_ENABLED:
            print(f"      CSV log: {cfg.CSV_OUTPUT_FILE}")

    return 0


# ---------------------------------------------------------------------------
# Replay mode
# ---------------------------------------------------------------------------

def run_replay(args: argparse.Namespace) -> int:
    """
    Replay a CSV file produced by the CSV logger through the wind engine.
    Useful for debugging filtering/gust detection without live hardware.
    """
    cfg.configure_logging()
    import csv
    from models.measurement import FrameFlowResult, DiagnosticCode

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}")
        return 1

    cal_mgr = CalibrationManager(cfg.CALIBRATION_FILE)
    try:
        calibration = cal_mgr.load()
    except FileNotFoundError:
        from vision.calibration import CameraCalibration
        calibration = CameraCalibration()

    direction_ref = DirectionReference.TRUE_NORTH
    wind_engine = WindEngine(calibration, speed_unit=cfg.SPEED_UNIT, direction_reference=direction_ref)
    formatter = JSONFormatter(indent=None)
    replay_speed = getattr(args, "speed", 1.0)

    print(f"\n[REPLAY] Reading {input_path} at {replay_speed}× speed")
    print("-" * 60)

    with open(input_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            # Reconstruct a synthetic FrameFlowResult from the CSV speed column
            try:
                speed_ms = float(row.get("wind_speed_ms", 0.0))
                direction = float(row.get("wind_direction", 0.0))
            except (ValueError, KeyError):
                continue

            # Inverse-convert speed to flow magnitude for replay
            flow_px_s = speed_ms / max(calibration.calibration_factor, 1e-9)
            # Approximate flow components from direction (met → flow)
            import math
            # Met direction is FROM, so flow direction is TO (opposite)
            to_dir_rad = math.radians((direction + 180.0) % 360.0 - 90.0)
            fx = flow_px_s * math.cos(to_dir_rad)
            fy = -flow_px_s * math.sin(to_dir_rad)

            flow = FrameFlowResult(
                timestamp=utcnow(),
                mean_flow_x=fx,
                mean_flow_y=fy,
                magnitude_px_s=flow_px_s,
                coverage=0.5,
                valid=True,
                fps=30.0,
            )

            estimate = wind_engine.process(flow)
            if estimate:
                _print_console_line(estimate)

            # Replay pacing
            if replay_speed > 0:
                time.sleep(1.0 / (30.0 * replay_speed))

    print("[REPLAY] Done.")
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open_camera(index: int) -> "cv2.VideoCapture | None":
    """Open camera at the requested index and set 1080p resolution."""
    # Use DSHOW on Windows to avoid MSMF errors
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        # Fallback to ANY
        cap = cv2.VideoCapture(index, cv2.CAP_ANY)
        if not cap.isOpened():
            return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, cfg.CAMERA_FPS)
    # Warm-up read
    for _ in range(3):
        cap.read()
    return cap


def _print_console_line(est) -> None:
    """Print a one-line summary to the terminal."""
    from models.measurement import TurbulenceLevel as TL
    gust_str = f" GUST={est.gust_peak_speed:.1f}" if est.gust_detected else ""
    ti_str = f" TI={est.turbulence_index:.3f}" if est.turbulence_index is not None else ""
    print(
        f"  {est.timestamp.strftime('%H:%M:%S')} "
        f"| {est.wind_speed:5.2f} {est.wind_speed_unit} "
        f"| {est.wind_direction:05.1f}° "
        f"| {est.quality_flag.value.upper():7s}"
        f"{gust_str}{ti_str}"
    )


def _print_help() -> None:
    print("\n" + "═"*54)
    print("  FCS Mark 1500 — Keyboard Shortcuts")
    print("═"*54)
    print("  Q / Esc  : Quit")
    print("  R        : Re-select wind ROI")
    print("  F        : Toggle optical-flow overlay")
    print("  S        : Save wind estimate to JSON")
    print("  C        : Print calibration info")
    print("  H        : Show this help")
    print("")
    print("  ── Target Tracking ──────────────────────")
    print("  Left-click  : Lock target (CSRT tracker)")
    print("  Right-click : Release target lock")
    print("  L           : Release target lock (keyboard)")
    print("")
    print("  ── Depth / Range ────────────────────────")
    print("  T           : Toggle auto-depth (MiDaS)")
    print("  D           : Toggle depth map overlay")
    print("                Cyan RANGE = auto mode")
    print("                Amber RANGE = manual mode")
    print("")
    print("  ── Ballistic FCS ────────────────────────")
    print("  ]           : Range +10 m")
    print("  [           : Range -10 m")
    print("  P           : Cycle projectile preset (shows dropdown)")
    print("")
    print("  ── Crosshairs ───────────────────────────")
    print("  White ╋     : Fixed crosshair (barrel aim)")
    print("  Green ╋     : Corrected crosshair (aim here to hit)")
    print("═"*54 + "\n")


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wind",
        description="CV-based wind estimation from webcam optical flow.",
    )
    p.add_argument(
        "--mode",
        choices=["live", "replay", "calibrate"],
        default="live",
        help="Operating mode (default: live).",
    )
    p.add_argument("--calibrate", action="store_true", help="Run calibration wizard (shortcut).")
    p.add_argument("--self-test", action="store_true", help="Run self-test and exit.")
    p.add_argument("--input", type=str, default="", help="Input CSV for replay mode.")
    p.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier.")
    p.add_argument("--config", type=str, default="", help="Path to YAML config file.")
    p.add_argument("--camera", type=int, default=None, help="Camera index (default: 0).")
    p.add_argument("--unit", choices=list(cfg.UNIT_CONVERSIONS.keys()), help="Output speed unit.")
    p.add_argument("--no-display", action="store_true", help="Headless mode (no window).")
    p.add_argument("--show-diagnostics", action="store_true", help="Print diagnostics on start.")
    p.add_argument(
        "--scene-dist", type=float, default=20.0,
        help="Approximate distance from camera to the observed scene (m). "
             "Used to auto-rescale the calibration factor for outdoor use. Default: 20 m.",
    )
    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # Load YAML config if specified
    if args.config:
        try:
            cfg.load_from_yaml(args.config)
        except FileNotFoundError as e:
            print(f"[ERROR] {e}")
            return 1

    cfg.apply_env_overrides()

    # Ensure data/log directories exist
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg.LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.self_test:
        return run_self_test()

    if args.calibrate or args.mode == "calibrate":
        return run_calibration(args)

    if args.mode == "replay":
        if not args.input:
            print("[ERROR] --input required for replay mode.")
            return 1
        return run_replay(args)

    # Default: live
    return run_live(args)


if __name__ == "__main__":
    sys.exit(main())
