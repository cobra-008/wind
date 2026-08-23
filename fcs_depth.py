"""
fcs_depth.py
============
Monocular depth estimator for the Fire Control System.

Uses Intel DPT-Large (Dense Prediction Transformer) via HuggingFace
transformers to estimate relative depth from a single RGB frame.
The model is lazy-loaded in a background thread on first use.

Range estimation
----------------
DPT outputs an *inverse depth* map (larger value = closer).
We convert to absolute distance using a reference scale factor derived
from the mean depth of the entire scene and an estimated absolute
scene depth derived from camera FOV + scene geometry.

When a tracked target centroid is provided, the estimated distance is
the depth at that pixel location.  Without a target, it returns the
median scene depth as a rough environmental estimate.

Threading model
---------------
MiDaS inference runs on a background thread to avoid blocking the main
video loop.  The main thread calls ``request_update(frame, centroid)``
and reads back ``last_range_m`` and ``last_depth_map`` on the next frame.

All fields accessed from the main thread are written atomically
(single Python object reference assignment — safe under the GIL).

Usage
-----
    depth = DepthEstimator(hfov_deg=67.0)
    depth.start()                    # launches background thread

    # Inside frame loop:
    depth.request_update(frame, centroid=(cx, cy))

    range_m  = depth.last_range_m   # None until first result
    depth_map = depth.last_depth_map # uint8 colourised map or None

    depth.stop()                     # join thread on shutdown
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default model — DPT-Large for maximum accuracy
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "Intel/dpt-large"
FALLBACK_MODEL = "Intel/dpt-hybrid-midas"

# Inference input size (model was trained on 384 px)
INFER_SIZE = 384

# How many frames to skip between depth inferences
# (prevents saturating CPU; 10 frames ≈ 333 ms at 30 FPS)
UPDATE_EVERY_N_FRAMES = 8

# Scale factor estimation window: we keep recent scale estimates and
# take the median to suppress outliers from bad depth readings.
SCALE_HISTORY = 30

# Minimum plausible target range (m)
MIN_RANGE_M = 0.5
# Maximum plausible target range (m)
MAX_RANGE_M = 2000.0

# Empirical: DPT-Large inverse-depth at 1 m reference distance
# (calibrated by hand at 3 m scene; adjust if model version changes)
_REF_DISTANCE_M = 3.0
_REF_SCENE_DEPTH_FRACTION = 0.60  # fraction of max depth at reference distance


class DepthEstimator:
    """
    Background MiDaS depth estimator for target-range estimation.

    Parameters
    ----------
    hfov_deg    Camera horizontal field of view [degrees].
    model_name  HuggingFace model ID.  DPT-Large is used by default.
    ref_dist_m  Reference distance used to bootstrap the scale factor.
                Should be roughly the distance to the dominant scene
                plane (e.g., the wall/fence behind the target).
    """

    def __init__(
        self,
        hfov_deg: float = 67.0,
        model_name: str = DEFAULT_MODEL,
        ref_dist_m: float = 10.0,
    ) -> None:
        self._hfov = hfov_deg
        self._model_name = model_name
        self._ref_dist_m = ref_dist_m

        # Public read-only outputs (written only by background thread)
        self.last_range_m: Optional[float] = None
        self.last_depth_map: Optional[np.ndarray] = None  # colourised uint8
        self.model_loaded: bool = False
        self.model_error: Optional[str] = None

        # Internal
        self._pipe = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._pending: Optional[Tuple[np.ndarray, Optional[Tuple[int, int]]]] = None
        self._stop_event = threading.Event()
        self._frame_counter = 0
        self._scale_history: list[float] = []
        self._current_scale: float = _REF_DISTANCE_M  # initial guess

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Launch background thread (non-blocking)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker, name="DepthEstimator", daemon=True
        )
        self._thread.start()
        logger.info("DepthEstimator background thread started (%s)", self._model_name)

    def stop(self) -> None:
        """Signal stop and join the background thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        logger.info("DepthEstimator stopped.")

    # ------------------------------------------------------------------
    # Main-thread API
    # ------------------------------------------------------------------

    def request_update(
        self,
        frame: np.ndarray,
        centroid: Optional[Tuple[int, int]] = None,
    ) -> None:
        """
        Queue a new frame for depth inference.

        Only every UPDATE_EVERY_N_FRAMES-th call actually enqueues a job
        (to avoid saturating the CPU).  Older pending jobs are replaced.
        """
        self._frame_counter += 1
        if self._frame_counter % UPDATE_EVERY_N_FRAMES != 0:
            return
        # Downsample for the queue to save memory
        small = cv2.resize(frame, (INFER_SIZE, INFER_SIZE), interpolation=cv2.INTER_LINEAR)
        with self._lock:
            self._pending = (small, centroid)

    def set_reference_distance(self, dist_m: float) -> None:
        """
        Provide a known reference distance (e.g., from manual input or GPS).
        This recalibrates the scale factor so subsequent estimates are
        accurate in absolute metres.
        """
        self._ref_dist_m = max(MIN_RANGE_M, dist_m)
        self._scale_history.clear()  # force recalibration
        logger.info("DepthEstimator reference distance updated to %.1f m", dist_m)

    # ------------------------------------------------------------------
    # Background worker
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        """Background thread: loads model then processes frames."""
        self._load_model()
        if self._pipe is None:
            return

        while not self._stop_event.is_set():
            with self._lock:
                job = self._pending
                self._pending = None

            if job is None:
                time.sleep(0.01)
                continue

            frame_small, centroid = job
            try:
                self._infer(frame_small, centroid)
            except Exception as exc:
                logger.error("Depth inference error: %s", exc, exc_info=True)

    def _load_model(self) -> None:
        """Load the DPT pipeline (may take several seconds on first run)."""
        try:
            logger.info("Loading depth model %s …", self._model_name)
            from transformers import pipeline as hf_pipeline
            self._pipe = hf_pipeline(
                task="depth-estimation",
                model=self._model_name,
            )
            self.model_loaded = True
            logger.info("Depth model loaded successfully (%s)", self._model_name)
        except Exception as exc:
            logger.warning(
                "Failed to load primary model %s: %s — trying fallback %s",
                self._model_name, exc, FALLBACK_MODEL,
            )
            try:
                from transformers import pipeline as hf_pipeline
                self._pipe = hf_pipeline(
                    task="depth-estimation",
                    model=FALLBACK_MODEL,
                )
                self.model_loaded = True
                self._model_name = FALLBACK_MODEL
                logger.info("Fallback depth model loaded (%s)", FALLBACK_MODEL)
            except Exception as exc2:
                self.model_error = str(exc2)
                logger.error(
                    "Cannot load any depth model: %s — depth estimation disabled.", exc2
                )
                self._pipe = None

    def _infer(
        self,
        frame_small: np.ndarray,
        centroid: Optional[Tuple[int, int]],
    ) -> None:
        """
        Run one inference pass and update public outputs.

        Parameters
        ----------
        frame_small     Frame already resized to INFER_SIZE × INFER_SIZE (BGR uint8).
        centroid        Target centroid in INFER_SIZE pixel coordinates.
                        If None, the median scene depth is used.
        """
        from PIL import Image as PILImage

        # Convert BGR → RGB PIL image
        rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)

        # Run model
        result = self._pipe(pil_img)

        # 'predicted_depth' is a torch.Tensor of shape (H, W)
        depth_tensor = result["predicted_depth"]

        # Convert to numpy — inverse depth (larger = closer)
        import torch
        depth_np = depth_tensor.squeeze().detach().cpu().numpy()

        # Normalise for display
        d_min, d_max = depth_np.min(), depth_np.max()
        if d_max - d_min < 1e-6:
            d_norm = np.zeros_like(depth_np, dtype=np.uint8)
        else:
            d_norm = ((depth_np - d_min) / (d_max - d_min) * 255).astype(np.uint8)

        # Colourised depth map for HUD overlay
        depth_colour = cv2.applyColorMap(d_norm, cv2.COLORMAP_INFERNO)

        # ── Depth → distance conversion ────────────────────────────────
        # DPT outputs inverse depth in arbitrary units.
        # Strategy:
        # 1. We assume the "background" (top 20 % of the frame by height,
        #    which is typically sky or far objects in an outdoor scene) has
        #    a very small depth value (far away).
        # 2. We estimate the scale using:
        #       scale = ref_dist_m × (median_background_inv_depth)
        # 3. For the target centroid: distance = scale / inv_depth_at_centroid

        h, w = depth_np.shape
        # Background band: top 20% of frame (sky / distant trees)
        bg_band = depth_np[: max(1, h // 5), :]
        bg_median = float(np.median(bg_band))

        if bg_median > 1e-6:
            # Scale: background is at ref_dist_m → scale = ref_dist_m * bg_median
            new_scale = self._ref_dist_m * bg_median
            self._scale_history.append(new_scale)
            if len(self._scale_history) > SCALE_HISTORY:
                self._scale_history.pop(0)
            # Robust scale estimate (median)
            self._current_scale = float(np.median(self._scale_history))

        # Depth at target centroid
        if centroid is not None:
            # centroid is in original frame coords; map to INFER_SIZE
            cx_s, cy_s = centroid  # already in small frame coords
            # Clamp
            cx_s = int(np.clip(cx_s, 0, w - 1))
            cy_s = int(np.clip(cy_s, 0, h - 1))
            inv_d_target = float(depth_np[cy_s, cx_s])
            # Smooth with a small 5×5 neighbourhood to reduce noise
            patch_x0 = max(0, cx_s - 2)
            patch_y0 = max(0, cy_s - 2)
            patch_x1 = min(w, cx_s + 3)
            patch_y1 = min(h, cy_s + 3)
            inv_d_target = float(np.median(depth_np[patch_y0:patch_y1, patch_x0:patch_x1]))
        else:
            # No target locked — use median scene depth
            inv_d_target = float(np.median(depth_np))

        # Convert inverse depth to metres
        if inv_d_target > 1e-6 and self._current_scale > 1e-6:
            range_est = self._current_scale / inv_d_target
        else:
            range_est = self._ref_dist_m  # fallback

        # Clamp to plausible range
        range_est = float(np.clip(range_est, MIN_RANGE_M, MAX_RANGE_M))

        # Write outputs (GIL-safe single assignment)
        self.last_range_m = range_est
        self.last_depth_map = depth_colour

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def map_centroid_to_infer_space(
        self,
        centroid: Tuple[int, int],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[int, int]:
        """
        Convert centroid pixel coordinates from the full-resolution frame
        to INFER_SIZE × INFER_SIZE space.
        """
        cx, cy = centroid
        ix = int(cx * INFER_SIZE / max(1, frame_w))
        iy = int(cy * INFER_SIZE / max(1, frame_h))
        return (
            int(np.clip(ix, 0, INFER_SIZE - 1)),
            int(np.clip(iy, 0, INFER_SIZE - 1)),
        )
