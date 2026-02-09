"""Checkerboard pattern detector for camera calibration."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import FeatureDetector
from distcorr.core.registry import register_detector


@register_detector
class CheckerboardDetector(FeatureDetector):
    """Detect inner corners of a checkerboard pattern for camera calibration.

    Uses ``cv2.findChessboardCorners`` with optional subpixel refinement.
    """

    name = "checkerboard"
    domain = "image"
    description = (
        "Detect checkerboard inner corners using OpenCV findChessboardCorners "
        "with subpixel refinement."
    )

    def detect(self, data: np.ndarray, **params) -> dict[str, Any]:
        """Detect checkerboard corners in a single image.

        Parameters
        ----------
        data : np.ndarray
            Input image (BGR).
        pattern_size : tuple[int, int]
            Number of inner corners per row and column (default ``(9, 6)``).
        square_size : float
            Physical size of each square in chosen units (default ``1.0``).

        Returns
        -------
        dict with keys:
            - ``"image_points"``: Nx1x2 float32 array of detected corners.
            - ``"object_points"``: Nx1x3 float32 array of corresponding 3-D points.
            - ``"found"``: bool indicating whether the pattern was found.
        """
        pattern_size: tuple[int, int] = params.get("pattern_size", (9, 6))
        square_size: float = params.get("square_size", 1.0)

        gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY) if data.ndim == 3 else data

        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags)

        if not found:
            return {"image_points": None, "object_points": None, "found": False}

        # Subpixel refinement
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # Construct object points (z=0 plane)
        rows, cols = pattern_size
        obj_pts = np.zeros((rows * cols, 1, 3), dtype=np.float32)
        for i in range(rows * cols):
            obj_pts[i, 0, 0] = (i % cols) * square_size
            obj_pts[i, 0, 1] = (i // cols) * square_size

        return {
            "image_points": corners.astype(np.float32),
            "object_points": obj_pts,
            "found": True,
        }
