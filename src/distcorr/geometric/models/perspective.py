"""Perspective distortion correction via homography."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import CorrectionModel
from distcorr.core.registry import register_model


@register_model
class PerspectiveModel(CorrectionModel):
    """Correct perspective distortion using a homography transform.

    Computes a homography from 4+ point correspondences (source → destination)
    and applies ``cv2.warpPerspective`` to rectify the image.
    """

    name = "perspective"
    domain = "geometric"
    description = (
        "Perspective correction via homography (4+ point correspondences). "
        "Uses OpenCV findHomography / warpPerspective."
    )

    def __init__(self) -> None:
        self.homography: np.ndarray | None = None
        self.output_size: tuple[int, int] | None = None  # (w, h)

    def fit(
        self,
        data: Any,
        features: Any | None = None,
        **params,
    ) -> PerspectiveModel:
        """Compute the homography matrix.

        Parameters
        ----------
        data : np.ndarray
            Input image (used to infer output size).
        features : dict, optional
            Must contain ``"src_points"`` and ``"dst_points"`` as Nx2 arrays.
        points : str, optional
            Manual source points as ``"x1,y1 x2,y2 x3,y3 x4,y4"``.  If given,
            destination points default to a tight axis-aligned rectangle.
        """
        h, w = data.shape[:2] if isinstance(data, np.ndarray) else (data[0].shape[:2])

        src_pts = None
        dst_pts = None

        if features is not None and isinstance(features, dict):
            src_pts = np.array(features["src_points"], dtype=np.float32)
            dst_pts = np.array(features["dst_points"], dtype=np.float32)

        # Manual override via 'points' string
        points_str = params.get("points")
        if points_str is not None:
            coords = [list(map(float, p.split(","))) for p in points_str.strip().split()]
            src_pts = np.array(coords, dtype=np.float32)
            # Default destination: axis-aligned bounding rect
            xs = src_pts[:, 0]
            ys = src_pts[:, 1]
            min_x, max_x = xs.min(), xs.max()
            min_y, max_y = ys.min(), ys.max()
            dst_pts = np.array([
                [min_x, min_y],
                [max_x, min_y],
                [max_x, max_y],
                [min_x, max_y],
            ], dtype=np.float32)

        if src_pts is None or dst_pts is None:
            raise ValueError(
                "PerspectiveModel.fit() requires point correspondences via "
                "features dict or --points argument."
            )

        H, _mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H is None:
            raise RuntimeError("Could not compute homography from the given points.")

        self.homography = H
        self.output_size = (w, h)
        return self

    def correct(self, data: np.ndarray, **params) -> np.ndarray:
        """Apply the perspective correction."""
        if self.homography is None:
            raise RuntimeError("Model not fitted. Call fit() or load_params() first.")

        w, h = self.output_size or (data.shape[1], data.shape[0])
        return cv2.warpPerspective(data, self.homography, (w, h),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)

    def get_params(self) -> dict:
        return {
            "homography": self.homography,
            "output_size": self.output_size,
        }

    def _set_params(self, params: dict) -> None:
        h = params.get("homography")
        self.homography = np.array(h) if h is not None else None
        self.output_size = tuple(params["output_size"]) if params.get("output_size") else None
