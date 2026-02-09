"""Affine distortion correction."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import CorrectionModel
from distcorr.core.registry import register_model


@register_model
class AffineModel(CorrectionModel):
    """Correct affine distortion (rotation, scale, shear, translation).

    Computes an affine transform from 3+ point correspondences and applies
    ``cv2.warpAffine`` to rectify the image.
    """

    name = "affine"
    domain = "geometric"
    description = (
        "Affine correction (rotation, scale, shear, translation) from "
        "3+ point correspondences. Uses OpenCV getAffineTransform / warpAffine."
    )

    def __init__(self) -> None:
        self.transform: np.ndarray | None = None
        self.output_size: tuple[int, int] | None = None  # (w, h)

    def fit(
        self,
        data: Any,
        features: Any | None = None,
        **params,
    ) -> AffineModel:
        """Compute the affine transformation matrix.

        Parameters
        ----------
        data : np.ndarray
            Input image.
        features : dict, optional
            Must contain ``"src_points"`` and ``"dst_points"`` (Nx2 arrays).
        points : str, optional
            Manual source points as ``"x1,y1 x2,y2 x3,y3"``.
        """
        h, w = data.shape[:2] if isinstance(data, np.ndarray) else (data[0].shape[:2])

        src_pts = None
        dst_pts = None

        if features is not None and isinstance(features, dict):
            src_pts = np.array(features["src_points"], dtype=np.float32)
            dst_pts = np.array(features["dst_points"], dtype=np.float32)

        points_str = params.get("points")
        if points_str is not None:
            coords = [list(map(float, p.split(","))) for p in points_str.strip().split()]
            src_pts = np.array(coords, dtype=np.float32)
            xs = src_pts[:, 0]
            ys = src_pts[:, 1]
            min_x, max_x = xs.min(), xs.max()
            min_y, max_y = ys.min(), ys.max()
            dst_pts = np.array([
                [min_x, min_y],
                [max_x, min_y],
                [min_x, max_y],
            ], dtype=np.float32)[:len(src_pts)]

        if src_pts is None or dst_pts is None:
            raise ValueError(
                "AffineModel.fit() requires point correspondences via "
                "features dict or --points argument."
            )

        if len(src_pts) == 3:
            M = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])
        else:
            M, _inliers = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.RANSAC)
            if M is None:
                raise RuntimeError("Could not estimate affine transform.")

        self.transform = M
        self.output_size = (w, h)
        return self

    def correct(self, data: np.ndarray, **params) -> np.ndarray:
        """Apply the affine correction."""
        if self.transform is None:
            raise RuntimeError("Model not fitted. Call fit() or load_params() first.")

        w, h = self.output_size or (data.shape[1], data.shape[0])
        return cv2.warpAffine(data, self.transform, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)

    def get_params(self) -> dict:
        return {
            "transform": self.transform,
            "output_size": self.output_size,
        }

    def _set_params(self, params: dict) -> None:
        t = params.get("transform")
        self.transform = np.array(t) if t is not None else None
        self.output_size = tuple(params["output_size"]) if params.get("output_size") else None
