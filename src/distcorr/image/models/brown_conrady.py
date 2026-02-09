"""Brown-Conrady lens distortion model (radial + tangential)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import CorrectionModel
from distcorr.core.registry import register_model


@register_model
class BrownConradyModel(CorrectionModel):
    """Standard lens distortion correction using OpenCV's camera calibration.

    Supports radial distortion coefficients (k1–k3) and tangential
    distortion coefficients (p1, p2).  Calibration is performed via
    ``cv2.calibrateCamera`` and correction via ``cv2.undistort``.
    """

    name = "brown-conrady"
    domain = "image"
    description = (
        "Brown-Conrady radial + tangential lens distortion model. "
        "Uses OpenCV calibrateCamera / undistort."
    )

    def __init__(self) -> None:
        self.camera_matrix: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None
        self.image_size: tuple[int, int] | None = None  # (w, h)
        self.new_camera_matrix: np.ndarray | None = None
        self.roi: tuple[int, int, int, int] | None = None
        self.reprojection_error: float | None = None

    def fit(
        self,
        data: Any,
        features: Any | None = None,
        **params,
    ) -> BrownConradyModel:
        """Calibrate the camera using detected chessboard / marker corners.

        Parameters
        ----------
        data : list[np.ndarray] | np.ndarray
            Calibration image(s).  If a single image, it is wrapped in a list.
        features : list[dict] | dict | None
            Detected features from a FeatureDetector.  Each dict must contain
            ``"image_points"`` (Nx1x2 float32) and ``"object_points"`` (Nx1x3 float32).
        **params
            Extra parameters (unused).
        """
        if features is None:
            raise ValueError(
                "BrownConradyModel.fit() requires detected features. "
                "Use a detector (e.g. 'checkerboard') first."
            )

        if isinstance(features, dict):
            features = [features]
        if isinstance(data, np.ndarray) and data.ndim == 3:
            data = [data]

        obj_points = [f["object_points"] for f in features]
        img_points = [f["image_points"] for f in features]

        h, w = data[0].shape[:2]
        self.image_size = (w, h)

        ret, mtx, dist, _rvecs, _tvecs = cv2.calibrateCamera(
            obj_points, img_points, (w, h), None, None
        )
        self.camera_matrix = mtx
        self.dist_coeffs = dist
        self.reprojection_error = ret

        self.new_camera_matrix, self.roi = cv2.getOptimalNewCameraMatrix(
            mtx, dist, (w, h), alpha=1, newImgSize=(w, h)
        )
        return self

    def correct(self, data: np.ndarray, **params) -> np.ndarray:
        """Undistort a single image.

        Parameters
        ----------
        data : np.ndarray
            Input (distorted) image.
        crop : bool
            If True, crop to the valid region of interest (default False).
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            raise RuntimeError("Model has not been fitted. Call fit() or load_params() first.")

        dst = cv2.undistort(data, self.camera_matrix, self.dist_coeffs,
                            None, self.new_camera_matrix)

        if params.get("crop", False) and self.roi is not None:
            x, y, w, h = self.roi
            dst = dst[y:y + h, x:x + w]

        return dst

    def get_params(self) -> dict:
        return {
            "camera_matrix": self.camera_matrix,
            "dist_coeffs": self.dist_coeffs,
            "image_size": self.image_size,
            "new_camera_matrix": self.new_camera_matrix,
            "roi": self.roi,
            "reprojection_error": self.reprojection_error,
        }

    def _set_params(self, params: dict) -> None:
        self.camera_matrix = np.array(params["camera_matrix"]) if params.get("camera_matrix") is not None else None
        self.dist_coeffs = np.array(params["dist_coeffs"]) if params.get("dist_coeffs") is not None else None
        self.image_size = tuple(params["image_size"]) if params.get("image_size") else None
        self.new_camera_matrix = np.array(params["new_camera_matrix"]) if params.get("new_camera_matrix") is not None else None
        self.roi = tuple(params["roi"]) if params.get("roi") else None
        self.reprojection_error = params.get("reprojection_error")
