"""Fisheye lens distortion model (equidistant projection)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import CorrectionModel
from distcorr.core.registry import register_model


@register_model
class FisheyeModel(CorrectionModel):
    """Fisheye distortion correction using OpenCV's fisheye module.

    Uses the equidistant projection model with 4 distortion coefficients
    (k1–k4).  Calibration via ``cv2.fisheye.calibrate`` and correction
    via ``cv2.fisheye.undistortImage``.
    """

    name = "fisheye"
    domain = "image"
    description = (
        "Fisheye equidistant projection model with 4 distortion coefficients. "
        "Uses OpenCV fisheye.calibrate / fisheye.undistortImage."
    )

    def __init__(self) -> None:
        self.camera_matrix: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None
        self.image_size: tuple[int, int] | None = None
        self.new_camera_matrix: np.ndarray | None = None
        self.reprojection_error: float | None = None

    def fit(
        self,
        data: Any,
        features: Any | None = None,
        **params,
    ) -> FisheyeModel:
        """Calibrate the fisheye camera model.

        Parameters
        ----------
        data : list[np.ndarray] | np.ndarray
            Calibration image(s).
        features : list[dict] | dict | None
            Each dict must contain ``"image_points"`` and ``"object_points"``.
        """
        if features is None:
            raise ValueError(
                "FisheyeModel.fit() requires detected features. "
                "Use a detector (e.g. 'checkerboard') first."
            )

        if isinstance(features, dict):
            features = [features]
        if isinstance(data, np.ndarray) and data.ndim == 3:
            data = [data]

        obj_points = [f["object_points"].reshape(-1, 1, 3).astype(np.float64)
                      for f in features]
        img_points = [f["image_points"].reshape(-1, 1, 2).astype(np.float64)
                      for f in features]

        h, w = data[0].shape[:2]
        self.image_size = (w, h)

        K = np.eye(3, dtype=np.float64)
        D = np.zeros((4, 1), dtype=np.float64)

        calibration_flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            | cv2.fisheye.CALIB_CHECK_COND
            | cv2.fisheye.CALIB_FIX_SKEW
        )

        ret, K, D, _rvecs, _tvecs = cv2.fisheye.calibrate(
            obj_points, img_points, (w, h), K, D,
            flags=calibration_flags,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6),
        )

        self.camera_matrix = K
        self.dist_coeffs = D
        self.reprojection_error = ret

        self.new_camera_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (w, h), np.eye(3), balance=1.0,
        )
        return self

    def correct(self, data: np.ndarray, **params) -> np.ndarray:
        """Undistort a fisheye image.

        Parameters
        ----------
        data : np.ndarray
            Input (distorted) fisheye image.
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            raise RuntimeError("Model not fitted. Call fit() or load_params() first.")

        h, w = data.shape[:2]
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            self.camera_matrix, self.dist_coeffs, np.eye(3),
            self.new_camera_matrix, (w, h), cv2.CV_16SC2,
        )
        return cv2.remap(data, map1, map2,
                         interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)

    def get_params(self) -> dict:
        return {
            "camera_matrix": self.camera_matrix,
            "dist_coeffs": self.dist_coeffs,
            "image_size": self.image_size,
            "new_camera_matrix": self.new_camera_matrix,
            "reprojection_error": self.reprojection_error,
        }

    def _set_params(self, params: dict) -> None:
        self.camera_matrix = np.array(params["camera_matrix"]) if params.get("camera_matrix") is not None else None
        self.dist_coeffs = np.array(params["dist_coeffs"]) if params.get("dist_coeffs") is not None else None
        self.image_size = tuple(params["image_size"]) if params.get("image_size") else None
        self.new_camera_matrix = np.array(params["new_camera_matrix"]) if params.get("new_camera_matrix") is not None else None
        self.reprojection_error = params.get("reprojection_error")
