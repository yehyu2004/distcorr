"""ArUco marker detector for camera calibration."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import FeatureDetector
from distcorr.core.registry import register_detector


@register_detector
class ArucoDetector(FeatureDetector):
    """Detect ArUco markers and use a ChArUco board for camera calibration.

    Uses ``cv2.aruco`` module to detect markers and interpolate ChArUco
    corners for high-accuracy calibration.
    """

    name = "aruco"
    domain = "image"
    description = (
        "Detect ArUco / ChArUco markers for camera calibration using "
        "OpenCV aruco module."
    )

    def detect(self, data: np.ndarray, **params) -> dict[str, Any]:
        """Detect ArUco markers in a single image.

        Parameters
        ----------
        data : np.ndarray
            Input image (BGR).
        dictionary : int
            ArUco dictionary ID (default ``cv2.aruco.DICT_6X6_250``).
        squares_x : int
            Number of squares in X direction for ChArUco board (default 5).
        squares_y : int
            Number of squares in Y direction for ChArUco board (default 7).
        square_length : float
            Length of a square side (default 0.04).
        marker_length : float
            Length of a marker side (default 0.02).

        Returns
        -------
        dict with keys:
            - ``"image_points"``: Nx1x2 float32 array of detected corners.
            - ``"object_points"``: Nx1x3 float32 array of corresponding 3-D points.
            - ``"found"``: bool.
            - ``"marker_ids"``: detected marker IDs.
        """
        dict_id = params.get("dictionary", cv2.aruco.DICT_6X6_250)
        squares_x = params.get("squares_x", 5)
        squares_y = params.get("squares_y", 7)
        square_length = params.get("square_length", 0.04)
        marker_length = params.get("marker_length", 0.02)

        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        board = cv2.aruco.CharucoBoard(
            (squares_x, squares_y), square_length, marker_length, aruco_dict,
        )

        detector = cv2.aruco.ArucoDetector(aruco_dict)
        corners, ids, _rejected = detector.detectMarkers(data)

        if ids is None or len(ids) == 0:
            return {
                "image_points": None,
                "object_points": None,
                "found": False,
                "marker_ids": None,
            }

        # Interpolate ChArUco corners
        num_charuco, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners, ids, data, board,
        )

        if num_charuco < 4:
            return {
                "image_points": None,
                "object_points": None,
                "found": False,
                "marker_ids": ids,
            }

        # Build object points from board geometry
        obj_points = board.getChessboardCorners()
        matched_obj = obj_points[charuco_ids.flatten()]

        return {
            "image_points": charuco_corners.astype(np.float32).reshape(-1, 1, 2),
            "object_points": matched_obj.astype(np.float32).reshape(-1, 1, 3),
            "found": True,
            "marker_ids": ids,
        }
