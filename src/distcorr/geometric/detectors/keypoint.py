"""Keypoint matching detector for geometric correction."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import FeatureDetector
from distcorr.core.registry import register_detector


@register_detector
class KeypointDetector(FeatureDetector):
    """Match keypoints between a distorted image and a reference image.

    Uses ORB (or SIFT when available) to detect and match features,
    producing point correspondences for ``PerspectiveModel`` or
    ``AffineModel``.
    """

    name = "keypoints"
    domain = "geometric"
    description = (
        "ORB/SIFT keypoint matching against a reference image to compute "
        "point correspondences for geometric correction."
    )

    def detect(self, data: np.ndarray, **params) -> dict[str, Any]:
        """Match keypoints between *data* and a reference image.

        Parameters
        ----------
        data : np.ndarray
            Distorted input image (BGR).
        reference : np.ndarray | str
            Reference (undistorted) image or path to it.
        method : str
            Feature detector: ``"orb"`` (default) or ``"sift"``.
        max_features : int
            Maximum number of features to detect (default 1000).
        match_ratio : float
            Lowe's ratio test threshold (default 0.75).

        Returns
        -------
        dict with ``"src_points"``, ``"dst_points"``, ``"matches"``, ``"found"``.
        """
        reference = params.get("reference")
        if reference is None:
            raise ValueError("KeypointDetector requires a 'reference' image parameter.")

        if isinstance(reference, str):
            reference = cv2.imread(reference)
            if reference is None:
                raise FileNotFoundError(f"Reference image not found: {params.get('reference')}")

        method = params.get("method", "orb").lower()
        max_features = params.get("max_features", 1000)
        match_ratio = params.get("match_ratio", 0.75)

        gray1 = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY) if data.ndim == 3 else data
        gray2 = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY) if reference.ndim == 3 else reference

        # Create detector
        if method == "sift":
            detector = cv2.SIFT_create(nfeatures=max_features)
            norm_type = cv2.NORM_L2
        else:
            detector = cv2.ORB_create(nfeatures=max_features)
            norm_type = cv2.NORM_HAMMING

        kp1, des1 = detector.detectAndCompute(gray1, None)
        kp2, des2 = detector.detectAndCompute(gray2, None)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return {"src_points": None, "dst_points": None, "matches": None, "found": False}

        # Match using BFMatcher with ratio test
        bf = cv2.BFMatcher(norm_type)
        raw_matches = bf.knnMatch(des1, des2, k=2)

        good = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < match_ratio * n.distance:
                    good.append(m)

        if len(good) < 4:
            return {"src_points": None, "dst_points": None, "matches": good, "found": False}

        src_pts = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float32)
        dst_pts = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float32)

        return {
            "src_points": src_pts,
            "dst_points": dst_pts,
            "matches": good,
            "found": True,
        }
