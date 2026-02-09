"""Hough line detector for perspective correction."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from distcorr.core.base import FeatureDetector
from distcorr.core.registry import register_detector


@register_detector
class LineDetector(FeatureDetector):
    """Detect dominant lines via Hough transform and infer vanishing points.

    Uses the detected vanishing points to compute source/destination point
    correspondences suitable for ``PerspectiveModel``.
    """

    name = "lines"
    domain = "geometric"
    description = (
        "Detect lines via Hough transform, infer vanishing points, and "
        "compute a rectifying homography for perspective correction."
    )

    def detect(self, data: np.ndarray, **params) -> dict[str, Any]:
        """Detect lines and compute rectification points.

        Parameters
        ----------
        data : np.ndarray
            Input image (BGR).
        canny_low : int
            Canny edge detector low threshold (default 50).
        canny_high : int
            Canny edge detector high threshold (default 150).
        hough_threshold : int
            Hough accumulator threshold (default 100).
        min_line_length : int
            Minimum line length in pixels (default 100).
        max_line_gap : int
            Maximum gap between line segments (default 10).

        Returns
        -------
        dict with ``"src_points"``, ``"dst_points"``, ``"lines"``, ``"found"``.
        """
        canny_low = params.get("canny_low", 50)
        canny_high = params.get("canny_high", 150)
        hough_threshold = params.get("hough_threshold", 100)
        min_line_length = params.get("min_line_length", 100)
        max_line_gap = params.get("max_line_gap", 10)

        gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY) if data.ndim == 3 else data
        edges = cv2.Canny(gray, canny_low, canny_high)

        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, hough_threshold,
            minLineLength=min_line_length, maxLineGap=max_line_gap,
        )

        if lines is None or len(lines) < 4:
            return {"src_points": None, "dst_points": None, "lines": lines, "found": False}

        h, w = gray.shape[:2]

        # Classify lines as roughly horizontal or vertical
        horizontal = []
        vertical = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if angle < 30 or angle > 150:
                horizontal.append(line[0])
            elif 60 < angle < 120:
                vertical.append(line[0])

        if len(horizontal) < 2 or len(vertical) < 2:
            return {"src_points": None, "dst_points": None, "lines": lines, "found": False}

        # Find the extreme lines (top, bottom, left, right)
        horizontal = sorted(horizontal, key=lambda l: (l[1] + l[3]) / 2)
        vertical = sorted(vertical, key=lambda l: (l[0] + l[2]) / 2)

        top_line = horizontal[0]
        bottom_line = horizontal[-1]
        left_line = vertical[0]
        right_line = vertical[-1]

        # Compute intersections of the 4 boundary lines
        def line_intersection(l1, l2):
            x1, y1, x2, y2 = l1
            x3, y3, x4, y4 = l2
            denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(denom) < 1e-6:
                return None
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
            ix = x1 + t * (x2 - x1)
            iy = y1 + t * (y2 - y1)
            return [ix, iy]

        corners = [
            line_intersection(top_line, left_line),
            line_intersection(top_line, right_line),
            line_intersection(bottom_line, right_line),
            line_intersection(bottom_line, left_line),
        ]

        if any(c is None for c in corners):
            return {"src_points": None, "dst_points": None, "lines": lines, "found": False}

        src_pts = np.array(corners, dtype=np.float32)

        # Destination: axis-aligned rectangle
        xs = src_pts[:, 0]
        ys = src_pts[:, 1]
        dst_pts = np.array([
            [xs.min(), ys.min()],
            [xs.max(), ys.min()],
            [xs.max(), ys.max()],
            [xs.min(), ys.max()],
        ], dtype=np.float32)

        return {
            "src_points": src_pts,
            "dst_points": dst_pts,
            "lines": lines,
            "found": True,
        }
