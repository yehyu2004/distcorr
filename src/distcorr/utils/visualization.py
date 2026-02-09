"""Visualization utilities for before/after comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def side_by_side(
    original: np.ndarray,
    corrected: np.ndarray,
    *,
    label_original: str = "Original",
    label_corrected: str = "Corrected",
    output: str | Path | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Create a side-by-side comparison image.

    Parameters
    ----------
    original : np.ndarray
        Original (distorted) image (BGR).
    corrected : np.ndarray
        Corrected image (BGR).
    label_original : str
        Label for the left panel.
    label_corrected : str
        Label for the right panel.
    output : path, optional
        If given, save the comparison image to this path.
    scale : float
        Scale factor for the output image (default 1.0).

    Returns
    -------
    np.ndarray
        The combined comparison image.
    """
    # Resize to match heights
    h1, w1 = original.shape[:2]
    h2, w2 = corrected.shape[:2]
    target_h = max(h1, h2)

    if h1 != target_h:
        s = target_h / h1
        original = cv2.resize(original, (int(w1 * s), target_h))
    if h2 != target_h:
        s = target_h / h2
        corrected = cv2.resize(corrected, (int(w2 * s), target_h))

    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, target_h / 1000)
    thickness = max(1, int(target_h / 500))
    color = (255, 255, 255)

    orig_labeled = original.copy()
    corr_labeled = corrected.copy()

    cv2.putText(orig_labeled, label_original, (10, int(30 * font_scale * 2)),
                font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.putText(corr_labeled, label_corrected, (10, int(30 * font_scale * 2)),
                font, font_scale, color, thickness, cv2.LINE_AA)

    # Separator
    sep = np.full((target_h, 3, 3), 200, dtype=np.uint8)

    combined = np.hstack([orig_labeled, sep, corr_labeled])

    if scale != 1.0:
        new_w = int(combined.shape[1] * scale)
        new_h = int(combined.shape[0] * scale)
        combined = cv2.resize(combined, (new_w, new_h))

    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), combined)

    return combined


def overlay_diff(
    original: np.ndarray,
    corrected: np.ndarray,
    *,
    alpha: float = 0.5,
    output: str | Path | None = None,
) -> np.ndarray:
    """Create an alpha-blended overlay of original and corrected images.

    Parameters
    ----------
    original : np.ndarray
        Original image (BGR).
    corrected : np.ndarray
        Corrected image (BGR).
    alpha : float
        Blending weight for the corrected image (default 0.5).
    output : path, optional
        Save path.

    Returns
    -------
    np.ndarray
        Blended image.
    """
    # Resize to match
    h, w = original.shape[:2]
    if corrected.shape[:2] != (h, w):
        corrected = cv2.resize(corrected, (w, h))

    blended = cv2.addWeighted(original, 1 - alpha, corrected, alpha, 0)

    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), blended)

    return blended
