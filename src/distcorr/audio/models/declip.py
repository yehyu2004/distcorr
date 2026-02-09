"""Audio declipping model using cubic-spline interpolation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import interpolate

from distcorr.core.base import CorrectionModel
from distcorr.core.registry import register_model


@register_model
class DeclipModel(CorrectionModel):
    """Restore clipped audio peaks via cubic-spline interpolation.

    Detects regions where consecutive samples hit the clipping threshold
    and replaces them with smooth interpolated values estimated from the
    surrounding non-clipped signal.
    """

    name = "declip"
    domain = "audio"
    description = (
        "Declip audio by detecting clipped regions and restoring peaks "
        "with cubic-spline interpolation."
    )

    def __init__(self) -> None:
        self.threshold: float = 0.99
        self.margin: int = 5

    def fit(self, data: Any, features: Any | None = None, **params) -> DeclipModel:
        """Configure declipping parameters.

        Parameters
        ----------
        data : tuple[np.ndarray, int] | np.ndarray
            Audio data (optionally with sample rate).
        features : dict, optional
            Output from AutoDetector; if present, uses its ``clip_threshold``.
        threshold : float
            Amplitude threshold above which samples are considered clipped
            (default 0.99).
        margin : int
            Number of non-clipped samples on each side to use for
            interpolation context (default 5).
        """
        self.threshold = params.get("threshold", self.threshold)
        self.margin = params.get("margin", self.margin)

        if features is not None and isinstance(features, dict):
            if "clip_threshold" in features:
                self.threshold = features["clip_threshold"]
        return self

    def correct(self, data: Any, **params) -> Any:
        """Declip audio signal.

        Parameters
        ----------
        data : tuple[np.ndarray, int] | np.ndarray
            Audio samples (float64, [-1, 1]).

        Returns
        -------
        Same type as input with clipped regions restored.
        """
        if isinstance(data, tuple):
            samples, sr = data
            return self._declip(samples), sr
        return self._declip(data)

    def _declip(self, samples: np.ndarray) -> np.ndarray:
        result = samples.copy()
        if result.ndim == 1:
            result = self._declip_channel(result)
        else:
            for ch in range(result.shape[1]):
                result[:, ch] = self._declip_channel(result[:, ch])
        return result

    def _declip_channel(self, channel: np.ndarray) -> np.ndarray:
        clipped = np.abs(channel) >= self.threshold
        if not np.any(clipped):
            return channel

        result = channel.copy()
        n = len(channel)

        # Find contiguous clipped regions
        diff = np.diff(clipped.astype(int))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1

        # Handle edge cases
        if clipped[0]:
            starts = np.concatenate(([0], starts))
        if clipped[-1]:
            ends = np.concatenate((ends, [n]))

        for s, e in zip(starts, ends):
            # Context region around the clipped segment
            ctx_start = max(0, s - self.margin)
            ctx_end = min(n, e + self.margin)

            # Indices of non-clipped samples in context region
            ctx_indices = np.arange(ctx_start, ctx_end)
            non_clipped_mask = ~clipped[ctx_start:ctx_end]

            if np.sum(non_clipped_mask) < 2:
                continue

            known_idx = ctx_indices[non_clipped_mask]
            known_vals = channel[known_idx]

            # Cubic spline interpolation
            try:
                cs = interpolate.CubicSpline(known_idx, known_vals, extrapolate=True)
                clipped_indices = np.arange(s, e)
                result[clipped_indices] = cs(clipped_indices)
            except Exception:
                # Fallback: linear interpolation
                result[s:e] = np.interp(np.arange(s, e), known_idx, known_vals)

        return result

    def get_params(self) -> dict:
        return {"threshold": self.threshold, "margin": self.margin}

    def _set_params(self, params: dict) -> None:
        self.threshold = params.get("threshold", 0.99)
        self.margin = params.get("margin", 5)
