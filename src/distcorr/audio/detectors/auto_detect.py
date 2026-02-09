"""Automatic audio distortion detector (clipping + noise floor)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sp_signal

from distcorr.core.base import FeatureDetector
from distcorr.core.registry import register_detector


@register_detector
class AutoDetector(FeatureDetector):
    """Automatically detect clipping and estimate noise floor in audio.

    Returns a feature dict consumable by both ``DeclipModel`` and
    ``DenoiseModel``.
    """

    name = "auto"
    domain = "audio"
    description = (
        "Auto-detect clipping (consecutive max-amplitude samples) and "
        "estimate the noise floor (RMS of quietest segments)."
    )

    def detect(self, data: Any, **params) -> dict[str, Any]:
        """Analyse audio for clipping and noise.

        Parameters
        ----------
        data : tuple[np.ndarray, int] | np.ndarray
            Audio samples.
        clip_threshold : float
            Amplitude above which a sample is clipped (default 0.99).
        n_fft : int
            FFT size for noise estimation (default 2048).
        hop_length : int
            Hop size (default 512).

        Returns
        -------
        dict with keys:
            - ``clip_threshold``: float
            - ``clipped_ratio``: fraction of samples that are clipped
            - ``is_clipped``: bool (True if clipped_ratio > 0.001)
            - ``noise_profile``: 1-D noise magnitude spectrum
            - ``noise_rms``: float
            - ``sample_rate``: int | None
        """
        clip_threshold = params.get("clip_threshold", 0.99)
        n_fft = params.get("n_fft", 2048)
        hop_length = params.get("hop_length", 512)

        sr: int | None = None
        if isinstance(data, tuple):
            samples, sr = data
        else:
            samples = data

        if samples.ndim > 1:
            mono = samples.mean(axis=1)
        else:
            mono = samples

        # --- Clipping detection ---
        clipped = np.abs(mono) >= clip_threshold
        clipped_ratio = float(np.mean(clipped))

        # --- Noise floor estimation ---
        # Split into short frames and find the quietest ones
        frame_len = n_fft
        n_frames = len(mono) // frame_len
        if n_frames < 1:
            noise_segment = mono
        else:
            frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
            rms_per_frame = np.sqrt(np.mean(frames ** 2, axis=1))
            # Use the quietest 10 % of frames as noise estimate
            k = max(1, n_frames // 10)
            quietest_idx = np.argsort(rms_per_frame)[:k]
            noise_segment = frames[quietest_idx].flatten()

        noise_rms = float(np.sqrt(np.mean(noise_segment ** 2)))

        # Compute noise magnitude spectrum
        _, _, Zxx = sp_signal.stft(noise_segment, fs=(sr or 44100),
                                    nperseg=n_fft,
                                    noverlap=n_fft - hop_length)
        noise_profile = np.mean(np.abs(Zxx), axis=1)

        return {
            "clip_threshold": clip_threshold,
            "clipped_ratio": clipped_ratio,
            "is_clipped": clipped_ratio > 0.001,
            "noise_profile": noise_profile,
            "noise_rms": noise_rms,
            "sample_rate": sr,
        }
