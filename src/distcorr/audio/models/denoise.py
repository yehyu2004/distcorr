"""Spectral-gating audio denoise model."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sp_signal

from distcorr.core.base import CorrectionModel
from distcorr.core.registry import register_model


@register_model
class DenoiseModel(CorrectionModel):
    """Remove background noise via spectral gating.

    Estimates the noise profile from a user-specified silent region (or the
    auto-detected noise floor) and subtracts it from the full signal in the
    frequency domain.
    """

    name = "denoise"
    domain = "audio"
    description = (
        "Spectral-gating denoiser. Estimates noise profile from a silent "
        "region and subtracts it in the frequency domain."
    )

    def __init__(self) -> None:
        self.noise_profile: np.ndarray | None = None
        self.n_fft: int = 2048
        self.hop_length: int = 512
        self.noise_reduction: float = 1.0
        self.sample_rate: int | None = None

    def fit(self, data: Any, features: Any | None = None, **params) -> DenoiseModel:
        """Estimate the noise profile.

        Parameters
        ----------
        data : tuple[np.ndarray, int] | np.ndarray
            Audio data.
        features : dict, optional
            From AutoDetector; may contain ``noise_profile`` and ``sample_rate``.
        noise_sample : tuple[float, float], optional
            ``(start_sec, end_sec)`` of a region containing only noise.
        n_fft : int
            FFT window size (default 2048).
        hop_length : int
            STFT hop (default 512).
        noise_reduction : float
            Strength multiplier for spectral subtraction (default 1.0).
        """
        self.n_fft = params.get("n_fft", self.n_fft)
        self.hop_length = params.get("hop_length", self.hop_length)
        self.noise_reduction = params.get("noise_reduction", self.noise_reduction)

        if isinstance(data, tuple):
            samples, sr = data
        else:
            samples = data
            sr = params.get("sample_rate", 44100)
        self.sample_rate = sr

        # If features already contain a noise profile, use it
        if features is not None and isinstance(features, dict):
            if "noise_profile" in features:
                self.noise_profile = features["noise_profile"]
                return self

        # Extract noise segment
        noise_sample = params.get("noise_sample")
        if samples.ndim > 1:
            mono = samples.mean(axis=1)
        else:
            mono = samples

        if noise_sample is not None:
            start_idx = int(noise_sample[0] * sr)
            end_idx = int(noise_sample[1] * sr)
            noise_segment = mono[start_idx:end_idx]
        else:
            # Default: use first 0.5 seconds as noise estimate
            noise_segment = mono[: max(int(0.5 * sr), self.n_fft * 2)]

        # Compute noise magnitude spectrum
        _, _, Zxx = sp_signal.stft(noise_segment, fs=sr,
                                    nperseg=self.n_fft, noverlap=self.n_fft - self.hop_length)
        self.noise_profile = np.mean(np.abs(Zxx), axis=1)
        return self

    def correct(self, data: Any, **params) -> Any:
        """Apply spectral gating to remove noise.

        Parameters
        ----------
        data : tuple[np.ndarray, int] | np.ndarray

        Returns
        -------
        Denoised audio in the same format as input.
        """
        if self.noise_profile is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if isinstance(data, tuple):
            samples, sr = data
            return self._denoise(samples, sr), sr
        sr = params.get("sample_rate", self.sample_rate or 44100)
        return self._denoise(data, sr)

    def _denoise(self, samples: np.ndarray, sr: int) -> np.ndarray:
        if samples.ndim == 1:
            return self._denoise_channel(samples, sr)
        result = samples.copy()
        for ch in range(samples.shape[1]):
            result[:, ch] = self._denoise_channel(samples[:, ch], sr)
        return result

    def _denoise_channel(self, channel: np.ndarray, sr: int) -> np.ndarray:
        f, t, Zxx = sp_signal.stft(channel, fs=sr,
                                    nperseg=self.n_fft,
                                    noverlap=self.n_fft - self.hop_length)
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)

        # Spectral subtraction
        noise = self.noise_profile[:magnitude.shape[0], np.newaxis] * self.noise_reduction
        clean_magnitude = np.maximum(magnitude - noise, 0.0)

        # Reconstruct
        clean_stft = clean_magnitude * np.exp(1j * phase)
        _, recovered = sp_signal.istft(clean_stft, fs=sr,
                                        nperseg=self.n_fft,
                                        noverlap=self.n_fft - self.hop_length)

        # Match original length
        if len(recovered) > len(channel):
            recovered = recovered[:len(channel)]
        elif len(recovered) < len(channel):
            recovered = np.pad(recovered, (0, len(channel) - len(recovered)))

        return recovered

    def get_params(self) -> dict:
        return {
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "noise_reduction": self.noise_reduction,
            "sample_rate": self.sample_rate,
            "noise_profile": self.noise_profile,
        }

    def _set_params(self, params: dict) -> None:
        self.n_fft = params.get("n_fft", 2048)
        self.hop_length = params.get("hop_length", 512)
        self.noise_reduction = params.get("noise_reduction", 1.0)
        self.sample_rate = params.get("sample_rate")
        np_profile = params.get("noise_profile")
        self.noise_profile = np.array(np_profile) if np_profile is not None else None
