"""Shared test fixtures."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def sample_image():
    """Create a simple 480×640 BGR test image with a grid pattern."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw grid lines
    for y in range(0, 480, 40):
        img[y:y + 1, :] = (200, 200, 200)
    for x in range(0, 640, 40):
        img[:, x:x + 1] = (200, 200, 200)
    return img


@pytest.fixture
def sample_audio_clean():
    """Create a clean 1-second sine wave at 440 Hz, 44100 Hz sample rate."""
    sr = 44100
    t = np.linspace(0, 1, sr, endpoint=False)
    samples = 0.5 * np.sin(2 * np.pi * 440 * t)
    return samples, sr


@pytest.fixture
def sample_audio_clipped():
    """Create a clipped 1-second sine wave."""
    sr = 44100
    t = np.linspace(0, 1, sr, endpoint=False)
    samples = 1.5 * np.sin(2 * np.pi * 440 * t)
    samples = np.clip(samples, -1.0, 1.0)
    return samples, sr


@pytest.fixture
def sample_audio_noisy():
    """Create a sine wave with additive noise."""
    sr = 44100
    t = np.linspace(0, 1, sr, endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 440 * t)
    noise = 0.05 * np.random.default_rng(42).standard_normal(sr)
    # Prepend 0.5s of pure noise for noise estimation
    noise_only = 0.05 * np.random.default_rng(123).standard_normal(sr // 2)
    samples = np.concatenate([noise_only, signal + noise])
    return samples, sr


@pytest.fixture
def tmp_image_path(tmp_path, sample_image):
    """Save a sample image to a temp file and return its path."""
    import cv2
    path = tmp_path / "test_image.png"
    cv2.imwrite(str(path), sample_image)
    return path


@pytest.fixture
def tmp_audio_path(tmp_path, sample_audio_clipped):
    """Save clipped audio to a temp WAV file and return its path."""
    import soundfile as sf
    samples, sr = sample_audio_clipped
    path = tmp_path / "test_audio.wav"
    sf.write(str(path), samples, sr)
    return path
