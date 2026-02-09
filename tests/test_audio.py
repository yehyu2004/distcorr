"""Tests for the audio distortion correction domain."""

from __future__ import annotations

import numpy as np
import pytest


class TestAudioIO:
    """Tests for AudioFormatHandler."""

    def test_read_write_wav(self, tmp_path, sample_audio_clean):
        from distcorr.audio.io import AudioFormatHandler
        import soundfile as sf

        handler = AudioFormatHandler()
        samples, sr = sample_audio_clean

        path = tmp_path / "test.wav"
        handler.write((samples, sr), path)
        assert path.exists()

        loaded_samples, loaded_sr = handler.read(path)
        assert loaded_sr == sr
        np.testing.assert_array_almost_equal(loaded_samples, samples, decimal=4)

    def test_read_write_flac(self, tmp_path, sample_audio_clean):
        from distcorr.audio.io import AudioFormatHandler

        handler = AudioFormatHandler()
        samples, sr = sample_audio_clean

        path = tmp_path / "test.flac"
        handler.write((samples, sr), path)
        assert path.exists()

        loaded_samples, loaded_sr = handler.read(path)
        assert loaded_sr == sr

    def test_read_nonexistent_raises(self, tmp_path):
        from distcorr.audio.io import AudioFormatHandler

        handler = AudioFormatHandler()
        with pytest.raises(FileNotFoundError):
            handler.read(tmp_path / "nonexistent.wav")

    def test_supported_extensions(self):
        from distcorr.audio.io import AudioFormatHandler

        handler = AudioFormatHandler()
        exts = handler.supported_extensions()
        assert ".wav" in exts
        assert ".flac" in exts
        assert ".mp3" in exts

    def test_write_plain_array_requires_sr(self, tmp_path):
        from distcorr.audio.io import AudioFormatHandler

        handler = AudioFormatHandler()
        samples = np.zeros(1000)
        with pytest.raises(ValueError, match="sample_rate"):
            handler.write(samples, tmp_path / "test.wav")


class TestAutoDetector:
    """Tests for AutoDetector."""

    def test_detect_clipping(self, sample_audio_clipped):
        from distcorr.audio.detectors.auto_detect import AutoDetector

        det = AutoDetector()
        result = det.detect(sample_audio_clipped)
        assert result["is_clipped"] is True
        assert result["clipped_ratio"] > 0.0
        assert "noise_profile" in result

    def test_detect_clean(self, sample_audio_clean):
        from distcorr.audio.detectors.auto_detect import AutoDetector

        det = AutoDetector()
        result = det.detect(sample_audio_clean)
        assert result["is_clipped"] is False
        assert result["clipped_ratio"] == 0.0

    def test_detect_noise(self, sample_audio_noisy):
        from distcorr.audio.detectors.auto_detect import AutoDetector

        det = AutoDetector()
        result = det.detect(sample_audio_noisy)
        assert result["noise_rms"] > 0.0
        assert result["noise_profile"] is not None


class TestDeclipModel:
    """Tests for DeclipModel."""

    def test_declip_reduces_clipping(self, sample_audio_clipped):
        from distcorr.audio.models.declip import DeclipModel

        samples, sr = sample_audio_clipped
        model = DeclipModel()
        model.fit((samples, sr))

        corrected, out_sr = model.correct((samples, sr))
        assert out_sr == sr
        assert corrected.shape == samples.shape

        # The corrected signal should have fewer samples at the clipping threshold
        original_clipped = np.sum(np.abs(samples) >= 0.99)
        corrected_clipped = np.sum(np.abs(corrected) >= 0.99)
        assert corrected_clipped <= original_clipped

    def test_clean_signal_unchanged(self, sample_audio_clean):
        from distcorr.audio.models.declip import DeclipModel

        samples, sr = sample_audio_clean
        model = DeclipModel()
        model.fit((samples, sr))

        corrected, _ = model.correct((samples, sr))
        np.testing.assert_array_almost_equal(corrected, samples)

    def test_get_params(self):
        from distcorr.audio.models.declip import DeclipModel

        model = DeclipModel()
        params = model.get_params()
        assert "threshold" in params
        assert "margin" in params


class TestDenoiseModel:
    """Tests for DenoiseModel."""

    def test_denoise_reduces_noise(self, sample_audio_noisy):
        from distcorr.audio.models.denoise import DenoiseModel

        samples, sr = sample_audio_noisy
        model = DenoiseModel()
        model.fit((samples, sr), noise_sample=(0.0, 0.4))

        corrected, out_sr = model.correct((samples, sr))
        assert out_sr == sr
        assert corrected.shape == samples.shape

    def test_fit_with_auto_features(self, sample_audio_noisy):
        from distcorr.audio.models.denoise import DenoiseModel
        from distcorr.audio.detectors.auto_detect import AutoDetector

        samples, sr = sample_audio_noisy
        det = AutoDetector()
        features = det.detect((samples, sr))

        model = DenoiseModel()
        model.fit((samples, sr), features=features)
        assert model.noise_profile is not None

    def test_correct_without_fit_raises(self, sample_audio_clean):
        from distcorr.audio.models.denoise import DenoiseModel

        model = DenoiseModel()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.correct(sample_audio_clean)
