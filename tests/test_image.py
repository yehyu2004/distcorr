"""Tests for the image distortion correction domain."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest


class TestImageIO:
    """Tests for ImageFormatHandler."""

    def test_read_write_png(self, tmp_path, sample_image):
        from distcorr.image.io import ImageFormatHandler

        handler = ImageFormatHandler()
        path = tmp_path / "test.png"
        handler.write(sample_image, path)
        assert path.exists()

        loaded = handler.read(path)
        assert loaded.shape == sample_image.shape
        np.testing.assert_array_equal(loaded, sample_image)

    def test_read_write_jpeg(self, tmp_path, sample_image):
        from distcorr.image.io import ImageFormatHandler

        handler = ImageFormatHandler()
        path = tmp_path / "test.jpg"
        handler.write(sample_image, path)
        assert path.exists()

        loaded = handler.read(path)
        assert loaded.shape == sample_image.shape

    def test_read_nonexistent_raises(self, tmp_path):
        from distcorr.image.io import ImageFormatHandler

        handler = ImageFormatHandler()
        with pytest.raises(FileNotFoundError):
            handler.read(tmp_path / "nonexistent.png")

    def test_supported_extensions(self):
        from distcorr.image.io import ImageFormatHandler

        handler = ImageFormatHandler()
        exts = handler.supported_extensions()
        assert ".png" in exts
        assert ".jpg" in exts
        assert ".tiff" in exts

    def test_can_handle(self):
        from distcorr.image.io import ImageFormatHandler

        handler = ImageFormatHandler()
        assert handler.can_handle("photo.png")
        assert handler.can_handle("photo.jpg")
        assert not handler.can_handle("audio.wav")


class TestCheckerboardDetector:
    """Tests for CheckerboardDetector."""

    def test_detect_no_pattern(self, sample_image):
        from distcorr.image.detectors.checkerboard import CheckerboardDetector

        det = CheckerboardDetector()
        result = det.detect(sample_image, pattern_size=(9, 6))
        assert result["found"] is False
        assert result["image_points"] is None

    def test_detect_synthetic_checkerboard(self):
        from distcorr.image.detectors.checkerboard import CheckerboardDetector

        # Create a synthetic checkerboard image
        pattern = (7, 5)
        square_size = 40
        board_w = (pattern[0] + 1) * square_size
        board_h = (pattern[1] + 1) * square_size
        img = np.ones((board_h + 100, board_w + 100, 3), dtype=np.uint8) * 255

        for row in range(pattern[1] + 1):
            for col in range(pattern[0] + 1):
                if (row + col) % 2 == 0:
                    x = 50 + col * square_size
                    y = 50 + row * square_size
                    cv2.rectangle(img, (x, y), (x + square_size, y + square_size), (0, 0, 0), -1)

        det = CheckerboardDetector()
        result = det.detect(img, pattern_size=pattern)
        assert result["found"] is True
        assert result["image_points"] is not None
        assert result["object_points"] is not None
        assert result["image_points"].shape[0] == pattern[0] * pattern[1]


class TestBrownConradyModel:
    """Tests for BrownConradyModel."""

    def test_requires_features(self, sample_image):
        from distcorr.image.models.brown_conrady import BrownConradyModel

        model = BrownConradyModel()
        with pytest.raises(ValueError, match="requires detected features"):
            model.fit(sample_image)

    def test_correct_without_fit_raises(self, sample_image):
        from distcorr.image.models.brown_conrady import BrownConradyModel

        model = BrownConradyModel()
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.correct(sample_image)

    def test_save_load_params(self, tmp_path):
        from distcorr.image.models.brown_conrady import BrownConradyModel

        model = BrownConradyModel()
        model.camera_matrix = np.eye(3, dtype=np.float64)
        model.dist_coeffs = np.zeros((1, 5), dtype=np.float64)
        model.image_size = (640, 480)
        model.new_camera_matrix = np.eye(3, dtype=np.float64)
        model.roi = (0, 0, 640, 480)
        model.reprojection_error = 0.5

        path = tmp_path / "params.json"
        model.save_params(path)
        assert path.exists()

        model2 = BrownConradyModel()
        model2.load_params(path)
        np.testing.assert_array_almost_equal(model2.camera_matrix, model.camera_matrix)
        assert model2.image_size == model.image_size


class TestFisheyeModel:
    """Tests for FisheyeModel."""

    def test_requires_features(self, sample_image):
        from distcorr.image.models.fisheye import FisheyeModel

        model = FisheyeModel()
        with pytest.raises(ValueError, match="requires detected features"):
            model.fit(sample_image)

    def test_correct_without_fit_raises(self, sample_image):
        from distcorr.image.models.fisheye import FisheyeModel

        model = FisheyeModel()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.correct(sample_image)
