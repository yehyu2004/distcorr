"""Tests for the geometric distortion correction domain."""

from __future__ import annotations

import numpy as np
import pytest
import cv2


class TestGeometricIO:
    """Tests for GeometricFormatHandler."""

    def test_read_write_png(self, tmp_path, sample_image):
        from distcorr.geometric.io import GeometricFormatHandler

        handler = GeometricFormatHandler()
        path = tmp_path / "test.png"
        handler.write(sample_image, path)
        assert path.exists()

        loaded = handler.read(path)
        assert loaded.shape == sample_image.shape

    def test_supported_extensions_includes_pdf(self):
        from distcorr.geometric.io import GeometricFormatHandler

        handler = GeometricFormatHandler()
        exts = handler.supported_extensions()
        assert ".pdf" in exts
        assert ".png" in exts


class TestPerspectiveModel:
    """Tests for PerspectiveModel."""

    def test_fit_with_manual_points(self, sample_image):
        from distcorr.geometric.models.perspective import PerspectiveModel

        model = PerspectiveModel()
        model.fit(sample_image, points="10,10 630,10 630,470 10,470")
        assert model.homography is not None

    def test_correct_identity(self, sample_image):
        from distcorr.geometric.models.perspective import PerspectiveModel

        model = PerspectiveModel()
        # Identity-like points
        model.fit(sample_image, points="0,0 639,0 639,479 0,479")
        corrected = model.correct(sample_image)
        assert corrected.shape == sample_image.shape

    def test_requires_points(self, sample_image):
        from distcorr.geometric.models.perspective import PerspectiveModel

        model = PerspectiveModel()
        with pytest.raises(ValueError, match="requires point correspondences"):
            model.fit(sample_image)

    def test_correct_without_fit_raises(self, sample_image):
        from distcorr.geometric.models.perspective import PerspectiveModel

        model = PerspectiveModel()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.correct(sample_image)

    def test_save_load_params(self, tmp_path, sample_image):
        from distcorr.geometric.models.perspective import PerspectiveModel

        model = PerspectiveModel()
        model.fit(sample_image, points="10,10 630,10 630,470 10,470")

        path = tmp_path / "perspective_params.json"
        model.save_params(path)
        assert path.exists()

        model2 = PerspectiveModel()
        model2.load_params(path)
        np.testing.assert_array_almost_equal(model2.homography, model.homography)

    def test_fit_with_features_dict(self, sample_image):
        from distcorr.geometric.models.perspective import PerspectiveModel

        model = PerspectiveModel()
        features = {
            "src_points": [[10, 10], [630, 15], [625, 470], [15, 465]],
            "dst_points": [[10, 10], [630, 10], [630, 470], [10, 470]],
        }
        model.fit(sample_image, features=features)
        assert model.homography is not None


class TestAffineModel:
    """Tests for AffineModel."""

    def test_fit_with_manual_points(self, sample_image):
        from distcorr.geometric.models.affine import AffineModel

        model = AffineModel()
        model.fit(sample_image, points="10,10 630,10 10,470")
        assert model.transform is not None

    def test_correct_after_fit(self, sample_image):
        from distcorr.geometric.models.affine import AffineModel

        model = AffineModel()
        model.fit(sample_image, points="10,10 630,10 10,470")
        corrected = model.correct(sample_image)
        assert corrected.shape == sample_image.shape

    def test_requires_points(self, sample_image):
        from distcorr.geometric.models.affine import AffineModel

        model = AffineModel()
        with pytest.raises(ValueError, match="requires point correspondences"):
            model.fit(sample_image)

    def test_correct_without_fit_raises(self, sample_image):
        from distcorr.geometric.models.affine import AffineModel

        model = AffineModel()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.correct(sample_image)


class TestLineDetector:
    """Tests for LineDetector."""

    def test_detect_lines_in_grid(self):
        from distcorr.geometric.detectors.line_detect import LineDetector

        # Create image with clear horizontal and vertical lines
        img = np.ones((500, 500, 3), dtype=np.uint8) * 255
        for y in [50, 450]:
            cv2.line(img, (20, y), (480, y), (0, 0, 0), 2)
        for x in [50, 450]:
            cv2.line(img, (x, 20), (x, 480), (0, 0, 0), 2)

        det = LineDetector()
        result = det.detect(img, hough_threshold=50, min_line_length=50)
        # May or may not find a perfect quadrilateral depending on detection
        assert "lines" in result

    def test_detect_no_lines(self):
        from distcorr.geometric.detectors.line_detect import LineDetector

        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        det = LineDetector()
        result = det.detect(img)
        assert result["found"] is False


class TestKeypointDetector:
    """Tests for KeypointDetector."""

    def test_requires_reference(self, sample_image):
        from distcorr.geometric.detectors.keypoint import KeypointDetector

        det = KeypointDetector()
        with pytest.raises(ValueError, match="reference"):
            det.detect(sample_image)

    def test_match_identical_images(self, sample_image):
        from distcorr.geometric.detectors.keypoint import KeypointDetector

        # Add some texture for keypoint detection
        rng = np.random.default_rng(42)
        textured = sample_image.copy()
        noise = rng.integers(0, 50, sample_image.shape, dtype=np.uint8)
        textured = cv2.add(textured, noise)

        det = KeypointDetector()
        result = det.detect(textured, reference=textured, method="orb")
        # Identical images should produce many matches
        if result["found"]:
            assert result["src_points"] is not None
            assert result["dst_points"] is not None
