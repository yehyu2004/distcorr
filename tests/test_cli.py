"""Tests for the CLI interface."""

from __future__ import annotations

import numpy as np
import pytest
from click.testing import CliRunner

from distcorr.cli import main


@pytest.fixture
def runner():
    return CliRunner()


class TestCLIRoot:
    """Tests for root CLI commands."""

    def test_version(self, runner):
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_help(self, runner):
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "distcorr" in result.output


class TestCLIList:
    """Tests for list subcommands."""

    def test_list_models(self, runner):
        result = runner.invoke(main, ["list", "models"])
        assert result.exit_code == 0
        assert "brown-conrady" in result.output
        assert "fisheye" in result.output
        assert "declip" in result.output
        assert "perspective" in result.output

    def test_list_models_filter_domain(self, runner):
        result = runner.invoke(main, ["list", "models", "--domain", "image"])
        assert result.exit_code == 0
        assert "brown-conrady" in result.output
        assert "declip" not in result.output

    def test_list_detectors(self, runner):
        result = runner.invoke(main, ["list", "detectors"])
        assert result.exit_code == 0
        assert "checkerboard" in result.output
        assert "auto" in result.output
        assert "lines" in result.output

    def test_list_formats(self, runner):
        result = runner.invoke(main, ["list", "formats"])
        assert result.exit_code == 0
        assert ".png" in result.output
        assert ".wav" in result.output


class TestCLIInfo:
    """Tests for the info command."""

    def test_info_model(self, runner):
        result = runner.invoke(main, ["info", "brown-conrady"])
        assert result.exit_code == 0
        assert "brown-conrady" in result.output
        assert "image" in result.output

    def test_info_detector(self, runner):
        result = runner.invoke(main, ["info", "checkerboard"])
        assert result.exit_code == 0
        assert "checkerboard" in result.output

    def test_info_unknown(self, runner):
        result = runner.invoke(main, ["info", "nonexistent"])
        assert result.exit_code != 0


class TestCLIAudioCorrect:
    """Tests for audio correct CLI command."""

    def test_audio_correct_declip(self, runner, tmp_path):
        import soundfile as sf

        # Create clipped test audio
        sr = 44100
        t = np.linspace(0, 0.5, sr // 2, endpoint=False)
        samples = np.clip(1.5 * np.sin(2 * np.pi * 440 * t), -1.0, 1.0)
        input_path = tmp_path / "clipped.wav"
        output_path = tmp_path / "fixed.wav"
        sf.write(str(input_path), samples, sr)

        result = runner.invoke(main, [
            "audio", "correct", str(input_path),
            "-o", str(output_path),
            "--model", "declip",
        ])
        assert result.exit_code == 0
        assert output_path.exists()


class TestCLIGeometricCorrect:
    """Tests for geometric correct CLI command."""

    def test_geometric_correct_perspective(self, runner, tmp_path):
        import cv2

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "output.png"
        cv2.imwrite(str(input_path), img)

        result = runner.invoke(main, [
            "geometric", "correct", str(input_path),
            "-o", str(output_path),
            "--model", "perspective",
            "--points", "10,10 630,10 630,470 10,470",
        ])
        assert result.exit_code == 0
        assert output_path.exists()
