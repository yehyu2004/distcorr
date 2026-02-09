"""Geometric distortion correction domain."""

from distcorr.geometric.io import GeometricFormatHandler
from distcorr.core.registry import register_format

register_format(GeometricFormatHandler())

import distcorr.geometric.models  # noqa: F401, E402
import distcorr.geometric.detectors  # noqa: F401, E402
