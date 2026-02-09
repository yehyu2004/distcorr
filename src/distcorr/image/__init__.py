"""Image distortion correction domain."""

# Register format handler
from distcorr.image.io import ImageFormatHandler
from distcorr.core.registry import register_format

register_format(ImageFormatHandler())

# Register models and detectors (side-effect imports)
import distcorr.image.models  # noqa: F401
import distcorr.image.detectors  # noqa: F401
