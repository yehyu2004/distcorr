"""Audio distortion correction domain."""

from distcorr.audio.io import AudioFormatHandler
from distcorr.core.registry import register_format

register_format(AudioFormatHandler())

import distcorr.audio.models  # noqa: F401, E402
import distcorr.audio.detectors  # noqa: F401, E402
