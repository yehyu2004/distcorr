"""Image format I/O using OpenCV with Pillow fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from distcorr.core.base import FormatHandler


# Extensions natively supported by OpenCV
_OPENCV_EXTENSIONS = {
    ".bmp", ".dib", ".jpeg", ".jpg", ".jpe", ".jp2",
    ".png", ".webp", ".pbm", ".pgm", ".ppm", ".pxm", ".pnm",
    ".pfm", ".sr", ".ras", ".tiff", ".tif", ".exr", ".hdr", ".pic",
}

# Additional extensions supported via Pillow
_PILLOW_EXTRA_EXTENSIONS = {
    ".gif", ".ico", ".icns", ".im", ".msp", ".pcx",
    ".sgi", ".spider", ".tga", ".xbm", ".cur", ".dcx",
    ".fits", ".fit", ".fts", ".flc", ".fli", ".fpx",
    ".ftex", ".gbr", ".gd", ".heic", ".heif",
    ".imt", ".iptc", ".naa", ".mcidas",
    ".mic", ".mpo", ".pcd", ".pixar", ".psd",
    ".qoi", ".sun", ".wal", ".wmf", ".emf", ".xpm",
}


class ImageFormatHandler(FormatHandler):
    """Read / write images via OpenCV + Pillow."""

    domain = "image"

    def supported_extensions(self) -> list[str]:
        return sorted(_OPENCV_EXTENSIONS | _PILLOW_EXTRA_EXTENSIONS)

    def read(self, path: str | Path, **kwargs) -> np.ndarray:
        """Read an image file and return a BGR numpy array (OpenCV convention).

        Falls back to Pillow for formats OpenCV cannot handle.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        ext = path.suffix.lower()

        # Try OpenCV first
        if ext in _OPENCV_EXTENSIONS:
            flags = kwargs.get("flags", cv2.IMREAD_COLOR)
            img = cv2.imread(str(path), flags)
            if img is not None:
                return img

        # Pillow fallback
        try:
            pil_img = Image.open(path)
            pil_img = pil_img.convert("RGB")
            arr = np.array(pil_img)
            # Convert RGB → BGR for consistency with OpenCV convention
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise IOError(f"Cannot read image '{path}': {exc}") from exc

    def write(self, data: np.ndarray, path: str | Path, **kwargs) -> None:
        """Write a BGR numpy array to an image file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower()

        if ext in _OPENCV_EXTENSIONS:
            params = kwargs.get("params", None)
            ok = cv2.imwrite(str(path), data, params)
            if ok:
                return

        # Pillow fallback
        try:
            rgb = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            pil_img.save(str(path), **kwargs)
        except Exception as exc:
            raise IOError(f"Cannot write image '{path}': {exc}") from exc
