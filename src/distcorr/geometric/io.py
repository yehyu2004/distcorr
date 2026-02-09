"""Geometric format I/O — reuses image I/O and adds PDF support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from distcorr.core.base import FormatHandler
from distcorr.image.io import ImageFormatHandler


_IMAGE_HANDLER = ImageFormatHandler()
_PDF_EXTENSIONS = {".pdf"}


class GeometricFormatHandler(FormatHandler):
    """Read / write images and PDFs for geometric correction."""

    domain = "geometric"

    def supported_extensions(self) -> list[str]:
        return sorted(set(_IMAGE_HANDLER.supported_extensions()) | _PDF_EXTENSIONS)

    def read(self, path: str | Path, **kwargs) -> np.ndarray:
        """Read an image or PDF page and return a BGR numpy array.

        Parameters
        ----------
        path : path
            Input file.
        page : int
            For PDFs, which page to rasterise (0-indexed, default 0).
        dpi : int
            PDF rasterisation DPI (default 300).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix.lower() in _PDF_EXTENSIONS:
            return self._read_pdf(path, **kwargs)

        return _IMAGE_HANDLER.read(path, **kwargs)

    def write(self, data: Any, path: str | Path, **kwargs) -> None:
        """Write result to an image or PDF file.

        For PDF output the image is saved as a single-page PDF via Pillow.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.suffix.lower() in _PDF_EXTENSIONS:
            self._write_pdf(data, path, **kwargs)
            return

        _IMAGE_HANDLER.write(data, path, **kwargs)

    # ------------------------------------------------------------------
    # PDF helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_pdf(path: Path, **kwargs) -> np.ndarray:
        try:
            from pdf2image import convert_from_path
        except ImportError as exc:
            raise ImportError(
                "pdf2image is required for PDF support. "
                "Install it with: pip install pdf2image  "
                "(also requires Poppler: https://poppler.freedesktop.org/)"
            ) from exc

        page_num = kwargs.get("page", 0)
        dpi = kwargs.get("dpi", 300)

        images = convert_from_path(str(path), dpi=dpi, first_page=page_num + 1,
                                    last_page=page_num + 1)
        if not images:
            raise IOError(f"Could not read page {page_num} from PDF '{path}'")

        arr = np.array(images[0])
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _write_pdf(data: np.ndarray, path: Path, **kwargs) -> None:
        from PIL import Image

        rgb = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_img.save(str(path), "PDF", resolution=kwargs.get("dpi", 300))
