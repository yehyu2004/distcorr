"""Abstract base classes for correction models, feature detectors, and format handlers."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class CorrectionModel(ABC):
    """Base class for all distortion correction models.

    Subclasses must set ``name`` and ``domain`` class attributes and implement
    the ``fit``, ``correct``, and ``get_params`` methods.
    """

    name: str = ""
    domain: str = ""  # "image" | "audio" | "geometric"
    description: str = ""

    @abstractmethod
    def fit(self, data: Any, features: Any | None = None, **params) -> CorrectionModel:
        """Calibrate / train the model from data and optional detected features.

        Returns self for chaining.
        """

    @abstractmethod
    def correct(self, data: Any, **params) -> Any:
        """Apply the learned correction to *data* and return the result."""

    @abstractmethod
    def get_params(self) -> dict:
        """Return the current model parameters as a JSON-serialisable dict."""

    def save_params(self, path: str | Path) -> None:
        """Persist model parameters to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"model": self.name, "domain": self.domain,
                        "params": self.get_params()}, f, indent=2, default=_json_default)

    def load_params(self, path: str | Path) -> CorrectionModel:
        """Load model parameters from a JSON file.  Returns self."""
        with open(path) as f:
            payload = json.load(f)
        self._set_params(payload.get("params", {}))
        return self

    def _set_params(self, params: dict) -> None:
        """Override in subclasses to restore state from *params*."""


class FeatureDetector(ABC):
    """Base class for feature / calibration-target detectors."""

    name: str = ""
    domain: str = ""
    description: str = ""

    @abstractmethod
    def detect(self, data: Any, **params) -> Any:
        """Detect features in *data* and return them in a model-consumable format."""


class FormatHandler(ABC):
    """Base class for file-format I/O handlers."""

    domain: str = ""

    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """Return a list of supported lowercase file extensions (e.g. ``['.png', '.jpg']``)."""

    @abstractmethod
    def read(self, path: str | Path, **kwargs) -> Any:
        """Read a file and return its data."""

    @abstractmethod
    def write(self, data: Any, path: str | Path, **kwargs) -> None:
        """Write *data* to a file."""

    def can_handle(self, path: str | Path) -> bool:
        """Return True if this handler supports the given file path."""
        ext = Path(path).suffix.lower()
        return ext in self.supported_extensions()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _json_default(obj: Any) -> Any:
    """JSON serialiser fallback for numpy arrays and similar."""
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
    except ImportError:
        pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
