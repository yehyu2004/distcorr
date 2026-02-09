"""Global plugin registry for models, detectors, and format handlers."""

from __future__ import annotations

from typing import Type

from distcorr.core.base import CorrectionModel, FeatureDetector, FormatHandler


class Registry:
    """Central registry that maps names to plugin classes.

    Plugins register themselves via the ``register_model``,
    ``register_detector``, and ``register_format`` decorators (or by calling
    the corresponding ``add_*`` methods directly).
    """

    def __init__(self) -> None:
        self._models: dict[str, Type[CorrectionModel]] = {}
        self._detectors: dict[str, Type[FeatureDetector]] = {}
        self._formats: dict[str, FormatHandler] = {}  # domain -> handler instance

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def add_model(self, cls: Type[CorrectionModel]) -> Type[CorrectionModel]:
        key = cls.name
        if not key:
            raise ValueError(f"{cls.__name__} must define a non-empty 'name' attribute")
        self._models[key] = cls
        return cls

    def get_model(self, name: str) -> CorrectionModel:
        if name not in self._models:
            available = ", ".join(sorted(self._models)) or "(none)"
            raise KeyError(f"Unknown model '{name}'. Available: {available}")
        return self._models[name]()

    def get_model_class(self, name: str) -> Type[CorrectionModel]:
        if name not in self._models:
            available = ", ".join(sorted(self._models)) or "(none)"
            raise KeyError(f"Unknown model '{name}'. Available: {available}")
        return self._models[name]

    def list_models(self, domain: str | None = None) -> list[str]:
        return sorted(
            n for n, cls in self._models.items()
            if domain is None or cls.domain == domain
        )

    # ------------------------------------------------------------------
    # Detectors
    # ------------------------------------------------------------------

    def add_detector(self, cls: Type[FeatureDetector]) -> Type[FeatureDetector]:
        key = cls.name
        if not key:
            raise ValueError(f"{cls.__name__} must define a non-empty 'name' attribute")
        self._detectors[key] = cls
        return cls

    def get_detector(self, name: str) -> FeatureDetector:
        if name not in self._detectors:
            available = ", ".join(sorted(self._detectors)) or "(none)"
            raise KeyError(f"Unknown detector '{name}'. Available: {available}")
        return self._detectors[name]()

    def get_detector_class(self, name: str) -> Type[FeatureDetector]:
        if name not in self._detectors:
            available = ", ".join(sorted(self._detectors)) or "(none)"
            raise KeyError(f"Unknown detector '{name}'. Available: {available}")
        return self._detectors[name]

    def list_detectors(self, domain: str | None = None) -> list[str]:
        return sorted(
            n for n, cls in self._detectors.items()
            if domain is None or cls.domain == domain
        )

    # ------------------------------------------------------------------
    # Format handlers
    # ------------------------------------------------------------------

    def add_format(self, handler: FormatHandler) -> FormatHandler:
        domain = handler.domain
        if not domain:
            raise ValueError("FormatHandler must define a non-empty 'domain' attribute")
        self._formats[domain] = handler
        return handler

    def get_format(self, domain: str) -> FormatHandler:
        if domain not in self._formats:
            available = ", ".join(sorted(self._formats)) or "(none)"
            raise KeyError(f"No format handler for domain '{domain}'. Available: {available}")
        return self._formats[domain]

    def list_formats(self, domain: str | None = None) -> list[str]:
        result: list[str] = []
        for d, handler in sorted(self._formats.items()):
            if domain is None or d == domain:
                for ext in handler.supported_extensions():
                    label = f"{d}:{ext}"
                    result.append(label)
        return result

    # ------------------------------------------------------------------
    # Info helpers
    # ------------------------------------------------------------------

    def model_info(self, name: str) -> dict:
        cls = self.get_model_class(name)
        return {"name": cls.name, "domain": cls.domain, "description": cls.description}

    def detector_info(self, name: str) -> dict:
        cls = self.get_detector_class(name)
        return {"name": cls.name, "domain": cls.domain, "description": cls.description}


# Singleton registry
registry = Registry()


# ------------------------------------------------------------------
# Decorators
# ------------------------------------------------------------------

def register_model(cls: Type[CorrectionModel]) -> Type[CorrectionModel]:
    """Class decorator that registers a CorrectionModel subclass."""
    return registry.add_model(cls)


def register_detector(cls: Type[FeatureDetector]) -> Type[FeatureDetector]:
    """Class decorator that registers a FeatureDetector subclass."""
    return registry.add_detector(cls)


def register_format(handler: FormatHandler) -> FormatHandler:
    """Register a FormatHandler instance in the global registry."""
    return registry.add_format(handler)
