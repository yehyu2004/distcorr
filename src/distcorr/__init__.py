"""distcorr — Universal distortion correction toolkit."""

__version__ = "0.1.0"

from distcorr.core.registry import registry
from distcorr.core.pipeline import Pipeline


def correct(input_path: str, *, model: str, detector: str | None = None,
            output: str | None = None, **kwargs):
    """High-level convenience function to correct distortion in a file.

    Parameters
    ----------
    input_path : str
        Path to the input file.
    model : str
        Name of the correction model to use.
    detector : str, optional
        Name of the feature detector. If None, model-specific defaults apply.
    output : str, optional
        Path to save the corrected output. If None, returns the result in memory.
    **kwargs
        Additional parameters forwarded to the pipeline.

    Returns
    -------
    The corrected data (numpy array for images, tuple of (array, sample_rate) for audio).
    """
    model_instance = registry.get_model(model)
    domain = model_instance.domain
    pipeline = Pipeline(domain=domain, model=model, detector=detector)
    return pipeline.run(input_path, output=output, **kwargs)


def list_models(domain: str | None = None) -> list[str]:
    """List available correction models, optionally filtered by domain."""
    return registry.list_models(domain)


def list_detectors(domain: str | None = None) -> list[str]:
    """List available feature detectors, optionally filtered by domain."""
    return registry.list_detectors(domain)


def list_formats(domain: str | None = None) -> list[str]:
    """List supported file formats, optionally filtered by domain."""
    return registry.list_formats(domain)


# Import subpackages to trigger plugin registration
import distcorr.image  # noqa: E402, F401
import distcorr.audio  # noqa: E402, F401
import distcorr.geometric  # noqa: E402, F401
