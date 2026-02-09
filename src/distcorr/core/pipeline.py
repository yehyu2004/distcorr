"""Processing pipeline: detect → fit → correct."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from distcorr.core.registry import registry


class Pipeline:
    """Orchestrates the detect → fit → correct workflow.

    Parameters
    ----------
    domain : str
        One of ``"image"``, ``"audio"``, ``"geometric"``.
    model : str
        Name of the registered correction model.
    detector : str, optional
        Name of the registered feature detector.  May be ``None`` if the model
        does not require detected features (e.g. audio models that auto-detect).
    """

    def __init__(self, domain: str, model: str, detector: str | None = None) -> None:
        self.domain = domain
        self.model_name = model
        self.detector_name = detector

    def run(
        self,
        input_path: str | Path,
        *,
        output: str | Path | None = None,
        calibration_images: list[str | Path] | None = None,
        params_file: str | Path | None = None,
        **kwargs,
    ) -> Any:
        """Execute the full pipeline.

        Parameters
        ----------
        input_path : path
            File to correct.
        output : path, optional
            Where to write the corrected result.
        calibration_images : list of paths, optional
            Additional calibration images (image domain).
        params_file : path, optional
            Load pre-computed model parameters instead of fitting.
        **kwargs
            Forwarded to detector / model as appropriate.

        Returns
        -------
        The corrected data.
        """
        fmt = registry.get_format(self.domain)
        model = registry.get_model(self.model_name)

        # --- Load input ---
        data = fmt.read(input_path)

        # --- Load or compute model parameters ---
        if params_file is not None:
            model.load_params(params_file)
        else:
            fit_data = data
            features = None

            # If calibration images are supplied, read them and detect features
            if calibration_images:
                fit_data = [fmt.read(p) for p in calibration_images]

            if self.detector_name is not None:
                detector = registry.get_detector(self.detector_name)
                if isinstance(fit_data, list):
                    features = [detector.detect(d, **kwargs) for d in fit_data]
                else:
                    features = detector.detect(fit_data, **kwargs)

            model.fit(fit_data, features=features, **kwargs)

        # --- Correct ---
        result = model.correct(data, **kwargs)

        # --- Write output ---
        if output is not None:
            fmt.write(result, output)

        return result
