"""Audio format I/O using soundfile with pydub/ffmpeg fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from distcorr.core.base import FormatHandler


# Extensions natively supported by soundfile (libsndfile)
_SOUNDFILE_EXTENSIONS = {
    ".wav", ".flac", ".ogg", ".aiff", ".aif", ".au", ".snd",
    ".raw", ".paf", ".svx", ".nist", ".voc", ".ircam", ".w64",
    ".mat4", ".mat5", ".pvf", ".htk", ".sds", ".avr", ".wavex",
    ".sd2", ".caf", ".wve", ".mpc2k", ".rf64",
}

# Extensions handled via pydub (requires ffmpeg)
_PYDUB_EXTENSIONS = {
    ".mp3", ".aac", ".m4a", ".wma", ".amr", ".opus",
    ".ac3", ".mp2", ".mka",
}


class AudioFormatHandler(FormatHandler):
    """Read / write audio files via soundfile + pydub."""

    domain = "audio"

    def supported_extensions(self) -> list[str]:
        return sorted(_SOUNDFILE_EXTENSIONS | _PYDUB_EXTENSIONS)

    def read(self, path: str | Path, **kwargs) -> tuple[np.ndarray, int]:
        """Read an audio file.

        Returns
        -------
        tuple[np.ndarray, int]
            ``(samples, sample_rate)`` where *samples* is a float64 array
            with shape ``(num_samples,)`` for mono or ``(num_samples, channels)``
            for multi-channel audio, values in [-1, 1].
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        ext = path.suffix.lower()

        # Try soundfile first
        if ext in _SOUNDFILE_EXTENSIONS:
            import soundfile as sf
            data, sr = sf.read(str(path), dtype="float64")
            return data, sr

        # pydub fallback
        if ext in _PYDUB_EXTENSIONS:
            return self._read_pydub(path)

        # Last resort: try soundfile anyway
        try:
            import soundfile as sf
            data, sr = sf.read(str(path), dtype="float64")
            return data, sr
        except Exception:
            return self._read_pydub(path)

    def write(self, data: Any, path: str | Path, **kwargs) -> None:
        """Write audio data to a file.

        Parameters
        ----------
        data : tuple[np.ndarray, int] | np.ndarray
            Either ``(samples, sample_rate)`` or just samples (sample_rate
            taken from ``kwargs``).
        path : path
            Output file path.
        sample_rate : int, optional
            Sample rate (required if *data* is just an array).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower()

        if isinstance(data, tuple):
            samples, sr = data
        else:
            samples = data
            sr = kwargs.get("sample_rate")
            if sr is None:
                raise ValueError("sample_rate must be provided when data is a plain array")

        if ext in _SOUNDFILE_EXTENSIONS:
            import soundfile as sf
            sf.write(str(path), samples, sr)
            return

        if ext in _PYDUB_EXTENSIONS:
            self._write_pydub(samples, sr, path)
            return

        # Default: try soundfile
        try:
            import soundfile as sf
            sf.write(str(path), samples, sr)
        except Exception:
            self._write_pydub(samples, sr, path)

    # ------------------------------------------------------------------
    # pydub helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_pydub(path: Path) -> tuple[np.ndarray, int]:
        from pydub import AudioSegment

        seg = AudioSegment.from_file(str(path))
        sr = seg.frame_rate
        samples = np.array(seg.get_array_of_samples(), dtype=np.float64)
        # Normalise to [-1, 1]
        max_val = float(2 ** (seg.sample_width * 8 - 1))
        samples /= max_val
        if seg.channels > 1:
            samples = samples.reshape(-1, seg.channels)
        return samples, sr

    @staticmethod
    def _write_pydub(samples: np.ndarray, sr: int, path: Path) -> None:
        from pydub import AudioSegment

        # Convert float [-1, 1] to int16
        int_samples = (samples * 32767).clip(-32768, 32767).astype(np.int16)
        channels = 1 if int_samples.ndim == 1 else int_samples.shape[1]
        seg = AudioSegment(
            data=int_samples.tobytes(),
            sample_width=2,
            frame_rate=sr,
            channels=channels,
        )
        fmt = path.suffix.lstrip(".").lower()
        seg.export(str(path), format=fmt)
