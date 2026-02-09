# distcorr

Universal distortion correction toolkit for images, audio, and geometric data.

`distcorr` is a Python library and CLI that provides a plugin-based architecture for correcting various types of distortion across three domains:

- **Image / Lens** — barrel, pincushion, fisheye distortion correction
- **Audio** — declipping, spectral denoising
- **Geometric / Spatial** — perspective and affine correction

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```bash
# From source
git clone <repo-url>
cd distortion-correction
uv sync

# With dev dependencies (pytest)
uv sync --all-extras
```

### System Dependencies

- **ffmpeg** — required for MP3/AAC/WMA and other non-WAV audio formats (via pydub)
- **Poppler** — required for PDF support (via pdf2image)

```bash
# macOS
brew install ffmpeg poppler

# Ubuntu/Debian
sudo apt-get install ffmpeg poppler-utils
```

## CLI Usage

### Image Distortion Correction

```bash
# Calibrate a camera from checkerboard images
distcorr image calibrate calib1.jpg calib2.jpg calib3.jpg \
    --detector checkerboard --model brown-conrady \
    --pattern-size 9,6 -o calibration.json

# Correct an image using saved calibration
distcorr image correct photo.jpg -o corrected.png \
    --model brown-conrady --params-file calibration.json

# Correct with inline calibration (detector + model in one step)
distcorr image correct photo.jpg -o corrected.png \
    --model brown-conrady --detector checkerboard \
    --calibration-images calib1.jpg calib2.jpg
```

### Audio Distortion Correction

```bash
# Declip audio
distcorr audio correct clipped.wav -o restored.wav --model declip

# Denoise audio (specify noise region in seconds)
distcorr audio correct noisy.wav -o clean.flac --model denoise --noise-sample 0.0-0.5

# Auto-detect and declip
distcorr audio correct recording.mp3 -o fixed.wav --model declip --detector auto
```

### Geometric Distortion Correction

```bash
# Perspective correction with manual points
distcorr geometric correct scan.png -o fixed.png \
    --model perspective --points "10,10 400,15 405,600 8,595"

# Perspective correction with automatic line detection
distcorr geometric correct document.jpg -o rectified.jpg \
    --model perspective --detector lines

# Affine correction with keypoint matching
distcorr geometric correct warped.png -o fixed.png \
    --model affine --detector keypoints --reference original.png
```

### Discovery Commands

```bash
# List all available models
distcorr list models

# List models for a specific domain
distcorr list models --domain image

# List all detectors
distcorr list detectors

# List supported file formats
distcorr list formats

# Get info about a specific model or detector
distcorr info brown-conrady
distcorr info checkerboard
```

## Python API

### High-Level API

```python
from distcorr import correct, list_models, list_detectors

# List available models
print(list_models())           # All models
print(list_models("image"))    # Image models only

# Correct an image
result = correct("photo.jpg", model="brown-conrady", detector="checkerboard",
                 calibration_images=["calib1.jpg", "calib2.jpg"])

# Correct audio
result = correct("clipped.wav", model="declip", output="fixed.wav")
```

### Low-Level API

```python
from distcorr.image.models import BrownConradyModel
from distcorr.image.detectors import CheckerboardDetector
from distcorr.image.io import ImageFormatHandler

# Read images
io = ImageFormatHandler()
calib_images = [io.read(f"calib{i}.jpg") for i in range(1, 6)]
photo = io.read("photo.jpg")

# Detect calibration features
detector = CheckerboardDetector()
features = [detector.detect(img, pattern_size=(9, 6)) for img in calib_images]
features = [f for f in features if f["found"]]

# Calibrate and correct
model = BrownConradyModel()
model.fit(calib_images, features=features)
corrected = model.correct(photo)

# Save
model.save_params("calibration.json")
io.write(corrected, "corrected.png")
```

### Pipeline API

```python
from distcorr.core.pipeline import Pipeline

pipeline = Pipeline(domain="audio", model="declip", detector="auto")
result = pipeline.run("clipped.wav", output="fixed.wav")
```

### Visualization

```python
from distcorr.utils.visualization import side_by_side, overlay_diff

# Side-by-side comparison
side_by_side(original, corrected, output="comparison.png")

# Alpha-blended overlay
overlay_diff(original, corrected, alpha=0.5, output="overlay.png")
```

## Supported Models

| Domain | Model | Description |
|--------|-------|-------------|
| image | `brown-conrady` | Radial + tangential lens distortion (OpenCV calibrateCamera) |
| image | `fisheye` | Equidistant fisheye model (OpenCV fisheye module) |
| audio | `declip` | Cubic-spline interpolation to restore clipped peaks |
| audio | `denoise` | Spectral-gating noise reduction |
| geometric | `perspective` | Homography-based perspective correction |
| geometric | `affine` | Affine warp correction |

## Supported Detectors

| Domain | Detector | Description |
|--------|----------|-------------|
| image | `checkerboard` | Checkerboard corner detection with subpixel refinement |
| image | `aruco` | ArUco / ChArUco marker detection |
| audio | `auto` | Automatic clipping and noise-floor detection |
| geometric | `lines` | Hough line detection for perspective rectification |
| geometric | `keypoints` | ORB/SIFT keypoint matching against a reference |

## Extending distcorr

Add new models or detectors by subclassing and using the registration decorators:

```python
from distcorr.core.base import CorrectionModel
from distcorr.core.registry import register_model

@register_model
class MyCustomModel(CorrectionModel):
    name = "my-model"
    domain = "image"
    description = "My custom distortion model"

    def fit(self, data, features=None, **params):
        # your calibration logic
        return self

    def correct(self, data, **params):
        # your correction logic
        return data

    def get_params(self):
        return {}
```

## Running Tests

```bash
uv run pytest tests/ -v
```

## License

MIT
