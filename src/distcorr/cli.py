"""Command-line interface for distcorr."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


# ---------------------------------------------------------------------------
# Root group
# ---------------------------------------------------------------------------

@click.group()
@click.version_option(package_name="distcorr")
def main():
    """distcorr — Universal distortion correction toolkit."""


# ---------------------------------------------------------------------------
# Image subgroup
# ---------------------------------------------------------------------------

@main.group()
def image():
    """Image / lens distortion correction."""


@image.command("correct")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, type=click.Path(), help="Output file path.")
@click.option("--model", default="brown-conrady", show_default=True,
              help="Correction model name.")
@click.option("--detector", default=None, help="Feature detector name.")
@click.option("--calibration-images", multiple=True, type=click.Path(exists=True),
              help="Calibration image paths (can specify multiple).")
@click.option("--params-file", type=click.Path(exists=True),
              help="Load pre-computed model parameters from JSON.")
@click.option("--pattern-size", default="9,6", show_default=True,
              help="Checkerboard pattern size as 'cols,rows'.")
@click.option("--crop/--no-crop", default=False, help="Crop to valid ROI after correction.")
def image_correct(input_file, output, model, detector, calibration_images,
                  params_file, pattern_size, crop):
    """Correct lens distortion in an image."""
    from distcorr.core.pipeline import Pipeline

    kwargs = {"crop": crop}
    if pattern_size:
        cols, rows = map(int, pattern_size.split(","))
        kwargs["pattern_size"] = (cols, rows)

    pipeline = Pipeline(domain="image", model=model, detector=detector)
    try:
        pipeline.run(
            input_file, output=output,
            calibration_images=list(calibration_images) if calibration_images else None,
            params_file=params_file,
            **kwargs,
        )
        console.print(f"[green]✓[/green] Corrected image saved to [bold]{output}[/bold]")
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {e}")
        sys.exit(1)


@image.command("calibrate")
@click.argument("images", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--detector", default="checkerboard", show_default=True,
              help="Feature detector name.")
@click.option("--model", default="brown-conrady", show_default=True,
              help="Correction model to calibrate.")
@click.option("-o", "--output", required=True, type=click.Path(),
              help="Output JSON file for calibration parameters.")
@click.option("--pattern-size", default="9,6", show_default=True,
              help="Checkerboard pattern size as 'cols,rows'.")
@click.option("--square-size", default=1.0, show_default=True, type=float,
              help="Physical square size.")
def image_calibrate(images, detector, model, output, pattern_size, square_size):
    """Calibrate a camera from multiple checkerboard / marker images."""
    from distcorr.core.registry import registry

    cols, rows = map(int, pattern_size.split(","))

    fmt = registry.get_format("image")
    det = registry.get_detector(detector)
    mdl = registry.get_model(model)

    image_data = [fmt.read(p) for p in images]

    features = []
    for i, img in enumerate(image_data):
        feat = det.detect(img, pattern_size=(cols, rows), square_size=square_size)
        if feat.get("found"):
            features.append(feat)
            console.print(f"  [green]✓[/green] Pattern found in image {i + 1}/{len(images)}")
        else:
            console.print(f"  [yellow]⚠[/yellow] Pattern NOT found in image {i + 1}/{len(images)}")

    if not features:
        console.print("[red]✗ No patterns detected in any image.[/red]")
        sys.exit(1)

    mdl.fit(image_data, features=features)
    mdl.save_params(output)

    error = mdl.reprojection_error if hasattr(mdl, "reprojection_error") else "N/A"
    console.print(f"[green]✓[/green] Calibration saved to [bold]{output}[/bold]  "
                  f"(reprojection error: {error:.4f})" if isinstance(error, float)
                  else f"[green]✓[/green] Calibration saved to [bold]{output}[/bold]")


# ---------------------------------------------------------------------------
# Audio subgroup
# ---------------------------------------------------------------------------

@main.group()
def audio():
    """Audio distortion correction."""


@audio.command("correct")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, type=click.Path(), help="Output file path.")
@click.option("--model", default="declip", show_default=True,
              help="Correction model name.")
@click.option("--detector", default=None, help="Feature detector name (e.g. 'auto').")
@click.option("--noise-sample", default=None,
              help="Noise sample range as 'start-end' in seconds (for denoise model).")
@click.option("--threshold", default=0.99, type=float, show_default=True,
              help="Clipping threshold for declip model.")
def audio_correct(input_file, output, model, detector, noise_sample, threshold):
    """Correct audio distortion (declipping, denoising)."""
    from distcorr.core.pipeline import Pipeline

    kwargs = {"threshold": threshold}
    if noise_sample:
        parts = noise_sample.split("-")
        kwargs["noise_sample"] = (float(parts[0]), float(parts[1]))

    pipeline = Pipeline(domain="audio", model=model, detector=detector)
    try:
        pipeline.run(input_file, output=output, **kwargs)
        console.print(f"[green]✓[/green] Corrected audio saved to [bold]{output}[/bold]")
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Geometric subgroup
# ---------------------------------------------------------------------------

@main.group()
def geometric():
    """Geometric / spatial distortion correction."""


@geometric.command("correct")
@click.argument("input_file", type=click.Path(exists=True))
@click.option("-o", "--output", required=True, type=click.Path(), help="Output file path.")
@click.option("--model", default="perspective", show_default=True,
              help="Correction model name.")
@click.option("--detector", default=None, help="Feature detector name (e.g. 'lines', 'keypoints').")
@click.option("--points", default=None,
              help="Manual source points as 'x1,y1 x2,y2 x3,y3 x4,y4'.")
@click.option("--reference", default=None, type=click.Path(exists=True),
              help="Reference image for keypoint matching.")
def geometric_correct(input_file, output, model, detector, points, reference):
    """Correct geometric distortion (perspective, affine)."""
    from distcorr.core.pipeline import Pipeline

    kwargs = {}
    if points:
        kwargs["points"] = points
    if reference:
        kwargs["reference"] = reference

    pipeline = Pipeline(domain="geometric", model=model, detector=detector)
    try:
        pipeline.run(input_file, output=output, **kwargs)
        console.print(f"[green]✓[/green] Corrected output saved to [bold]{output}[/bold]")
    except Exception as e:
        console.print(f"[red]✗ Error:[/red] {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# List / info commands
# ---------------------------------------------------------------------------

@main.group("list")
def list_cmd():
    """List available models, detectors, or formats."""


@list_cmd.command("models")
@click.option("--domain", default=None, help="Filter by domain (image, audio, geometric).")
def list_models(domain):
    """List all registered correction models."""
    from distcorr.core.registry import registry

    table = Table(title="Correction Models")
    table.add_column("Name", style="cyan")
    table.add_column("Domain", style="green")
    table.add_column("Description")

    for name in registry.list_models(domain):
        info = registry.model_info(name)
        table.add_row(info["name"], info["domain"], info["description"])

    console.print(table)


@list_cmd.command("detectors")
@click.option("--domain", default=None, help="Filter by domain.")
def list_detectors(domain):
    """List all registered feature detectors."""
    from distcorr.core.registry import registry

    table = Table(title="Feature Detectors")
    table.add_column("Name", style="cyan")
    table.add_column("Domain", style="green")
    table.add_column("Description")

    for name in registry.list_detectors(domain):
        info = registry.detector_info(name)
        table.add_row(info["name"], info["domain"], info["description"])

    console.print(table)


@list_cmd.command("formats")
@click.option("--domain", default=None, help="Filter by domain.")
def list_formats(domain):
    """List all supported file formats."""
    from distcorr.core.registry import registry

    table = Table(title="Supported Formats")
    table.add_column("Domain", style="green")
    table.add_column("Extension", style="cyan")

    for entry in registry.list_formats(domain):
        d, ext = entry.split(":", 1)
        table.add_row(d, ext)

    console.print(table)


@main.command("info")
@click.argument("name")
def info(name):
    """Show detailed info about a model or detector."""
    from distcorr.core.registry import registry

    # Try model first, then detector
    try:
        data = registry.model_info(name)
        kind = "Model"
    except KeyError:
        try:
            data = registry.detector_info(name)
            kind = "Detector"
        except KeyError:
            console.print(f"[red]Unknown model or detector: '{name}'[/red]")
            sys.exit(1)

    console.print(f"[bold]{kind}:[/bold] {data['name']}")
    console.print(f"[bold]Domain:[/bold] {data['domain']}")
    console.print(f"[bold]Description:[/bold] {data['description']}")


if __name__ == "__main__":
    main()
