# SPDX-FileCopyrightText: 2026 carlosmwh
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command line interface: ``photo-preparation protect``."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Annotated

import typer

from photo_preparation.errors import PhotoPreparationError
from photo_preparation.metadata import DEFAULT_DATA_MINING_POLICY, DataMiningPolicy, ExifTool
from photo_preparation.methods import Strength, available_methods, get_protector
from photo_preparation.pipeline import protect_file

app = typer.Typer(no_args_is_help=True, help=__doc__)

_EXTENSIONS = {".jpg", ".jpeg", ".tif", ".tiff"}


@app.command()
def protect(
    inputs: Annotated[list[Path], typer.Argument(help="Image files or directories.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output directory.")],
    method: Annotated[str, typer.Option(help="Protection method.")] = "encoder",
    strength: Annotated[
        Strength, typer.Option(help="Visibility / protection trade-off.")
    ] = Strength.MEDIUM,
    data_mining: Annotated[
        DataMiningPolicy, typer.Option(help="IPTC data-mining opt-out written to each file.")
    ] = DEFAULT_DATA_MINING_POLICY,
    no_opt_out: Annotated[
        bool, typer.Option("--no-opt-out", help="Do not write the data-mining opt-out.")
    ] = False,
    overwrite: Annotated[bool, typer.Option(help="Replace existing output files.")] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show progress per tile.")
    ] = False,
) -> None:
    """Write protected copies of JPEG and TIFF files, keeping format, size and metadata."""
    # Third-party libraries are noisy below WARNING (HTTP requests, downloads),
    # so only this package's own messages are shown at INFO / DEBUG.
    logging.basicConfig(level=logging.WARNING, format="       %(message)s")
    logging.getLogger("photo_preparation").setLevel(logging.DEBUG if verbose else logging.INFO)
    try:
        protector = get_protector(method, strength)
        exiftool = ExifTool()
    except (ValueError, PhotoPreparationError) as error:
        raise typer.BadParameter(str(error)) from error

    failures = 0
    for source in _collect(inputs):
        target = output / source.name
        if target.exists() and not overwrite:
            typer.echo(f"skip   {source} ({target} exists, use --overwrite)", err=True)
            failures += 1
            continue
        typer.echo(f"start  {source}")
        started = time.perf_counter()
        try:
            report = protect_file(
                source,
                target,
                protector,
                exiftool=exiftool,
                data_mining=None if no_opt_out else data_mining,
            )
        except PhotoPreparationError as error:
            typer.echo(f"error  {source}: {error}", err=True)
            failures += 1
            continue
        growth = report.target_bytes / report.source_bytes - 1
        typer.echo(
            f"ok     {source} -> {target}  {report.width}x{report.height} {report.format}  "
            f"PSNR {report.psnr:.1f} dB  size {growth:+.0%}  {time.perf_counter() - started:.0f} s"
        )
    if failures:
        raise typer.Exit(code=1)


@app.command()
def methods() -> None:
    """List the available protection methods."""
    for name in available_methods():
        typer.echo(name)


def _collect(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in inputs:
        if path.is_dir():
            files.extend(
                sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _EXTENSIONS)
            )
        else:
            files.append(path)
    return files
