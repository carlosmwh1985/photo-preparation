# photo-preparation

Protect your photos against unauthorised use in generative-AI training, without
changing their format, dimensions or metadata.

Many AI crawlers ignore `robots.txt` and the terms of the websites they scrape.
This tool adds layers of protection to the image files themselves before you
publish them:

1. **A machine-readable opt-out** in every file: the IPTC PLUS `DataMining`
   property (by default *"prohibited except for search engine indexing"*). In
   the EU this is the kind of reservation that §44b UrhG / Art. 4 of the DSM
   Directive and Art. 53 of the AI Act refer to.
2. **An adversarial perturbation** (in development): small pixel changes that
   disrupt fine-tuning (LoRA / DreamBooth) of diffusion models on your photos,
   based on published research (encoder attacks, score-distillation attacks).

## Status

| Part | State |
|---|---|
| Format-faithful JPEG / TIFF I/O, metadata transfer, data-mining opt-out, CLI | ✅ working |
| Protection methods (encoder attack, SDS) | 🚧 in development |
| Evaluation harness (quality, effectiveness, robustness) | 🚧 planned |
| API / Django integration | 🚧 planned |

Only the `noop` method exists so far: it keeps the pixels unchanged and adds
the opt-out.

## What is preserved

- **Format and encoder settings**: JPEG quantization tables, chroma subsampling
  and progressive mode; TIFF bit depth (8/16-bit), compression, predictor,
  byte order, strip/tile layout, extra channels (alpha).
- **Dimensions** and stored orientation (the EXIF `Orientation` tag is kept, the
  pixels are not rotated).
- **Metadata**: all EXIF, IPTC and XMP, and the ICC colour profile.

What deliberately changes:

- **Embedded previews are removed** (Photoshop thumbnail, maker-note previews):
  they are unprotected copies of your photo. The EXIF thumbnail is regenerated
  from the protected pixels.
- The JPEG file size changes slightly (Huffman tables are re-optimized; the
  perturbation itself will make files somewhat larger).

Not supported yet: CMYK, multi-page TIFF, lossy (JPEG-in-TIFF) compression,
floating-point TIFF, PNG/WebP/HEIC.

## Limitations — please read

No protection of this kind is permanent. Published research has shown that
perturbations can be weakened or removed (e.g. Hönig et al., *Adversarial
perturbations cannot reliably protect artists from generative AI*, 2024;
LightShed, USENIX Security 2025), and future models may not be affected by
perturbations made today. Treat the perturbation as one layer among several:
keep the opt-out in your files, declare it on your website (TDMRep,
`robots.txt`), and serve the protected files without server-side resizing or
recompression, which would weaken the protection.

## Installation

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/) and
[ExifTool](https://exiftool.org):

```sh
sudo apt install libimage-exiftool-perl   # Debian/Ubuntu
uv sync
```

The protection methods (in development) need an NVIDIA GPU; 6 GB of VRAM is
the target.

## Usage

```sh
# Protect all JPEG/TIFF files in a directory
uv run photo-preparation protect ~/exports/web -o ~/exports/protected

# Choose a different data-mining policy, or none
uv run photo-preparation protect photo.jpg -o out --data-mining DMI-PROHIBITED
uv run photo-preparation protect photo.jpg -o out --no-opt-out

uv run photo-preparation methods
```

The source files are never modified; each output file is written atomically.

## Development

```sh
uv run pytest
uv run ruff check src tests && uv run ruff format --check src tests
uv run ty check
```

Tests that need ExifTool are skipped when it is not installed.

## License

Copyright (C) 2026 Carlos Granados.

This program is free software: you can redistribute it and/or modify it under
the terms of the **GNU Affero General Public License** as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. See [LICENSE](LICENSE).

If you run a modified version of this software as a network service, the AGPL
requires you to offer its source code to the users of that service.

Model weights downloaded by the protection methods are not part of this
project and keep their own licenses. They will be listed here as methods are
added.

Contributions are welcome under the Developer Certificate of Origin; see
[CONTRIBUTING.md](CONTRIBUTING.md).
