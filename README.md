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
2. **An adversarial perturbation**: small pixel changes that make the image
   encoder of Stable Diffusion see a different picture, to disrupt fine-tuning
   (LoRA / DreamBooth / textual inversion) of diffusion models on your photos.
   It is based on published research (PhotoGuard, Mist, Xue et al. ICLR 2024),
   implemented from the papers; see [References](#references).

## Status

| Part | State |
|---|---|
| Format-faithful JPEG / TIFF I/O, metadata transfer, data-mining opt-out, CLI | ✅ working |
| Website opt-out guide for Django (`robots.txt`, TDMRep, headers) | ✅ [docs/website-opt-out.md](docs/website-opt-out.md) |
| Encoder attack on the SD 1.x VAE (`encoder` method) | ✅ working, effect on fine-tuning not yet measured |
| Evaluation harness (LoRA training on protected photos) | 🚧 next |
| More encoders (SDXL, FLUX), score-distillation attack | 🚧 planned |
| API / Django integration | 🚧 planned |

See [ROADMAP.md](ROADMAP.md) for every phase, step by step.

## How the perturbation works

The `encoder` method changes the photo so that the Stable Diffusion VAE encodes
it close to a generated target pattern. Fine-tuning trains on these encodings,
so a model trained on protected photos learns the pattern instead of your
photo. To keep the change hard to see:

- the change per pixel is capped, and lower in smooth areas (sky, skin) than in
  textured ones;
- its visibility is limited by a structural-similarity (SSIM) budget [9], so the
  optimiser (Adam [11] on a tanh-bounded change [10]) puts it where it is least
  visible;
- it is optimised through simulated JPEG compression [8], resizing and blur
  (Expectation over Transformation [7]), so it survives typical website
  processing.

| `--strength` | Max change per pixel | Typical PSNR | Visibility at 100% zoom |
|---|---|---|---|
| `low` | 8/255 | ~41 dB | hardly visible |
| `medium` (default) | 12/255 | ~38 dB | faint grain in smooth areas when compared side by side |
| `high` | 16/255 | ~36 dB | visible mottling in smooth areas |

**Speed:** roughly 5 minutes for a 2048 x 1152 photo on an RTX 2060 (6 GB)
shared with desktop applications. Time grows with the pixel count, so protect
your web exports, not full-resolution originals (a 24 MP photo takes about an
hour). The tile size adapts to the free GPU memory automatically.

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
- The JPEG file size grows, because the perturbation is fine detail that
  compresses less well (about +12% for a 2048 px photo, more for small images).

Not supported yet: CMYK, multi-page TIFF, lossy (JPEG-in-TIFF) compression,
floating-point TIFF, PNG/WebP/HEIC.

## Limitations — please read

No protection of this kind is permanent. Published research has shown that
perturbations can be weakened or removed (Hönig et al., ICLR 2025 [15];
LightShed, USENIX Security 2025 [16]), and future models may not be affected by
perturbations made today. Treat the perturbation as one layer among several:
keep the opt-out in your files, declare it on your website (TDMRep,
`robots.txt`; see [the guide](docs/website-opt-out.md)), and serve the protected files without server-side resizing or
recompression, which would weaken the protection.

## Installation

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/) and
[ExifTool](https://exiftool.org):

```sh
sudo apt install libimage-exiftool-perl   # Debian/Ubuntu
uv sync
```

The `encoder` method needs an NVIDIA GPU with CUDA (it works with about 1 GB
of free GPU memory; more is faster). On first use it downloads the model
weights (~335 MB); afterwards it runs without network access. Without a GPU it
falls back to the CPU, which is very slow.

## Usage

```sh
# Protect all JPEG/TIFF files in a directory
uv run photo-preparation protect ~/exports/web -o ~/exports/protected

# Less visible / stronger protection, progress per tile
uv run photo-preparation protect photo.jpg -o out --strength low -v

# Only add the opt-out, without changing the pixels
uv run photo-preparation protect photo.jpg -o out --method noop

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

Tests that need ExifTool are skipped when it is not installed, and the GPU test
(marker `gpu`) when there is no CUDA GPU. Run `uv run pytest -m "not gpu"` to
skip it explicitly.

## References

Encoder attack — the method this tool implements:

1. H. Salman, A. Khaddaj, G. Leclerc, A. Ilyas, A. Madry. *Raising the Cost of
   Malicious AI-Powered Image Editing* (PhotoGuard). ICML 2023.
   [Proceedings](https://proceedings.mlr.press/v202/salman23a.html) ·
   [arXiv:2302.06588](https://arxiv.org/abs/2302.06588) ·
   [code](https://github.com/MadryLab/photoguard)
2. C. Liang, X. Wu, Y. Hua, J. Zhang, Y. Xue, T. Song, Z. Xue, R. Ma, H. Guan.
   *Adversarial Example Does Good: Preventing Painting Imitation from Diffusion
   Models via Adversarial Examples* (AdvDM). ICML 2023.
   [Proceedings](https://proceedings.mlr.press/v202/liang23g.html) ·
   [arXiv:2302.04578](https://arxiv.org/abs/2302.04578)
3. C. Liang, X. Wu. *Mist: Towards Improved Adversarial Examples for Diffusion
   Models*. Preprint, 2023.
   [arXiv:2305.12683](https://arxiv.org/abs/2305.12683) ·
   [code](https://github.com/psyker-team/mist)
4. H. Xue, C. Liang, X. Wu, Y. Chen. *Toward Effective Protection Against
   Diffusion-Based Mimicry Through Score Distillation*. ICLR 2024. Shows that
   the VAE encoder is the weak point of latent diffusion models.
   [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html) ·
   [arXiv:2311.12832](https://arxiv.org/abs/2311.12832) ·
   [code](https://github.com/xavihart/Diff-Protect)
5. R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. *High-Resolution
   Image Synthesis with Latent Diffusion Models*. CVPR 2022. The VAE that is
   attacked. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
6. S. Shan, J. Cryan, E. Wenger, H. Zheng, R. Hanocka, B. Y. Zhao. *Glaze:
   Protecting Artists from Style Mimicry by Text-to-Image Models*. USENIX
   Security 2023. Perceptually bounded perturbations.
   [Proceedings](https://www.usenix.org/conference/usenixsecurity23/presentation/shan) ·
   [arXiv:2302.04222](https://arxiv.org/abs/2302.04222)

Building blocks:

7. A. Athalye, L. Engstrom, A. Ilyas, K. Kwok. *Synthesizing Robust Adversarial
   Examples* (Expectation over Transformation). ICML 2018.
   [Proceedings](https://proceedings.mlr.press/v80/athalye18b.html) ·
   [arXiv:1707.07397](https://arxiv.org/abs/1707.07397)
8. C. Reich, B. Debnath, D. Patel, S. Chakradhar. *Differentiable JPEG: The
   Devil is in the Details*. WACV 2024. Basis of kornia's differentiable JPEG.
   [arXiv:2309.06978](https://arxiv.org/abs/2309.06978)
9. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality
   Assessment: From Error Visibility to Structural Similarity* (SSIM). IEEE
   Transactions on Image Processing 13(4), 600–612, 2004.
   [doi:10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861)
10. N. Carlini, D. Wagner. *Towards Evaluating the Robustness of Neural
    Networks*. IEEE S&P 2017. The tanh change of variables that bounds the
    perturbation. [doi:10.1109/SP.2017.49](https://doi.org/10.1109/SP.2017.49) ·
    [arXiv:1608.04644](https://arxiv.org/abs/1608.04644)
11. D. P. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization*. ICLR
    2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)

Related protections, not implemented (yet):

12. S. Shan, W. Ding, J. Passananti, S. Wu, H. Zheng, B. Y. Zhao. *Nightshade:
    Prompt-Specific Poisoning Attacks on Text-to-Image Generative Models*. IEEE
    S&P 2024. [doi:10.1109/SP54263.2024.00207](https://doi.org/10.1109/SP54263.2024.00207) ·
    [arXiv:2310.13828](https://arxiv.org/abs/2310.13828)
13. T. V. Le, H. Phung, T. H. Nguyen, Q. Dao, N. Tran, A. Tran.
    *Anti-DreamBooth: Protecting Users from Personalized Text-to-Image
    Synthesis*. ICCV 2023. [arXiv:2303.15433](https://arxiv.org/abs/2303.15433) ·
    [code](https://github.com/VinAIResearch/Anti-DreamBooth)
14. A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. *Towards Deep
    Learning Models Resistant to Adversarial Attacks* (PGD). ICLR 2018. Tried
    first and replaced: it left a visible pattern on photos.
    [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)

Limits of these protections:

15. R. Hönig, J. Rando, N. Carlini, F. Tramèr. *Adversarial Perturbations Cannot
    Reliably Protect Artists From Generative AI*. ICLR 2025.
    [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/af800ac69aea2fb5c4bcf8c6a5f3c79d-Abstract-Conference.html) ·
    [arXiv:2406.12027](https://arxiv.org/abs/2406.12027)
16. H. Foerster, S. Behrouzi, P. Rieger, M. Jadliwala, A.-R. Sadeghi. *LightShed:
    Defeating Perturbation-based Image Copyright Protections*. USENIX Security
    2025. [Proceedings](https://www.usenix.org/conference/usenixsecurity25/presentation/foerster)

## License

Copyright (C) 2026 Carlos Granados.

This program is free software: you can redistribute it and/or modify it under
the terms of the **GNU Affero General Public License** as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. See [LICENSE](LICENSE).

If you run a modified version of this software as a network service, the AGPL
requires you to offer its source code to the users of that service.

Model weights downloaded by the protection methods are not part of this
project and keep their own licenses:

| Weights | Used by | License |
|---|---|---|
| [`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse) (pinned revision) | `encoder` | MIT |

Contributions are welcome under the Developer Certificate of Origin; see
[CONTRIBUTING.md](CONTRIBUTING.md).
