# EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS
![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?logo=PyTorch&logoColor=white)&nbsp;
![CUDA](https://img.shields.io/badge/-CUDA-76B900?logo=NVIDIA&logoColor=white)&nbsp;
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

__A 3D error volume that shows where to densify 3DGS.__  
Error maps show where a reconstruction is wrong, but not at what depth along the pixel rays. Computed tomography (CT) resolves the same ambiguity for X-ray projections by reconstructing a volume from many views.  
This repository contains the official implementation of "_EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS_", which reconstructs a 3D error volume from the per-pixel training loss during the optimization and uses it to decide which Gaussians are densified.
The error volume is a model of Lagrangian-CT, our cone-beam CT framework from the same paper, which is available at [nerficg-project/Lagrangian-CT](https://github.com/nerficg-project/Lagrangian-CT).

> __EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS__  
> [Florian Hahlbohm](https://fhahlbohm.github.io/), [Linus Franke](https://lfranke.github.io/), [Lukas Radl](https://r4dl.github.io/), [Darius Rückert](https://scholar.google.com/citations?user=mAeJ6OkAAAAJ), [Tim Weyrich](https://reality.tf.fau.de/weyrich.html), [Martin Eisemann](https://graphics.tu-bs.de/people/eisemann), [Marcus Magnor](https://graphics.tu-bs.de/people/magnor)  
> _arXiv, 2026_  
> __[Project page](https://fhahlbohm.github.io/evil/)&nbsp;| [Paper](https://fhahlbohm.github.io/evil/assets/hahlbohm2026evil.pdf)&nbsp;| [CT Viewer](https://fhahlbohm.github.io/evil/ct-viewer/)&nbsp;| [BibTeX](https://fhahlbohm.github.io/evil/assets/hahlbohm2026evil.bib)__


## Overview

- __Decoupled:__ the error volume is an independent set of primitives that only receives the error and depth maps of the 3DGS model.
- __Surface-aware:__ the rendered depth and its variance pull the errors to the visible surfaces.
- __Online:__ the error volume is updated in every iteration until the densification ends, and its projections replace the error signal of confidence-aware densification.

The code of the paper is split into two methods for the [NeRFICG](https://github.com/nerficg-project/nerficg) framework, one per repository:

| Repository                                                            | Method         | Description                                                                    |
|-----------------------------------------------------------------------|----------------|--------------------------------------------------------------------------------|
| [EViL](https://github.com/nerficg-project/EViL)                       | `EViL`         | __EViL__: error-volume-driven densification for 3DGS, and the compared methods |
| [Lagrangian-CT](https://github.com/nerficg-project/Lagrangian-CT)     | `LagrangianCT` | __Lagrangian-CT__: cone-beam CT reconstruction with ellipsoidal primitives     |

This repository contains its own copy of the Lagrangian-CT renderer, extended by the surface weighting, so Lagrangian-CT does not have to be installed.


## Installation

Requirements: an NVIDIA GPU, Linux (preferred) or Windows, a recent CUDA SDK ([CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive) recommended) with a compatible C++ compiler, and [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install).

1. Set up the [NeRFICG framework](https://github.com/nerficg-project/nerficg) and its Conda environment as described in its README.
2. Clone this repository, including the tiny-cuda-nn submodule, into `src/Methods/EViL`:
   ```shell
   git clone --recursive https://github.com/nerficg-project/EViL.git src/Methods/EViL
   ```
3. Install the method's dependencies and CUDA extension:
   ```shell
   python ./scripts/install.py -m EViL
   ```

__Tips for Windows:__ CUDA 12.8 requires a specific compiler version; we used 19.44.35228 (VS 2022). If you still get `fatal error C1189: #error:  -- unsupported Microsoft Visual Studio version!` after installing it, set up its environment in PowerShell before installing the method:

```powershell
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && set' | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }

$env:DISTUTILS_USE_SDK = "1"
```


## Data

Our experiments use the nine scenes of [Mip-NeRF 360](https://jonbarron.info/mipnerf360/), expected in `dataset/mipnerf360/<scene>`, and the four undistorted scenes of [Zip-NeRF](https://smerf-3d.github.io/#data), expected in `dataset/zipnerf/<scene>`.
All other datasets supported by NeRFICG (see `src/Datasets/`) work as well, e.g., `Colmap` for your own captures.


## Usage

The method works with all NeRFICG scripts (`train.py`, `sequential_train.py`, `benchmark.py`, `inference.py`, `gui.py`, ...).
For example, to train on the garden scene of Mip-NeRF 360:
```shell
python scripts/train.py -c src/Methods/EViL/evil_garden.yaml
```

The densification is selected with `TRAINING.DENSIFICATION_MODE`. All modes share the same rasterizer, optimizer, and appearance model:

| Mode         | Description                                                                                                                          |
|--------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `evil`       | __EViL__: relocation and growth driven by the positional gradients and the error volume                                              |
| `confidence` | our implementation of the confidence-aware densification of [Hofer et al.](https://arxiv.org/abs/2610.13541)                         |
| `mcmc`       | [3DGS-MCMC](https://ubc-vision.github.io/3dgs-mcmc/)                                                                                 |
| `adc`        | adaptive density control of [3DGS](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), not bound to `TRAINING.MAX_PRIMITIVES` |

The modes also differ in some learning rates, regularization weights, and schedules, so use the matching paper config as the starting point for a comparison.

__Paper configs:__ `paper_configs/<experiment>/<scene>.yaml` contains the config of every run in Table 3, except for ConeGS, which was trained with its official release.
Train all scenes of an experiment with `python scripts/sequential_train.py -d src/Methods/EViL/paper_configs/<experiment>`.

| Experiment                      | Paper                         |
|---------------------------------|-------------------------------|
| `mipnerf360/<mode>`             | Table 3 (Mip-NeRF 360)        |
| `zipnerf/<mode>`                | Table 3 (Zip-NeRF)            |
| `<dataset>/evil_wo_lr_schedule` | Table 3: Ours w/o LR schedule |

__Ablations of the supplemental material:__ train the `mipnerf360` configs of `mcmc`, `confidence`, and `evil` with these changes and `GLOBAL.RANDOM_SEED` 0 and 1.
- Budgets: `TRAINING.MAX_PRIMITIVES` 100k or 500k.
- Error-volume size (only `evil`): the same budgets with `TRAINING.ERROR_VOLUME.MAX_PRIMITIVES` 30k, 100k, or 300k.
- Training length (_treehill_, _garden_, and _counter_): `TRAINING.MAX_PRIMITIVES` 1M. For `n` iterations, scale all iteration counts except the densification interval by `f = n / 30_000`, including the hardcoded ones in `Trainer.py` and `Model.py` and the PPISP learning rate schedule, round the relocation intervals up to multiples of 100, and use a growth per densification step of `1.05^(1/f)` and an EMA decay of `1 - 0.001/f`.

__Foreground and background metrics:__ `python src/Methods/EViL/tools/fgbg_eval.py -d <run_dir>` computes the metrics by region of Table 3 from the test renderings of a run and writes them to `metrics_fgbg.txt` next to its `metrics_8bit.txt`.
With `-r`, it evaluates all runs in the given directory, e.g., the output directory of `sequential_train.py`, and writes a table with the means to `summary_fgbg.txt`.
It downloads Depth Anything V2 on first use, whose weights are licensed under CC-BY-NC-4.0.

`RENDERER.RENDER_ERROR_VOLUME` adds the rendered error volume to the inference outputs of models trained with EViL.
To enable it for a trained model, set it in the `training_config.yaml` of the run.

__Additional features__ (not used in the paper):
- Five more appearance models (`MODEL.APPEARANCE.TYPE`: `SV`, `NASG`, `NASGabor`, `Neural`, `SB`) from our [appearance framework for Faster-GS](https://github.com/nerficg-project/efficient-gaussian-appearance), fused into the rasterizer.
- Exact evaluation of the Gaussians along the pixel rays instead of EWA splatting (`RENDERER.EVAL3D`), using a copy of the code from our [FasterHTGS](https://github.com/nerficg-project/4EVER/tree/FasterHTGS).
- A constant or Epanechnikov density falloff for the error volume (`MODEL.ERROR_VOLUME.DENSITY_FALLOFF`), and its supervision at a reduced resolution (`TRAINING.ERROR_VOLUME.DOWNSAMPLING`).


## Acknowledgements

We thank Timon Scholz and Kjell Keune for their contributions to the software infrastructure supporting this work.
We also thank Jannis Möller for sharing computational resources.

This work was partially funded by the DFG projects
[Real-Action VR](https://graphics.tu-bs.de/projects/real-action-vr) (ID 523421583) and
[Increasing Realism of Omnidirectional Videos in Virtual Reality](https://graphics.tu-bs.de/projects/increasing-perceived-realism-in-omnidirectional-visual-media) (ID 491805996).

This repository builds on our own [Faster-GS](https://github.com/nerficg-project/faster-gaussian-splatting#acknowledgements) implementation, [appearance framework](https://github.com/nerficg-project/efficient-gaussian-appearance#acknowledgements), [Lagrangian-CT](https://github.com/nerficg-project/Lagrangian-CT#acknowledgements), and [FasterHTGS](https://github.com/nerficg-project/4EVER/tree/FasterHTGS#acknowledgements); please see their acknowledgements for the works they integrate.

We thank the authors of the following works, whose ideas and/or open-source implementations form the foundation of this project:
- Franke et al. [_VET: Visual Error Tomography for Point Cloud Completion and High-Quality Neural Rendering._](https://lfranke.github.io/vet/) SIGGRAPH Asia 2023.
- Hofer et al. [_Efficient Confidence-Aware Densification for 3DGS._](https://arxiv.org/abs/2610.13541) arXiv 2026.
- Kheradmand et al. [_3D Gaussian Splatting as Markov Chain Monte Carlo._](https://ubc-vision.github.io/3dgs-mcmc/) NeurIPS 2024.


## License and Citation

This project is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

If you use this project in your research, please cite our paper:

```bibtex
@misc{hahlbohm2026evil,
  title         = {EViL: Tomographic Error-Volume-in-the-Loop Densification for 3DGS},
  author        = {Florian Hahlbohm and Linus Franke and Lukas Radl and Darius Rückert and Tim Weyrich and Martin Eisemann and Marcus Magnor},
  year          = {2026},
  eprint        = {2612.39566},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.39566},
}
```
