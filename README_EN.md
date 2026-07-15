# Dark Video Brightening and Quality Enhancement

[中文](README.md) | [English](README_EN.md)

## 1. Project Overview

This repository organizes code, utility scripts, third-party method adaptations, and experiment documents for dark, night-time, and high-dynamic-range video brightening and quality enhancement experiments.

The repository currently includes:

- First-party experiment code: CLAHE + Gamma enhancement and FFmpeg hqdn3d denoising.
- Utility scripts: video metadata collection, RayNeo/Meta alignment analysis, side-by-side comparison generation, key-frame analysis, and related experiment helpers.
- Third-party enhancement methods: local source adaptations for low-light image enhancement, low-light video enhancement, and night enhancement methods.
- Experiment documents: technical research notes, staged experiment records, and result summaries.

For the full experiment background, workflow, results, and conclusions, see:

`docs/暗光视频提亮和画质增强实验 V2.0/暗光视频提亮和画质增强实验 V2.0.md`

## 2. Repository Structure

```text
暗视频提亮和画质增强/
  README.md
  README_EN.md
  environment.yml
  .gitignore

  clahe/
  hqdn3d/
  tools/
  docs/

  SCI/
  Zero-DCE/
  Zero-DCE_extension/
  Illumination-Adaptive-Transformer/
  Retinexformer/
  FastLLVE/
  night-enhancement/
```

Main directories and files:

- `clahe/`: OpenCV-based Gamma + CLAHE video enhancement experiments.
- `hqdn3d/`: FFmpeg `hqdn3d` video denoising experiments, including parameter probing, batch denoising, and effect analysis.
- `tools/`: Utility scripts for video metadata collection, RayNeo/Meta alignment analysis, side-by-side comparison generation, key-frame analysis, and VEViD/VEViD-lite batch processing.
- `docs/`: Experiment documents, technical research notes, and staged summaries.
- `SCI/`, `Zero-DCE/`, `Zero-DCE_extension/`, `Illumination-Adaptive-Transformer/`, `Retinexformer/`, `FastLLVE/`, `night-enhancement/`: third-party dark-image enhancement, night enhancement, or video enhancement methods with local adaptations.
- `environment.yml`: base Conda environment for first-party scripts and common utilities.
- `.gitignore`: excludes datasets, logs, model weights, caches, experiment outputs, and large media files.

The following content is not tracked by Git by default:

- `data/`: local source videos, paired videos, and intermediate data.
- `logs/`: experiment outputs, comparison videos, logs, and statistical results.
- Model weights, source videos, output videos, archives, and local cache files.
- `fastdvdnet/` is currently outside the scope of this round of repository cleanup.

## 3. Quick Start

### 3.1 Create the Environment

The base environment is intended for the first-party experiment code and common utility scripts in this repository:

```bash
cd <repo-root>

conda env create -f environment.yml
conda activate dark-video-enhancement
```

Check the basic dependencies:

```bash
python --version
ffmpeg -version
```

When running experiments from third-party methods, configure dependencies and model weights according to the corresponding third-party repository. The top-level `environment.yml` only provides the base environment for first-party scripts and common utilities.

### 3.2 Run Basic Experiments

CLAHE + Gamma video enhancement:

```bash
bash clahe/test_clahe.sh
```

FFmpeg hqdn3d video denoising:

```bash
python hqdn3d/denoise_hqdn3d.py --help
python hqdn3d/probe_hqdn3d_param_grid.py --help
python hqdn3d/analyze_hqdn3d_effect.py --help
```

Collect video metadata and brightness statistics:

```bash
python tools/collect_video_info.py
```

RayNeo / Meta video alignment analysis:

```bash
python tools/analyze_rayneo_meta_alignment.py \
  --root data/rayneo_meta_comparison_20260625 \
  --output tools/rayneo_meta_alignment.csv
```

RayNeo / Meta side-by-side comparison:

```bash
python tools/stitch_rayneo_meta_pairs.py \
  --input-dir data/rayneo_meta_comparison_20260625 \
  --output-dir data/rayneo_meta_comparison_20260625/paired_side_by_side
```

RayNeo / Meta side-by-side comparison using alignment results:

```bash
python tools/stitch_rayneo_meta_aligned_pairs.py \
  --alignment-csv tools/rayneo_meta_alignment.csv \
  --output-dir data/rayneo_meta_comparison_20260625/paired_side_by_side_aligned
```

RayNeo original videos and Jianying-enhanced results side-by-side comparison:

```bash
python tools/stitch_jianying_rayneo_pairs.py \
  --video-ids 001 004 006 023 \
  --crf 18 \
  --preset medium
```

For more utility script descriptions and parameter examples, see:

`tools/README.md`
