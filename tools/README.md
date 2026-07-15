# Tools

This directory contains first-party utilities used by the dark video enhancement experiments. Generated media, logs, datasets, and alignment CSV outputs should stay outside Git unless they are intentionally converted into small examples.

## Scripts

| Script | Purpose |
| --- | --- |
| `collect_video_info.py` | Collect video metadata and sampled brightness statistics. |
| `compare_4way.sh` | Build 2x2 comparison videos from original and enhanced outputs. |
| `analyze_rayneo_meta_alignment.py` | Estimate temporal offsets between paired RayNeo and Meta videos. |
| `stitch_rayneo_meta_pairs.py` | Create side-by-side RayNeo/Meta comparison videos. |
| `stitch_rayneo_meta_aligned_pairs.py` | Create side-by-side RayNeo/Meta videos using trim offsets from an alignment CSV. |
| `stitch_jianying_rayneo_pairs.py` | Create side-by-side RayNeo original and Jianying enhanced comparison videos. |
| `extract_keyframe_analysis.py` | Extract key frames and build visual comparison grids. |
| `run_phycv_vevid_videos.py` | Run phycv VEViD or VEViD-lite enhancement on batches of videos. |

## Path Conventions

The tools resolve project paths relative to the repository root:

```text
data/   input datasets and generated dataset derivatives
logs/   experiment outputs, videos, logs, and analysis artifacts
tools/  utility scripts
```

Use command-line arguments such as `--input-dir`, `--output-dir`, `--log-root`, `--ffmpeg`, and `--ffprobe` to override defaults for a local machine.

## Typical Commands

```bash
python tools/collect_video_info.py

python tools/analyze_rayneo_meta_alignment.py \
  --root data/rayneo_meta_comparison_20260625 \
  --output tools/rayneo_meta_alignment.csv

python tools/stitch_rayneo_meta_pairs.py \
  --input-dir data/rayneo_meta_comparison_20260625 \
  --output-dir data/rayneo_meta_comparison_20260625/paired_side_by_side

python tools/stitch_rayneo_meta_aligned_pairs.py \
  --alignment-csv tools/rayneo_meta_alignment.csv \
  --output-dir data/rayneo_meta_comparison_20260625/paired_side_by_side_aligned

python tools/stitch_jianying_rayneo_pairs.py \
  --video-ids 001 004 006 023 \
  --crf 18 \
  --preset medium

python tools/extract_keyframe_analysis.py \
  --alignment-csv tools/rayneo_meta_alignment.csv \
  --output-dir logs/大光比场景/关键帧分析

python tools/run_phycv_vevid_videos.py \
  --lite \
  --input-dir data/rayneo_meta_comparison_20260625/大光比场景 \
  --log-root logs/大光比场景
```

## Validation

```bash
python -m py_compile tools/*.py
bash -n tools/compare_4way.sh
```
