#!/usr/bin/env python3
"""Probe hqdn3d parameter strengths on sampled frames without exporting videos."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


FFMPEG = Path(r"D:\jingchong\download\Miniforge3\envs\dark-video-enhancement\Library\bin\ffmpeg.exe")
INPUT_001 = Path(
    r"D:\jingchong\暗视频提亮和画质增强\logs\大光比场景"
    r"\clahe_rayneo_high_contrast_no_nlm_20260629_151200\videos"
    r"\001_VID_20260625_203634_雷鸟_clahe.mp4"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT_001)
    parser.add_argument("--ffmpeg", type=Path, default=FFMPEG)
    return parser.parse_args()


def read_original_frames(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: dict[int, np.ndarray] = {}
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        frames[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    cap.release()
    return frames


def run_filtered_frames(
    ffmpeg: Path,
    input_path: Path,
    width: int,
    height: int,
    indices: list[int],
    hqdn3d: str,
) -> dict[int, np.ndarray]:
    select_expr = "+".join(f"eq(n\\,{idx})" for idx in indices)
    vf = f"hqdn3d={hqdn3d},select='{select_expr}',format=gray"
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-an",
        "-vf",
        vf,
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    frame_size = width * height
    expected = frame_size * len(indices)
    if len(result.stdout) < expected:
        raise RuntimeError(f"Expected {expected} bytes, got {len(result.stdout)} bytes")
    frames: dict[int, np.ndarray] = {}
    for offset, idx in enumerate(indices):
        start = offset * frame_size
        end = start + frame_size
        frames[idx] = np.frombuffer(result.stdout[start:end], dtype=np.uint8).reshape(height, width).astype(
            np.float32
        )
    return frames


def mask_metrics(before0: np.ndarray, before1: np.ndarray, after0: np.ndarray, after1: np.ndarray) -> dict[str, float]:
    grad_x = cv2.Sobel(before0, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(before0, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.abs(grad_x) + np.abs(grad_y)
    bright_mask = before0 > np.percentile(before0, 78)
    diff = np.abs(before0 - after0)
    lap_before = np.abs(cv2.Laplacian(before0, cv2.CV_32F, ksize=3))
    lap_after = np.abs(cv2.Laplacian(after0, cv2.CV_32F, ksize=3))
    temporal_mask = bright_mask & (np.abs(before1 - before0) < 30.0)
    bright_lap_before = float(np.mean(lap_before[bright_mask]))
    bright_lap_after = float(np.mean(lap_after[bright_mask]))
    bright_temp_before = float(np.mean(np.abs(before1 - before0)[temporal_mask]))
    bright_temp_after = float(np.mean(np.abs(after1 - after0)[temporal_mask]))
    return {
        "mean_abs_y": float(np.mean(diff)),
        "p95_abs_y": float(np.percentile(diff, 95)),
        "changed_gt5_pct": float(np.mean(diff > 5.0) * 100.0),
        "bright_changed_gt5_pct": float(np.mean(diff[bright_mask] > 5.0) * 100.0),
        "bright_lap_drop_pct": (bright_lap_before - bright_lap_after) / bright_lap_before * 100.0,
        "bright_temporal_drop_pct": (bright_temp_before - bright_temp_after) / bright_temp_before * 100.0,
    }


def main() -> int:
    args = parse_args()
    cap = cv2.VideoCapture(str(args.input))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    base_indices = sorted(
        set(max(1, min(frame_count - 3, int(round(frame_count * ratio)))) for ratio in (0.1, 0.25, 0.5, 0.75, 0.9))
    )
    indices = sorted(set(base_indices + [idx + 1 for idx in base_indices]))
    originals = read_original_frames(args.input, indices)
    params = [
        "8:6:12:9",
        "12:9:16:12",
        "16:12:20:15",
        "20:15:24:18",
    ]
    print("params, mean_abs_Y, p95_abs_Y, changed>5%, bright_changed>5%, bright_lap_drop%, bright_temporal_drop%")
    for param in params:
        filtered = run_filtered_frames(args.ffmpeg, args.input, width, height, indices, param)
        rows = []
        for idx in base_indices:
            rows.append(mask_metrics(originals[idx], originals[idx + 1], filtered[idx], filtered[idx + 1]))
        print(
            f"{param}, "
            f"{np.mean([row['mean_abs_y'] for row in rows]):.3f}, "
            f"{np.mean([row['p95_abs_y'] for row in rows]):.3f}, "
            f"{np.mean([row['changed_gt5_pct'] for row in rows]):.2f}, "
            f"{np.mean([row['bright_changed_gt5_pct'] for row in rows]):.2f}, "
            f"{np.mean([row['bright_lap_drop_pct'] for row in rows]):.2f}, "
            f"{np.mean([row['bright_temporal_drop_pct'] for row in rows]):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
