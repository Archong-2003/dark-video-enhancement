#!/usr/bin/env python3
"""Enhance video luminance with OpenCV CLAHE and write a comparison video."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply CLAHE to the L channel of a video in LAB color space."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input video path")
    parser.add_argument("--output", required=True, type=Path, help="Output video path")
    parser.add_argument(
        "--comparison-output",
        required=True,
        type=Path,
        help="Side-by-side original/enhanced output video path",
    )
    parser.add_argument(
        "--device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="CLAHE processing device, default: gpu",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="CUDA device index, default: 0",
    )
    parser.add_argument(
        "--clip-limit",
        type=float,
        default=2.0,
        help="CLAHE contrast limit, default: 2.0",
    )
    parser.add_argument(
        "--tile-grid-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(8, 8),
        help="CLAHE tile grid size, default: 8 8",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC output codec, default: mp4v",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=100,
        help="Print progress every N frames, default: 100",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input.is_file():
        raise ValueError(f"Input video does not exist: {args.input}")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output paths must be different")
    paths = {
        args.input.resolve(),
        args.output.resolve(),
        args.comparison_output.resolve(),
    }
    if len(paths) != 3:
        raise ValueError(
            "Input, enhanced output, and comparison output paths must be different"
        )
    if args.clip_limit <= 0:
        raise ValueError("--clip-limit must be greater than 0")
    if any(value <= 0 for value in args.tile_grid_size):
        raise ValueError("--tile-grid-size values must be greater than 0")
    if len(args.codec) != 4:
        raise ValueError("--codec must contain exactly four characters")
    if args.progress_interval <= 0:
        raise ValueError("--progress-interval must be greater than 0")
    if args.gpu_id < 0:
        raise ValueError("--gpu-id must be zero or greater")


def create_gpu_clahe(
    clip_limit: float,
    tile_grid_size: tuple[int, int],
    gpu_id: int,
) -> object:
    if not hasattr(cv2, "cuda"):
        raise RuntimeError("This OpenCV build does not expose the CUDA module")

    try:
        device_count = cv2.cuda.getCudaEnabledDeviceCount()
    except cv2.error as exc:
        raise RuntimeError(
            "This OpenCV build does not have working CUDA support"
        ) from exc

    if device_count <= 0:
        raise RuntimeError(
            "No CUDA-enabled GPU is available to OpenCV. Install a CUDA-enabled "
            "OpenCV build, or run with --device cpu."
        )
    if gpu_id >= device_count:
        raise RuntimeError(
            f"CUDA device {gpu_id} does not exist; available device count: "
            f"{device_count}"
        )
    if not hasattr(cv2.cuda, "createCLAHE"):
        raise RuntimeError(
            "This OpenCV build has CUDA support but does not expose CUDA CLAHE "
            "to Python. Install an OpenCV CUDA build with cudaarithm, "
            "cudaimgproc, and Python bindings."
        )

    cv2.cuda.setDevice(gpu_id)
    return cv2.cuda.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )


def enhance_frame_cpu(frame: object, clahe: object) -> object:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    enhanced_lightness = clahe.apply(lightness)
    enhanced_lab = cv2.merge((enhanced_lightness, channel_a, channel_b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def enhance_frame_gpu(frame: object, clahe: object) -> object:
    gpu_frame = cv2.cuda_GpuMat()
    gpu_frame.upload(frame)
    gpu_lab = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.cuda.split(gpu_lab)
    enhanced_lightness = clahe.apply(lightness)
    enhanced_lab = cv2.cuda.merge(
        (enhanced_lightness, channel_a, channel_b)
    )
    enhanced_frame = cv2.cuda.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    return enhanced_frame.download()


def enhance_video(args: argparse.Namespace) -> dict[str, object]:
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot open input video: {args.input}")

    writer: cv2.VideoWriter | None = None
    comparison_writer: cv2.VideoWriter | None = None
    start_time = time.perf_counter()
    processed_frames = 0

    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            raise RuntimeError("Invalid input video resolution")
        if fps <= 0:
            raise RuntimeError("Invalid input video frame rate")

        tile_grid_size = tuple(args.tile_grid_size)
        if args.device == "gpu":
            clahe = create_gpu_clahe(
                args.clip_limit,
                tile_grid_size,
                args.gpu_id,
            )
            enhance_frame = enhance_frame_gpu
        else:
            clahe = cv2.createCLAHE(
                clipLimit=args.clip_limit,
                tileGridSize=tile_grid_size,
            )
            enhance_frame = enhance_frame_cpu

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*args.codec)
        writer = cv2.VideoWriter(
            str(args.output),
            fourcc,
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"OpenCV cannot create output video with codec {args.codec}: "
                f"{args.output}"
            )

        comparison_writer = cv2.VideoWriter(
            str(args.comparison_output),
            fourcc,
            fps,
            (width * 2, height),
        )
        if not comparison_writer.isOpened():
            raise RuntimeError(
                f"OpenCV cannot create comparison video with codec "
                f"{args.codec}: {args.comparison_output}"
            )

        print(f"Input: {args.input}")
        print(f"Enhanced output: {args.output}")
        print(f"Comparison output: {args.comparison_output}")
        print("Comparison layout: left=original, right=enhanced")
        print(f"Resolution: {width}x{height}, FPS: {fps:.3f}")
        print(f"Processing device: {args.device}")
        if args.device == "gpu":
            print(f"CUDA device: {args.gpu_id}")
        print(
            f"CLAHE: clipLimit={args.clip_limit}, "
            f"tileGridSize={tile_grid_size}"
        )

        while True:
            success, frame = capture.read()
            if not success:
                break

            enhanced_frame = enhance_frame(frame, clahe)
            writer.write(enhanced_frame)
            comparison_writer.write(cv2.hconcat((frame, enhanced_frame)))
            processed_frames += 1

            if processed_frames % args.progress_interval == 0:
                if total_frames > 0:
                    percent = processed_frames / total_frames * 100
                    print(
                        f"Progress: {processed_frames}/{total_frames} "
                        f"({percent:.1f}%)",
                        flush=True,
                    )
                else:
                    print(f"Progress: {processed_frames} frames", flush=True)

        elapsed_seconds = time.perf_counter() - start_time
        if processed_frames == 0:
            raise RuntimeError("No frames were decoded from the input video")

        result = {
            "input": str(args.input.resolve()),
            "enhanced_output": str(args.output.resolve()),
            "comparison_output": str(args.comparison_output.resolve()),
            "comparison_layout": "left=original,right=enhanced",
            "device": args.device,
            "gpu_id": args.gpu_id if args.device == "gpu" else None,
            "clip_limit": args.clip_limit,
            "tile_grid_size": list(args.tile_grid_size),
            "codec": args.codec,
            "width": width,
            "height": height,
            "fps": round(fps, 6),
            "reported_total_frames": total_frames,
            "processed_frames": processed_frames,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "processing_fps": round(processed_frames / elapsed_seconds, 3),
            "audio_preserved": False,
        }
        print("Completed:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if comparison_writer is not None:
            comparison_writer.release()


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        enhance_video(args)
    except (ValueError, RuntimeError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
