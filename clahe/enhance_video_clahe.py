#!/usr/bin/env python3
"""Enhance video luminance with OpenCV CLAHE and write a comparison video."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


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
        "--denoise-enabled",
        type=parse_bool,
        default=True,
        help="Enable multi-frame colored NLM before enhancement, default: true",
    )
    parser.add_argument(
        "--denoise-temporal-window",
        type=int,
        default=3,
        help="Odd number of neighboring frames used by NLM, default: 3",
    )
    parser.add_argument(
        "--denoise-h",
        type=float,
        default=5.0,
        help="NLM luminance filtering strength, default: 5.0",
    )
    parser.add_argument(
        "--denoise-h-color",
        type=float,
        default=7.0,
        help="NLM color filtering strength, default: 7.0",
    )
    parser.add_argument(
        "--denoise-template-window",
        type=int,
        default=7,
        help="Odd NLM template patch size, default: 7",
    )
    parser.add_argument(
        "--denoise-search-window",
        type=int,
        default=15,
        help="Odd NLM search area size, default: 15",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.6,
        help="Gamma correction value; below 1 brightens, default: 0.6",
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
    if (
        args.denoise_temporal_window < 3
        or args.denoise_temporal_window % 2 == 0
    ):
        raise ValueError("--denoise-temporal-window must be an odd number >= 3")
    if args.denoise_h <= 0:
        raise ValueError("--denoise-h must be greater than 0")
    if args.denoise_h_color <= 0:
        raise ValueError("--denoise-h-color must be greater than 0")
    if (
        args.denoise_template_window <= 0
        or args.denoise_template_window % 2 == 0
    ):
        raise ValueError("--denoise-template-window must be a positive odd number")
    if (
        args.denoise_search_window <= 0
        or args.denoise_search_window % 2 == 0
    ):
        raise ValueError("--denoise-search-window must be a positive odd number")
    if args.denoise_search_window < args.denoise_template_window:
        raise ValueError(
            "--denoise-search-window must be at least "
            "--denoise-template-window"
        )
    if args.gamma <= 0:
        raise ValueError("--gamma must be greater than 0")
    if args.clip_limit <= 0:
        raise ValueError("--clip-limit must be greater than 0")
    if any(value <= 0 for value in args.tile_grid_size):
        raise ValueError("--tile-grid-size values must be greater than 0")
    if len(args.codec) != 4:
        raise ValueError("--codec must contain exactly four characters")
    if args.progress_interval <= 0:
        raise ValueError("--progress-interval must be greater than 0")


def create_gamma_lut(gamma: float) -> object:
    values = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(np.power(values, gamma) * 255.0, 0, 255).astype(np.uint8)


def enhance_frame(frame: object, clahe: object) -> object:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    enhanced_lightness = clahe.apply(lightness)
    enhanced_lab = cv2.merge((enhanced_lightness, channel_a, channel_b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def denoise_frames(
    capture: cv2.VideoCapture,
    args: argparse.Namespace,
) -> Iterator[tuple[object, object]]:
    success, first_frame = capture.read()
    if not success:
        return

    radius = args.denoise_temporal_window // 2
    frames: deque[object] = deque(
        [first_frame.copy() for _ in range(radius)],
        maxlen=args.denoise_temporal_window,
    )
    frames.append(first_frame)

    future_frame_count = 0
    reached_end = False
    last_frame = first_frame
    for _ in range(radius):
        success, frame = capture.read()
        if success:
            frames.append(frame)
            last_frame = frame
            future_frame_count += 1
        else:
            reached_end = True
            frames.append(last_frame.copy())

    while True:
        original_frame = frames[radius]
        denoised_frame = cv2.fastNlMeansDenoisingColoredMulti(
            list(frames),
            radius,
            args.denoise_temporal_window,
            None,
            args.denoise_h,
            args.denoise_h_color,
            args.denoise_template_window,
            args.denoise_search_window,
        )
        yield original_frame, denoised_frame

        if reached_end:
            if future_frame_count == 0:
                break
            frames.append(last_frame.copy())
            future_frame_count -= 1
            continue

        success, frame = capture.read()
        if success:
            frames.append(frame)
            last_frame = frame
        else:
            reached_end = True
            future_frame_count = radius - 1
            frames.append(last_frame.copy())


def source_frames(
    capture: cv2.VideoCapture,
    args: argparse.Namespace,
) -> Iterator[tuple[object, object]]:
    if args.denoise_enabled:
        yield from denoise_frames(capture, args)
        return

    while True:
        success, frame = capture.read()
        if not success:
            break
        yield frame, frame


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
        clahe = cv2.createCLAHE(
            clipLimit=args.clip_limit,
            tileGridSize=tile_grid_size,
        )
        gamma_lut = create_gamma_lut(args.gamma)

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
        print("Processing backend: OpenCV CPU")
        if args.denoise_enabled:
            print(
                "Denoising: multi-frame colored NLM, "
                f"temporalWindow={args.denoise_temporal_window}, "
                f"h={args.denoise_h}, hColor={args.denoise_h_color}, "
                f"templateWindow={args.denoise_template_window}, "
                f"searchWindow={args.denoise_search_window}"
            )
        else:
            print("Denoising: disabled")
        print(f"Gamma correction: gamma={args.gamma}")
        print(
            f"CLAHE: clipLimit={args.clip_limit}, "
            f"tileGridSize={tile_grid_size}"
        )

        for original_frame, preprocessed_frame in source_frames(capture, args):
            gamma_corrected_frame = cv2.LUT(preprocessed_frame, gamma_lut)
            enhanced_frame = enhance_frame(gamma_corrected_frame, clahe)
            writer.write(enhanced_frame)
            comparison_writer.write(
                cv2.hconcat((original_frame, enhanced_frame))
            )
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
            "processing_backend": "opencv_cpu",
            "denoise_enabled": args.denoise_enabled,
            "denoise_algorithm": (
                "opencv_multi_frame_colored_nlm"
                if args.denoise_enabled
                else None
            ),
            "denoise_temporal_window": args.denoise_temporal_window,
            "denoise_h": args.denoise_h,
            "denoise_h_color": args.denoise_h_color,
            "denoise_template_window": args.denoise_template_window,
            "denoise_search_window": args.denoise_search_window,
            "gamma": args.gamma,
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
