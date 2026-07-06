#!/usr/bin/env python3
"""Create side-by-side RayNeo/Meta comparison videos with ffmpeg."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_DIR / "data" / "rayneo_meta_comparison_20260625"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR / "paired_side_by_side"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: Fraction | None


@dataclass(frozen=True)
class VideoPair:
    scene: str
    video_id: str
    rayneo: Path
    meta: Path


def format_command(command: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in command)


def run_command(command: list[str], log_path: Path, dry_run: bool = False) -> None:
    command_text = format_command(command)
    print(command_text)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        log_file.write(command_text + "\n\n")
        log_file.flush()

        if dry_run:
            return

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return_code = process.wait()

        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)


def run_capture(command: list[str], log_path: Path | None = None) -> str:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if log_path is not None:
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write("\n" + format_command(command) + "\n")
            if result.stdout:
                log_file.write(result.stdout)
            if result.stderr:
                log_file.write(result.stderr)
    result.check_returncode()
    return result.stdout


def parse_video_id(path: Path) -> str | None:
    match = re.match(r"^(\d{3})[_-]", path.name)
    if not match:
        return None
    return match.group(1)


def list_videos(directory: Path) -> dict[str, Path]:
    videos: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        video_id = parse_video_id(path)
        if video_id is None:
            print(f"Skip file without 3-digit id: {path}", file=sys.stderr)
            continue
        if video_id in videos:
            raise ValueError(f"Duplicate video id {video_id} in {directory}")
        videos[video_id] = path
    return videos


def find_pairs(input_dir: Path) -> list[VideoPair]:
    pairs: list[VideoPair] = []
    for scene_dir in sorted(input_dir.iterdir()):
        if not scene_dir.is_dir() or scene_dir.name.endswith("Meta"):
            continue

        meta_dir = scene_dir.with_name(f"{scene_dir.name}Meta")
        if not meta_dir.is_dir():
            print(f"Skip scene without Meta directory: {scene_dir.name}", file=sys.stderr)
            continue

        rayneo_videos = list_videos(scene_dir)
        meta_videos = list_videos(meta_dir)
        for video_id, rayneo in rayneo_videos.items():
            meta = meta_videos.get(video_id)
            if meta is None:
                print(f"Skip {scene_dir.name}/{video_id}: missing Meta video", file=sys.stderr)
                continue
            pairs.append(VideoPair(scene_dir.name, video_id, rayneo, meta))
    return pairs


def ffprobe_video(path: Path, ffprobe_bin: str, log_path: Path | None = None) -> VideoInfo:
    command = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    output = run_capture(command, log_path=log_path)
    streams = json.loads(output).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found: {path}")

    stream = streams[0]
    fps_text = stream.get("r_frame_rate", "0/0")
    try:
        fps = Fraction(fps_text)
        if fps.numerator == 0 or fps.denominator == 0:
            fps = None
    except (ValueError, ZeroDivisionError):
        fps = None

    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
    )


def fps_filter(video_info: VideoInfo, fps_source: str) -> str:
    if fps_source == "none" or video_info.fps is None:
        return ""
    fps = video_info.fps
    return f",fps={fps.numerator}/{fps.denominator}"


def build_filter(
    rayneo_info: VideoInfo,
    meta_info: VideoInfo,
    fps_source: str,
) -> str:
    fps_video = rayneo_info if fps_source == "rayneo" else meta_info
    output_fps = fps_filter(fps_video, fps_source)

    left = "[0:v]setpts=PTS-STARTPTS,setsar=1[left]"
    right = "[1:v]setpts=PTS-STARTPTS,setsar=1[right]"
    stack = (
        "[left][right]"
        f"xstack=inputs=2:layout=0_0|w0_0:fill=black:shortest=1{output_fps}[v]"
    )
    return f"{left};{right};{stack}"


def make_output_path(output_dir: Path, pair: VideoPair) -> Path:
    scene_output_dir = output_dir / pair.scene
    scene_output_dir.mkdir(parents=True, exist_ok=True)
    return scene_output_dir / f"{pair.video_id}_{pair.scene}_rayneo_meta_side_by_side.mp4"


def make_log_path(output_path: Path) -> Path:
    return output_path.with_suffix(".log")


def stitch_pair(
    pair: VideoPair,
    output_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    crf: int,
    preset: str,
    fps_source: str,
    overwrite: bool,
    dry_run: bool,
) -> None:
    output_path = make_output_path(output_dir, pair)
    log_path = make_log_path(output_path)
    if output_path.exists() and not overwrite:
        print(f"Skip existing output: {output_path}")
        return

    rayneo_info = ffprobe_video(pair.rayneo, ffprobe_bin, log_path=log_path)
    meta_info = ffprobe_video(pair.meta, ffprobe_bin, log_path=log_path)
    filter_complex = build_filter(rayneo_info, meta_info, fps_source)

    command = [
        ffmpeg_bin,
        "-hide_banner",
        "-y" if overwrite else "-n",
        "-i",
        str(pair.rayneo),
        "-i",
        str(pair.meta),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    run_command(command, log_path=log_path, dry_run=dry_run)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch paired RayNeo and Meta videos side by side."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Input dataset directory. Default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable.")
    parser.add_argument("--ffprobe", default="ffprobe", help="ffprobe executable.")
    parser.add_argument("--crf", type=int, default=18, help="x264 CRF; lower is better.")
    parser.add_argument("--preset", default="medium", help="x264 preset.")
    parser.add_argument(
        "--fps-source",
        choices=("rayneo", "meta", "none"),
        default="rayneo",
        help="Output FPS source. Default: rayneo.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only.")
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately when one pair fails. By default, continue and summarize failures.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if shutil.which(args.ffmpeg) is None:
        print(f"ffmpeg not found: {args.ffmpeg}", file=sys.stderr)
        return 1
    if shutil.which(args.ffprobe) is None:
        print(f"ffprobe not found: {args.ffprobe}", file=sys.stderr)
        return 1
    if not args.input_dir.is_dir():
        print(f"Input directory not found: {args.input_dir}", file=sys.stderr)
        return 1

    pairs = find_pairs(args.input_dir)
    if not pairs:
        print(f"No paired videos found under: {args.input_dir}", file=sys.stderr)
        return 1

    print(f"Found {len(pairs)} paired videos.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[VideoPair, Exception]] = []
    for pair in pairs:
        print(f"\n[{pair.scene}] {pair.video_id}")
        try:
            stitch_pair(
                pair=pair,
                output_dir=args.output_dir,
                ffmpeg_bin=args.ffmpeg,
                ffprobe_bin=args.ffprobe,
                crf=args.crf,
                preset=args.preset,
                fps_source=args.fps_source,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            failures.append((pair, exc))
            output_path = make_output_path(args.output_dir, pair)
            print(f"Failed: {pair.scene}/{pair.video_id}", file=sys.stderr)
            print(f"Log: {make_log_path(output_path)}", file=sys.stderr)
            print(f"Error: {exc}", file=sys.stderr)
            if args.stop_on_error:
                raise

    if failures:
        print("\nFailed pairs:", file=sys.stderr)
        for pair, exc in failures:
            output_path = make_output_path(args.output_dir, pair)
            print(
                f"- {pair.scene}/{pair.video_id}: {exc}; log={make_log_path(output_path)}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
