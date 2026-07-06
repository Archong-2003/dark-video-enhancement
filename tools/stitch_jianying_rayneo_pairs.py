#!/usr/bin/env python3
"""Create side-by-side RayNeo/Jianying comparison videos with ffmpeg."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ORIGINAL_DIR = PROJECT_DIR / "data" / "rayneo_meta_comparison_20260625" / "大光比场景"
DEFAULT_ENHANCED_DIR = PROJECT_DIR / "data" / "剪映"
DEFAULT_LOGS_DIR = PROJECT_DIR / "logs"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}
TIMESTAMP_PATTERN = re.compile(r"_\d{8}_\d{6}$")


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    display_width: int
    display_height: int
    fps: Fraction | None
    rotation: int

    @property
    def encoded_size(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def display_size(self) -> str:
        return f"{self.display_width}x{self.display_height}"


@dataclass(frozen=True)
class VideoPair:
    video_id: str
    original: Path
    enhanced: Path


def format_command(command: list[str]) -> str:
    return " ".join(f'"{part}"' if " " in part else part for part in command)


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


def run_command(command: list[str], log_path: Path, dry_run: bool) -> None:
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


def parse_video_id(path: Path) -> str | None:
    match = re.match(r"^(\d{3})[_-]", path.name)
    if match:
        return match.group(1)
    if re.fullmatch(r"\d{3}", path.name):
        return path.name
    return None


def list_original_videos(directory: Path) -> dict[str, Path]:
    videos: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        video_id = parse_video_id(path)
        if video_id is None:
            print(f"Skip original without 3-digit id: {path}", file=sys.stderr)
            continue
        if video_id in videos:
            raise ValueError(f"Duplicate original video id {video_id} in {directory}")
        videos[video_id] = path
    return videos


def list_enhanced_videos(directory: Path) -> dict[str, Path]:
    videos: dict[str, Path] = {}
    for id_dir in sorted(directory.iterdir()):
        if not id_dir.is_dir():
            continue
        video_id = parse_video_id(id_dir)
        if video_id is None:
            print(f"Skip enhanced directory without 3-digit id: {id_dir}", file=sys.stderr)
            continue

        candidates = sorted(
            path
            for path in id_dir.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not candidates:
            print(f"Skip enhanced directory without video: {id_dir}", file=sys.stderr)
            continue
        if len(candidates) > 1:
            raise ValueError(f"Multiple enhanced videos for id {video_id}: {candidates}")
        videos[video_id] = candidates[0]
    return videos


def find_pairs(original_dir: Path, enhanced_dir: Path, video_ids: list[str] | None) -> list[VideoPair]:
    originals = list_original_videos(original_dir)
    enhanced = list_enhanced_videos(enhanced_dir)
    ids = video_ids if video_ids is not None else sorted(set(originals) & set(enhanced))

    pairs: list[VideoPair] = []
    for video_id in ids:
        if video_id not in originals:
            raise FileNotFoundError(f"Missing original video for id {video_id}")
        if video_id not in enhanced:
            raise FileNotFoundError(f"Missing Jianying video for id {video_id}")
        pairs.append(VideoPair(video_id, originals[video_id], enhanced[video_id]))
    return pairs


def ffprobe_video(path: Path, ffprobe_bin: str, log_path: Path | None = None) -> VideoInfo:
    command = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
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

    width = int(stream["width"])
    height = int(stream["height"])
    rotation = parse_rotation(stream)
    normalized_rotation = abs(rotation) % 360
    if normalized_rotation in {90, 270}:
        display_width, display_height = height, width
    else:
        display_width, display_height = width, height

    return VideoInfo(
        width=width,
        height=height,
        display_width=display_width,
        display_height=display_height,
        fps=fps,
        rotation=rotation,
    )


def parse_rotation(stream: dict) -> int:
    tags = stream.get("tags") or {}
    rotate = tags.get("rotate")
    if rotate not in (None, ""):
        try:
            return int(float(rotate))
        except ValueError:
            pass

    for side_data in stream.get("side_data_list") or []:
        rotation = side_data.get("rotation")
        if rotation not in (None, ""):
            try:
                return int(float(rotation))
            except ValueError:
                continue
    return 0


def build_filter(original_info: VideoInfo) -> str:
    fps = ""
    if original_info.fps is not None:
        fps = f",fps={original_info.fps.numerator}/{original_info.fps.denominator}"

    # Use the original video's displayed size as the pane size. RayNeo originals
    # can be landscape-coded with a +/-90 degree display matrix, while Jianying
    # exports the same image as portrait-coded pixels without that matrix.
    pane_width = original_info.display_width
    pane_height = original_info.display_height

    left = (
        "[0:v]setpts=PTS-STARTPTS,setsar=1,"
        f"scale={pane_width}:{pane_height}:force_original_aspect_ratio=decrease,"
        f"pad={pane_width}:{pane_height}:(ow-iw)/2:(oh-ih)/2:black"
        "[left]"
    )
    right = (
        "[1:v]setpts=PTS-STARTPTS,setsar=1,"
        f"scale={pane_width}:{pane_height}:force_original_aspect_ratio=decrease,"
        f"pad={pane_width}:{pane_height}:(ow-iw)/2:(oh-ih)/2:black"
        "[right]"
    )
    stack = (
        "[left][right]"
        f"xstack=inputs=2:layout=0_0|w0_0:fill=black:shortest=1{fps}[v]"
    )
    return f"{left};{right};{stack}"


def make_output_path(output_dir: Path, pair: VideoPair) -> Path:
    return output_dir / f"{pair.video_id}_rayneo_jianying_side_by_side.mp4"


def add_timestamp_to_output_dir(output_dir: Path, timestamp: str) -> Path:
    if TIMESTAMP_PATTERN.search(output_dir.name):
        return output_dir
    return output_dir.with_name(f"{output_dir.name}_{timestamp}")


def write_config(output_dir: Path, pairs: list[VideoPair], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.txt"
    with config_path.open("w", encoding="utf-8", errors="replace") as config:
        config.write(f"timestamp={datetime.now().astimezone().isoformat(timespec='seconds')}\n")
        config.write(f"original_dir={args.original_dir}\n")
        config.write(f"enhanced_dir={args.enhanced_dir}\n")
        config.write(f"output_dir={output_dir}\n")
        config.write(f"video_ids={' '.join(pair.video_id for pair in pairs)}\n")
        config.write("layout=left_original_right_jianying\n")
        config.write("pane_size=original_video_display_resolution\n")
        config.write("fps_source=original_video\n")
        config.write(f"crf={args.crf}\n")
        config.write(f"preset={args.preset}\n")
        config.write(f"ffmpeg={args.ffmpeg}\n")
        config.write(f"ffprobe={args.ffprobe}\n")


def stitch_pair(
    pair: VideoPair,
    output_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    crf: int,
    preset: str,
    overwrite: bool,
    dry_run: bool,
) -> None:
    output_path = make_output_path(output_dir, pair)
    log_path = output_path.with_suffix(".log")
    if output_path.exists() and not overwrite:
        print(f"Skip existing output: {output_path}")
        return

    original_info = ffprobe_video(pair.original, ffprobe_bin, log_path=log_path)
    enhanced_info = ffprobe_video(pair.enhanced, ffprobe_bin, log_path=log_path)
    print(
        "Original video: "
        f"encoded={original_info.encoded_size}, "
        f"display={original_info.display_size}, "
        f"rotation={original_info.rotation}"
    )
    print(
        "Jianying video: "
        f"encoded={enhanced_info.encoded_size}, "
        f"display={enhanced_info.display_size}, "
        f"rotation={enhanced_info.rotation}"
    )
    print(f"Pane size: {original_info.display_size}")
    filter_complex = build_filter(original_info)
    command = [
        ffmpeg_bin,
        "-hide_banner",
        "-y" if overwrite else "-n",
        "-i",
        str(pair.original),
        "-i",
        str(pair.enhanced),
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
    default_output_dir = DEFAULT_LOGS_DIR / "jianying_rayneo_high_contrast_side_by_side"
    parser = argparse.ArgumentParser(
        description="Stitch RayNeo originals and Jianying enhanced videos side by side."
    )
    parser.add_argument(
        "--original-dir",
        type=Path,
        default=DEFAULT_ORIGINAL_DIR,
        help=f"RayNeo original video directory. Default: {DEFAULT_ORIGINAL_DIR}",
    )
    parser.add_argument(
        "--enhanced-dir",
        type=Path,
        default=DEFAULT_ENHANCED_DIR,
        help=f"Jianying enhanced video root directory. Default: {DEFAULT_ENHANCED_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help=(
            "Output run directory prefix. A timestamp suffix is appended automatically. "
            f"Default: {default_output_dir}"
        ),
    )
    parser.add_argument(
        "--video-ids",
        nargs="+",
        help="Optional 3-digit video ids to process, for example: --video-ids 001 004 006 023",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable.")
    parser.add_argument("--ffprobe", default="ffprobe", help="ffprobe executable.")
    parser.add_argument("--crf", type=int, default=18, help="x264 CRF; lower is better.")
    parser.add_argument("--preset", default="medium", help="x264 preset.")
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
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir = add_timestamp_to_output_dir(args.output_dir, run_timestamp)

    if shutil.which(args.ffmpeg) is None and not Path(args.ffmpeg).is_file():
        print(f"ffmpeg not found: {args.ffmpeg}", file=sys.stderr)
        return 1
    if shutil.which(args.ffprobe) is None and not Path(args.ffprobe).is_file():
        print(f"ffprobe not found: {args.ffprobe}", file=sys.stderr)
        return 1
    if not args.original_dir.is_dir():
        print(f"Original directory not found: {args.original_dir}", file=sys.stderr)
        return 1
    if not args.enhanced_dir.is_dir():
        print(f"Jianying directory not found: {args.enhanced_dir}", file=sys.stderr)
        return 1

    video_ids = None
    if args.video_ids is not None:
        video_ids = [str(video_id).zfill(3) for video_id in args.video_ids]

    pairs = find_pairs(args.original_dir, args.enhanced_dir, video_ids)
    if not pairs:
        print("No paired videos found.", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_config(args.output_dir, pairs, args)
    print(f"Found {len(pairs)} paired videos.")
    print(f"Output directory: {args.output_dir}")

    failures: list[tuple[VideoPair, Exception]] = []
    for pair in pairs:
        print(f"\n[{pair.video_id}]")
        print(f"Original: {pair.original}")
        print(f"Jianying: {pair.enhanced}")
        try:
            stitch_pair(
                pair=pair,
                output_dir=args.output_dir,
                ffmpeg_bin=args.ffmpeg,
                ffprobe_bin=args.ffprobe,
                crf=args.crf,
                preset=args.preset,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            failures.append((pair, exc))
            print(f"Failed: {pair.video_id}: {exc}", file=sys.stderr)
            if args.stop_on_error:
                raise

    if failures:
        print("\nFailed pairs:", file=sys.stderr)
        for pair, exc in failures:
            print(f"- {pair.video_id}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
