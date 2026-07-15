#!/usr/bin/env python3
"""Create aligned RayNeo/Meta side-by-side videos using CSV offsets."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "rayneo_meta_comparison_20260625"
DEFAULT_ALIGNMENT_CSV = PROJECT_DIR / "tools" / "rayneo_meta_alignment.csv"
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR / "paired_side_by_side_aligned"
DEFAULT_FFMPEG = "ffmpeg"
DEFAULT_FFPROBE = "ffprobe"


@dataclass(frozen=True)
class VideoInfo:
    fps: Fraction | None


@dataclass(frozen=True)
class AlignmentRow:
    video_id: str
    scene: str
    rayneo_file: Path
    meta_file: Path
    meta_trim_start_s: float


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


def parse_video_id(path_text: str) -> str | None:
    match = re.match(r"^(\d{3})[_-]", Path(path_text).name)
    return match.group(1) if match else None


def project_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_DIR / path


def load_alignment_rows(csv_path: Path) -> list[AlignmentRow]:
    rows: list[AlignmentRow] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            video_id = row.get("id") or parse_video_id(row["rayneo_file"])
            if video_id is None:
                raise ValueError(f"Cannot parse video id from row: {row}")

            trim_text = row.get("estimated_meta_trim_start_s", "")
            if trim_text == "":
                raise ValueError(f"Missing trim offset for video {video_id}")

            rows.append(
                AlignmentRow(
                    video_id=video_id,
                    scene=row.get("scene", ""),
                    rayneo_file=project_path(row["rayneo_file"]),
                    meta_file=project_path(row["meta_file"]),
                    meta_trim_start_s=float(trim_text),
                )
            )
    return sorted(rows, key=lambda item: item.video_id)


def ffprobe_video(path: Path, ffprobe_bin: str, log_path: Path | None = None) -> VideoInfo:
    command = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    output = run_capture(command, log_path=log_path)
    streams = json.loads(output).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found: {path}")

    fps_text = streams[0].get("r_frame_rate", "0/0")
    try:
        fps = Fraction(fps_text)
        if fps.numerator == 0 or fps.denominator == 0:
            fps = None
    except (ValueError, ZeroDivisionError):
        fps = None
    return VideoInfo(fps=fps)


def fps_filter(video_info: VideoInfo, fps_source: str) -> str:
    if fps_source == "none" or video_info.fps is None:
        return ""
    fps = video_info.fps
    return f",fps={fps.numerator}/{fps.denominator}"


def build_filter(
    rayneo_info: VideoInfo,
    meta_info: VideoInfo,
    fps_source: str,
    meta_trim_start_s: float,
) -> str:
    fps_video = rayneo_info if fps_source == "rayneo" else meta_info
    output_fps = fps_filter(fps_video, fps_source)
    trim = f"{meta_trim_start_s:.3f}".rstrip("0").rstrip(".")

    left = "[0:v]setpts=PTS-STARTPTS,setsar=1[left]"
    right = (
        f"[1:v]trim=start={trim},setpts=PTS-STARTPTS,"
        "setsar=1[right]"
    )
    stack = (
        "[left][right]"
        f"xstack=inputs=2:layout=0_0|w0_0:fill=black:shortest=1"
        f"{output_fps}[v]"
    )
    return f"{left};{right};{stack}"


def make_output_path(output_dir: Path, item: AlignmentRow) -> Path:
    scene = item.scene or "unknown_scene"
    scene_output_dir = output_dir / scene
    scene_output_dir.mkdir(parents=True, exist_ok=True)
    return scene_output_dir / f"{item.video_id}_{scene}_rayneo_meta_aligned.mp4"


def make_log_path(output_path: Path) -> Path:
    return output_path.with_suffix(".log")


def stitch_one(
    item: AlignmentRow,
    output_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    crf: int,
    preset: str,
    fps_source: str,
    overwrite: bool,
    dry_run: bool,
) -> None:
    if not item.rayneo_file.is_file():
        raise FileNotFoundError(item.rayneo_file)
    if not item.meta_file.is_file():
        raise FileNotFoundError(item.meta_file)

    output_path = make_output_path(output_dir, item)
    log_path = make_log_path(output_path)
    if output_path.exists() and not overwrite:
        print(f"Skip existing output: {output_path}")
        return

    rayneo_info = ffprobe_video(item.rayneo_file, ffprobe_bin, log_path)
    meta_info = ffprobe_video(item.meta_file, ffprobe_bin, log_path)
    filter_complex = build_filter(
        rayneo_info=rayneo_info,
        meta_info=meta_info,
        fps_source=fps_source,
        meta_trim_start_s=item.meta_trim_start_s,
    )

    command = [
        ffmpeg_bin,
        "-hide_banner",
        "-y" if overwrite else "-n",
        "-i",
        str(item.rayneo_file),
        "-i",
        str(item.meta_file),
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
    run_command(command, log_path, dry_run)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch RayNeo/Meta videos side by side after trimming Meta offsets."
    )
    parser.add_argument(
        "--alignment-csv",
        type=Path,
        default=DEFAULT_ALIGNMENT_CSV,
        help=f"Alignment CSV. Default: {DEFAULT_ALIGNMENT_CSV}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG)
    parser.add_argument("--ffprobe", default=DEFAULT_FFPROBE)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument(
        "--fps-source",
        choices=("rayneo", "meta", "none"),
        default="rayneo",
        help="Output FPS source. Default: rayneo.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ffmpeg_bin = str(args.ffmpeg)
    ffprobe_bin = str(args.ffprobe)

    if shutil.which(ffmpeg_bin) is None and not Path(ffmpeg_bin).is_file():
        print(f"ffmpeg not found: {ffmpeg_bin}", file=sys.stderr)
        return 1
    if shutil.which(ffprobe_bin) is None and not Path(ffprobe_bin).is_file():
        print(f"ffprobe not found: {ffprobe_bin}", file=sys.stderr)
        return 1
    if not args.alignment_csv.is_file():
        print(f"Alignment CSV not found: {args.alignment_csv}", file=sys.stderr)
        return 1

    rows = load_alignment_rows(args.alignment_csv)
    if not rows:
        print(f"No rows found in: {args.alignment_csv}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(rows)} aligned pairs.")
    print(f"Output directory: {args.output_dir}")

    failures: list[tuple[AlignmentRow, Exception]] = []
    for item in rows:
        print(
            f"\n[{item.scene}] {item.video_id}: "
            f"trim Meta start={item.meta_trim_start_s:.2f}s"
        )
        try:
            stitch_one(
                item=item,
                output_dir=args.output_dir,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                crf=args.crf,
                preset=args.preset,
                fps_source=args.fps_source,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            failures.append((item, exc))
            output_path = make_output_path(args.output_dir, item)
            print(f"Failed: {item.scene}/{item.video_id}", file=sys.stderr)
            print(f"Log: {make_log_path(output_path)}", file=sys.stderr)
            print(f"Error: {exc}", file=sys.stderr)
            if args.stop_on_error:
                raise

    if failures:
        print("\nFailed pairs:", file=sys.stderr)
        for item, exc in failures:
            output_path = make_output_path(args.output_dir, item)
            print(
                f"- {item.scene}/{item.video_id}: {exc}; "
                f"log={make_log_path(output_path)}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
