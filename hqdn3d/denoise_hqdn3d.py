#!/usr/bin/env python3
"""Run FFmpeg hqdn3d denoising for the RayNeo high-contrast CLAHE outputs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


DEFAULT_INPUT_DIR = Path(
    r"D:\jingchong\暗视频提亮和画质增强\logs\大光比场景"
    r"\clahe_rayneo_high_contrast_no_nlm_20260629_151200\videos"
)
DEFAULT_OUTPUT_ROOT = Path(r"D:\jingchong\暗视频提亮和画质增强\logs\大光比场景")
DEFAULT_FFMPEG = Path(
    r"D:\jingchong\download\Miniforge3\envs\dark-video-enhancement\Library\bin\ffmpeg.exe"
)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
CSV_FIELDS = [
    "video_id",
    "status",
    "input",
    "denoised_output",
    "comparison_output",
    "width",
    "height",
    "fps",
    "duration_seconds",
    "source_frames",
    "denoise_elapsed_seconds",
    "comparison_elapsed_seconds",
    "total_elapsed_seconds",
    "denoise_speed_x",
    "denoise_processing_fps",
    "hqdn3d_luma_spatial",
    "hqdn3d_chroma_spatial",
    "hqdn3d_luma_temporal",
    "hqdn3d_chroma_temporal",
    "filter",
    "codec",
    "preset",
    "crf",
    "audio_preserved",
    "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply FFmpeg's hqdn3d denoiser to enhanced videos, excluding comparison "
            "videos, and create before/after side-by-side comparisons plus logs."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--run-name",
        default=None,
        help="Output run folder name. Default: hqdn3d_rayneo_high_contrast_<timestamp>",
    )
    parser.add_argument("--ffmpeg", type=Path, default=DEFAULT_FFMPEG)
    parser.add_argument(
        "--ffprobe",
        type=Path,
        default=None,
        help="ffprobe path. Default: beside --ffmpeg, or ffprobe from PATH.",
    )
    parser.add_argument("--include-pattern", default="_clahe")
    parser.add_argument("--exclude-pattern", default="comparison")
    parser.add_argument("--suffix", default="_hqdn3d")
    parser.add_argument("--luma-spatial", type=float, default=4.0)
    parser.add_argument("--chroma-spatial", type=float, default=3.0)
    parser.add_argument("--luma-temporal", type=float, default=6.0)
    parser.add_argument("--chroma-temporal", type=float, default=4.5)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--codec", default="libx264")
    parser.add_argument("--no-audio", action="store_true", help="Do not copy audio streams.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {args.input_dir}")
    if args.crf < 0 or args.crf > 51:
        raise ValueError("--crf must be between 0 and 51")
    for field in ("luma_spatial", "chroma_spatial", "luma_temporal", "chroma_temporal"):
        if getattr(args, field) < 0:
            raise ValueError(f"--{field.replace('_', '-')} must be >= 0")


def resolve_executable(path_or_name: Path | str, fallback_name: str | None = None) -> str:
    candidate = Path(path_or_name)
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(str(path_or_name))
    if found:
        return found
    if fallback_name:
        found = shutil.which(fallback_name)
        if found:
            return found
    raise ValueError(f"Executable not found: {path_or_name}")


def resolve_ffprobe(args: argparse.Namespace, ffmpeg: str) -> str:
    if args.ffprobe:
        return resolve_executable(args.ffprobe)
    beside_ffmpeg = Path(ffmpeg).with_name("ffprobe.exe")
    if beside_ffmpeg.is_file():
        return str(beside_ffmpeg)
    return resolve_executable("ffprobe")


def run_capture(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, capture_output=True, check=False)


def ensure_hqdn3d_filter(ffmpeg: str) -> None:
    result = run_capture([ffmpeg, "-hide_banner", "-filters"])
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Unable to query ffmpeg filters")
    if " hqdn3d " not in result.stdout:
        raise RuntimeError("This FFmpeg build does not include the hqdn3d filter")


def make_run_dir(args: argparse.Namespace) -> Path:
    run_name = args.run_name or f"hqdn3d_rayneo_high_contrast_{datetime.now():%Y%m%d_%H%M%S}"
    return args.output_root / run_name


def discover_inputs(args: argparse.Namespace) -> list[Path]:
    include = args.include_pattern.lower()
    exclude = args.exclude_pattern.lower()
    videos: list[Path] = []
    for path in sorted(args.input_dir.iterdir()):
        lower_name = path.name.lower()
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if include and include not in lower_name:
            continue
        if exclude and exclude in lower_name:
            continue
        videos.append(path)
    return videos


def hqdn3d_filter(args: argparse.Namespace) -> str:
    return (
        "hqdn3d="
        f"{args.luma_spatial:g}:"
        f"{args.chroma_spatial:g}:"
        f"{args.luma_temporal:g}:"
        f"{args.chroma_temporal:g}"
    )


def video_id(path: Path) -> str:
    return path.name.split("_", 1)[0]


def output_path_for(input_path: Path, videos_dir: Path, suffix: str) -> Path:
    return videos_dir / f"{input_path.stem}{suffix}{input_path.suffix}"


def comparison_path_for(input_path: Path, videos_dir: Path, suffix: str) -> Path:
    return videos_dir / f"{input_path.stem}{suffix}_comparison{input_path.suffix}"


def parse_fraction(text: str) -> float:
    if not text or text == "0/0":
        return 0.0
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        denominator_f = float(denominator)
        return 0.0 if denominator_f == 0 else float(numerator) / denominator_f
    return float(text)


def probe_video(ffprobe: str, path: Path) -> dict[str, float | int | str]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    result = run_capture(command)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe failed for {path}")
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    fps = parse_fraction(stream.get("avg_frame_rate", "0/0"))
    duration = float(stream.get("duration") or 0.0)
    frame_text = stream.get("nb_frames")
    frames = int(frame_text) if frame_text and frame_text != "N/A" else int(round(duration * fps))
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "duration_seconds": duration,
        "source_frames": frames,
    }


def base_ffmpeg_command(args: argparse.Namespace) -> list[str]:
    return ["-y" if args.overwrite else "-n", "-hide_banner"]


def denoise_command(
    ffmpeg: str,
    input_path: Path,
    output_path: Path,
    filter_expr: str,
    args: argparse.Namespace,
) -> list[str]:
    command = [ffmpeg, *base_ffmpeg_command(args), "-i", str(input_path)]
    command.extend(["-map", "0:v:0"])
    if not args.no_audio:
        command.extend(["-map", "0:a?"])
    command.extend(
        [
            "-vf",
            filter_expr,
            "-c:v",
            args.codec,
            "-preset",
            args.preset,
            "-crf",
            str(args.crf),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if args.no_audio:
        command.append("-an")
    else:
        command.extend(["-c:a", "copy"])
    command.extend(["-movflags", "+faststart", str(output_path)])
    return command


def comparison_command(
    ffmpeg: str,
    input_path: Path,
    denoised_path: Path,
    comparison_path: Path,
    meta: dict[str, float | int | str],
    args: argparse.Namespace,
) -> list[str]:
    width = int(meta["width"])
    height = int(meta["height"])
    filter_complex = (
        f"[0:v]setpts=PTS-STARTPTS,scale={width}:{height},setsar=1[left];"
        f"[1:v]setpts=PTS-STARTPTS,scale={width}:{height},setsar=1[right];"
        "[left][right]hstack=inputs=2,format=yuv420p[v]"
    )
    command = [
        ffmpeg,
        *base_ffmpeg_command(args),
        "-i",
        str(input_path),
        "-i",
        str(denoised_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
    ]
    if not args.no_audio:
        command.extend(["-map", "0:a?"])
    command.extend(["-c:v", args.codec, "-preset", args.preset, "-crf", str(args.crf)])
    if args.no_audio:
        command.append("-an")
    else:
        command.extend(["-c:a", "copy"])
    command.extend(["-movflags", "+faststart", str(comparison_path)])
    return command


def run_logged(command: list[str], log_path: Path, dry_run: bool) -> tuple[int, float]:
    printable = subprocess.list2cmdline(command)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(printable + "\n")
        log.flush()
        print(printable, flush=True)
        start = time.perf_counter()
        if dry_run:
            log.write("[DRY RUN]\n")
            return 0, 0.0
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        elapsed = time.perf_counter() - start
        log.write(f"\nreturncode={process.returncode}, elapsed_seconds={elapsed:.3f}\n")
        return process.returncode, elapsed


def write_config(
    path: Path,
    args: argparse.Namespace,
    ffmpeg: str,
    ffprobe: str,
    filter_expr: str,
    inputs: list[Path],
) -> None:
    values = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_dir": str(args.input_dir.resolve()),
        "output_root": str(args.output_root.resolve()),
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "video_ids": " ".join(video_id(path) for path in inputs),
        "algorithm": "FFmpeg hqdn3d",
        "filter": filter_expr,
        "luma_spatial": args.luma_spatial,
        "chroma_spatial": args.chroma_spatial,
        "luma_temporal": args.luma_temporal,
        "chroma_temporal": args.chroma_temporal,
        "codec": args.codec,
        "preset": args.preset,
        "crf": args.crf,
        "audio_preserved": not args.no_audio,
        "comparison_layout": "left=before_denoise,right=after_hqdn3d",
        "include_pattern": args.include_pattern,
        "exclude_pattern": args.exclude_pattern,
        "dry_run": args.dry_run,
    }
    path.write_text(
        "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_text(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(text)


def row_for_failure(input_path: Path, error: str, args: argparse.Namespace, filter_expr: str) -> dict[str, object]:
    return {
        "video_id": video_id(input_path),
        "status": "failed",
        "input": str(input_path.resolve()),
        "filter": filter_expr,
        "hqdn3d_luma_spatial": args.luma_spatial,
        "hqdn3d_chroma_spatial": args.chroma_spatial,
        "hqdn3d_luma_temporal": args.luma_temporal,
        "hqdn3d_chroma_temporal": args.chroma_temporal,
        "codec": args.codec,
        "preset": args.preset,
        "crf": args.crf,
        "audio_preserved": not args.no_audio,
        "error": error,
    }


def main() -> int:
    args = parse_args()
    rows: list[dict[str, object]] = []
    try:
        validate_args(args)
        ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
        ffprobe = resolve_ffprobe(args, ffmpeg)
        ensure_hqdn3d_filter(ffmpeg)

        run_dir = make_run_dir(args)
        videos_dir = run_dir / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
        inputs = discover_inputs(args)
        if not inputs:
            raise RuntimeError("No matching input videos were found")

        filter_expr = hqdn3d_filter(args)
        run_log = run_dir / "run.log"
        results_csv = run_dir / "results.csv"
        config_txt = run_dir / "config.txt"
        write_config(config_txt, args, ffmpeg, ffprobe, filter_expr, inputs)

        total_start = time.perf_counter()
        print(f"Input directory: {args.input_dir.resolve()}")
        print(f"Run directory: {run_dir.resolve()}")
        print(f"Matched videos: {len(inputs)}")
        print(f"Filter: {filter_expr}")

        for index, input_path in enumerate(inputs, start=1):
            log_path = run_dir / f"{video_id(input_path)}.log"
            denoised_path = output_path_for(input_path, videos_dir, args.suffix)
            comparison_path = comparison_path_for(input_path, videos_dir, args.suffix)
            append_text(
                log_path,
                f"Input: {input_path.resolve()}\n"
                f"Denoised output: {denoised_path.resolve()}\n"
                f"Comparison output: {comparison_path.resolve()}\n"
                "Comparison layout: left=before denoise, right=after hqdn3d\n"
                f"Filter: {filter_expr}\n",
            )
            print(f"[{index}/{len(inputs)}] {input_path.name}")
            try:
                meta = probe_video(ffprobe, input_path)
                denoise_rc, denoise_elapsed = run_logged(
                    denoise_command(ffmpeg, input_path, denoised_path, filter_expr, args),
                    log_path,
                    args.dry_run,
                )
                if denoise_rc != 0:
                    raise RuntimeError(f"denoise ffmpeg exited with {denoise_rc}")

                comparison_rc, comparison_elapsed = run_logged(
                    comparison_command(
                        ffmpeg, input_path, denoised_path, comparison_path, meta, args
                    ),
                    log_path,
                    args.dry_run,
                )
                if comparison_rc != 0:
                    raise RuntimeError(f"comparison ffmpeg exited with {comparison_rc}")

                total_elapsed = denoise_elapsed + comparison_elapsed
                duration = float(meta["duration_seconds"])
                frames = int(meta["source_frames"])
                denoise_speed_x = duration / denoise_elapsed if denoise_elapsed > 0 else 0.0
                denoise_processing_fps = frames / denoise_elapsed if denoise_elapsed > 0 else 0.0
                row = {
                    "video_id": video_id(input_path),
                    "status": "success",
                    "input": str(input_path.resolve()),
                    "denoised_output": str(denoised_path.resolve()),
                    "comparison_output": str(comparison_path.resolve()),
                    "width": meta["width"],
                    "height": meta["height"],
                    "fps": f"{float(meta['fps']):.6f}",
                    "duration_seconds": f"{duration:.3f}",
                    "source_frames": frames,
                    "denoise_elapsed_seconds": f"{denoise_elapsed:.3f}",
                    "comparison_elapsed_seconds": f"{comparison_elapsed:.3f}",
                    "total_elapsed_seconds": f"{total_elapsed:.3f}",
                    "denoise_speed_x": f"{denoise_speed_x:.4f}",
                    "denoise_processing_fps": f"{denoise_processing_fps:.4f}",
                    "hqdn3d_luma_spatial": args.luma_spatial,
                    "hqdn3d_chroma_spatial": args.chroma_spatial,
                    "hqdn3d_luma_temporal": args.luma_temporal,
                    "hqdn3d_chroma_temporal": args.chroma_temporal,
                    "filter": filter_expr,
                    "codec": args.codec,
                    "preset": args.preset,
                    "crf": args.crf,
                    "audio_preserved": not args.no_audio,
                    "error": "",
                }
                append_text(
                    log_path,
                    f"[TIME] denoise_elapsed_seconds={denoise_elapsed:.3f}, "
                    f"comparison_elapsed_seconds={comparison_elapsed:.3f}, "
                    f"denoise_speed_x={denoise_speed_x:.4f}, "
                    f"denoise_processing_fps={denoise_processing_fps:.4f}\n"
                    f"[OK] Denoised: {denoised_path.resolve()}\n"
                    f"[OK] Comparison: {comparison_path.resolve()}\n",
                )
                rows.append(row)
            except Exception as exc:  # keep the batch report complete across files
                error = str(exc)
                append_text(log_path, f"[ERROR] {error}\n")
                rows.append(row_for_failure(input_path, error, args, filter_expr))
                print(f"Failed: {input_path.name}: {error}", file=sys.stderr)
                if not args.dry_run:
                    break
            finally:
                write_csv(results_csv, rows)

        batch_elapsed = time.perf_counter() - total_start
        append_text(run_log, f"batch_elapsed_seconds={batch_elapsed:.3f}\n")
        write_csv(results_csv, rows)
        print(f"Config: {config_txt.resolve()}")
        print(f"Results: {results_csv.resolve()}")
        print(f"Run log: {run_log.resolve()}")
        return 0 if rows and all(row.get("status") == "success" for row in rows) else 1
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
