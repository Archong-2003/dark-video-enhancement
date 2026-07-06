# !/usr/bin/env python3
"""Collect metadata and sampled brightness statistics for videos."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
    ".wmv",
    ".flv",
    ".webm",
    ".ts",
    ".mts",
    ".m2ts",
}

LOSSLESS_CODECS = {
    "ffv1",
    "huffyuv",
    "ffvhuff",
    "lagarith",
    "utvideo",
    "rawvideo",
}

LOSSY_CODECS = {
    "h264",
    "hevc",
    "av1",
    "vp8",
    "vp9",
    "mpeg1video",
    "mpeg2video",
    "mpeg4",
    "mjpeg",
    "theora",
    "wmv1",
    "wmv2",
    "wmv3",
    "vc1",
}

CSV_FIELDS = [
    "文件名",
    "相对路径",
    "文件大小_MB",
    "封装格式",
    "时长_秒",
    "平均帧率_fps",
    "总帧数",
    "总帧数来源",
    "分辨率",
    "像素格式",
    "位深",
    "视频编码",
    "视频平均码率_Mbps",
    "压缩类型_推断",
    "亮度抽样帧数",
    "平均亮度_0至255",
    "暗像素比例_百分比",
    "错误信息",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="统计视频元数据，并通过均匀抽帧估计亮度。"
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=PROJECT_DIR / "data",
        help="视频目录，默认：data",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=PROJECT_DIR / "data" / "video_info.csv",
        help="输出 CSV 路径，默认：data/video_info.csv",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="每个视频均匀抽取的亮度统计帧数，默认：20",
    )
    parser.add_argument(
        "--dark-threshold",
        type=int,
        default=50,
        help="灰度值低于该值的像素视为暗像素，默认：50",
    )
    return parser.parse_args()


def run_ffprobe(video_path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=codec_name,width,height,pix_fmt,bits_per_raw_sample,"
            "avg_frame_rate,r_frame_rate,nb_frames,duration,"
            "bit_rate:format=format_name,duration,bit_rate"
        ),
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.strip() or "ffprobe 执行失败"
        raise RuntimeError(message)
    return json.loads(result.stdout)


def to_float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def parse_frame_rate(value: Any) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        rate = float(Fraction(str(value)))
        return rate if math.isfinite(rate) and rate > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def infer_bit_depth(stream: dict[str, Any]) -> int | str:
    raw_depth = stream.get("bits_per_raw_sample")
    if raw_depth not in (None, "", "0"):
        try:
            return int(raw_depth)
        except (TypeError, ValueError):
            pass

    pixel_format = str(stream.get("pix_fmt") or "").lower()
    for depth in (16, 14, 12, 10, 9):
        if str(depth) in pixel_format:
            return depth
    if pixel_format:
        return 8
    return ""


def infer_compression(codec_name: str) -> str:
    codec = codec_name.lower()
    if codec in LOSSLESS_CODECS:
        return "无损"
    if codec in LOSSY_CODECS:
        return "通常为有损"
    return "未知"


def get_brightness_stats(
    video_path: Path, requested_samples: int, dark_threshold: int
) -> tuple[int, float | None, float | None]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV 无法打开视频")

    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise RuntimeError("OpenCV 无法读取总帧数")

        sample_count = min(requested_samples, frame_count)
        positions = np.linspace(0, frame_count - 1, sample_count, dtype=np.int64)
        brightness_sum = 0.0
        dark_pixel_count = 0
        pixel_count = 0
        valid_samples = 0

        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            success, frame = capture.read()
            if not success:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness_sum += float(gray.sum(dtype=np.float64))
            dark_pixel_count += int(np.count_nonzero(gray < dark_threshold))
            pixel_count += gray.size
            valid_samples += 1

        if valid_samples == 0 or pixel_count == 0:
            raise RuntimeError("未成功读取任何抽样帧")

        mean_brightness = brightness_sum / pixel_count
        dark_ratio = dark_pixel_count / pixel_count * 100
        return valid_samples, mean_brightness, dark_ratio
    finally:
        capture.release()


def collect_one(
    video_path: Path,
    input_dir: Path,
    samples: int,
    dark_threshold: int,
) -> dict[str, Any]:
    row = {field: "" for field in CSV_FIELDS}
    row["文件名"] = video_path.name
    row["相对路径"] = str(video_path.relative_to(input_dir))
    row["文件大小_MB"] = round(video_path.stat().st_size / (1024 * 1024), 3)
    errors: list[str] = []

    try:
        probe = run_ffprobe(video_path)
        streams = probe.get("streams") or []
        stream = streams[0] if streams else {}
        format_info = probe.get("format") or {}

        duration = to_float(stream.get("duration")) or to_float(
            format_info.get("duration")
        )
        frame_rate = parse_frame_rate(stream.get("avg_frame_rate"))
        if frame_rate is None:
            frame_rate = parse_frame_rate(stream.get("r_frame_rate"))

        exact_frames = stream.get("nb_frames")
        if exact_frames not in (None, "", "N/A"):
            total_frames = int(exact_frames)
            frame_source = "ffprobe"
        elif duration is not None and frame_rate is not None:
            total_frames = round(duration * frame_rate)
            frame_source = "估算"
        else:
            total_frames = ""
            frame_source = "未知"

        bit_rate = to_float(stream.get("bit_rate")) or to_float(
            format_info.get("bit_rate")
        )
        width = stream.get("width") or ""
        height = stream.get("height") or ""
        codec_name = str(stream.get("codec_name") or "")

        row.update(
            {
                "封装格式": format_info.get("format_name", ""),
                "时长_秒": round(duration, 3) if duration is not None else "",
                "平均帧率_fps": (
                    round(frame_rate, 3) if frame_rate is not None else ""
                ),
                "总帧数": total_frames,
                "总帧数来源": frame_source,
                "分辨率": f"{width}x{height}" if width and height else "",
                "像素格式": stream.get("pix_fmt", ""),
                "位深": infer_bit_depth(stream),
                "视频编码": codec_name,
                "视频平均码率_Mbps": (
                    round(bit_rate / 1_000_000, 3) if bit_rate is not None else ""
                ),
                "压缩类型_推断": infer_compression(codec_name),
            }
        )
    except Exception as exc:
        errors.append(f"元数据：{exc}")

    try:
        valid_samples, mean_brightness, dark_ratio = get_brightness_stats(
            video_path, samples, dark_threshold
        )
        row["亮度抽样帧数"] = valid_samples
        row["平均亮度_0至255"] = round(mean_brightness, 3)
        row["暗像素比例_百分比"] = round(dark_ratio, 3)
    except Exception as exc:
        errors.append(f"亮度：{exc}")

    row["错误信息"] = "；".join(errors)
    return row


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_path = args.output.resolve()

    if shutil.which("ffprobe") is None:
        print(
            "错误：未找到 ffprobe。请先在 Conda 环境中安装 ffmpeg。",
            file=sys.stderr,
        )
        return 2
    if not input_dir.is_dir():
        print(f"错误：目录不存在：{input_dir}", file=sys.stderr)
        return 2
    if args.samples <= 0:
        print("错误：--samples 必须大于 0", file=sys.stderr)
        return 2
    if not 0 <= args.dark_threshold <= 255:
        print("错误：--dark-threshold 必须位于 0 到 255 之间", file=sys.stderr)
        return 2

    videos = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        print(f"未找到视频文件：{input_dir}")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for index, video_path in enumerate(videos, start=1):
            print(f"[{index}/{len(videos)}] {video_path.name}")
            writer.writerow(
                collect_one(
                    video_path,
                    input_dir,
                    args.samples,
                    args.dark_threshold,
                )
            )
            csv_file.flush()

    print(f"统计完成：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
