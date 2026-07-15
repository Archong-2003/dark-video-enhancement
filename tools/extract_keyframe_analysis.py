#!/usr/bin/env python3
"""Extract key frames and make comparison grids for enhancement experiments."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "rayneo_meta_comparison_20260625"
LOGS_DIR = PROJECT_DIR / "logs"
OUTPUT_DIR = LOGS_DIR / "关键帧分析"
ALIGNMENT_CSV = PROJECT_DIR / "tools" / "rayneo_meta_alignment.csv"
FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
HIGH_CONTRAST_LOGS_DIR = LOGS_DIR / "大光比场景"

VIDEO_IDS = ["001", "004", "006", "023"]
ALL_METHOD_TIMEPOINTS = {"t50": 0.50}
BASELINE_TIMEPOINTS = {"t25": 0.25, "t50": 0.50, "t75": 0.75}

METHOD_RUNS = {
    "gamma_clahe": HIGH_CONTRAST_LOGS_DIR
    / "CLAHE"
    / "clahe_rayneo_high_contrast_no_nlm_20260629_151200"
    / "videos",
    "zero_dce_pp": HIGH_CONTRAST_LOGS_DIR
    / "Zero-DCE++"
    / "zero_dce_pp_rayneo_high_contrast_20260629_162014"
    / "videos",
    "sci_easy": HIGH_CONTRAST_LOGS_DIR
    / "SCI-CVPR"
    / "sci_cvpr_easy_20260701_134711"
    / "videos",
    "iat": HIGH_CONTRAST_LOGS_DIR
    / "IAT"
    / "iat_rayneo_high_contrast_enhance_20260701_151022"
    / "videos",
    "lol": HIGH_CONTRAST_LOGS_DIR
    / "NightImageEnhancement"
    / "night_enhancement_LOL_20260630_143157"
    / "videos",
    "retinexformer": HIGH_CONTRAST_LOGS_DIR
    / "RetinexFormer"
    / "retinexformer_rayneo_high_contrast_lolv2real_20260702_145913"
    / "videos",
}

METHOD_LABELS = {
    "original": "Original",
    "gamma_clahe": "Gamma + CLAHE",
    "zero_dce_pp": "Zero-DCE++",
    "sci_easy": "SCI easy",
    "iat": "IAT",
    "lol": "LOL",
    "retinexformer": "RetinexFormer",
    "meta": "Meta",
}

ALL_METHODS = [
    "original",
    "gamma_clahe",
    "zero_dce_pp",
    "sci_easy",
    "iat",
    "lol",
    "retinexformer",
    "meta",
]
BASELINE_METHODS = ["original", "gamma_clahe", "zero_dce_pp", "sci_easy", "meta"]
HQDN3D_METHOD_RUNS = {
    "gamma_clahe": HIGH_CONTRAST_LOGS_DIR
    / "CLAHE"
    / "clahe_rayneo_high_contrast_no_nlm_20260629_151200"
    / "videos",
    "hqdn3d_4_3_6_4_5": HIGH_CONTRAST_LOGS_DIR
    / "HQDN3D"
    / "hqdn3d_rayneo_high_contrast_20260708_153217"
    / "videos",
    "hqdn3d_50_25_25_25": HIGH_CONTRAST_LOGS_DIR
    / "HQDN3D"
    / "hqdn3d_rayneo_high_contrast_20260708_171717"
    / "videos",
    "hqdn3d_100_100_25_25": HIGH_CONTRAST_LOGS_DIR
    / "HQDN3D"
    / "hqdn3d_rayneo_high_contrast_20260708_165508"
    / "videos",
}
HQDN3D_METHOD_LABELS = {
    "original": "Original",
    "gamma_clahe": "CLAHE",
    "hqdn3d_4_3_6_4_5": "HQDN3D 4:3:6",
    "hqdn3d_50_25_25_25": "HQDN3D 50:25",
    "hqdn3d_100_100_25_25": "HQDN3D 100:100",
}
HQDN3D_METHODS = [
    "original",
    "gamma_clahe",
    "hqdn3d_4_3_6_4_5",
    "hqdn3d_50_25_25_25",
    "hqdn3d_100_100_25_25",
]


@dataclass(frozen=True)
class VideoPair:
    video_id: str
    scene: str
    rayneo_file: Path
    meta_file: Path
    meta_trim_start_s: float


def project_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_DIR / path


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=True, text=True, encoding="utf-8", errors="replace", capture_output=True)


def ffprobe_json(video: Path, entries: str) -> dict:
    result = run_command(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entries,
            "-of",
            "json",
            str(video),
        ]
    )
    return json.loads(result.stdout)


def get_duration_s(video: Path) -> float:
    result = run_command(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video),
        ]
    )
    value = result.stdout.strip()
    if not value or value.upper() == "N/A":
        raise ValueError(f"Duration is not available: {video}")
    return float(value)


def load_alignment_rows(csv_path: Path) -> dict[str, VideoPair]:
    pairs: dict[str, VideoPair] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_id = row["id"].zfill(3)
            pairs[video_id] = VideoPair(
                video_id=video_id,
                scene=row["scene"],
                rayneo_file=project_path(row["rayneo_file"]),
                meta_file=project_path(row["meta_file"]),
                meta_trim_start_s=float(row["estimated_meta_trim_start_s"]),
            )
    return pairs


def find_method_video(video_id: str, method: str, pair: VideoPair) -> Path:
    if method == "original":
        return pair.rayneo_file
    if method == "meta":
        return pair.meta_file

    method_dir = METHOD_RUNS[method]
    candidates = sorted(
        p
        for p in method_dir.glob(f"{video_id}_*.mp4")
        if "comparison" not in p.name.lower()
        and "compare" not in p.name.lower()
        and "side_by" not in p.name.lower()
    )
    if not candidates:
        raise FileNotFoundError(f"No video found for {video_id} {method} in {method_dir}")
    return candidates[0]


def find_hqdn3d_method_video(video_id: str, method: str, pair: VideoPair) -> Path:
    if method == "original":
        return pair.rayneo_file

    method_dir = HQDN3D_METHOD_RUNS[method]
    candidates = sorted(
        p
        for p in method_dir.glob(f"{video_id}_*.mp4")
        if "comparison" not in p.name.lower()
        and "compare" not in p.name.lower()
        and "side_by" not in p.name.lower()
    )
    if not candidates:
        raise FileNotFoundError(f"No HQDN3D comparison video found for {video_id} {method} in {method_dir}")
    return candidates[0]


def clamp_time(time_s: float, duration_s: float) -> float:
    if duration_s <= 0.2:
        return 0.0
    return max(0.0, min(time_s, duration_s - 0.1))


def extract_frame(video: Path, time_s: float, output: Path, overwrite: bool) -> None:
    if output.exists() and not overwrite:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            str(FFMPEG),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{time_s:.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(output),
        ]
    )


def resize_and_pad(image: np.ndarray, width: int, height: int) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def make_tile(image_path: Path, label: str, cell_w: int, cell_h: int, header_h: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    body = resize_and_pad(image, cell_w, cell_h)
    header = np.full((header_h, cell_w, 3), 32, dtype=np.uint8)
    cv2.putText(
        header,
        label,
        (12, int(header_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([header, body])


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    if not ok:
        raise ValueError(f"Failed to encode image: {path}")
    encoded.tofile(str(path))


def make_grid(
    image_paths: list[Path],
    labels: list[str],
    output: Path,
    cols: int,
    cell_w: int,
    cell_h: int,
    header_h: int,
) -> None:
    tiles = [
        make_tile(image_path, label, cell_w=cell_w, cell_h=cell_h, header_h=header_h)
        for image_path, label in zip(image_paths, labels)
    ]
    rows = []
    for start in range(0, len(tiles), cols):
        row_tiles = tiles[start : start + cols]
        if len(row_tiles) < cols:
            blank = np.full_like(tiles[0], 245)
            row_tiles.extend([blank] * (cols - len(row_tiles)))
        rows.append(np.hstack(row_tiles))
    write_image(output, np.vstack(rows))


def make_overview(
    row_image_paths: list[list[Path]],
    labels: list[str],
    row_labels: list[str],
    output: Path,
    cell_w: int,
    cell_h: int,
    header_h: int,
    row_label_w: int = 70,
) -> None:
    rows = []
    for row_label, image_paths in zip(row_labels, row_image_paths):
        tiles = [
            make_tile(image_path, label, cell_w=cell_w, cell_h=cell_h, header_h=header_h)
            for image_path, label in zip(image_paths, labels)
        ]
        row_label_img = np.full((cell_h + header_h, row_label_w, 3), 32, dtype=np.uint8)
        cv2.putText(
            row_label_img,
            row_label,
            (8, int((cell_h + header_h) * 0.53)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        rows.append(np.hstack([row_label_img, *tiles]))
    write_image(output, np.vstack(rows))


def read_image_native(image_path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return image


def pad_native(image: np.ndarray, width: int, height: int) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    if src_w > width or src_h > height:
        raise ValueError("Native grid never scales images; target cell must be at least source size.")
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - src_w) // 2
    y = (height - src_h) // 2
    canvas[y : y + src_h, x : x + src_w] = image
    return canvas


def make_native_grid(image_rows: list[list[Path]], output: Path) -> None:
    """Make a tight grid without scaling source images.

    Each source frame keeps its native pixel size. If images in the same row or
    column have different dimensions, smaller images are centered on black
    padding so that the grid remains rectangular.
    """
    if not image_rows or not image_rows[0]:
        raise ValueError("No images provided for native grid.")
    decoded_rows = [[read_image_native(path) for path in row] for row in image_rows]
    col_count = max(len(row) for row in decoded_rows)
    col_widths = [0] * col_count
    row_heights: list[int] = []
    for row in decoded_rows:
        row_heights.append(max(image.shape[0] for image in row))
        for col_idx, image in enumerate(row):
            col_widths[col_idx] = max(col_widths[col_idx], image.shape[1])

    rendered_rows = []
    for row_idx, row in enumerate(decoded_rows):
        rendered_cells = []
        for col_idx in range(col_count):
            if col_idx < len(row):
                rendered_cells.append(pad_native(row[col_idx], col_widths[col_idx], row_heights[row_idx]))
            else:
                rendered_cells.append(np.zeros((row_heights[row_idx], col_widths[col_idx], 3), dtype=np.uint8))
        rendered_rows.append(np.hstack(rendered_cells))
    write_image(output, np.vstack(rendered_rows))


def ensure_frames_exist(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(f"Native mode expects existing single-frame images. Missing:\n{joined}")


def process_native_video(pair: VideoPair, output_dir: Path) -> list[dict[str, str]]:
    video_dir_name = f"{pair.video_id}_{pair.scene}"
    rows: list[dict[str, str]] = []

    all_root = output_dir / "全方法初筛" / video_dir_name
    all_time = "t50"
    all_paths = [all_root / all_time / f"{method}.jpg" for method in ALL_METHODS]
    ensure_frames_exist(all_paths)
    all_grid_native = all_root / f"{pair.video_id}_{all_time}_all_methods_grid_native.jpg"
    make_native_grid([all_paths[:4], all_paths[4:]], all_grid_native)
    rows.append(
        {
            "section": "all_methods_native",
            "id": pair.video_id,
            "scene": pair.scene,
            "timepoint": all_time,
            "output": str(all_grid_native),
        }
    )

    baseline_root = output_dir / "baseline对比" / video_dir_name
    overview_rows: list[list[Path]] = []
    for time_label in BASELINE_TIMEPOINTS:
        row_paths = [baseline_root / time_label / f"{method}.jpg" for method in BASELINE_METHODS]
        ensure_frames_exist(row_paths)
        row_output_native = baseline_root / f"{pair.video_id}_{time_label}_baseline_row_native.jpg"
        make_native_grid([row_paths], row_output_native)
        overview_rows.append(row_paths)
        rows.append(
            {
                "section": "baseline_row_native",
                "id": pair.video_id,
                "scene": pair.scene,
                "timepoint": time_label,
                "output": str(row_output_native),
            }
        )

    overview_native = baseline_root / f"{pair.video_id}_baseline_overview_native.jpg"
    make_native_grid(overview_rows, overview_native)
    rows.append(
        {
            "section": "baseline_overview_native",
            "id": pair.video_id,
            "scene": pair.scene,
            "timepoint": "t25_t50_t75",
            "output": str(overview_native),
        }
    )
    return rows
def extract_method_frames(
    pair: VideoPair,
    methods: Iterable[str],
    timepoints: dict[str, float],
    output_root: Path,
    overwrite: bool,
) -> dict[str, dict[str, Path]]:
    rayneo_duration = get_duration_s(pair.rayneo_file)
    durations: dict[str, float] = {}
    frames: dict[str, dict[str, Path]] = {}

    for time_label, ratio in timepoints.items():
        ray_time_s = rayneo_duration * ratio
        time_dir = output_root / time_label
        frames[time_label] = {}
        for method in methods:
            video = find_method_video(pair.video_id, method, pair)
            if method not in durations:
                try:
                    durations[method] = get_duration_s(video)
                except ValueError:
                    # Some generated enhancement files report format duration as N/A.
                    # They are frame-aligned with the RayNeo input, so the RayNeo
                    # duration is the safest clamp for choosing percentage frames.
                    durations[method] = rayneo_duration
            time_s = ray_time_s
            if method == "meta":
                time_s += pair.meta_trim_start_s
            time_s = clamp_time(time_s, durations[method])
            output = time_dir / f"{method}.jpg"
            extract_frame(video, time_s, output, overwrite=overwrite)
            frames[time_label][method] = output
    return frames


def extract_hqdn3d_frames(
    pair: VideoPair,
    timepoints: dict[str, float],
    output_root: Path,
    overwrite: bool,
) -> dict[str, dict[str, Path]]:
    rayneo_duration = get_duration_s(pair.rayneo_file)
    durations: dict[str, float] = {}
    frames: dict[str, dict[str, Path]] = {}

    for time_label, ratio in timepoints.items():
        ray_time_s = rayneo_duration * ratio
        time_dir = output_root / time_label
        frames[time_label] = {}
        for method in HQDN3D_METHODS:
            video = find_hqdn3d_method_video(pair.video_id, method, pair)
            if method not in durations:
                try:
                    durations[method] = get_duration_s(video)
                except ValueError:
                    durations[method] = rayneo_duration
            time_s = clamp_time(ray_time_s, durations[method])
            output = time_dir / f"{method}.jpg"
            extract_frame(video, time_s, output, overwrite=overwrite)
            frames[time_label][method] = output
    return frames


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def process_video(
    pair: VideoPair,
    output_dir: Path,
    overwrite: bool,
    cell_w: int,
    cell_h: int,
    header_h: int,
) -> list[dict[str, str]]:
    video_dir_name = f"{pair.video_id}_{pair.scene}"
    rows: list[dict[str, str]] = []

    all_root = output_dir / "全方法初筛" / video_dir_name
    all_frames = extract_method_frames(
        pair,
        methods=ALL_METHODS,
        timepoints=ALL_METHOD_TIMEPOINTS,
        output_root=all_root,
        overwrite=overwrite,
    )
    all_time = "t50"
    all_grid = all_root / f"{pair.video_id}_{all_time}_all_methods_grid.jpg"
    make_grid(
        [all_frames[all_time][m] for m in ALL_METHODS],
        [METHOD_LABELS[m] for m in ALL_METHODS],
        all_grid,
        cols=4,
        cell_w=cell_w,
        cell_h=cell_h,
        header_h=header_h,
    )
    rows.append(
        {
            "section": "all_methods",
            "id": pair.video_id,
            "scene": pair.scene,
            "timepoint": all_time,
            "output": str(all_grid),
        }
    )

    baseline_root = output_dir / "baseline对比" / video_dir_name
    baseline_frames = extract_method_frames(
        pair,
        methods=BASELINE_METHODS,
        timepoints=BASELINE_TIMEPOINTS,
        output_root=baseline_root,
        overwrite=overwrite,
    )

    overview_rows = []
    overview_row_labels = []
    for time_label in BASELINE_TIMEPOINTS:
        row_paths = [baseline_frames[time_label][m] for m in BASELINE_METHODS]
        row_output = baseline_root / f"{pair.video_id}_{time_label}_baseline_row.jpg"
        make_grid(
            row_paths,
            [METHOD_LABELS[m] for m in BASELINE_METHODS],
            row_output,
            cols=len(BASELINE_METHODS),
            cell_w=cell_w,
            cell_h=cell_h,
            header_h=header_h,
        )
        overview_rows.append(row_paths)
        overview_row_labels.append(time_label)
        rows.append(
            {
                "section": "baseline_row",
                "id": pair.video_id,
                "scene": pair.scene,
                "timepoint": time_label,
                "output": str(row_output),
            }
        )

    overview = baseline_root / f"{pair.video_id}_baseline_overview.jpg"
    make_overview(
        overview_rows,
        [METHOD_LABELS[m] for m in BASELINE_METHODS],
        overview_row_labels,
        overview,
        cell_w=cell_w,
        cell_h=cell_h,
        header_h=header_h,
    )
    rows.append(
        {
            "section": "baseline_overview",
            "id": pair.video_id,
            "scene": pair.scene,
            "timepoint": "t25_t50_t75",
            "output": str(overview),
        }
    )
    return rows


def process_hqdn3d_video(
    pair: VideoPair,
    output_dir: Path,
    overwrite: bool,
    cell_w: int,
    cell_h: int,
    header_h: int,
) -> list[dict[str, str]]:
    video_dir_name = f"{pair.video_id}_{pair.scene}"
    output_root = output_dir / "HQDN3D降噪对比" / video_dir_name
    frames = extract_hqdn3d_frames(
        pair,
        timepoints=BASELINE_TIMEPOINTS,
        output_root=output_root,
        overwrite=overwrite,
    )

    rows: list[dict[str, str]] = []
    overview_rows = []
    overview_row_labels = []
    labels = [HQDN3D_METHOD_LABELS[m] for m in HQDN3D_METHODS]
    for time_label in BASELINE_TIMEPOINTS:
        row_paths = [frames[time_label][m] for m in HQDN3D_METHODS]
        row_output_native = output_root / f"{pair.video_id}_{time_label}_hqdn3d_row_native.jpg"
        make_native_grid([row_paths], row_output_native)
        row_output = output_root / f"{pair.video_id}_{time_label}_hqdn3d_row.jpg"
        make_grid(
            row_paths,
            labels,
            row_output,
            cols=len(HQDN3D_METHODS),
            cell_w=cell_w,
            cell_h=cell_h,
            header_h=header_h,
        )
        overview_rows.append(row_paths)
        overview_row_labels.append(time_label)
        rows.append(
            {
                "section": "hqdn3d_row",
                "id": pair.video_id,
                "scene": pair.scene,
                "timepoint": time_label,
                "output": str(row_output),
            }
        )
        rows.append(
            {
                "section": "hqdn3d_row_native",
                "id": pair.video_id,
                "scene": pair.scene,
                "timepoint": time_label,
                "output": str(row_output_native),
            }
        )

    overview_native = output_root / f"{pair.video_id}_hqdn3d_overview_native.jpg"
    make_native_grid(overview_rows, overview_native)
    overview = output_root / f"{pair.video_id}_hqdn3d_overview.jpg"
    make_overview(
        overview_rows,
        labels,
        overview_row_labels,
        overview,
        cell_w=cell_w,
        cell_h=cell_h,
        header_h=header_h,
    )
    rows.append(
        {
            "section": "hqdn3d_overview",
            "id": pair.video_id,
            "scene": pair.scene,
            "timepoint": "t25_t50_t75",
            "output": str(overview),
        }
    )
    rows.append(
        {
            "section": "hqdn3d_overview_native",
            "id": pair.video_id,
            "scene": pair.scene,
            "timepoint": "t25_t50_t75",
            "output": str(overview_native),
        }
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", default=VIDEO_IDS, help="Video IDs to process.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--alignment-csv", type=Path, default=ALIGNMENT_CSV)
    parser.add_argument("--ffmpeg", default=FFMPEG, help="ffmpeg executable. Default: ffmpeg.")
    parser.add_argument("--ffprobe", default=FFPROBE, help="ffprobe executable. Default: ffprobe.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing frames.")
    parser.add_argument("--cell-width", type=int, default=420)
    parser.add_argument("--cell-height", type=int, default=300)
    parser.add_argument("--header-height", type=int, default=42)
    parser.add_argument("--native-only", action="store_true", help="Only create native no-scale grids from existing frames.")
    parser.add_argument(
        "--hqdn3d",
        action="store_true",
        help="Create 3x5 HQDN3D denoise comparison grids for high-contrast videos.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    global FFMPEG, FFPROBE
    FFMPEG = args.ffmpeg
    FFPROBE = args.ffprobe
    pairs = load_alignment_rows(args.alignment_csv)
    manifest_rows: list[dict[str, str]] = []
    for video_id in args.ids:
        video_id = video_id.zfill(3)
        if video_id not in pairs:
            raise KeyError(f"Video ID {video_id} not found in {args.alignment_csv}")
        pair = pairs[video_id]
        if args.hqdn3d:
            print(f"[{pair.video_id} {pair.scene}] extracting HQDN3D denoise comparison frames and grids")
            manifest_rows.extend(
                process_hqdn3d_video(
                    pair,
                    output_dir=args.output_dir,
                    overwrite=args.overwrite,
                    cell_w=args.cell_width,
                    cell_h=args.cell_height,
                    header_h=args.header_height,
                )
            )
        elif args.native_only:
            print(f"[{pair.video_id} {pair.scene}] creating native grids")
            manifest_rows.extend(process_native_video(pair, output_dir=args.output_dir))
        else:
            print(f"[{pair.video_id} {pair.scene}] extracting frames and grids")
            manifest_rows.extend(
                process_video(
                    pair,
                    output_dir=args.output_dir,
                    overwrite=args.overwrite,
                    cell_w=args.cell_width,
                    cell_h=args.cell_height,
                    header_h=args.header_height,
                )
            )
    manifest_name = "manifest_hqdn3d.csv" if args.hqdn3d else ("manifest_native.csv" if args.native_only else "manifest.csv")
    manifest_path = args.output_dir / manifest_name
    write_manifest(manifest_path, manifest_rows)
    print(f"Done. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()






