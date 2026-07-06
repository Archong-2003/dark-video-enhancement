#!/usr/bin/env python3
"""Estimate temporal offsets between paired RayNeo and Meta videos."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


@dataclass(frozen=True)
class Pair:
    video_id: str
    scene: str
    rayneo: Path
    meta: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="rayneo_meta_comparison_20260625 directory",
    )
    parser.add_argument(
        "--ffprobe",
        type=Path,
        default=None,
        help="Optional ffprobe path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("rayneo_meta_alignment.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--max-offset", type=float, default=5.0)
    parser.add_argument("--offset-step", type=float, default=0.25)
    parser.add_argument("--thumb-width", type=int, default=64)
    parser.add_argument("--thumb-height", type=int, default=36)
    parser.add_argument(
        "--refine-csv",
        type=Path,
        default=None,
        help="Update an existing alignment CSV with focused frame matching.",
    )
    parser.add_argument(
        "--refine-ids",
        nargs="*",
        default=list(FOCUSED_DEFAULT_IDS),
        help="Video IDs to refine when --refine-csv is used.",
    )
    parser.add_argument("--refine-min-offset", type=float, default=2.0)
    parser.add_argument("--refine-max-offset", type=float, default=3.0)
    parser.add_argument("--refine-offset-step", type=float, default=0.25)
    parser.add_argument("--refine-sample-count", type=int, default=12)
    parser.add_argument("--refine-thumb-size", type=int, default=96)
    return parser.parse_args()


def video_id_from_name(path: Path) -> str | None:
    match = re.match(r"^(\d{3})[_-]", path.name)
    return match.group(1) if match else None


def collect_pairs(root: Path) -> list[Pair]:
    rayneo: dict[str, tuple[str, Path]] = {}
    meta: dict[str, tuple[str, Path]] = {}

    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if "paired_side_by_side" in path.parts:
            continue

        video_id = video_id_from_name(path)
        if video_id is None:
            continue

        parent = path.parent.name
        if parent.lower().endswith("meta") or "_meta" in path.stem.lower():
            scene = parent[:-4] if parent.endswith("Meta") else parent
            meta[video_id] = (scene, path)
        else:
            rayneo[video_id] = (parent, path)

    pairs: list[Pair] = []
    for video_id in sorted(set(rayneo) & set(meta)):
        ray_scene, ray_path = rayneo[video_id]
        meta_scene, meta_path = meta[video_id]
        scene = ray_scene or meta_scene
        pairs.append(Pair(video_id, scene, ray_path, meta_path))
    return pairs


def ffprobe_info(path: Path, ffprobe: Path | None) -> dict[str, float | str]:
    if ffprobe is None:
        return {}
    command = [
        str(ffprobe),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,duration,nb_frames:format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return {"ffprobe_error": result.stderr.strip()}

    data = json.loads(result.stdout)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    duration = stream.get("duration") or fmt.get("duration") or ""
    return {
        "duration": float(duration) if duration else math.nan,
        "avg_frame_rate": stream.get("avg_frame_rate", ""),
        "nb_frames": stream.get("nb_frames", ""),
    }


def fallback_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if frame_count > 0 and fps > 0:
            return float(frame_count / fps)
        return math.nan
    finally:
        cap.release()


def read_feature_at(
    capture: cv2.VideoCapture,
    t: float,
    thumb_size: tuple[int, int],
) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000.0)
    ok, frame = capture.read()
    if not ok:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, thumb_size, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    edges_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    edges_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = cv2.magnitude(edges_x, edges_y)

    feature = np.concatenate(
        [
            gray.astype(np.float32).reshape(-1) / 255.0,
            edge_mag.reshape(-1) / 255.0,
        ]
    )
    feature -= float(feature.mean())
    norm = float(np.linalg.norm(feature))
    if norm <= 1e-8:
        return None
    return feature / norm


def sample_features(
    path: Path,
    duration: float,
    sample_fps: float,
    thumb_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        step = 1.0 / sample_fps
        times = np.arange(0.0, max(0.0, duration - 0.1), step)
        features: list[np.ndarray] = []
        valid_times: list[float] = []
        for t in times:
            feature = read_feature_at(capture, float(t), thumb_size)
            if feature is not None:
                valid_times.append(float(t))
                features.append(feature)
        if not features:
            raise RuntimeError(f"No features sampled: {path}")
        return np.asarray(valid_times, dtype=np.float32), np.vstack(features)
    finally:
        capture.release()


def nearest_feature(
    times: np.ndarray,
    features: np.ndarray,
    target_time: float,
    tolerance: float,
) -> np.ndarray | None:
    index = int(np.searchsorted(times, target_time))
    candidates = []
    if index < len(times):
        candidates.append(index)
    if index > 0:
        candidates.append(index - 1)
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(float(times[i]) - target_time))
    if abs(float(times[best]) - target_time) > tolerance:
        return None
    return features[best]


def score_offset(
    ray_times: np.ndarray,
    ray_features: np.ndarray,
    meta_times: np.ndarray,
    meta_features: np.ndarray,
    offset: float,
    sample_step: float,
) -> tuple[float, int]:
    scores: list[float] = []
    tolerance = sample_step * 0.6
    for t, ray_feature in zip(ray_times, ray_features):
        meta_feature = nearest_feature(
            meta_times,
            meta_features,
            float(t + offset),
            tolerance,
        )
        if meta_feature is None:
            continue
        scores.append(float(np.dot(ray_feature, meta_feature)))
    if not scores:
        return -1.0, 0
    return float(np.mean(scores)), len(scores)


def estimate_offset(
    ray_times: np.ndarray,
    ray_features: np.ndarray,
    meta_times: np.ndarray,
    meta_features: np.ndarray,
    max_offset: float,
    offset_step: float,
    sample_step: float,
) -> tuple[float, float, int]:
    best_offset = 0.0
    best_score = -1.0
    best_count = 0
    offsets = np.arange(-max_offset, max_offset + offset_step * 0.5, offset_step)
    for offset in offsets:
        score, count = score_offset(
            ray_times,
            ray_features,
            meta_times,
            meta_features,
            float(offset),
            sample_step,
        )
        if count >= 5 and score > best_score:
            best_offset = float(offset)
            best_score = score
            best_count = count
    return best_offset, best_score, best_count


def change_peaks(times: np.ndarray, features: np.ndarray, top_k: int = 6) -> list[float]:
    if len(times) < 2:
        return []
    diffs = np.linalg.norm(np.diff(features, axis=0), axis=1)
    if len(diffs) == 0:
        return []
    indexes = np.argsort(diffs)[::-1][:top_k]
    return sorted(float(times[i + 1]) for i in indexes)


def nearest_peak_offset(ray_peaks: list[float], meta_peaks: list[float]) -> float | None:
    offsets = []
    for rp in ray_peaks:
        if not meta_peaks:
            continue
        mp = min(meta_peaks, key=lambda value: abs(value - rp))
        offsets.append(mp - rp)
    if not offsets:
        return None
    return float(np.median(offsets))



FOCUSED_DEFAULT_IDS = ("001", "008", "030")


def read_alignment_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return fieldnames, rows


def write_alignment_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_frame_at(capture: cv2.VideoCapture, t: float) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000.0)
    ok, frame = capture.read()
    return frame if ok else None


def crop_center(image: np.ndarray, ratio: float) -> np.ndarray:
    h, w = image.shape[:2]
    crop_w = max(1, int(w * ratio))
    crop_h = max(1, int(h * ratio))
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    return image[y0 : y0 + crop_h, x0 : x0 + crop_w]


def focused_feature(image: np.ndarray, size: int) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(sobel_x, sobel_y)
    values = np.concatenate(
        [
            gray.astype(np.float32).reshape(-1) / 255.0,
            edge.reshape(-1) / 255.0,
        ]
    )
    values -= float(values.mean())
    norm = float(np.linalg.norm(values))
    return values if norm <= 1e-8 else values / norm


def rotated_images(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    return [
        ("rot0", image),
        ("rot90cw", cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)),
        ("rot90ccw", cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ("rot180", cv2.rotate(image, cv2.ROTATE_180)),
    ]


def focused_frame_similarity(
    ray_frame: np.ndarray,
    meta_frame: np.ndarray,
    size: int,
) -> tuple[float, str]:
    best_score = -1.0
    best_mode = ""
    for crop_ratio in (1.0, 0.85, 0.7):
        ray_crop = crop_center(ray_frame, crop_ratio)
        ray_feature = focused_feature(ray_crop, size)
        for rotation, meta_rotated in rotated_images(meta_frame):
            meta_crop = crop_center(meta_rotated, crop_ratio)
            meta_feature = focused_feature(meta_crop, size)
            score = float(np.dot(ray_feature, meta_feature))
            if score > best_score:
                best_score = score
                best_mode = f"{rotation},center={crop_ratio:.2f}"
    return best_score, best_mode


def focused_sample_times(
    ray_duration: float,
    meta_duration: float,
    offset: float,
    count: int,
) -> np.ndarray:
    end = min(ray_duration, meta_duration - offset)
    start = 1.0
    end = max(start + 0.5, end - 1.0)
    if end <= start:
        return np.asarray([], dtype=np.float32)
    return np.linspace(start, end, count, dtype=np.float32)


def score_focused_offset(
    ray_path: Path,
    meta_path: Path,
    ray_duration: float,
    meta_duration: float,
    offset: float,
    sample_count: int,
    thumb_size: int,
) -> tuple[float, int, str, str]:
    ray_cap = cv2.VideoCapture(str(ray_path))
    meta_cap = cv2.VideoCapture(str(meta_path))
    if not ray_cap.isOpened() or not meta_cap.isOpened():
        raise RuntimeError(f"Cannot open pair: {ray_path} / {meta_path}")

    scores: list[float] = []
    modes: list[str] = []
    used_times: list[str] = []
    try:
        for t in focused_sample_times(
            ray_duration,
            meta_duration,
            offset,
            sample_count,
        ):
            ray_frame = read_frame_at(ray_cap, float(t))
            meta_frame = read_frame_at(meta_cap, float(t + offset))
            if ray_frame is None or meta_frame is None:
                continue
            score, mode = focused_frame_similarity(
                ray_frame,
                meta_frame,
                thumb_size,
            )
            scores.append(score)
            modes.append(mode)
            used_times.append(f"{float(t):.2f}->{float(t + offset):.2f}")
    finally:
        ray_cap.release()
        meta_cap.release()

    if not scores:
        return -1.0, 0, "", ""
    median_score = float(np.median(scores))
    best_mode = max(set(modes), key=modes.count) if modes else ""
    return median_score, len(scores), best_mode, ";".join(used_times)


def duration_from_row(row: dict[str, str], key: str, path_key: str) -> float:
    try:
        value = float(row[key])
        if math.isfinite(value) and value > 0:
            return value
    except (KeyError, TypeError, ValueError):
        pass
    return fallback_duration(Path(row[path_key]))


def ensure_fields(fieldnames: list[str], extra_fields: list[str]) -> list[str]:
    result = list(fieldnames)
    for field in extra_fields:
        if field not in result:
            result.append(field)
    return result


def refine_alignment_csv(args: argparse.Namespace) -> int:
    fieldnames, rows = read_alignment_csv(args.refine_csv)
    target_ids = set(args.refine_ids)
    extra_fields = [
        "focused_offset_search_range_s",
        "focused_best_meta_trim_start_s",
        "focused_best_similarity_median",
        "focused_matched_frame_pairs",
        "focused_best_feature_mode",
        "focused_frame_pairs_s",
        "focused_offset_scores",
        "alignment_review_note",
    ]
    fieldnames = ensure_fields(fieldnames, extra_fields)
    offsets = np.arange(
        args.refine_min_offset,
        args.refine_max_offset + args.refine_offset_step * 0.5,
        args.refine_offset_step,
    )

    for row in rows:
        if row.get("id") not in target_ids:
            for field in extra_fields:
                row.setdefault(field, "")
            continue

        ray_path = Path(row["rayneo_file"])
        meta_path = Path(row["meta_file"])
        ray_duration = duration_from_row(
            row,
            "rayneo_duration_s",
            "rayneo_file",
        )
        meta_duration = duration_from_row(
            row,
            "meta_duration_s",
            "meta_file",
        )

        best_offset = args.refine_min_offset
        best_score = -1.0
        best_count = 0
        best_mode = ""
        best_times = ""
        score_parts: list[str] = []

        print(f"[{row.get('id')}] focused matching", flush=True)
        for offset in offsets:
            score, count, mode, times = score_focused_offset(
                ray_path,
                meta_path,
                ray_duration,
                meta_duration,
                float(offset),
                args.refine_sample_count,
                args.refine_thumb_size,
            )
            score_parts.append(f"{offset:.2f}:{score:.4f}/{count}")
            if score > best_score:
                best_offset = float(offset)
                best_score = score
                best_count = count
                best_mode = mode
                best_times = times

        row["estimated_meta_trim_start_s"] = f"{best_offset:.2f}"
        row["feature_similarity"] = f"{best_score:.4f}"
        row["matched_samples"] = str(best_count)
        row["focused_offset_search_range_s"] = (
            f"{args.refine_min_offset:.2f}-{args.refine_max_offset:.2f},"
            f"step={args.refine_offset_step:.2f}"
        )
        row["focused_best_meta_trim_start_s"] = f"{best_offset:.2f}"
        row["focused_best_similarity_median"] = f"{best_score:.4f}"
        row["focused_matched_frame_pairs"] = str(best_count)
        row["focused_best_feature_mode"] = best_mode
        row["focused_frame_pairs_s"] = best_times
        row["focused_offset_scores"] = ";".join(score_parts)
        row["alignment_review_note"] = (
            "Focused rematch within assumed RayNeo-leading interval; "
            "updated estimated_meta_trim_start_s."
        )

    write_alignment_csv(args.refine_csv, fieldnames, rows)
    print(f"Updated {args.refine_csv}")
    return 0


def main() -> int:
    args = parse_args()
    if args.refine_csv is not None:
        args.refine_csv = args.refine_csv.resolve()
        return refine_alignment_csv(args)

    if args.root is None:
        print("--root is required unless --refine-csv is used", file=sys.stderr)
        return 2
    root = args.root.resolve()
    output = args.output.resolve()
    pairs = collect_pairs(root)
    if not pairs:
        print(f"No pairs found under {root}", file=sys.stderr)
        return 1

    thumb_size = (args.thumb_width, args.thumb_height)
    sample_step = 1.0 / args.sample_fps
    rows: list[dict[str, object]] = []

    for pair in pairs:
        print(f"[{pair.video_id}] {pair.scene}", flush=True)
        ray_info = ffprobe_info(pair.rayneo, args.ffprobe)
        meta_info = ffprobe_info(pair.meta, args.ffprobe)
        ray_duration = float(ray_info.get("duration") or math.nan)
        meta_duration = float(meta_info.get("duration") or math.nan)
        if not math.isfinite(ray_duration):
            ray_duration = fallback_duration(pair.rayneo)
        if not math.isfinite(meta_duration):
            meta_duration = fallback_duration(pair.meta)

        ray_times, ray_features = sample_features(
            pair.rayneo, ray_duration, args.sample_fps, thumb_size
        )
        meta_times, meta_features = sample_features(
            pair.meta, meta_duration, args.sample_fps, thumb_size
        )
        offset, score, count = estimate_offset(
            ray_times,
            ray_features,
            meta_times,
            meta_features,
            args.max_offset,
            args.offset_step,
            sample_step,
        )
        ray_peaks = change_peaks(ray_times, ray_features)
        meta_peaks = change_peaks(meta_times, meta_features)
        peak_offset = nearest_peak_offset(ray_peaks, meta_peaks)

        rows.append(
            {
                "id": pair.video_id,
                "scene": pair.scene,
                "rayneo_file": str(pair.rayneo),
                "meta_file": str(pair.meta),
                "rayneo_duration_s": round(ray_duration, 3),
                "meta_duration_s": round(meta_duration, 3),
                "duration_diff_meta_minus_rayneo_s": round(
                    meta_duration - ray_duration, 3
                ),
                "estimated_meta_trim_start_s": round(offset, 3),
                "feature_similarity": round(score, 4),
                "matched_samples": count,
                "peak_based_meta_minus_rayneo_s": (
                    round(peak_offset, 3) if peak_offset is not None else ""
                ),
                "rayneo_key_change_times_s": ";".join(
                    f"{value:.2f}" for value in ray_peaks
                ),
                "meta_key_change_times_s": ";".join(
                    f"{value:.2f}" for value in meta_peaks
                ),
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


