from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "rayneo_meta_comparison_20260625" / "大光比场景"
RUNS = [
    ROOT / "logs" / "retinexformer_rayneo_high_contrast_lolv2real_20260702_105304",
    ROOT / "logs" / "retinexformer_rayneo_high_contrast_lolv2real_20260702_122357",
]
OUT = ROOT / "logs" / "retinexformer_visual_analysis_20260702"
FRAMES_DIR = OUT / "frames"


def image_stats(img: np.ndarray) -> dict[str, float]:
    b, g, r = cv2.split(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    maxc = img.max(axis=2)
    minc = img.min(axis=2)
    return {
        "mean_y": float(gray.mean()),
        "p95_y": float(np.percentile(gray, 95)),
        "clip_any_250_pct": float((maxc >= 250).mean() * 100),
        "clip_all_245_pct": float(((b >= 245) & (g >= 245) & (r >= 245)).mean() * 100),
        "red_dominant_pct": float(((r > g + 20) & (r > b + 20) & (r > 120)).mean() * 100),
        "mean_r": float(r.mean()),
        "mean_g": float(g.mean()),
        "mean_b": float(b.mean()),
        "rg_mean_diff": float(r.mean() - g.mean()),
        "rb_mean_diff": float(r.mean() - b.mean()),
        "sat_pct": float(((maxc - minc) > 50).mean() * 100),
    }


def read_frame(path: Path, index: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def save_preview(path: Path, original: np.ndarray, enhanced: np.ndarray) -> None:
    combined = np.concatenate([original, enhanced], axis=1)
    target_w = 1200
    target_h = max(1, int(target_w * combined.shape[0] / combined.shape[1]))
    preview = cv2.resize(combined, (target_w, target_h), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"Cannot encode preview: {path}")
    path.write_bytes(encoded.tobytes())


def main() -> None:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for run in RUNS:
        videos = sorted((run / "videos").glob("*_retinexformer_lolv2real.mp4"))
        videos = [path for path in videos if "comparison" not in path.name]
        for enhanced_path in videos:
            source_name = enhanced_path.name.replace("_retinexformer_lolv2real.mp4", ".mp4")
            source_path = INPUT_DIR / source_name
            cap = cv2.VideoCapture(str(enhanced_path))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            sample_indices = sorted(
                {0, max(0, frame_count // 4), max(0, frame_count // 2), max(0, 3 * frame_count // 4), max(0, frame_count - 1)}
            )
            video_id = source_name.split("_", 1)[0]

            for index in sample_indices:
                original = read_frame(source_path, index)
                enhanced = read_frame(enhanced_path, index)
                if original is None or enhanced is None:
                    continue

                original_stats = image_stats(original)
                enhanced_stats = image_stats(enhanced)
                save_preview(FRAMES_DIR / f"{video_id}_f{index:04d}_orig_vs_retinex.jpg", original, enhanced)

                row: dict[str, object] = {
                    "run": run.name,
                    "video": source_name,
                    "frame": index,
                    "time_sec": index / fps,
                }
                row.update({f"orig_{key}": value for key, value in original_stats.items()})
                row.update({f"enh_{key}": value for key, value in enhanced_stats.items()})
                row["delta_mean_y"] = enhanced_stats["mean_y"] - original_stats["mean_y"]
                row["delta_red_dominant_pct"] = enhanced_stats["red_dominant_pct"] - original_stats["red_dominant_pct"]
                row["delta_clip_any_250_pct"] = enhanced_stats["clip_any_250_pct"] - original_stats["clip_any_250_pct"]
                rows.append(row)

    frame_stats = OUT / "frame_stats.csv"
    with frame_stats.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for video in sorted({str(row["video"]) for row in rows}):
        subset = [row for row in rows if row["video"] == video]
        summary_rows.append(
            {
                "video": video,
                "sample_frames": len(subset),
                "orig_mean_y_avg": np.mean([float(row["orig_mean_y"]) for row in subset]),
                "enh_mean_y_avg": np.mean([float(row["enh_mean_y"]) for row in subset]),
                "orig_clip_any_250_avg_pct": np.mean([float(row["orig_clip_any_250_pct"]) for row in subset]),
                "enh_clip_any_250_avg_pct": np.mean([float(row["enh_clip_any_250_pct"]) for row in subset]),
                "orig_clip_all_245_avg_pct": np.mean([float(row["orig_clip_all_245_pct"]) for row in subset]),
                "enh_clip_all_245_avg_pct": np.mean([float(row["enh_clip_all_245_pct"]) for row in subset]),
                "orig_red_dominant_avg_pct": np.mean([float(row["orig_red_dominant_pct"]) for row in subset]),
                "enh_red_dominant_avg_pct": np.mean([float(row["enh_red_dominant_pct"]) for row in subset]),
                "orig_rg_diff_avg": np.mean([float(row["orig_rg_mean_diff"]) for row in subset]),
                "enh_rg_diff_avg": np.mean([float(row["enh_rg_mean_diff"]) for row in subset]),
            }
        )

    summary = OUT / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"analysis_dir={OUT}")
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
