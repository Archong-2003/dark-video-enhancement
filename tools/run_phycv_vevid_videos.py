import argparse
import csv
import subprocess
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import imageio_ffmpeg
from phycv.vevid import VEVID


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_DIR / "data" / "rayneo_meta_comparison_20260625" / "大光比场景"
DEFAULT_LOG_ROOT = PROJECT_DIR / "logs" / "大光比场景"


def fourcc_for(path: Path) -> int:
    if path.suffix.lower() == ".avi":
        return cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter_fourcc(*"mp4v")


def remux_audio(video_no_audio: Path, source_video: Path, output_video: Path) -> bool:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_no_audio),
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-shortest",
        str(output_video),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode == 0 and output_video.exists() and output_video.stat().st_size > 0


def video_id_for(path: Path) -> str:
    return path.stem.split("_", 1)[0]


def now_for_name() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def now_iso_cn() -> str:
    tz = timezone(timedelta(hours=8))
    return datetime.now(tz).isoformat(timespec="seconds")


def method_names(lite: bool) -> tuple[str, str, str]:
    if lite:
        return "VEViD-lite", "vevid_lite", "vevid_lite_rayneo_high_contrast"
    return "VEViD", "vevid", "vevid_rayneo_high_contrast"


def create_run_dir(args: argparse.Namespace) -> Path:
    method_dir, _, run_prefix = method_names(args.lite)
    run_name = args.run_name or f"{run_prefix}_{now_for_name()}"
    if args.output_dir:
        return args.output_dir
    return args.log_root / method_dir / run_name


def write_config(config_path: Path, args: argparse.Namespace, run_dir: Path) -> None:
    method_dir, suffix, _ = method_names(args.lite)
    lines = [
        f"timestamp={now_iso_cn()}",
        f"input_dir={args.input_dir}",
        f"log_root={args.log_root}",
        f"run_dir={run_dir}",
        f"videos_dir={run_dir / 'videos'}",
        f"algorithm=phycv {method_dir}",
        f"phycv_class=phycv.vevid.VEVID",
        f"mode={'lite' if args.lite else 'full'}",
        f"output_suffix={suffix}",
        f"S={args.S}",
        f"T={args.T}",
        f"b={args.b}",
        f"G={args.G}",
        f"color={args.color}",
        f"pattern={args.pattern}",
        f"keep_audio={args.keep_audio}",
        f"comparison={args.comparison}",
        f"fps_fallback={args.fps}",
    ]
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_log(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def enhance_video(input_path: Path, output_path: Path, comparison_path: Path | None, log_path: Path, args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    append_log(log_path, f"start={now_iso_cn()}")
    append_log(log_path, f"input={input_path}")
    append_log(log_path, f"output={output_path}")
    if comparison_path:
        append_log(log_path, f"comparison={comparison_path}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    duration = total / fps if fps else 0.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.stem + ".silent" + output_path.suffix)
    writer = cv2.VideoWriter(str(temp_path), fourcc_for(temp_path), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {temp_path}")

    comparison_writer = None
    temp_comparison_path = None
    if comparison_path:
        temp_comparison_path = comparison_path.with_name(comparison_path.stem + ".silent" + comparison_path.suffix)
        comparison_writer = cv2.VideoWriter(
            str(temp_comparison_path),
            fourcc_for(temp_comparison_path),
            fps,
            (width * 2, height),
        )
        if not comparison_writer.isOpened():
            writer.release()
            cap.release()
            raise RuntimeError(f"Cannot create comparison video: {temp_comparison_path}")

    vevid = VEVID(h=height, w=width)
    if not args.lite:
        vevid.init_kernel(args.S, args.T)

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        vevid.load_img(img_array=frame_bgr)
        vevid.apply_kernel(args.b, args.G, color=args.color, lite=args.lite)
        enhanced_bgr = cv2.cvtColor(vevid.vevid_output, cv2.COLOR_RGB2BGR)
        writer.write(enhanced_bgr)
        if comparison_writer is not None:
            comparison_writer.write(cv2.hconcat([frame_bgr, enhanced_bgr]))

        frame_idx += 1
        if args.progress and frame_idx % args.progress == 0:
            msg = f"{input_path.name}: {frame_idx}/{total or '?'} frames"
            print(msg)
            append_log(log_path, msg)

    cap.release()
    writer.release()
    if comparison_writer is not None:
        comparison_writer.release()

    if args.keep_audio and remux_audio(temp_path, input_path, output_path):
        temp_path.unlink(missing_ok=True)
    else:
        if output_path.exists():
            output_path.unlink()
        temp_path.replace(output_path)

    if comparison_path and temp_comparison_path:
        if comparison_path.exists():
            comparison_path.unlink()
        temp_comparison_path.replace(comparison_path)

    elapsed = time.perf_counter() - started
    processing_fps = frame_idx / elapsed if elapsed else 0.0
    speed_x = duration / elapsed if elapsed else 0.0
    append_log(log_path, f"frames={frame_idx}")
    append_log(log_path, f"elapsed_seconds={elapsed:.3f}")
    append_log(log_path, f"processing_fps={processing_fps:.4f}")
    append_log(log_path, f"speed_x={speed_x:.4f}")
    append_log(log_path, f"finish={now_iso_cn()}")
    print(f"done: {input_path.name} -> {output_path}")
    return {
        "video_id": video_id_for(input_path),
        "status": "success",
        "input": str(input_path),
        "enhanced_output": str(output_path),
        "comparison_output": str(comparison_path or ""),
        "width": width,
        "height": height,
        "fps": f"{fps:.6f}",
        "duration_seconds": f"{duration:.3f}",
        "source_frames": frame_idx,
        "elapsed_seconds": f"{elapsed:.3f}",
        "speed_x": f"{speed_x:.4f}",
        "processing_fps": f"{processing_fps:.4f}",
        "mode": "lite" if args.lite else "full",
        "S": args.S,
        "T": args.T,
        "b": args.b,
        "G": args.G,
        "color": args.color,
        "audio_preserved": args.keep_audio,
        "error": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch enhance videos with phycv VEVID.")
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        type=Path,
    )
    parser.add_argument(
        "--log-root",
        default=DEFAULT_LOG_ROOT,
        type=Path,
        help="Root log directory. The script creates a method subfolder and timestamped run folder below it.",
    )
    parser.add_argument("--output-dir", type=Path, help="Optional explicit run directory, mainly for debugging.")
    parser.add_argument("--run-name", help="Optional run folder name under the method directory.")
    parser.add_argument("--pattern", default="*.mp4")
    parser.add_argument("--S", type=float, default=0.2, help="Phase strength for full VEVID.")
    parser.add_argument("--T", type=float, default=0.001, help="Spectral phase variance for full VEVID.")
    parser.add_argument("--b", type=float, default=0.16, help="Regularization term.")
    parser.add_argument("--G", type=float, default=1.4, help="Phase activation gain.")
    parser.add_argument("--color", action="store_true", help="Enhance saturation channel instead of value channel.")
    parser.add_argument("--lite", action="store_true", help="Run VEVID-lite, much faster and ignores S/T.")
    parser.add_argument("--keep-audio", action="store_true", help="Copy audio from the original video when possible.")
    parser.add_argument("--no-comparison", dest="comparison", action="store_false", help="Do not write side-by-side comparison videos.")
    parser.add_argument("--fps", type=float, default=30.0, help="Fallback FPS if metadata is missing.")
    parser.add_argument("--progress", type=int, default=120, help="Print progress every N frames; 0 disables.")
    parser.set_defaults(comparison=True)
    args = parser.parse_args()

    videos = sorted(args.input_dir.glob(args.pattern))
    if not videos:
        raise SystemExit(f"No videos matched {args.input_dir / args.pattern}")

    run_dir = create_run_dir(args)
    videos_dir = run_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    write_config(run_dir / "config.txt", args, run_dir)
    run_log = run_dir / "run.log"
    append_log(run_log, f"start={now_iso_cn()}")
    append_log(run_log, f"run_dir={run_dir}")

    _, suffix, _ = method_names(args.lite)
    rows = []
    for video in videos:
        output = videos_dir / f"{video.stem}_{suffix}.mp4"
        comparison = videos_dir / f"{video.stem}_{suffix}_comparison.mp4" if args.comparison else None
        log_path = run_dir / f"{video_id_for(video)}.log"
        try:
            rows.append(enhance_video(video, output, comparison, log_path, args))
        except Exception as exc:
            append_log(log_path, f"error={exc}")
            rows.append({
                "video_id": video_id_for(video),
                "status": "failed",
                "input": str(video),
                "enhanced_output": str(output),
                "comparison_output": str(comparison or ""),
                "width": "",
                "height": "",
                "fps": "",
                "duration_seconds": "",
                "source_frames": "",
                "elapsed_seconds": "",
                "speed_x": "",
                "processing_fps": "",
                "mode": "lite" if args.lite else "full",
                "S": args.S,
                "T": args.T,
                "b": args.b,
                "G": args.G,
                "color": args.color,
                "audio_preserved": args.keep_audio,
                "error": str(exc),
            })
            append_log(run_log, f"failed: {video.name}: {exc}")

    fields = [
        "video_id",
        "status",
        "input",
        "enhanced_output",
        "comparison_output",
        "width",
        "height",
        "fps",
        "duration_seconds",
        "source_frames",
        "elapsed_seconds",
        "speed_x",
        "processing_fps",
        "mode",
        "S",
        "T",
        "b",
        "G",
        "color",
        "audio_preserved",
        "error",
    ]
    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    append_log(run_log, f"finish={now_iso_cn()}")
    append_log(run_log, f"results={run_dir / 'results.csv'}")
    print(f"run_dir: {run_dir}")


if __name__ == "__main__":
    main()
