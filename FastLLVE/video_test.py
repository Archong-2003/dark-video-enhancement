import argparse
import csv
import hashlib
import platform
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.IALUT.IALUT_model import IALUT_LLVE  # noqa: E402
from models.IALUT.IALUT_transform.IALUT.pyinterfaces import IALUT_cforward  # noqa: E402


DEFAULT_VIDEO_IDS = ["021", "029", "034", "035", "041"]
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data"
DEFAULT_LOGS_ROOT = PROJECT_ROOT / "logs"
DEFAULT_WEIGHTS = SCRIPT_DIR / "pretrain" / "FastLLVE_indoor.pth"
MODEL_NAME = "FastLLVE"
CODEC = "mp4v"
CHUNK_SIZE = 7
PROGRESS_INTERVAL = 100

RESULT_FIELDS = [
    "video_id",
    "status",
    "input",
    "enhanced_output",
    "comparison_output",
    "width",
    "height",
    "process_width",
    "process_height",
    "fps",
    "source_frames",
    "processed_frames",
    "elapsed_seconds",
    "total_elapsed_seconds",
    "processing_fps",
    "device",
    "peak_gpu_memory_mb",
    "model",
    "ialut_backend",
    "weights",
    "weights_sha256",
    "chunk_size",
    "max_side",
    "codec",
    "audio_preserved",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Enhance selected videos frame by frame with FastLLVE."
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=DEFAULT_VIDEO_IDS,
        help="Video filename prefixes to process.",
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument(
        "--logs-root",
        type=Path,
        default=DEFAULT_LOGS_ROOT,
        help="Parent directory for timestamped test runs.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Use an explicit run directory instead of creating a timestamped one.",
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=960,
        help="Resize the longest side before inference; use 0 to keep original size.",
    )
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--codec", default=CODEC)
    parser.add_argument("--progress-interval", type=int, default=PROGRESS_INTERVAL)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Do not use FFmpeg to copy source audio to either output.",
    )
    parser.add_argument(
        "--non-strict",
        action="store_true",
        help="Load checkpoint with strict=False.",
    )
    return parser.parse_args()


class RunLogger:
    def __init__(self, run_log):
        self.run_log = run_log

    def write(self, message, video_log=None, console=True):
        if console:
            print(message, flush=True)
        with self.run_log.open("a", encoding="utf-8") as handle:
            handle.write(f"{message}\n")
        if video_log is not None:
            with video_log.open("a", encoding="utf-8") as handle:
                handle.write(f"{message}\n")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_seconds(seconds):
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def find_videos(input_dir, video_ids):
    files = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    selected = []
    for video_id in video_ids:
        matches = [path for path in files if path.stem.startswith(video_id)]
        if not matches:
            raise FileNotFoundError(f"No video found for id prefix {video_id!r}")
        if len(matches) > 1:
            names = ", ".join(path.name for path in matches)
            raise RuntimeError(f"Video id {video_id!r} is ambiguous: {names}")
        selected.append((video_id, matches[0]))
    return selected


def compute_process_size(width, height, max_side):
    if max_side <= 0 or max(width, height) <= max_side:
        return width, height
    scale = max_side / float(max(width, height))
    process_width = max(32, int(round(width * scale)))
    process_height = max(32, int(round(height * scale)))
    return process_width, process_height


def load_checkpoint(path, device):
    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location=device)

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint is not a state dict.")

    for key in ("params_ema", "params", "state_dict", "model", "net"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and any(torch.is_tensor(v) for v in value.values()):
            checkpoint = value
            break

    cleaned = OrderedDict()
    for key, value in checkpoint.items():
        if not torch.is_tensor(value):
            continue
        for prefix in ("module.", "netG.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


def build_model(weights, device, process_size, strict):
    process_width, process_height = process_size
    model = IALUT_LLVE(
        input_resolution=[process_width, process_height],
        train_resolution=[process_width, process_height],
        n_ranks=3,
        n_vertices_4d=33,
        n_base_feats=8,
        smooth_factor=0,
        monotonicity_factor=10,
    ).to(device)
    state_dict = load_checkpoint(weights, device)
    load_result = model.load_state_dict(state_dict, strict=strict)
    model.eval()
    return model, load_result


def frame_batch_to_tensor(frames, process_size, chunk_size, device):
    padded = list(frames)
    while len(padded) < chunk_size:
        padded.append(padded[-1])

    process_width, process_height = process_size
    rgb_frames = []
    for frame in padded:
        if (frame.shape[1], frame.shape[0]) != (process_width, process_height):
            frame = cv2.resize(
                frame, (process_width, process_height), interpolation=cv2.INTER_AREA
            )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frames.append(rgb)

    array = np.stack(rgb_frames, axis=0).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(3, 0, 1, 2).unsqueeze(0)
    return tensor.contiguous().to(device)


def enhance_chunk(frames, model, device, process_size, chunk_size):
    tensor = frame_batch_to_tensor(frames, process_size, chunk_size, device)
    with torch.inference_mode():
        _, enhanced, _, _, _ = model(tensor, if_train=False)
    enhanced = enhanced[0].clamp(0.0, 1.0).cpu()

    output_frames = []
    for index in range(len(frames)):
        output = enhanced[:, index].permute(1, 2, 0).numpy()
        output = np.clip(output * 255.0 + 0.5, 0, 255).astype(np.uint8)
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        if output.shape[:2] != frames[index].shape[:2]:
            output = cv2.resize(
                output,
                (frames[index].shape[1], frames[index].shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        output_frames.append(output)
    return output_frames


def finalize_video(source, silent_output, final_output, no_audio, logger, video_log):
    if no_audio:
        silent_output.replace(final_output)
        return False

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.write("FFmpeg not found; keeping video without audio.", video_log)
        silent_output.replace(final_output)
        return False

    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(silent_output),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(final_output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == 0:
        silent_output.unlink(missing_ok=True)
        return True

    message = result.stderr.strip() or "unknown FFmpeg error"
    logger.write(f"FFmpeg audio mux failed: {message}", video_log)
    silent_output.replace(final_output)
    return False


def write_config(run_dir, args, videos, weights_hash):
    backend = "cuda_extension" if IALUT_cforward is not None else "pytorch_fallback"
    lines = [
        f"run_dir={run_dir}",
        f"model={MODEL_NAME}",
        f"script={Path(__file__).resolve()}",
        f"input_dir={args.input_dir.resolve()}",
        f"video_ids={' '.join(args.ids)}",
        f"videos={', '.join(str(path) for _, path in videos)}",
        f"weights={args.weights.resolve()}",
        f"weights_sha256={weights_hash}",
        f"device={args.device}",
        f"ialut_backend={backend}",
        f"max_side={args.max_side}",
        f"chunk_size={args.chunk_size}",
        f"codec={args.codec}",
        f"audio={'disabled' if args.no_audio else 'try_ffmpeg'}",
        f"python={platform.python_version()}",
        f"torch={torch.__version__}",
        f"torch_cuda={torch.version.cuda}",
        f"cuda_available={torch.cuda.is_available()}",
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        f"opencv={cv2.__version__}",
    ]
    (run_dir / "config.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_result(csv_path, row):
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in RESULT_FIELDS})


def open_writer(path, codec, fps, size):
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {path}")
    return writer


def process_video(video_id, source, args, run_dir, model_cache, logger, weights_hash, start_time):
    video_log = run_dir / f"{video_id}.log"
    videos_dir = run_dir / "videos"
    output = videos_dir / f"{video_id}_fastllve.mp4"
    comparison = videos_dir / f"{video_id}_comparison.mp4"
    silent_output = videos_dir / f"{video_id}_fastllve.silent.mp4"
    silent_comparison = videos_dir / f"{video_id}_comparison.silent.mp4"

    for path in (output, comparison, silent_output, silent_comparison):
        if path.exists():
            if not args.overwrite:
                raise FileExistsError(f"{path} exists; use --overwrite to replace it.")
            path.unlink()

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open input video: {source}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    process_size = compute_process_size(width, height, args.max_side)
    process_width, process_height = process_size

    logger.write(f"[{video_id}] input={source}", video_log)
    logger.write(
        f"[{video_id}] size={width}x{height}, process={process_width}x{process_height}, "
        f"fps={fps:.3f}, frames={source_frames}",
        video_log,
    )

    if process_size not in model_cache:
        logger.write(f"Loading FastLLVE model for process size {process_width}x{process_height}")
        model_cache[process_size], load_result = build_model(
            args.weights,
            torch.device(args.device),
            process_size,
            strict=not args.non_strict,
        )
        if getattr(load_result, "missing_keys", None):
            logger.write(f"missing_keys={load_result.missing_keys}", video_log)
        if getattr(load_result, "unexpected_keys", None):
            logger.write(f"unexpected_keys={load_result.unexpected_keys}", video_log)

    model = model_cache[process_size]
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    writer = open_writer(silent_output, args.codec, fps, (width, height))
    comparison_writer = open_writer(silent_comparison, args.codec, fps, (width * 2, height))

    processed = 0
    chunk = []
    video_start = time.time()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            chunk.append(frame)
            if len(chunk) == args.chunk_size:
                enhanced_frames = enhance_chunk(chunk, model, device, process_size, args.chunk_size)
                for original, enhanced in zip(chunk, enhanced_frames):
                    writer.write(enhanced)
                    comparison_writer.write(np.hstack((original, enhanced)))
                processed += len(chunk)
                chunk = []
                if args.progress_interval > 0 and processed % args.progress_interval < args.chunk_size:
                    logger.write(f"[{video_id}] processed_frames={processed}", video_log)

        if chunk:
            enhanced_frames = enhance_chunk(chunk, model, device, process_size, args.chunk_size)
            for original, enhanced in zip(chunk, enhanced_frames):
                writer.write(enhanced)
                comparison_writer.write(np.hstack((original, enhanced)))
            processed += len(chunk)
    finally:
        capture.release()
        writer.release()
        comparison_writer.release()

    enhanced_audio = finalize_video(source, silent_output, output, args.no_audio, logger, video_log)
    comparison_audio = finalize_video(
        source, silent_comparison, comparison, args.no_audio, logger, video_log
    )

    elapsed = time.time() - video_start
    peak_gpu_memory = ""
    if device.type == "cuda":
        peak_gpu_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

    logger.write(
        f"[{video_id}] done frames={processed}, elapsed={format_seconds(elapsed)}, "
        f"fps={processed / elapsed if elapsed else 0:.3f}",
        video_log,
    )

    return {
        "video_id": video_id,
        "status": "ok",
        "input": str(source.resolve()),
        "enhanced_output": str(output.resolve()),
        "comparison_output": str(comparison.resolve()),
        "width": width,
        "height": height,
        "process_width": process_width,
        "process_height": process_height,
        "fps": f"{fps:.6f}",
        "source_frames": source_frames,
        "processed_frames": processed,
        "elapsed_seconds": f"{elapsed:.3f}",
        "total_elapsed_seconds": f"{time.time() - start_time:.3f}",
        "processing_fps": f"{processed / elapsed if elapsed else 0:.6f}",
        "device": args.device,
        "peak_gpu_memory_mb": f"{peak_gpu_memory:.3f}" if peak_gpu_memory != "" else "",
        "model": MODEL_NAME,
        "ialut_backend": "cuda_extension" if IALUT_cforward is not None else "pytorch_fallback",
        "weights": str(args.weights.resolve()),
        "weights_sha256": weights_hash,
        "chunk_size": args.chunk_size,
        "max_side": args.max_side,
        "codec": args.codec,
        "audio_preserved": enhanced_audio and comparison_audio,
        "error": "",
    }


def validate_args(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    if args.chunk_size < 2:
        raise ValueError("--chunk-size must be at least 2 for FastLLVE.")
    if len(args.codec) != 4:
        raise ValueError("--codec must be a four-character code such as mp4v.")
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"FastLLVE checkpoint not found: {args.weights}")


def main():
    args = parse_args()
    validate_args(args)

    videos = find_videos(args.input_dir, args.ids)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or (args.logs_root / f"fastllve_test_{timestamp}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "videos").mkdir(parents=True, exist_ok=True)

    weights_hash = file_sha256(args.weights)
    write_config(run_dir, args, videos, weights_hash)
    logger = RunLogger(run_dir / "run.log")
    logger.write(f"Run directory: {run_dir}")
    logger.write(f"Videos: {' '.join(video_id for video_id, _ in videos)}")
    logger.write(f"IALUT backend: {'cuda_extension' if IALUT_cforward is not None else 'pytorch_fallback'}")

    csv_path = run_dir / "results.csv"
    start_time = time.time()
    model_cache = {}
    failures = 0

    for video_id, source in videos:
        try:
            row = process_video(
                video_id, source, args, run_dir, model_cache, logger, weights_hash, start_time
            )
        except Exception as exc:
            failures += 1
            logger.write(f"[{video_id}] failed: {exc}")
            row = {
                "video_id": video_id,
                "status": "failed",
                "input": str(source.resolve()),
                "model": MODEL_NAME,
                "ialut_backend": "cuda_extension" if IALUT_cforward is not None else "pytorch_fallback",
                "weights": str(args.weights.resolve()),
                "weights_sha256": weights_hash,
                "chunk_size": args.chunk_size,
                "max_side": args.max_side,
                "codec": args.codec,
                "error": str(exc),
                "total_elapsed_seconds": f"{time.time() - start_time:.3f}",
            }
        append_result(csv_path, row)

    total = time.time() - start_time
    logger.write(
        f"Finished: success={len(videos) - failures}, failed={failures}, "
        f"elapsed={format_seconds(total)}"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
