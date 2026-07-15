import argparse
import csv
import hashlib
import platform
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from networks import ResnetGenerator
from utils import denorm, tensor2numpy


DEFAULT_VIDEO_IDS = ["001", "004", "006", "023"]
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
MODEL_NAME = "NightImageEnhancement"
MODEL_CLASS = "ResnetGenerator"
CODEC = "mp4v"
PROGRESS_INTERVAL = 100
ENHANCE_MODE = "luma"
ENHANCE_MODES = ("luma", "rgb")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT_DIR = (
    PROJECT_ROOT / "data" / "rayneo_meta_comparison_20260625" / "大光比场景"
)
DEFAULT_LOGS_ROOT = PROJECT_ROOT / "logs"
DEFAULT_RESULT_DIR = SCRIPT_DIR / "results"
RESULT_FIELDS = [
    "video_id",
    "status",
    "input",
    "enhanced_output",
    "comparison_output",
    "width",
    "height",
    "fps",
    "source_frames",
    "processed_frames",
    "elapsed_seconds",
    "total_elapsed_seconds",
    "processing_fps",
    "device",
    "peak_gpu_memory_mb",
    "model",
    "model_class",
    "dataset",
    "enhance_mode",
    "img_size",
    "weights",
    "weights_sha256",
    "parameter_count",
    "codec",
    "audio_preserved",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Enhance selected videos frame by frame with night-enhancement."
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=DEFAULT_VIDEO_IDS,
        help="Video filename prefixes to process.",
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--logs-root", type=Path, default=DEFAULT_LOGS_ROOT)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--dataset",
        default="LOL",
        choices=["LOL", "delighteffects"],
        help="Use the low-light or light-effects suppression checkpoint.",
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument(
        "--use-source-size",
        action="store_true",
        help="Run inference at each frame's original resolution instead of resizing to --img-size.",
    )
    parser.add_argument("--ch", type=int, default=64)
    parser.add_argument("--n-res", type=int, default=4)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Do not use FFmpeg to copy source audio to either output.",
    )
    parser.add_argument("--codec", default=CODEC)
    parser.add_argument(
        "--enhance-mode",
        default=ENHANCE_MODE,
        choices=ENHANCE_MODES,
        help=(
            "Use 'luma' to enhance only luminance and preserve source chroma, "
            "or 'rgb' for the original per-channel model output."
        ),
    )
    parser.add_argument("--progress-interval", type=int, default=PROGRESS_INTERVAL)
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


def find_latest_weights(result_dir, dataset):
    model_dir = result_dir / dataset / "model"
    model_list = sorted(model_dir.glob("*.pt"))
    if not model_list:
        raise FileNotFoundError(f"No checkpoint found in {model_dir}")
    return model_list[-1]


def find_videos(input_dir, video_ids):
    files = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    selected = []
    for video_id in video_ids:
        matches = sorted(
            path
            for path in files
            if path.stem == video_id
            or path.stem.startswith(f"{video_id}_")
            or path.stem.startswith(f"{video_id}-")
        )
        if not matches:
            print(f"[WARN] No video found for ID {video_id} in {input_dir}")
            continue
        if len(matches) > 1:
            names = ", ".join(path.name for path in matches)
            raise RuntimeError(
                f"ID {video_id} matches multiple videos: {names}. "
                "Rename the files or pass a more specific ID."
            )
        selected.append(matches[0])
    return selected


def load_generator(weights, args, device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA GPU.")
    generator = ResnetGenerator(
        input_nc=3,
        output_nc=3,
        ngf=args.ch,
        n_blocks=args.n_res,
        img_size=args.img_size,
    ).to(device)
    params = torch.load(weights, map_location=device)
    generator.load_state_dict(params["genA2B"])
    generator.eval()
    return generator


def build_transform(img_size=None):
    steps = []
    if img_size is not None:
        steps.append(transforms.Resize((img_size, img_size)))
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(steps)


def run_network_rgb(rgb, network, transform, device, output_size):
    image = Image.fromarray(rgb)
    tensor = transform(image).unsqueeze(0).to(device)
    tensor_height, tensor_width = tensor.shape[-2:]
    pad_height = (-tensor_height) % 4
    pad_width = (-tensor_width) % 4
    network_input = tensor
    if pad_height or pad_width:
        network_input = F.pad(tensor, (0, pad_width, 0, pad_height), mode="reflect")
    output, _, _ = network(network_input)
    if pad_height or pad_width:
        output = output[:, :, :tensor_height, :tensor_width]
    enhanced = tensor2numpy(denorm(output[0]))
    if enhanced.shape[:2] != output_size:
        enhanced = cv2.resize(
            enhanced,
            (output_size[1], output_size[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    return np.clip(enhanced * 255.0, 0, 255).astype(np.uint8)


def enhance_frame_rgb(frame, network, transform, device):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    enhanced_rgb = run_network_rgb(rgb, network, transform, device, frame.shape[:2])
    return cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)


def enhance_frame_luma(frame, network, transform, device):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    luma = ycrcb[:, :, 0]
    luma_rgb = cv2.cvtColor(luma, cv2.COLOR_GRAY2RGB)
    enhanced_luma_rgb = run_network_rgb(
        luma_rgb,
        network,
        transform,
        device,
        frame.shape[:2],
    )
    enhanced_luma = cv2.cvtColor(enhanced_luma_rgb, cv2.COLOR_RGB2GRAY)
    output_ycrcb = ycrcb.copy()
    output_ycrcb[:, :, 0] = enhanced_luma
    return cv2.cvtColor(output_ycrcb, cv2.COLOR_YCrCb2BGR)


def enhance_frame(frame, network, transform, device, enhance_mode=ENHANCE_MODE):
    if enhance_mode == "luma":
        return enhance_frame_luma(frame, network, transform, device)
    if enhance_mode == "rgb":
        return enhance_frame_rgb(frame, network, transform, device)
    raise ValueError(f"Unsupported enhance mode: {enhance_mode}")


def output_suffix(dataset, enhance_mode):
    if dataset == "LOL":
        return f"night_lol_{enhance_mode}"
    if dataset == "delighteffects":
        return f"night_delighteffects_{enhance_mode}"
    return f"night_{dataset}_{enhance_mode}"


def copy_audio(source, silent_video, final_video, logger, video_log):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.write("[WARN] FFmpeg was not found; keeping output without audio.", video_log)
        silent_video.replace(final_video)
        return False

    command = [
        ffmpeg,
        "-y",
        "-i",
        str(silent_video),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(final_video),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        logger.write("[WARN] FFmpeg audio copy failed; keeping output without audio.", video_log)
        logger.write(completed.stderr.strip(), video_log, console=False)
        silent_video.replace(final_video)
        return False
    silent_video.unlink(missing_ok=True)
    return True


def finalize_video(source, silent_video, output, no_audio, logger, video_log):
    if no_audio:
        silent_video.replace(output)
        return False
    return copy_audio(source, silent_video, output, logger, video_log)


def process_video(
    source,
    video_id,
    output_dir,
    network,
    transform,
    device,
    model_metadata,
    args,
    logger,
    video_log,
):
    if args.progress_interval <= 0:
        raise ValueError("--progress-interval must be greater than zero.")
    if len(args.codec) != 4:
        raise ValueError("--codec must be a four-character OpenCV codec.")

    total_started = time.perf_counter()
    suffix = output_suffix(args.dataset, args.enhance_mode)
    output = output_dir / f"{source.stem}_{suffix}.mp4"
    comparison_output = output_dir / f"{source.stem}_{suffix}_comparison.mp4"
    result = {
        "video_id": video_id,
        "status": "failed",
        "input": str(source),
        "enhanced_output": str(output),
        "comparison_output": str(comparison_output),
        "device": str(device),
        "model": MODEL_NAME,
        "model_class": MODEL_CLASS,
        "dataset": args.dataset,
        "enhance_mode": args.enhance_mode,
        "img_size": "source" if args.use_source_size else args.img_size,
        "codec": args.codec,
        "audio_preserved": False,
        **model_metadata,
    }
    if output.exists() and comparison_output.exists() and not args.overwrite:
        result["status"] = "skipped"
        result["error"] = "Both outputs already exist"
        logger.write(f"[SKIP] Outputs exist for {source.name}", video_log)
        return result

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    result.update(
        {
            "width": width,
            "height": height,
            "fps": f"{fps:.6f}",
            "source_frames": frame_count,
        }
    )
    if not fps or fps <= 0:
        capture.release()
        raise RuntimeError(f"Invalid FPS reported for video: {source}")

    silent_output = output.with_name(f"{output.stem}.silent.mp4")
    silent_comparison = comparison_output.with_name(f"{comparison_output.stem}.silent.mp4")
    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    writer = cv2.VideoWriter(str(silent_output), fourcc, fps, (width, height))
    comparison_writer = cv2.VideoWriter(
        str(silent_comparison),
        fourcc,
        fps,
        (width * 2, height),
    )
    if not writer.isOpened() or not comparison_writer.isOpened():
        capture.release()
        writer.release()
        comparison_writer.release()
        raise RuntimeError(f"Cannot create output video: {silent_output}")

    logger.write(f"Input: {source}", video_log)
    logger.write(f"Enhanced output: {output}", video_log)
    logger.write(f"Comparison output: {comparison_output}", video_log)
    logger.write("Comparison layout: left=original, right=enhanced", video_log)
    logger.write(
        f"Resolution: {width}x{height}, FPS: {fps:.3f}, frames: {frame_count}",
        video_log,
    )
    logger.write(
        f"Model: {MODEL_NAME}, class={MODEL_CLASS}, dataset={args.dataset}, "
        f"enhance_mode={args.enhance_mode}, "
        f"img_size={'source' if args.use_source_size else args.img_size}",
        video_log,
    )
    logger.write(
        f"Weights: {model_metadata['weights']}, sha256={model_metadata['weights_sha256']}",
        video_log,
    )
    logger.write(
        f"Parameters: {model_metadata['parameter_count']}, device={device}, "
        f"codec={args.codec}, audio_requested={not args.no_audio}",
        video_log,
    )
    logger.write(f"[START] {source.name}: {width}x{height}, {fps:.3f} FPS, {frame_count} frames", video_log)

    started = time.perf_counter()
    processed = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        with torch.inference_mode():
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                enhanced = enhance_frame(
                    frame,
                    network,
                    transform,
                    device,
                    args.enhance_mode,
                )
                writer.write(enhanced)
                comparison_writer.write(np.hstack((frame, enhanced)))
                processed += 1
                if processed % args.progress_interval == 0 or processed == frame_count:
                    percent = processed / frame_count * 100 if frame_count else 0
                    logger.write(f"Progress: {processed}/{frame_count} ({percent:.1f}%)", video_log)
    finally:
        capture.release()
        writer.release()
        comparison_writer.release()

    elapsed = time.perf_counter() - started
    processing_fps = processed / elapsed if elapsed else 0.0
    enhanced_audio = finalize_video(source, silent_output, output, args.no_audio, logger, video_log)
    comparison_audio = finalize_video(
        source,
        silent_comparison,
        comparison_output,
        args.no_audio,
        logger,
        video_log,
    )
    total_elapsed = time.perf_counter() - total_started
    peak_gpu_memory_mb = ""
    if device.type == "cuda":
        peak_gpu_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    result.update(
        {
            "status": "success",
            "processed_frames": processed,
            "elapsed_seconds": f"{elapsed:.6f}",
            "total_elapsed_seconds": f"{total_elapsed:.6f}",
            "processing_fps": f"{processing_fps:.6f}",
            "peak_gpu_memory_mb": f"{peak_gpu_memory_mb:.3f}" if peak_gpu_memory_mb != "" else "",
            "audio_preserved": enhanced_audio and comparison_audio,
            "error": "",
        }
    )
    logger.write(
        f"[TIME] {source.name}, elapsed_seconds={elapsed:.3f}, "
        f"elapsed={format_seconds(elapsed)}, total_elapsed_seconds={total_elapsed:.3f}, "
        f"total_elapsed={format_seconds(total_elapsed)}, processing_fps={processing_fps:.3f}",
        video_log,
    )
    if peak_gpu_memory_mb != "":
        logger.write(f"Peak GPU memory: {peak_gpu_memory_mb:.3f} MB", video_log)
    logger.write(f"[OK] Enhanced: {output}", video_log)
    logger.write(f"[OK] Comparison: {comparison_output}", video_log)
    return result


def write_config(config_file, args, run_dir, output_dir, device, model_metadata):
    values = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_dir": args.input_dir.resolve(),
        "run_dir": run_dir,
        "video_output_dir": output_dir,
        "video_ids": " ".join(args.ids),
        "model": MODEL_NAME,
        "model_class": MODEL_CLASS,
        "dataset": args.dataset,
        "enhance_mode": args.enhance_mode,
        "img_size": "source" if args.use_source_size else args.img_size,
        "weights": model_metadata["weights"],
        "weights_sha256": model_metadata["weights_sha256"],
        "parameter_count": model_metadata["parameter_count"],
        "input_normalization": (
            "source_resolution_rgb_float32_minus1_to_1"
            if args.use_source_size
            else "resize_to_img_size_rgb_float32_minus1_to_1"
        ),
        "luma_mode": (
            "YCrCb_Y_enhanced_with_source_CrCb"
            if args.enhance_mode == "luma"
            else "disabled"
        ),
        "inference_mode": "torch.inference_mode",
        "device": device,
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda or "none",
        "cudnn": torch.backends.cudnn.version() or "none",
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "none",
        "opencv": cv2.__version__,
        "codec": args.codec,
        "audio_requested": not args.no_audio,
        "comparison_layout": "left_original_right_enhanced",
        "progress_interval": args.progress_interval,
        "frame_outputs_saved": False,
    }
    with config_file.open("w", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def append_result(results_file, result):
    exists = results_file.exists()
    with results_file.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: result.get(field, "") for field in RESULT_FIELDS})


def create_failed_result(video_id, source, device, model_metadata, args, error):
    return {
        "video_id": video_id,
        "status": "failed",
        "input": str(source),
        "device": str(device),
        "model": MODEL_NAME,
        "model_class": MODEL_CLASS,
        "dataset": args.dataset,
        "enhance_mode": args.enhance_mode,
        "img_size": "source" if args.use_source_size else args.img_size,
        "codec": args.codec,
        "audio_preserved": False,
        "error": str(error),
        **model_metadata,
    }


def video_id_for(source, requested_ids):
    for video_id in requested_ids:
        if (
            source.stem == video_id
            or source.stem.startswith(f"{video_id}_")
            or source.stem.startswith(f"{video_id}-")
        ):
            return video_id
    return source.stem


def main():
    args = parse_args()
    input_dir = args.input_dir.resolve()
    weights = find_latest_weights(args.result_dir.resolve(), args.dataset)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        args.run_dir.resolve()
        if args.run_dir
        else (args.logs_root.resolve() / f"night_enhancement_{args.dataset}_{timestamp}")
    )
    output_dir = run_dir / "videos"
    run_log = run_dir / "run.log"
    config_file = run_dir / "config.txt"
    results_file = run_dir / "results.csv"

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_log)

    videos = find_videos(input_dir, args.ids)
    if not videos:
        raise RuntimeError(f"No matching videos found for IDs: {', '.join(args.ids)}")

    device = torch.device(args.device)
    network = load_generator(weights, args, device)
    transform = build_transform(None if args.use_source_size else args.img_size)
    model_metadata = {
        "weights": str(weights),
        "weights_sha256": file_sha256(weights),
        "parameter_count": sum(parameter.numel() for parameter in network.parameters()),
    }
    write_config(config_file, args, run_dir, output_dir, device, model_metadata)

    logger.write(f"Run directory: {run_dir}")
    logger.write(f"Model: {MODEL_NAME}, dataset: {args.dataset}, device: {device}")
    logger.write(f"Weights: {weights}")
    logger.write(f"Videos: {', '.join(path.name for path in videos)}")
    logger.write("Frame outputs saved: False")

    run_started = time.perf_counter()
    success_count = 0
    failure_count = 0
    for source in videos:
        video_id = video_id_for(source, args.ids)
        video_log = run_dir / f"{video_id}.log"
        try:
            result = process_video(
                source,
                video_id,
                output_dir,
                network,
                transform,
                device,
                model_metadata,
                args,
                logger,
                video_log,
            )
        except Exception as error:
            result = create_failed_result(video_id, source, device, model_metadata, args, error)
            logger.write(f"[FAILED] {source.name}: {error}", video_log)
        append_result(results_file, result)
        if result["status"] == "success":
            success_count += 1
        elif result["status"] == "failed":
            failure_count += 1

    run_elapsed = time.perf_counter() - run_started
    logger.write(f"Total elapsed: {run_elapsed:.3f} seconds ({format_seconds(run_elapsed)})")
    logger.write(f"Finished: success={success_count}, failed={failure_count}")
    if failure_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
