import argparse
import csv
import hashlib
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from model.IAT_main import IAT


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "rayneo_meta_comparison_20260625" / "大光比场景"
DEFAULT_LOG_ROOT = PROJECT_ROOT / "logs"
DEFAULT_VIDEOS = [
    "001_VID_20260625_203634_雷鸟.mp4",
    "004_VID_20260625_201623_雷鸟.mp4",
    "006_VID_20260625_200345_雷鸟.mp4",
    "023_VID_20260623_194656_雷鸟.mp4",
]


def format_seconds(seconds):
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def log_line(handles, message):
    print(message, flush=True)
    for handle in handles:
        handle.write(message + "\n")
        handle.flush()


def choose_weights(task):
    if task == "exposure":
        return Path("best_Epoch_exposure.pth")
    if task == "enhance":
        return Path("best_Epoch_lol_v1.pth")
    raise ValueError(f"Unsupported task: {task}")


def load_model(task, device):
    weights = choose_weights(task)
    model = IAT().to(device)
    state = torch.load(str(weights), map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, weights


def resize_for_inference(frame_bgr, max_side):
    if max_side <= 0:
        return frame_bgr, frame_bgr.shape[1], frame_bgr.shape[0]

    h, w = frame_bgr.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return frame_bgr, w, h

    scale = max_side / float(long_side)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, w, h


@torch.inference_mode()
def enhance_frame(model, frame_bgr, device, max_side):
    infer_frame, original_w, original_h = resize_for_inference(frame_bgr, max_side)
    rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).to(device=device, dtype=torch.float32) / 255.0
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)

    _, _, enhanced = model(tensor)
    out = enhanced.squeeze(0).detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    out = (out * 255.0).round().astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    if out_bgr.shape[1] != original_w or out_bgr.shape[0] != original_h:
        out_bgr = cv2.resize(out_bgr, (original_w, original_h), interpolation=cv2.INTER_CUBIC)
    return out_bgr


def open_writer(path, fps, width, height, codec):
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter: {path}")
    return writer


def process_video(video_path, run_dir, model, weights, weights_hash, args, device, run_log):
    video_id = video_path.name.split("_", 1)[0]
    video_log_path = run_dir / f"{video_path.stem}.log"
    enhanced_path = run_dir / "videos" / f"{video_path.stem}_iat_{args.task}.mp4"
    comparison_path = run_dir / "videos" / f"{video_path.stem}_iat_{args.task}_comparison.mp4"

    row = {
        "video_id": video_id,
        "status": "failed",
        "input": str(video_path),
        "enhanced_output": str(enhanced_path),
        "comparison_output": str(comparison_path) if args.comparison else "",
        "width": "",
        "height": "",
        "fps": "",
        "source_frames": "",
        "processed_frames": 0,
        "elapsed_seconds": "",
        "total_elapsed_seconds": "",
        "processing_fps": "",
        "device": str(device),
        "peak_gpu_memory_mb": "",
        "model": "Illumination-Adaptive-Transformer",
        "model_class": "IAT",
        "task": args.task,
        "max_side": args.max_side,
        "weights": str(weights.resolve()),
        "weights_sha256": weights_hash,
        "parameter_count": count_parameters(model),
        "codec": args.codec,
        "audio_preserved": False,
        "error": "",
    }

    start_total = time.perf_counter()
    with video_log_path.open("w", encoding="utf-8", newline="\n") as video_log:
        logs = [run_log, video_log]
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open input video: {video_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0:
                fps = 30.0

            row.update(
                {
                    "width": width,
                    "height": height,
                    "fps": f"{fps:.6f}",
                    "source_frames": frames,
                }
            )

            log_line(logs, f"Input: {video_path}")
            log_line(logs, f"Enhanced output: {enhanced_path}")
            if args.comparison:
                log_line(logs, f"Comparison output: {comparison_path}")
                log_line(logs, "Comparison layout: left=original, right=enhanced")
            log_line(logs, f"Resolution: {width}x{height}, FPS: {fps:.3f}, frames: {frames}")
            log_line(logs, f"Model: IAT, class=IAT, task={args.task}, max_side={args.max_side}")
            log_line(logs, f"Weights: {weights.resolve()}, sha256={weights_hash}")
            log_line(
                logs,
                f"Parameters: {row['parameter_count']}, device={device}, codec={args.codec}, audio_requested=False",
            )
            log_line(logs, f"[START] {video_path.name}: {width}x{height}, {fps:.3f} FPS, {frames} frames")

            enhanced_writer = open_writer(enhanced_path, fps, width, height, args.codec)
            comparison_writer = None
            if args.comparison:
                comparison_writer = open_writer(comparison_path, fps, width * 2, height, args.codec)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            processed = 0
            start = time.perf_counter()
            progress_interval = max(1, args.progress_interval)

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                enhanced = enhance_frame(model, frame, device, args.max_side)
                enhanced_writer.write(enhanced)

                if comparison_writer is not None:
                    comparison_writer.write(np.concatenate([frame, enhanced], axis=1))

                processed += 1
                if processed % progress_interval == 0 or (frames > 0 and processed == frames):
                    pct = (processed / frames * 100.0) if frames else 0.0
                    log_line(logs, f"Progress: {processed}/{frames} ({pct:.1f}%)")

            elapsed = time.perf_counter() - start
            total_elapsed = time.perf_counter() - start_total
            processing_fps = processed / elapsed if elapsed > 0 else 0.0
            peak_mb = ""
            if device.type == "cuda":
                peak_mb = torch.cuda.max_memory_allocated(device) / 1024.0 / 1024.0
                row["peak_gpu_memory_mb"] = f"{peak_mb:.3f}"

            row.update(
                {
                    "status": "success",
                    "processed_frames": processed,
                    "elapsed_seconds": f"{elapsed:.6f}",
                    "total_elapsed_seconds": f"{total_elapsed:.6f}",
                    "processing_fps": f"{processing_fps:.6f}",
                }
            )

            log_line(
                logs,
                "[TIME] "
                f"{video_path.name}, elapsed_seconds={elapsed:.3f}, elapsed={format_seconds(elapsed)}, "
                f"total_elapsed_seconds={total_elapsed:.3f}, total_elapsed={format_seconds(total_elapsed)}, "
                f"processing_fps={processing_fps:.3f}",
            )
            if peak_mb != "":
                log_line(logs, f"Peak GPU memory: {peak_mb:.3f} MB")
            log_line(logs, f"[OK] Enhanced: {enhanced_path}")
            if comparison_writer is not None:
                log_line(logs, f"[OK] Comparison: {comparison_path}")

        except Exception as exc:
            row["error"] = repr(exc)
            log_line(logs, f"[ERROR] {video_path.name}: {exc!r}")
        finally:
            try:
                cap.release()
            except Exception:
                pass
            try:
                enhanced_writer.release()
            except Exception:
                pass
            try:
                if comparison_writer is not None:
                    comparison_writer.release()
            except Exception:
                pass

    return row


def write_config(run_dir, args, device, weights, weights_hash, model):
    config_path = run_dir / "config.txt"
    with config_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"algorithm=Illumination-Adaptive-Transformer\n")
        f.write(f"model_class=IAT\n")
        f.write(f"task={args.task}\n")
        f.write(f"input_dir={args.input_dir}\n")
        f.write(f"run_dir={run_dir}\n")
        f.write(f"weights={weights.resolve()}\n")
        f.write(f"weights_sha256={weights_hash}\n")
        f.write(f"parameter_count={count_parameters(model)}\n")
        f.write(f"device={device}\n")
        f.write(f"max_side={args.max_side}\n")
        f.write(f"codec={args.codec}\n")
        f.write(f"comparison={args.comparison}\n")
        f.write(f"audio_preserved=False\n")
        f.write(f"python={sys.version.replace(chr(10), ' ')}\n")
        f.write(f"platform={platform.platform()}\n")
        f.write(f"torch={torch.__version__}\n")
        f.write(f"torch_cuda={torch.version.cuda}\n")
        f.write(f"opencv={cv2.__version__}\n")
        f.write(f"cuda_available={torch.cuda.is_available()}\n")
        if torch.cuda.is_available():
            f.write(f"cuda_device={torch.cuda.get_device_name(0)}\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run IAT video enhancement on RayNeo high-contrast videos."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--task", choices=["enhance", "exposure"], default="enhance")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--codec", type=str, default="mp4v")
    parser.add_argument("--max-side", type=int, default=0, help="0 keeps original resolution.")
    parser.add_argument("--progress-interval", type=int, default=100)
    parser.add_argument("--no-comparison", dest="comparison", action="store_false")
    parser.set_defaults(comparison=True)
    parser.add_argument("--videos", nargs="*", default=DEFAULT_VIDEOS)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"iat_rayneo_high_contrast_{args.task}_{timestamp}"
    run_dir = args.log_root / run_name
    (run_dir / "videos").mkdir(parents=True, exist_ok=True)

    model, weights = load_model(args.task, device)
    weights_hash = sha256_file(weights)
    write_config(run_dir, args, device, weights, weights_hash, model)

    rows = []
    start_all = time.perf_counter()
    run_log_path = run_dir / "run.log"
    with run_log_path.open("w", encoding="utf-8", newline="\n") as run_log:
        log_line([run_log], f"Run directory: {run_dir}")
        log_line([run_log], f"Model: Illumination-Adaptive-Transformer, device: {device}")
        log_line([run_log], f"Weights: {weights.resolve()}")
        log_line([run_log], "Videos: " + ", ".join(args.videos))

        for name in args.videos:
            rows.append(
                process_video(args.input_dir / name, run_dir, model, weights, weights_hash, args, device, run_log)
            )

        total_elapsed = time.perf_counter() - start_all
        success = sum(1 for row in rows if row["status"] == "success")
        failed = len(rows) - success
        log_line([run_log], f"Total elapsed: {total_elapsed:.3f} seconds ({format_seconds(total_elapsed)})")
        log_line([run_log], f"Finished: success={success}, failed={failed}")

    results_path = run_dir / "results.csv"
    fieldnames = [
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
        "task",
        "max_side",
        "weights",
        "weights_sha256",
        "parameter_count",
        "codec",
        "audio_preserved",
        "error",
    ]
    with results_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if any(row["status"] != "success" for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
