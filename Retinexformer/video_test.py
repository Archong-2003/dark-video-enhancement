#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run Retinexformer on RayNeo videos and write logs in the project style."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from basicsr.models import create_model
from basicsr.utils.options import parse as parse_options


PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
DEFAULT_INPUT_DIR = WORKSPACE_DIR / "data" / "rayneo_meta_comparison_20260625" / "大光比场景"
DEFAULT_LOGS_DIR = WORKSPACE_DIR / "logs"
DEFAULT_WEIGHTS = PROJECT_DIR / "pretrained_weights" / "LOL_v2_real.pth"
DEFAULT_OPT = PROJECT_DIR / "Options" / "RetinexFormer_LOL_v2_real.yml"
DEFAULT_VIDEOS = (
    "001_VID_20260625_203634_雷鸟.mp4",
    "004_VID_20260625_201623_雷鸟.mp4",
    "006_VID_20260625_200345_雷鸟.mp4",
    "023_VID_20260623_194656_雷鸟.mp4",
)


CSV_FIELDS = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enhance videos with Retinexformer and write logs/results.csv."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--base-opt", type=Path, default=DEFAULT_OPT)
    parser.add_argument("--dataset", default="rayneo_video")
    parser.add_argument("--run-prefix", default="retinexformer_rayneo_high_contrast_lolv2real")
    parser.add_argument("--videos", nargs="*", default=list(DEFAULT_VIDEOS))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--crf", default="18")
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--comparison", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preserve-audio", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--self-ensemble", action="store_true")
    parser.add_argument(
        "--keep-frames",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compatibility option; direct video mode does not write intermediate frames.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0, help="Process only the first N frames when > 0.")
    return parser.parse_args()


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, text: str) -> None:
        for file in self.files:
            file.write(text)
            file.flush()

    def flush(self) -> None:
        for file in self.files:
            file.flush()


@contextmanager
def tee_stdout(*paths: Path):
    original_out = sys.stdout
    original_err = sys.stderr
    files = [path.open("a", encoding="utf-8", newline="") for path in paths]
    tee = Tee(original_out, *files)
    sys.stdout = tee
    sys.stderr = tee
    try:
        yield
    finally:
        sys.stdout = original_out
        sys.stderr = original_err
        for file in files:
            file.close()


def format_seconds(seconds: float) -> str:
    seconds_int = int(round(seconds))
    h = seconds_int // 3600
    m = (seconds_int % 3600) // 60
    s = seconds_int % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"{name} not found in PATH. Install it in the active conda environment.")


def project_env() -> dict[str, str]:
    env = os.environ.copy()
    old_pythonpath = env.get("PYTHONPATH")
    project_path = str(PROJECT_DIR)
    env["PYTHONPATH"] = (
        project_path if not old_pythonpath else project_path + os.pathsep + old_pythonpath
    )
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_command(cmd: list[str], log_prefix: str | None = None) -> None:
    if log_prefix:
        print(log_prefix)
    print("$ " + " ".join(str(part) for part in cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_DIR),
        env=project_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def probe_video(path: Path) -> dict[str, float | int | str]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    output = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")
    stream = json.loads(output)["streams"][0]
    fps_expr = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1"
    fps = eval_fraction(fps_expr)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "fps_expr": fps_expr,
        "frames": int(stream["nb_frames"]) if stream.get("nb_frames", "N/A").isdigit() else 0,
    }


def eval_fraction(expr: str) -> float:
    if "/" not in expr:
        return float(expr)
    num, den = expr.split("/", 1)
    den_float = float(den)
    if den_float == 0:
        return 0.0
    return float(num) / den_float


def count_pngs(path: Path) -> int:
    return sum(1 for _ in path.glob("*.png"))


def write_config(args: argparse.Namespace, run_dir: Path, weights_hash: str, device_info: dict[str, str]) -> None:
    config = run_dir / "config.txt"
    lines = [
        "algorithm=Retinexformer",
        "model_class=RetinexFormer",
        "task=low_light_enhancement",
        f"input_dir={args.input_dir}",
        f"run_dir={run_dir}",
        f"weights={args.weights}",
        f"weights_sha256={weights_hash}",
        "parameter_count=",
        f"device={device_info.get('device', '')}",
        "max_side=0",
        "codec=libx264",
        f"comparison={args.comparison}",
        f"audio_preserved={args.preserve_audio}",
        f"self_ensemble={args.self_ensemble}",
        "frame_mode=direct_video_capture",
        f"python={sys.version.replace(os.linesep, ' ')}",
        f"platform={platform.platform()}",
        f"torch={device_info.get('torch', '')}",
        f"torch_cuda={device_info.get('torch_cuda', '')}",
        f"opencv={device_info.get('opencv', '')}",
        f"cuda_available={device_info.get('cuda_available', '')}",
        f"cuda_device={device_info.get('cuda_device', '')}",
    ]
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")


def get_device_info() -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = str(torch.version.cuda)
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["cuda_device"] = torch.cuda.get_device_name(0)
        else:
            info["device"] = "cpu"
            info["cuda_device"] = ""
    except Exception as exc:
        info["torch"] = f"unavailable: {exc}"
        info["device"] = "unknown"
    try:
        import cv2

        info["opencv"] = cv2.__version__
    except Exception as exc:
        info["opencv"] = f"unavailable: {exc}"
    return info


def count_parameters(model: torch.nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def load_retinexformer(opt_path: Path, weights: Path, device: torch.device) -> torch.nn.Module:
    opt = parse_options(str(opt_path), is_train=False)
    opt["dist"] = False
    model = create_model(opt).net_g
    checkpoint = torch.load(str(weights), map_location=device)
    state = checkpoint["params"] if isinstance(checkpoint, dict) and "params" in checkpoint else checkpoint
    try:
        model.load_state_dict(state)
    except RuntimeError:
        prefixed = {f"module.{key}": value for key, value in state.items()}
        model.load_state_dict(prefixed)
    model.to(device)
    model.eval()
    return model


def self_ensemble_tensor(x: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
    def forward_transformed(hflip: bool, vflip: bool, rotate: bool) -> torch.Tensor:
        transformed = x
        if hflip:
            transformed = torch.flip(transformed, (-2,))
        if vflip:
            transformed = torch.flip(transformed, (-1,))
        if rotate:
            transformed = torch.rot90(transformed, dims=(-2, -1))
        output = model(transformed)
        if rotate:
            output = torch.rot90(output, dims=(-2, -1), k=3)
        if vflip:
            output = torch.flip(output, (-1,))
        if hflip:
            output = torch.flip(output, (-2,))
        return output

    outputs = [
        forward_transformed(hflip, vflip, rotate)
        for hflip in (False, True)
        for vflip in (False, True)
        for rotate in (False, True)
    ]
    return torch.mean(torch.stack(outputs), dim=0)


@torch.inference_mode()
def enhance_frame(frame_bgr: np.ndarray, model: torch.nn.Module, device: torch.device, self_ensemble: bool) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = np.float32(rgb) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0).to(device)

    factor = 4
    _, _, height, width = tensor.shape
    padded_h = ((height + factor) // factor) * factor
    padded_w = ((width + factor) // factor) * factor
    pad_h = padded_h - height if height % factor != 0 else 0
    pad_w = padded_w - width if width % factor != 0 else 0
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

    if height < 3000 and width < 3000:
        restored = self_ensemble_tensor(tensor, model) if self_ensemble else model(tensor)
    else:
        tensor_1 = tensor[:, :, :, 1::2]
        tensor_2 = tensor[:, :, :, 0::2]
        restored_1 = self_ensemble_tensor(tensor_1, model) if self_ensemble else model(tensor_1)
        restored_2 = self_ensemble_tensor(tensor_2, model) if self_ensemble else model(tensor_2)
        restored = torch.zeros_like(tensor)
        restored[:, :, :, 1::2] = restored_1
        restored[:, :, :, 0::2] = restored_2

    restored = restored[:, :, :height, :width].clamp(0.0, 1.0)
    output = restored.squeeze(0).permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()
    return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)


def open_writer(path: Path, fps: float, width: int, height: int, codec: str) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter: {path}")
    return writer


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def process_video(
    video_path: Path,
    args: argparse.Namespace,
    run_dir: Path,
    videos_dir: Path,
    model: torch.nn.Module,
    device: torch.device,
    parameter_count: int,
    weights_hash: str,
    device_info: dict[str, str],
    run_start: float,
) -> dict[str, object]:
    video_stem = video_path.stem
    video_id = video_stem.split("_", 1)[0]
    video_log = run_dir / f"{video_stem}.log"
    enhanced_video = videos_dir / f"{video_stem}_retinexformer_lolv2real.mp4"
    comparison_video = videos_dir / f"{video_stem}_retinexformer_lolv2real_comparison.mp4"

    with tee_stdout(run_dir / "run.log", video_log):
        print(f"Input: {video_path}")
        print(f"Enhanced output: {enhanced_video}")
        print(f"Comparison output: {comparison_video if args.comparison else ''}")
        print("Frame mode: direct VideoCapture -> Retinexformer -> VideoWriter")
        print("Comparison layout: left=original, right=enhanced" if args.comparison else "Comparison: disabled")
        start = time.perf_counter()
        cap = None
        enhanced_writer = None
        comparison_writer = None
        try:
            if not video_path.exists():
                raise FileNotFoundError(video_path)
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open input video: {video_path}")

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0:
                fps = 30.0

            print(f"Resolution: {width}x{height}, FPS: {fps:.3f}, frames: {source_frames}")
            print("Model: Retinexformer, class=RetinexFormer, task=low_light_enhancement, max_side=0")
            print(f"Weights: {args.weights}, sha256={weights_hash}")
            print(f"Parameters: {parameter_count}, device={device}, codec=mp4v, audio_requested=False")
            print(f"[START] {video_path.name}: {width}x{height}, {fps:.3f} FPS, {source_frames} frames")

            if enhanced_video.exists() and not args.overwrite:
                raise FileExistsError(f"Output already exists: {enhanced_video}")
            if comparison_video.exists() and args.comparison and not args.overwrite:
                raise FileExistsError(f"Output already exists: {comparison_video}")

            enhanced_writer = open_writer(enhanced_video, fps, width, height, "mp4v")
            if args.comparison:
                comparison_writer = open_writer(comparison_video, fps, width * 2, height, "mp4v")

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            processed_frames = 0
            progress_interval = max(1, args.progress_interval)
            while True:
                if args.max_frames > 0 and processed_frames >= args.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break

                enhanced = enhance_frame(frame, model, device, args.self_ensemble)
                enhanced_writer.write(enhanced)
                if comparison_writer is not None:
                    comparison_writer.write(np.concatenate([frame, enhanced], axis=1))

                processed_frames += 1
                if processed_frames % progress_interval == 0 or (
                    source_frames > 0 and processed_frames == source_frames
                ):
                    pct = (processed_frames / source_frames * 100.0) if source_frames else 0.0
                    print(f"Progress: {processed_frames}/{source_frames} ({pct:.1f}%)")

            elapsed = time.perf_counter() - start
            total_elapsed = time.perf_counter() - run_start
            processing_fps = processed_frames / elapsed if elapsed > 0 else 0.0
            peak_gpu_memory = ""
            if device.type == "cuda":
                peak_gpu_memory = f"{torch.cuda.max_memory_allocated(device) / 1024.0 / 1024.0:.3f}"
            print(
                f"[TIME] {video_path.name}, elapsed_seconds={elapsed:.3f}, "
                f"elapsed={format_seconds(elapsed)}, total_elapsed_seconds={total_elapsed:.3f}, "
                f"total_elapsed={format_seconds(total_elapsed)}, processing_fps={processing_fps:.3f}"
            )
            if peak_gpu_memory:
                print(f"Peak GPU memory: {peak_gpu_memory} MB")
            print(f"[OK] Enhanced: {enhanced_video}")
            if args.comparison:
                print(f"[OK] Comparison: {comparison_video}")

            return {
                "video_id": video_id,
                "status": "success",
                "input": str(video_path),
                "enhanced_output": str(enhanced_video),
                "comparison_output": str(comparison_video) if args.comparison else "",
                "width": width,
                "height": height,
                "fps": f"{fps:.6f}",
                "source_frames": source_frames,
                "processed_frames": processed_frames,
                "elapsed_seconds": f"{elapsed:.6f}",
                "total_elapsed_seconds": f"{total_elapsed:.6f}",
                "processing_fps": f"{processing_fps:.6f}",
                "device": device_info.get("device", ""),
                "peak_gpu_memory_mb": peak_gpu_memory,
                "model": "Retinexformer",
                "model_class": "RetinexFormer",
                "task": "low_light_enhancement",
                "max_side": 0,
                "weights": str(args.weights),
                "weights_sha256": weights_hash,
                "parameter_count": parameter_count,
                "codec": "mp4v",
                "audio_preserved": False,
                "error": "",
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            total_elapsed = time.perf_counter() - run_start
            print(f"[ERROR] {video_path.name}: {exc}")
            return {
                "video_id": video_id,
                "status": "failed",
                "input": str(video_path),
                "enhanced_output": str(enhanced_video),
                "comparison_output": str(comparison_video) if args.comparison else "",
                "elapsed_seconds": f"{elapsed:.6f}",
                "total_elapsed_seconds": f"{total_elapsed:.6f}",
                "device": device_info.get("device", ""),
                "model": "Retinexformer",
                "model_class": "RetinexFormer",
                "task": "low_light_enhancement",
                "max_side": 0,
                "weights": str(args.weights),
                "weights_sha256": weights_hash,
                "codec": "mp4v",
                "audio_preserved": False,
                "error": repr(exc),
            }
        finally:
            if cap is not None:
                cap.release()
            if enhanced_writer is not None:
                enhanced_writer.release()
            if comparison_writer is not None:
                comparison_writer.release()


def main() -> int:
    args = parse_args()
    args.input_dir = args.input_dir.resolve()
    args.logs_dir = args.logs_dir.resolve()
    args.weights = args.weights.resolve()
    args.base_opt = args.base_opt.resolve()

    if not args.weights.exists():
        raise FileNotFoundError(f"Missing weights: {args.weights}")
    if not args.base_opt.exists():
        raise FileNotFoundError(f"Missing base option YAML: {args.base_opt}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.logs_dir / f"{args.run_prefix}_{timestamp}"
    videos_dir = run_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=False)

    weights_hash = sha256_file(args.weights)
    device_info = get_device_info()
    write_config(args, run_dir, weights_hash, device_info)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_retinexformer(args.base_opt, args.weights, device)
    parameter_count = count_parameters(model)

    run_start = time.perf_counter()
    rows: list[dict[str, object]] = []
    with tee_stdout(run_dir / "run.log"):
        print(f"Run directory: {run_dir}")
        print(f"Model: Retinexformer, device: {device_info.get('device', '')}")
        print(f"Weights: {args.weights}")
        print(f"Parameters: {parameter_count}")
        print("Frame mode: direct VideoCapture -> Retinexformer -> VideoWriter")
        print(f"Videos: {', '.join(args.videos)}")

    for video_name in args.videos:
        row = process_video(
            args.input_dir / video_name,
            args,
            run_dir,
            videos_dir,
            model,
            device,
            parameter_count,
            weights_hash,
            device_info,
            run_start,
        )
        rows.append(row)
        write_csv(run_dir / "results.csv", rows)

    success = sum(1 for row in rows if row.get("status") == "success")
    failed = len(rows) - success
    total_elapsed = time.perf_counter() - run_start
    with tee_stdout(run_dir / "run.log"):
        print(f"Total elapsed: {total_elapsed:.3f} seconds ({format_seconds(total_elapsed)})")
        print(f"Finished: success={success}, failed={failed}")
        print(f"Results CSV: {run_dir / 'results.csv'}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
