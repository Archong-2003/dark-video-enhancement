#!/usr/bin/env bash

set -uo pipefail

# Run from VS Code CMD with: bash test_clahe.sh
# These values are the main test configuration.
CLIP_LIMIT="2.0"
TILE_GRID_WIDTH="8"
TILE_GRID_HEIGHT="8"
DEVICE="gpu"
# DEVICE="cpu"
GPU_ID="0"
CODEC="mp4v"
PROGRESS_INTERVAL="100"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT_DIR="${INPUT_DIR:-${SCRIPT_DIR}/data}"
LOGS_ROOT="${LOGS_ROOT:-${SCRIPT_DIR}/logs}"
PYTHON_BIN="${PYTHON_BIN:-python}"

VIDEO_PREFIXES=(
  "021"
  "029"
  "034"
  "035"
  "041"
)

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[ERROR] Python was not found: ${PYTHON_BIN}" >&2
  echo "Activate the Conda environment before running this script." >&2
  exit 2
fi

if ! "${PYTHON_BIN}" -c "import cv2" >/dev/null 2>&1; then
  echo "[ERROR] Python cannot import OpenCV (cv2)." >&2
  echo "Activate the dark-video-enhancement Conda environment first." >&2
  exit 2
fi

if [[ "${DEVICE}" == "gpu" ]]; then
  if ! "${PYTHON_BIN}" -c "import cv2, sys; sys.exit(0 if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > ${GPU_ID} and hasattr(cv2.cuda, 'createCLAHE') else 1)" >/dev/null 2>&1; then
    echo "[ERROR] OpenCV CUDA CLAHE is unavailable on GPU ${GPU_ID}." >&2
    echo "Install a CUDA-enabled OpenCV build, or set DEVICE=\"cpu\"." >&2
    exit 2
  fi
fi

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
RUN_DIR="${LOGS_ROOT}/clahe_test_${TIMESTAMP}"
VIDEO_OUTPUT_DIR="${RUN_DIR}/videos"
RUN_LOG="${RUN_DIR}/run.log"
CONFIG_FILE="${RUN_DIR}/config.txt"

mkdir -p "${VIDEO_OUTPUT_DIR}"

{
  echo "timestamp=${TIMESTAMP}"
  echo "input_dir=${INPUT_DIR}"
  echo "run_dir=${RUN_DIR}"
  echo "clip_limit=${CLIP_LIMIT}"
  echo "tile_grid_size=${TILE_GRID_WIDTH}x${TILE_GRID_HEIGHT}"
  echo "device=${DEVICE}"
  echo "gpu_id=${GPU_ID}"
  echo "codec=${CODEC}"
  echo "audio_preserved=false"
  echo "comparison_layout=left_original_right_enhanced"
  echo "video_prefixes=${VIDEO_PREFIXES[*]}"
} > "${CONFIG_FILE}"

echo "Run directory: ${RUN_DIR}" | tee -a "${RUN_LOG}"
echo "CLAHE: clipLimit=${CLIP_LIMIT}, tileGridSize=${TILE_GRID_WIDTH}x${TILE_GRID_HEIGHT}" | tee -a "${RUN_LOG}"
echo "Device: ${DEVICE}, GPU ID: ${GPU_ID}" | tee -a "${RUN_LOG}"

success_count=0
failure_count=0

for prefix in "${VIDEO_PREFIXES[@]}"; do
  matches=("${INPUT_DIR}/${prefix}_"*.mp4)

  if [[ ! -e "${matches[0]}" ]]; then
    echo "[ERROR] No input video found for prefix ${prefix}" | tee -a "${RUN_LOG}"
    failure_count=$((failure_count + 1))
    continue
  fi

  if (( ${#matches[@]} > 1 )); then
    echo "[ERROR] Multiple input videos found for prefix ${prefix}" | tee -a "${RUN_LOG}"
    failure_count=$((failure_count + 1))
    continue
  fi

  input_video="${matches[0]}"
  input_name="$(basename "${input_video}")"
  output_video="${VIDEO_OUTPUT_DIR}/${input_name%.mp4}_clahe.mp4"
  comparison_video="${VIDEO_OUTPUT_DIR}/${input_name%.mp4}_comparison.mp4"
  video_log="${RUN_DIR}/${prefix}.log"

  echo "[START] ${input_name}" | tee -a "${RUN_LOG}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/enhance_video_clahe.py" \
    --input "${input_video}" \
    --output "${output_video}" \
    --comparison-output "${comparison_video}" \
    --device "${DEVICE}" \
    --gpu-id "${GPU_ID}" \
    --clip-limit "${CLIP_LIMIT}" \
    --tile-grid-size "${TILE_GRID_WIDTH}" "${TILE_GRID_HEIGHT}" \
    --codec "${CODEC}" \
    --progress-interval "${PROGRESS_INTERVAL}" \
    2>&1 | tee "${video_log}"
  status=${PIPESTATUS[0]}

  if (( status == 0 )); then
    echo "[OK] Enhanced: ${output_video}" | tee -a "${RUN_LOG}"
    echo "[OK] Comparison: ${comparison_video}" | tee -a "${RUN_LOG}"
    success_count=$((success_count + 1))
  else
    echo "[FAILED] ${input_name}, exit code ${status}" | tee -a "${RUN_LOG}"
    failure_count=$((failure_count + 1))
  fi
done

echo "Finished: success=${success_count}, failed=${failure_count}" | tee -a "${RUN_LOG}"

if (( failure_count > 0 )); then
  exit 1
fi
