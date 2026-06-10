#!/usr/bin/env bash

set -uo pipefail

# Run from VS Code CMD with: bash test_clahe.sh
# These values are the main test configuration.
GAMMA="0.6"
CLIP_LIMIT="2.0"
TILE_GRID_WIDTH="8"
TILE_GRID_HEIGHT="8"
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
  echo "gamma=${GAMMA}"
  echo "clip_limit=${CLIP_LIMIT}"
  echo "tile_grid_size=${TILE_GRID_WIDTH}x${TILE_GRID_HEIGHT}"
  echo "processing_backend=opencv_cpu"
  echo "codec=${CODEC}"
  echo "audio_preserved=false"
  echo "comparison_layout=left_original_right_enhanced"
  echo "video_prefixes=${VIDEO_PREFIXES[*]}"
} > "${CONFIG_FILE}"

echo "Run directory: ${RUN_DIR}" | tee -a "${RUN_LOG}"
echo "Gamma: ${GAMMA}" | tee -a "${RUN_LOG}"
echo "CLAHE: clipLimit=${CLIP_LIMIT}, tileGridSize=${TILE_GRID_WIDTH}x${TILE_GRID_HEIGHT}" | tee -a "${RUN_LOG}"
echo "Processing backend: OpenCV CPU" | tee -a "${RUN_LOG}"

success_count=0
failure_count=0
run_start_seconds=${SECONDS}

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
  video_start_seconds=${SECONDS}
  "${PYTHON_BIN}" "${SCRIPT_DIR}/enhance_video_clahe.py" \
    --input "${input_video}" \
    --output "${output_video}" \
    --comparison-output "${comparison_video}" \
    --gamma "${GAMMA}" \
    --clip-limit "${CLIP_LIMIT}" \
    --tile-grid-size "${TILE_GRID_WIDTH}" "${TILE_GRID_HEIGHT}" \
    --codec "${CODEC}" \
    --progress-interval "${PROGRESS_INTERVAL}" \
    2>&1 | tee "${video_log}"
  status=${PIPESTATUS[0]}
  video_elapsed_seconds=$((SECONDS - video_start_seconds))
  printf -v video_elapsed_hms '%02d:%02d:%02d' \
    $((video_elapsed_seconds / 3600)) \
    $(((video_elapsed_seconds % 3600) / 60)) \
    $((video_elapsed_seconds % 60))
  echo "[TIME] ${input_name}, elapsed_seconds=${video_elapsed_seconds}, elapsed=${video_elapsed_hms}" \
    | tee -a "${video_log}" "${RUN_LOG}"

  if (( status == 0 )); then
    echo "[OK] Enhanced: ${output_video}" | tee -a "${RUN_LOG}"
    echo "[OK] Comparison: ${comparison_video}" | tee -a "${RUN_LOG}"
    success_count=$((success_count + 1))
  else
    echo "[FAILED] ${input_name}, exit code ${status}" | tee -a "${RUN_LOG}"
    failure_count=$((failure_count + 1))
  fi
done

run_elapsed_seconds=$((SECONDS - run_start_seconds))
printf -v run_elapsed_hms '%02d:%02d:%02d' \
  $((run_elapsed_seconds / 3600)) \
  $(((run_elapsed_seconds % 3600) / 60)) \
  $((run_elapsed_seconds % 60))
echo "Total elapsed: ${run_elapsed_seconds} seconds (${run_elapsed_hms})" | tee -a "${RUN_LOG}"
echo "Finished: success=${success_count}, failed=${failure_count}" | tee -a "${RUN_LOG}"

if (( failure_count > 0 )); then
  exit 1
fi
