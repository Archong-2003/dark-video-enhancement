#!/usr/bin/env bash

set -uo pipefail

# Run from the project root:
#   bash tools/compare_4way.sh
# Use old RGB Zero-DCE++ outputs:
#   ZERO_DCE_SUFFIX=zero_dce_pp bash tools/compare_4way.sh
#
# Layout:
#   original              | gamma + CLAHE
#   NLM + gamma + CLAHE   | Zero-DCE++ luma

FFMPEG_BIN="${FFMPEG_BIN:-ffmpeg}"
TILE_WIDTH="${TILE_WIDTH:-960}"
TILE_HEIGHT="${TILE_HEIGHT:-1280}"
CRF="${CRF:-18}"
PRESET="${PRESET:-veryfast}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
LOGS_DIR="${LOGS_DIR:-${PROJECT_DIR}/logs}"

GAMMA_CLAHE_DIR="${GAMMA_CLAHE_DIR:-${LOGS_DIR}/clahe_test_20260610_104245/videos}"
NLM_GAMMA_CLAHE_DIR="${NLM_GAMMA_CLAHE_DIR:-${LOGS_DIR}/clahe_test_20260610_111757/videos}"
ZERO_DCE_021_DIR="${ZERO_DCE_021_DIR:-${LOGS_DIR}/zero_dce_pp_test_20260610_150445/videos}"
ZERO_DCE_OTHER_DIR="${ZERO_DCE_OTHER_DIR:-${LOGS_DIR}/zero_dce_pp_test_20260610_151915/videos}"
ZERO_DCE_SUFFIX="${ZERO_DCE_SUFFIX:-zero_dce_pp_luma}"

VIDEO_IDS=(
  "021"
  "029"
  "034"
  "035"
  "041"
)

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
RUN_DIR="${OUTPUT_DIR:-${LOGS_DIR}/compare_4way_${TIMESTAMP}}"
VIDEO_OUTPUT_DIR="${RUN_DIR}/videos"
RUN_LOG="${RUN_DIR}/run.log"
CONFIG_FILE="${RUN_DIR}/config.txt"

if ! command -v "${FFMPEG_BIN}" >/dev/null 2>&1; then
  echo "[ERROR] FFmpeg was not found: ${FFMPEG_BIN}" >&2
  echo "Activate the Conda environment containing ffmpeg, then run again." >&2
  exit 2
fi

mkdir -p "${VIDEO_OUTPUT_DIR}"

{
  echo "timestamp=${TIMESTAMP}"
  echo "data_dir=${DATA_DIR}"
  echo "gamma_clahe_dir=${GAMMA_CLAHE_DIR}"
  echo "nlm_gamma_clahe_dir=${NLM_GAMMA_CLAHE_DIR}"
  echo "zero_dce_021_dir=${ZERO_DCE_021_DIR}"
  echo "zero_dce_other_dir=${ZERO_DCE_OTHER_DIR}"
  echo "zero_dce_suffix=${ZERO_DCE_SUFFIX}"
  echo "output_dir=${VIDEO_OUTPUT_DIR}"
  echo "video_ids=${VIDEO_IDS[*]}"
  echo "tile_size=${TILE_WIDTH}x${TILE_HEIGHT}"
  echo "layout=top_left_original,top_right_gamma_clahe,bottom_left_nlm_gamma_clahe,bottom_right_${ZERO_DCE_SUFFIX}"
  echo "codec=libx264"
  echo "crf=${CRF}"
  echo "preset=${PRESET}"
  echo "audio=false"
} > "${CONFIG_FILE}"

find_one() {
  local directory="$1"
  local pattern="$2"
  local label="$3"
  local matches=()

  shopt -s nullglob
  matches=("${directory}"/${pattern})
  shopt -u nullglob

  if (( ${#matches[@]} != 1 )); then
    echo "[ERROR] ${label}: expected 1 file, found ${#matches[@]} for ${directory}/${pattern}" >&2
    return 1
  fi

  printf '%s\n' "${matches[0]}"
}

FILTER_COMPLEX="
  [0:v]setpts=PTS-STARTPTS,scale=${TILE_WIDTH}:${TILE_HEIGHT}:force_original_aspect_ratio=decrease,pad=${TILE_WIDTH}:${TILE_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v0];
  [1:v]setpts=PTS-STARTPTS,scale=${TILE_WIDTH}:${TILE_HEIGHT}:force_original_aspect_ratio=decrease,pad=${TILE_WIDTH}:${TILE_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v1];
  [2:v]setpts=PTS-STARTPTS,scale=${TILE_WIDTH}:${TILE_HEIGHT}:force_original_aspect_ratio=decrease,pad=${TILE_WIDTH}:${TILE_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v2];
  [3:v]setpts=PTS-STARTPTS,scale=${TILE_WIDTH}:${TILE_HEIGHT}:force_original_aspect_ratio=decrease,pad=${TILE_WIDTH}:${TILE_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v3];
  [v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1[out]
"

echo "Run directory: ${RUN_DIR}" | tee -a "${RUN_LOG}"
echo "Output layout: original | gamma+CLAHE / NLM+gamma+CLAHE | Zero-DCE++ (${ZERO_DCE_SUFFIX})" | tee -a "${RUN_LOG}"

success_count=0
failure_count=0

for video_id in "${VIDEO_IDS[@]}"; do
  original="$(find_one "${DATA_DIR}" "${video_id}_*.mp4" "original ${video_id}")" || {
    failure_count=$((failure_count + 1))
    continue
  }
  gamma_clahe="$(find_one "${GAMMA_CLAHE_DIR}" "${video_id}_*_clahe.mp4" "gamma+CLAHE ${video_id}")" || {
    failure_count=$((failure_count + 1))
    continue
  }
  nlm_gamma_clahe="$(find_one "${NLM_GAMMA_CLAHE_DIR}" "${video_id}_*_clahe.mp4" "NLM+gamma+CLAHE ${video_id}")" || {
    failure_count=$((failure_count + 1))
    continue
  }

  if [[ "${video_id}" == "021" ]]; then
    zero_dce_dir="${ZERO_DCE_021_DIR}"
  else
    zero_dce_dir="${ZERO_DCE_OTHER_DIR}"
  fi
  zero_dce="$(find_one "${zero_dce_dir}" "${video_id}_*_${ZERO_DCE_SUFFIX}.mp4" "Zero-DCE++ ${video_id}")" || {
    failure_count=$((failure_count + 1))
    continue
  }

  output_video="${VIDEO_OUTPUT_DIR}/${video_id}_compare_4way.mp4"
  video_log="${RUN_DIR}/${video_id}.log"

  {
    echo "[START] ${video_id}"
    echo "  original=${original}"
    echo "  gamma_clahe=${gamma_clahe}"
    echo "  nlm_gamma_clahe=${nlm_gamma_clahe}"
    echo "  zero_dce=${zero_dce}"
    echo "  output=${output_video}"
  } | tee -a "${RUN_LOG}"

  "${FFMPEG_BIN}" -y \
    -i "${original}" \
    -i "${gamma_clahe}" \
    -i "${nlm_gamma_clahe}" \
    -i "${zero_dce}" \
    -filter_complex "${FILTER_COMPLEX}" \
    -map "[out]" \
    -an \
    -c:v libx264 \
    -crf "${CRF}" \
    -preset "${PRESET}" \
    -pix_fmt yuv420p \
    -movflags +faststart \
    "${output_video}" \
    2>&1 | tee "${video_log}"
  status=${PIPESTATUS[0]}

  if (( status == 0 )); then
    echo "[OK] ${output_video}" | tee -a "${RUN_LOG}"
    success_count=$((success_count + 1))
  else
    echo "[FAILED] ${video_id}, FFmpeg exit code ${status}; see ${video_log}" | tee -a "${RUN_LOG}"
    failure_count=$((failure_count + 1))
  fi
done

echo "Finished: success=${success_count}, failed=${failure_count}" | tee -a "${RUN_LOG}"

if (( failure_count > 0 )); then
  exit 1
fi
