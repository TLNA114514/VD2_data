#!/usr/bin/env bash
# Portable multi-GPU Slurm cluster launcher for ego_hand_routeA.
# Zero hardcoded cluster paths: specify --account / --partition as needed for your cluster.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_PATH=""
WINDOWS_JSONL=""
DATASET_ROOT=""
OUTPUT_DIR=""
INTRINSICS=""
DEFAULT_FOV_DEG="65.0"
VIDEO_GLOB=""
CHUNK_FRAMES="900"
GPUS="8"
TIME_LIMIT="01:00:00"
PARTITION=""
ACCOUNT=""
RESIZE="480"
VD2_FT_CKPT="${VD2_FT_CKPT:-}"
CLEAN_HARDWARE=0
HW_INFER_RES="768"
HW_STEPS="12"
HW_PROMPTS=""
QA_EVERY="20"
RENDER_QA_VIDEO=0
NO_VERTS=0
USE_TACTILE=0
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input)           INPUT_PATH="$2"; shift 2 ;;
    --windows-jsonl)   WINDOWS_JSONL="$2"; shift 2 ;;
    --dataset-root)    DATASET_ROOT="$2"; shift 2 ;;
    --output)          OUTPUT_DIR="$2"; shift 2 ;;
    --intrinsics)      INTRINSICS="$2"; shift 2 ;;
    --default-fov-deg) DEFAULT_FOV_DEG="$2"; shift 2 ;;
    --video-glob)      VIDEO_GLOB="$2"; shift 2 ;;
    --chunk-frames)    CHUNK_FRAMES="$2"; shift 2 ;;
    --gpus)            GPUS="$2"; shift 2 ;;
    --time)            TIME_LIMIT="$2"; shift 2 ;;
    --partition)       PARTITION="$2"; shift 2 ;;
    --account)         ACCOUNT="$2"; shift 2 ;;
    --resize)          RESIZE="$2"; shift 2 ;;
    --vd2-ft-ckpt)     VD2_FT_CKPT="$2"; shift 2 ;;
    --clean-hardware)  CLEAN_HARDWARE=1; shift ;;
    --hw-infer-res)    HW_INFER_RES="$2"; shift 2 ;;
    --hw-steps)        HW_STEPS="$2"; shift 2 ;;
    --hw-prompts)      HW_PROMPTS="$2"; shift 2 ;;
    --qa-every)        QA_EVERY="$2"; shift 2 ;;
    --render-qa-video) RENDER_QA_VIDEO=1; shift ;;
    --no-verts)        NO_VERTS=1; shift ;;
    --use-tactile)     USE_TACTILE=1; shift ;;
    --overwrite)       OVERWRITE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash slurm/submit_array.sh (--input <path> | --windows-jsonl <jsonl> --dataset-root <dir>) --output <dir> [options]

Options:
  --input <path>             Video (.mp4/.h264), episode dir, or dataset root
  --windows-jsonl <jsonl>    Pre-segmented windows.jsonl over Quest/PICO raw .h264 takes
  --dataset-root <dir>       Dataset root directory referenced by --windows-jsonl
  --output <dir>             Output root directory (required)
  --chunk-frames <N>         Max frames per chunk for long raw .h264 takes (default: 900)
  --gpus <N>                 Parallel GPU shard count (default: 8)
  --time <HH:MM:SS>          Per-shard Slurm walltime (default: 01:00:00)
  --partition <name>         Slurm partition(s), e.g. gpu or icrc_group,gpu
  --account <name>           Slurm account name (optional)
  --vd2-ft-ckpt <dir>        Optional fine-tuned/merged ViDiHand2 checkpoint dir (projector.safetensors + tower_lora.safetensors)
  --clean-hardware           Enable Stage 0 (SAM3 + MiniMax-Remover hardware/cable removal)
  --hw-prompts "<p1,p2>"     Optional comma-separated SAM3 hardware prompts
  --intrinsics fx,fy,cx,cy   Explicit pinhole intrinsics (optional)
  --qa-every <N>             Render qa_strip.jpg every N episodes (default: 20)
  --render-qa-video          Also render qa_overlay.mp4 on QA episodes
  --no-verts                 Save ultra-compact .npz without 778 mesh vertices
  --use-tactile              Enable tactile contact grasp stabilization
  --overwrite                Force re-run on already finished episodes
EOF
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ (-z "$INPUT_PATH" && -z "$WINDOWS_JSONL") || -z "$OUTPUT_DIR" ]]; then
  echo "ERROR: (--input or --windows-jsonl) and --output are required." >&2
  exit 2
fi

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"

export REPO_ROOT INPUT_PATH WINDOWS_JSONL DATASET_ROOT OUTPUT_DIR INTRINSICS DEFAULT_FOV_DEG VIDEO_GLOB CHUNK_FRAMES
export NUM_SHARDS="$GPUS" RESIZE VD2_FT_CKPT CLEAN_HARDWARE HW_INFER_RES HW_STEPS HW_PROMPTS QA_EVERY RENDER_QA_VIDEO NO_VERTS USE_TACTILE OVERWRITE

SBATCH_COMMON=(--export=ALL)
[[ -n "$PARTITION" ]] && SBATCH_COMMON+=(--partition="$PARTITION")
[[ -n "$ACCOUNT" ]] && SBATCH_COMMON+=(--account="$ACCOUNT")

MAX_IDX=$((GPUS - 1))
DISC_ID=$(sbatch --parsable "${SBATCH_COMMON[@]}" --output="$LOG_DIR/disc_%j.out" --error="$LOG_DIR/disc_%j.err" "$REPO_ROOT/slurm/job_discover.slurm")
ARR_ID=$(sbatch --parsable "${SBATCH_COMMON[@]}" --time="$TIME_LIMIT" --array="0-${MAX_IDX}" --dependency="afterok:${DISC_ID}" --output="$LOG_DIR/run_%A_%a.out" --error="$LOG_DIR/run_%A_%a.err" "$REPO_ROOT/slurm/job_array.slurm")
SUM_ID=$(sbatch --parsable "${SBATCH_COMMON[@]}" --dependency="afterok:${ARR_ID}" --output="$LOG_DIR/sum_%j.out" --error="$LOG_DIR/sum_%j.err" "$REPO_ROOT/slurm/job_summarize.slurm")

echo "Submitted ego_hand_routeA Slurm Pipeline:"
echo "  1) Discover : $DISC_ID"
echo "  2) Array    : ${ARR_ID}_[0-${MAX_IDX}] (${GPUS} GPUs, clean_hardware=${CLEAN_HARDWARE}, qa_every=${QA_EVERY})"
echo "  3) Summary  : $SUM_ID"
echo "Logs: $LOG_DIR"
