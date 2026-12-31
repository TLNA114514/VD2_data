#!/usr/bin/env bash
# Single-machine / single-shard entrypoint for ego_hand_routeA.
# Supports both fast pure Route A (`raw -> ViDiHand2 -> Route A`) and close-up hardware removal
# (`--clean-hardware`: `raw -> SAM3 + MiniMax-Remover -> ViDiHand2 -> Route A`).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$REPO_ROOT/config/env.sh" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/config/env.sh"
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
VD_PYTHON="${VD_PYTHON:-$PYTHON_BIN}"
MANO_PYTHON="${MANO_PYTHON:-$PYTHON_BIN}"
SAM3_PYTHON="${SAM3_PYTHON:-$PYTHON_BIN}"
MMR_PYTHON="${MMR_PYTHON:-$PYTHON_BIN}"

VD_REPO="${VD_REPO:-$REPO_ROOT/third_party/ViDiHand}"
MANO_DIR="${MANO_DIR:-$REPO_ROOT/weights/mano_clean}"
MMR_REPO="${MMR_REPO:-$REPO_ROOT/third_party/MiniMax-Remover}"
MMR_WEIGHTS="${MMR_WEIGHTS:-$REPO_ROOT/weights/minimax-remover}"
SAM3_REPO="${SAM3_REPO:-$REPO_ROOT/third_party/sam3}"
SAM3_CKPT="${SAM3_CKPT:-$REPO_ROOT/weights/sam3/sam3.pt}"
VD_EXTRA_PYTHONPATH="${VD_EXTRA_PYTHONPATH:-}"

INPUT_PATH=""
WINDOWS_JSONL=""
DATASET_ROOT=""
OUTPUT_DIR=""
MANIFEST_PATH=""
INTRINSICS=""
DEFAULT_FOV_DEG="65.0"
VIDEO_GLOB=""
CHUNK_FRAMES="900"
RESIZE="480"
VD2_FT_CKPT="${VD2_FT_CKPT:-}"
SHARD_ID="0"
NUM_SHARDS="1"
CLEAN_HARDWARE=0
HW_INFER_RES="768"
HW_STEPS="12"
HW_PROMPTS=""
QA_EVERY="0"
RENDER_QA_VIDEO=0
NO_VERTS=0
USE_TACTILE=0
OVERWRITE=0
SKIP_SUMMARIZE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input)           INPUT_PATH="$2"; shift 2 ;;
    --windows-jsonl)   WINDOWS_JSONL="$2"; shift 2 ;;
    --dataset-root)    DATASET_ROOT="$2"; shift 2 ;;
    --output)          OUTPUT_DIR="$2"; shift 2 ;;
    --manifest)        MANIFEST_PATH="$2"; shift 2 ;;
    --intrinsics)      INTRINSICS="$2"; shift 2 ;;
    --default-fov-deg) DEFAULT_FOV_DEG="$2"; shift 2 ;;
    --video-glob)      VIDEO_GLOB="$2"; shift 2 ;;
    --chunk-frames)    CHUNK_FRAMES="$2"; shift 2 ;;
    --resize)          RESIZE="$2"; shift 2 ;;
    --vd2-ft-ckpt)     VD2_FT_CKPT="$2"; shift 2 ;;
    --shard-id)        SHARD_ID="$2"; shift 2 ;;
    --num-shards)      NUM_SHARDS="$2"; shift 2 ;;
    --clean-hardware)  CLEAN_HARDWARE=1; shift ;;
    --hw-infer-res)    HW_INFER_RES="$2"; shift 2 ;;
    --hw-steps)        HW_STEPS="$2"; shift 2 ;;
    --hw-prompts)      HW_PROMPTS="$2"; shift 2 ;;
    --qa-every)        QA_EVERY="$2"; shift 2 ;;
    --render-qa-video) RENDER_QA_VIDEO=1; shift ;;
    --no-verts)        NO_VERTS=1; shift ;;
    --use-tactile)     USE_TACTILE=1; shift ;;
    --overwrite)       OVERWRITE=1; shift ;;
    --skip-summarize)  SKIP_SUMMARIZE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash run.sh (--input <path> | --windows-jsonl <jsonl> --dataset-root <dir>) --output <dir> [options]

Options:
  --input <path>             Video file (.mp4/.h264), episode folder, or dataset root
  --windows-jsonl <jsonl>    Pre-segmented windows.jsonl over Quest/PICO raw .h264 takes
  --dataset-root <dir>       Dataset root directory referenced by --windows-jsonl
  --output <dir>             Output root directory
  --manifest <json>          Pre-built manifest.json (skips discovery)
  --chunk-frames <N>         Max frames per chunk when slicing long raw .h264 takes (default: 900)
  --clean-hardware           Enable Stage 0 (SAM3 hand-ROI hardware mask + MiniMax-Remover video inpainting)
  --hw-infer-res <int>       MiniMax-Remover inference resolution (default: 768)
  --hw-steps <int>           MiniMax-Remover denoising steps (default: 12)
  --hw-prompts "<p1,p2>"     Optional comma-separated SAM3 hardware prompts
  --intrinsics fx,fy,cx,cy   Explicit pinhole intrinsics (overrides auto metadata/presets)
  --default-fov-deg <deg>    Fallback horizontal FOV if uncalibrated (default: 65.0)
  --video-glob <pattern>     Optional glob filter during discovery
  --resize <int>             ViDiHand2 short-side canvas resize (default: 480)
  --vd2-ft-ckpt <dir>        Optional fine-tuned/merged ViDiHand2 checkpoint dir (projector.safetensors + tower_lora.safetensors)
  --qa-every <N>             Render 6-frame qa_strip.jpg every N episodes (0=off, 1=all)
  --render-qa-video          Also render side-by-side qa_overlay.mp4 on QA episodes
  --no-verts                 Omit (T,2,778,3) verts_cam (~180KB/ep ultra-compact output)
  --use-tactile              Enable tactile contact grasp stabilization when tactile_rgb.npz exists
  --shard-id <i>             Shard index for parallel GPU execution (default: 0)
  --num-shards <N>           Total shard count (default: 1)
  --overwrite                Recompute already finished episodes
  --skip-summarize           Skip dataset summary step
EOF
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$OUTPUT_DIR" ]]; then
  echo "ERROR: --output is required." >&2
  exit 2
fi
mkdir -p "$OUTPUT_DIR"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
# Ensure ffmpeg/ffprobe from any configured conda/venv env is visible to all substages
for _py in "$PYTHON_BIN" "$MANO_PYTHON" "$VD_PYTHON" "$MMR_PYTHON" "$SAM3_PYTHON"; do
  _dir="$(dirname "$_py")"
  if [[ -d "$_dir" && ":$PATH:" != *":$_dir:"* ]]; then
    export PATH="$_dir:$PATH"
  fi
done

if [[ -z "$MANIFEST_PATH" ]]; then
  MANIFEST_PATH="$OUTPUT_DIR/manifest.json"
fi

# STEP 0a: Discover episodes
if [[ ! -f "$MANIFEST_PATH" ]]; then
  if [[ -z "$INPUT_PATH" && -z "$WINDOWS_JSONL" ]]; then
    echo "ERROR: --input or --windows-jsonl is required when --manifest does not exist." >&2
    exit 2
  fi
  echo "=== [$(date)] STEP 0: Discovering episodes ==="
  DISC_ARGS=(--out-manifest "$MANIFEST_PATH" --default-fov-deg "$DEFAULT_FOV_DEG" --chunk-frames "$CHUNK_FRAMES")
  [[ -n "$INPUT_PATH" ]] && DISC_ARGS+=(--input "$INPUT_PATH")
  [[ -n "$WINDOWS_JSONL" ]] && DISC_ARGS+=(--windows-jsonl "$WINDOWS_JSONL")
  [[ -n "$DATASET_ROOT" ]] && DISC_ARGS+=(--dataset-root "$DATASET_ROOT")
  [[ -n "$INTRINSICS" ]] && DISC_ARGS+=(--intrinsics "$INTRINSICS")
  [[ -n "$VIDEO_GLOB" ]] && DISC_ARGS+=(--video-glob "$VIDEO_GLOB")
  "$MANO_PYTHON" -m ego_hand_routeA.discover "${DISC_ARGS[@]}"
fi

# OPTIONAL STAGE 0: SAM3 Hardware Segmentation + MiniMax-Remover Video Inpainting
if [[ "$CLEAN_HARDWARE" -eq 1 ]]; then
  echo "=== [$(date)] STAGE 0: Hardware Cleaning (SAM3 + MiniMax-Remover, Shard ${SHARD_ID}/${NUM_SHARDS}) ==="
  COMMON_S0=(--manifest "$MANIFEST_PATH" --output-dir "$OUTPUT_DIR" --shard-id "$SHARD_ID" --num-shards "$NUM_SHARDS" --infer-res "$HW_INFER_RES" --steps "$HW_STEPS")
  [[ -n "$HW_PROMPTS" ]] && COMMON_S0+=(--prompts "$HW_PROMPTS")
  [[ "$OVERWRITE" -eq 1 ]] && COMMON_S0+=(--overwrite)
  if [[ "$SAM3_PYTHON" == "$MMR_PYTHON" ]]; then
    "$SAM3_PYTHON" -m ego_hand_routeA.stage0_clean_hardware "${COMMON_S0[@]}" \
      --substage both --sam3-repo "$SAM3_REPO" --sam3-ckpt "$SAM3_CKPT" \
      --mmr-repo "$MMR_REPO" --mmr-weights "$MMR_WEIGHTS"
  else
    "$SAM3_PYTHON" -m ego_hand_routeA.stage0_clean_hardware "${COMMON_S0[@]}" \
      --substage sam3 --sam3-repo "$SAM3_REPO" --sam3-ckpt "$SAM3_CKPT"
    "$MMR_PYTHON" -m ego_hand_routeA.stage0_clean_hardware "${COMMON_S0[@]}" \
      --substage remover --mmr-repo "$MMR_REPO" --mmr-weights "$MMR_WEIGHTS"
  fi
fi

# STAGE 1: Batched ViDiHand2
echo "=== [$(date)] STAGE 1: ViDiHand2 Inference (Shard ${SHARD_ID}/${NUM_SHARDS}) ==="
S1_ARGS=(--manifest "$MANIFEST_PATH" --vidihand-repo "$VD_REPO" --output-dir "$OUTPUT_DIR" --shard-id "$SHARD_ID" --num-shards "$NUM_SHARDS" --resize "$RESIZE")
[[ -n "$VD2_FT_CKPT" ]] && S1_ARGS+=(--vd2-ft-ckpt "$VD2_FT_CKPT")
[[ "$CLEAN_HARDWARE" -eq 1 ]] && S1_ARGS+=(--use-cleaned)
[[ "$OVERWRITE" -eq 1 ]] && S1_ARGS+=(--overwrite)
VD_PP="$REPO_ROOT:$VD_REPO"
[[ -n "$VD_EXTRA_PYTHONPATH" ]] && VD_PP="$VD_EXTRA_PYTHONPATH:$VD_PP"
PYTHONPATH="$VD_PP" "$VD_PYTHON" -m ego_hand_routeA.stage1_vidihand2 "${S1_ARGS[@]}"

# STAGE 2: Batched Route A GPU MANO Polish
echo "=== [$(date)] STAGE 2: Route A GPU MANO Polish (Shard ${SHARD_ID}/${NUM_SHARDS}) ==="
S2_ARGS=(--manifest "$MANIFEST_PATH" --mano-dir "$MANO_DIR" --output-dir "$OUTPUT_DIR" --shard-id "$SHARD_ID" --num-shards "$NUM_SHARDS" --qa-every "$QA_EVERY")
[[ "$RENDER_QA_VIDEO" -eq 1 ]] && S2_ARGS+=(--render-qa-video)
[[ "$NO_VERTS" -eq 1 ]] && S2_ARGS+=(--no-verts)
[[ "$USE_TACTILE" -eq 1 ]] && S2_ARGS+=(--use-tactile)
[[ "$OVERWRITE" -eq 1 ]] && S2_ARGS+=(--overwrite)
"$MANO_PYTHON" -m ego_hand_routeA.stage2_routeA_polish "${S2_ARGS[@]}"

# STAGE 3: Summary
if [[ "$SKIP_SUMMARIZE" -eq 0 && "$NUM_SHARDS" -eq 1 ]]; then
  echo "=== [$(date)] STAGE 3: Dataset Health Summary ==="
  "$MANO_PYTHON" -m ego_hand_routeA.summarize --output-dir "$OUTPUT_DIR"
fi

echo "=== [$(date)] DONE (Shard ${SHARD_ID}/${NUM_SHARDS}) ==="
