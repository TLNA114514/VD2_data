#!/bin/bash
#SBATCH --job-name=eh_disc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
source "$REPO_ROOT/config/env.sh"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
mkdir -p "$OUTPUT_DIR"
ARGS=(--out-manifest "$OUTPUT_DIR/manifest.json" --default-fov-deg "${DEFAULT_FOV_DEG:-65.0}" --chunk-frames "${CHUNK_FRAMES:-900}")
[[ -n "${INPUT_PATH:-}" ]] && ARGS+=(--input "$INPUT_PATH")
[[ -n "${WINDOWS_JSONL:-}" ]] && ARGS+=(--windows-jsonl "$WINDOWS_JSONL")
[[ -n "${DATASET_ROOT:-}" ]] && ARGS+=(--dataset-root "$DATASET_ROOT")
[[ -n "${INTRINSICS:-}" ]] && ARGS+=(--intrinsics "$INTRINSICS")
[[ -n "${VIDEO_GLOB:-}" ]] && ARGS+=(--video-glob "$VIDEO_GLOB")
"${MANO_PYTHON:-$PYTHON_BIN}" -m ego_hand_routeA.discover "${ARGS[@]}"
