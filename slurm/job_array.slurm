#!/bin/bash
#SBATCH --job-name=eh_routeA
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
echo "=== Host: $(hostname -s) | Date: $(date) | JobID: ${SLURM_JOB_ID:-local} | Shard: ${SHARD_ID}/${NUM_SHARDS} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

CMD=(bash "$REPO_ROOT/run.sh"
  --manifest "$OUTPUT_DIR/manifest.json"
  --output "$OUTPUT_DIR"
  --shard-id "$SHARD_ID"
  --num-shards "$NUM_SHARDS"
  --resize "${RESIZE:-480}"
  --hw-infer-res "${HW_INFER_RES:-768}"
  --hw-steps "${HW_STEPS:-12}"
  --qa-every "${QA_EVERY:-0}"
  --skip-summarize
)
[[ -n "${VD2_FT_CKPT:-}" ]] && CMD+=(--vd2-ft-ckpt "$VD2_FT_CKPT")
[[ "${CLEAN_HARDWARE:-0}" -eq 1 ]] && CMD+=(--clean-hardware)
[[ -n "${HW_PROMPTS:-}" ]] && CMD+=(--hw-prompts "$HW_PROMPTS")
[[ "${RENDER_QA_VIDEO:-0}" -eq 1 ]] && CMD+=(--render-qa-video)
[[ "${NO_VERTS:-0}" -eq 1 ]] && CMD+=(--no-verts)
[[ "${USE_TACTILE:-0}" -eq 1 ]] && CMD+=(--use-tactile)
[[ "${OVERWRITE:-0}" -eq 1 ]] && CMD+=(--overwrite)
"${CMD[@]}"
