#!/bin/bash
#SBATCH --job-name=eh_sum
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -euo pipefail
source "$REPO_ROOT/config/env.sh"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
"${MANO_PYTHON:-$PYTHON_BIN}" -m ego_hand_routeA.summarize --output-dir "$OUTPUT_DIR"
