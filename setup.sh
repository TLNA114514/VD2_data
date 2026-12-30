#!/usr/bin/env bash
# ==============================================================================
# One-Command Turnkey Bootstrap for ego_hand_routeA
#
# Sets up a fresh Linux + NVIDIA GPU machine from scratch:
#   1. Creates ONE unified Python 3.10 env (conda or venv) with PyTorch CUDA
#      + ViDiHand2 + smplx MANO (+ optional MiniMax-Remover & SAM3)
#      — ZERO flash-attn, ZERO nvdiffrast, ZERO C++ CUDA extension builds!
#   2. Clones pinned third-party repos (`NTUYWANG103/ViDiHand`, and with
#      `--with-remover`: `zibojia/MiniMax-Remover` + `facebookresearch/sam3`)
#   3. Downloads pretrained weights (official HuggingFace or `--mirror` China CDN)
#   4. Auto-sanitizes official chumpy `MANO_RIGHT.pkl` -> pure-NumPy `MANO_RIGHT.pkl`
#   5. Writes `config/env.sh` and runs `scripts/verify_install.py`
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="ego_hand_routeA"
ENV_MODE="auto"       # auto | conda | venv
CUDA_TAG="cu128"      # cu128 | cu124 | cu121
USE_MIRROR=0
WITH_REMOVER=0
SKIP_WEIGHTS=0
MANO_PKL=""
WEIGHTS_DIR="$REPO_ROOT/weights"
THIRD_PARTY_DIR="$REPO_ROOT/third_party"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mirror)          USE_MIRROR=1; shift ;;
    --with-remover)    WITH_REMOVER=1; shift ;;
    --skip-weights)    SKIP_WEIGHTS=1; shift ;;
    --env-name)        ENV_NAME="$2"; shift 2 ;;
    --env-mode)        ENV_MODE="$2"; shift 2 ;;
    --cuda)            CUDA_TAG="$2"; shift 2 ;;
    --mano-pkl)        MANO_PKL="$2"; shift 2 ;;
    --weights-dir)     WEIGHTS_DIR="$2"; shift 2 ;;
    --third-party-dir) THIRD_PARTY_DIR="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: bash setup.sh [options]

Options:
  --mirror                Use China mirrors (TUNA/Aliyun PyPI, SJTU/NJU PyTorch, hf-mirror.com, ModelScope)
  --with-remover          Also install & download Stage 0 hardware cleaner (SAM3 + MiniMax-Remover)
  --mano-pkl <path>       Path to official MANO_RIGHT.pkl (auto-cleaned to pure-NumPy, zero chumpy needed)
  --cuda <cu128|cu124|cu121>  PyTorch CUDA wheel tag (default: cu128; use cu124 for CUDA 12.4 / older GPUs)
  --env-mode <auto|conda|venv> Environment backend (default: auto -> prefers conda, falls back to venv)
  --env-name <name>       Conda environment name (default: ego_hand_routeA)
  --weights-dir <dir>     Directory to store weights (default: ./weights)
  --skip-weights          Install Python env & clone repos only (skip downloading checkpoints)

Examples:
  # International machine (Route A only)
  bash setup.sh --mano-pkl ~/downloads/MANO_RIGHT.pkl

  # China server / cluster with Stage 0 MiniMax-Remover + SAM3
  bash setup.sh --mirror --with-remover --mano-pkl ~/downloads/MANO_RIGHT.pkl
EOF
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$WEIGHTS_DIR" "$THIRD_PARTY_DIR" "$REPO_ROOT/config"

# 1. Configure mirrors if requested
if [[ "$USE_MIRROR" -eq 1 ]]; then
  export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
  export PIP_EXTRA_INDEX_URL="https://mirrors.aliyun.com/pypi/simple"
  export HF_ENDPOINT="https://hf-mirror.com"
  PT_INDEX_URL="https://mirror.sjtu.edu.cn/pytorch-wheels/${CUDA_TAG}"
  PT_FALLBACK_URL="https://mirrors.nju.edu.cn/pytorch/whl/${CUDA_TAG}"
  CONDA_CF="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge"
  GH_PREFIXES=("https://gh-proxy.org/" "https://gh-proxy.com/" "")
else
  export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
  PT_INDEX_URL="https://download.pytorch.org/whl/${CUDA_TAG}"
  PT_FALLBACK_URL="https://download.pytorch.org/whl/${CUDA_TAG}"
  CONDA_CF="conda-forge"
  GH_PREFIXES=("" "https://gh-proxy.org/")
fi
export PIP_DEFAULT_TIMEOUT=180
export PIP_RETRIES=10

# 2. Create or reuse unified Python 3.10 environment
if [[ "$ENV_MODE" == "auto" ]]; then
  if command -v conda >/dev/null 2>&1; then
    ENV_MODE="conda"
  else
    ENV_MODE="venv"
  fi
fi

echo "=== [1/5] Preparing Python environment (mode=$ENV_MODE, cuda=$CUDA_TAG, mirror=$USE_MIRROR) ==="
if [[ "$ENV_MODE" == "conda" ]]; then
  eval "$(conda shell.bash hook)"
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" -c "$CONDA_CF" python=3.10 pip ffmpeg
  fi
  conda activate "$ENV_NAME"
  PYTHON_BIN="$(command -v python)"
else
  VENV_DIR="$REPO_ROOT/.venv"
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    python3 -m venv "$VENV_DIR"
  fi
  PYTHON_BIN="$VENV_DIR/bin/python"
fi
echo "Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version))"

"$PYTHON_BIN" -m pip install --upgrade pip wheel "setuptools<81"
echo "=== [2/5] Installing PyTorch ($CUDA_TAG) + core dependencies ==="
if [[ "$CUDA_TAG" == "cu128" ]]; then
  "$PYTHON_BIN" -m pip install torch==2.7.0 torchvision==0.22.0 --index-url "$PT_INDEX_URL" --extra-index-url "$PT_FALLBACK_URL"
else
  "$PYTHON_BIN" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url "$PT_INDEX_URL" --extra-index-url "$PT_FALLBACK_URL"
fi
"$PYTHON_BIN" -m pip install -r "$REPO_ROOT/requirements.txt"
"$PYTHON_BIN" -m pip install --no-deps -e "$REPO_ROOT"

# 3. Clone pinned third-party repos
clone_repo() {
  local url="$1" dest="$2" commit="${3:-}"
  shift 3 || true
  if [[ -d "$dest/.git" ]]; then
    echo "[SKIP] Repo already exists: $dest"
    return 0
  fi
  for pfx in "${GH_PREFIXES[@]}"; do
    rm -rf "$dest"
    echo "[CLONE] ${pfx}${url} -> $dest"
    if [[ "$#" -gt 0 ]]; then
      if git clone --depth 1 --filter=blob:none --no-checkout "${pfx}${url}" "$dest"; then
        if (cd "$dest" && git sparse-checkout set "$@" && git checkout); then
          return 0
        fi
      fi
    else
      if git clone --depth 1 --filter=blob:none "${pfx}${url}" "$dest"; then
        if [[ -n "$commit" ]]; then
          (cd "$dest" && git fetch --depth 1 origin "$commit" && git checkout "$commit") || true
        fi
        return 0
      fi
    fi
  done
  echo "FATAL: Failed to clone $url" >&2
  return 1
}

echo "=== [3/5] Cloning third-party repositories ==="
VD_REPO="$THIRD_PARTY_DIR/ViDiHand"
clone_repo "https://github.com/NTUYWANG103/ViDiHand.git" "$VD_REPO" "23cf80c"

MMR_REPO="$THIRD_PARTY_DIR/MiniMax-Remover"
SAM3_REPO="$THIRD_PARTY_DIR/sam3"
if [[ "$WITH_REMOVER" -eq 1 ]]; then
  clone_repo "https://github.com/zibojia/MiniMax-Remover.git" "$MMR_REPO" "" \
    pipeline_minimax_remover.py transformer_minimax_remover.py requirements.txt README.md
  clone_repo "https://github.com/facebookresearch/sam3.git" "$SAM3_REPO" ""
  "$PYTHON_BIN" -m pip install --no-deps -e "$SAM3_REPO"
fi

# 4. Sanitize official MANO_RIGHT.pkl -> pure-NumPy (zero chumpy required!)
echo "=== [4/5] Checking & sanitizing MANO_RIGHT.pkl ==="
MANO_CLEAN_DIR="$WEIGHTS_DIR/mano_clean"
mkdir -p "$MANO_CLEAN_DIR" "$VD_REPO/checkpoints/mano"
if [[ -z "$MANO_PKL" ]]; then
  for cand in "$WEIGHTS_DIR/mano/MANO_RIGHT.pkl" "$REPO_ROOT/MANO_RIGHT.pkl" "$MANO_CLEAN_DIR/MANO_RIGHT.pkl"; do
    if [[ -f "$cand" ]]; then
      MANO_PKL="$cand"
      break
    fi
  done
fi
if [[ -n "$MANO_PKL" && -f "$MANO_PKL" ]]; then
  if [[ "$(realpath "$MANO_PKL")" != "$(realpath -m "$MANO_CLEAN_DIR/MANO_RIGHT.pkl")" ]]; then
    "$PYTHON_BIN" "$REPO_ROOT/scripts/clean_mano_pkl.py" --src "$MANO_PKL" --dst "$MANO_CLEAN_DIR/MANO_RIGHT.pkl"
  fi
  ln -sfn "$MANO_CLEAN_DIR/MANO_RIGHT.pkl" "$VD_REPO/checkpoints/mano/MANO_RIGHT.pkl"
else
  echo ""
  echo "[NOTICE] Official MANO_RIGHT.pkl not found yet (requires free registration at https://mano.is.tue.mpg.de/)."
  echo "  After downloading MANO_RIGHT.pkl, run:"
  echo "    $PYTHON_BIN $REPO_ROOT/scripts/clean_mano_pkl.py --src /path/to/MANO_RIGHT.pkl --dst $MANO_CLEAN_DIR/MANO_RIGHT.pkl"
  echo "    ln -sfn $MANO_CLEAN_DIR/MANO_RIGHT.pkl $VD_REPO/checkpoints/mano/MANO_RIGHT.pkl"
  echo ""
fi

# 5. Download model weights
if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
  echo "=== [5/5] Downloading pretrained weights ==="
  DL_ARGS=(--weights-dir "$WEIGHTS_DIR" --vidihand-repo "$VD_REPO")
  [[ "$USE_MIRROR" -eq 1 ]] && DL_ARGS+=(--mirror)
  if [[ "$WITH_REMOVER" -eq 1 ]]; then
    DL_ARGS+=(--with-remover --mmr-repo "$MMR_REPO")
  fi
  "$PYTHON_BIN" "$REPO_ROOT/scripts/download_weights.py" "${DL_ARGS[@]}"
else
  echo "=== [5/5] Skipping weight downloads (--skip-weights) ==="
fi

# Write config/env.sh so run.sh & slurm/submit_array.sh work with zero hardcoded paths
cat > "$REPO_ROOT/config/env.sh" <<EOF
# Auto-generated by setup.sh on $(date '+%F %T')
export REPO_ROOT="$REPO_ROOT"
export PYTHON_BIN="$PYTHON_BIN"
export VD_PYTHON="$PYTHON_BIN"
export MANO_PYTHON="$PYTHON_BIN"
export SAM3_PYTHON="$PYTHON_BIN"
export MMR_PYTHON="$PYTHON_BIN"
export VD_REPO="$VD_REPO"
export MANO_DIR="$MANO_CLEAN_DIR"
export MMR_REPO="$MMR_REPO"
export MMR_WEIGHTS="$WEIGHTS_DIR/minimax-remover"
export SAM3_REPO="$SAM3_REPO"
export SAM3_CKPT="$WEIGHTS_DIR/sam3/sam3.pt"
export HF_ENDPOINT="$HF_ENDPOINT"
export HF_HOME="$WEIGHTS_DIR/.hf_cache"
export TORCH_HOME="$WEIGHTS_DIR/torch_hub"
EOF

echo "Saved resolved environment config -> $REPO_ROOT/config/env.sh"
source "$REPO_ROOT/config/env.sh"
VERIFY_ARGS=()
[[ "$WITH_REMOVER" -eq 1 ]] && VERIFY_ARGS+=(--with-remover)
"$PYTHON_BIN" "$REPO_ROOT/scripts/verify_install.py" "${VERIFY_ARGS[@]}" || true
