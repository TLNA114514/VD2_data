#!/usr/bin/env python3
"""5-second installation self-check for ego_hand_routeA (CUDA, packages, repos, weights, MANO FK)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-remover", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))

    ok = True
    def check(label: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        status = "PASS" if passed else "FAIL"
        if not passed:
            ok = False
        print(f"  [{status}] {label:32s} {detail}", flush=True)

    print("=== ego_hand_routeA Installation Self-Check ===", flush=True)
    import torch, cv2, numpy, scipy, smplx
    check("Python & PyTorch", True, f"py={sys.version.split()[0]}, torch={torch.__version__}")
    check("CUDA GPU available", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only!")
    check("Core deps (cv2/scipy/smplx)", True, f"cv2={cv2.__version__}, numpy={numpy.__version__}")

    vd_repo = Path(os.environ.get("VD_REPO", repo_root / "third_party/ViDiHand"))
    mano_dir = Path(os.environ.get("MANO_DIR", repo_root / "weights/mano_clean"))
    check("ViDiHand repo", (vd_repo / "vidihand_v2/inference.py").is_file(), str(vd_repo))
    check("ViDiHand2 weights", (vd_repo / "checkpoints/vidihand_v2/vdm.safetensors").is_file() and (vd_repo / "checkpoints/vidihand_v2/projector.safetensors").is_file(), str(vd_repo / "checkpoints/vidihand_v2"))

    mano_pkl = mano_dir / "MANO_RIGHT.pkl"
    if mano_pkl.is_file():
        try:
            from ego_hand_routeA.geometry import load_smplx_mano_right, mano_openpose_local_torch
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            layer, faces, _ = load_smplx_mano_right(mano_dir, dev)
            j, v = mano_openpose_local_torch(
                layer,
                torch.eye(3, device=dev).view(1, 1, 3, 3).expand(2, 15, 3, 3),
                torch.zeros((2, 10), device=dev),
            )
            check("MANO_RIGHT.pkl FK", tuple(j.shape) == (2, 21, 3) and tuple(v.shape) == (2, 778, 3), f"faces={faces.shape}")
        except Exception as e:
            check("MANO_RIGHT.pkl FK", False, str(e))
    else:
        check("MANO_RIGHT.pkl present", False, f"Missing {mano_pkl} (download from https://mano.is.tue.mpg.de/)")

    if args.with_remover:
        mmr_repo = Path(os.environ.get("MMR_REPO", repo_root / "third_party/MiniMax-Remover"))
        mmr_w = Path(os.environ.get("MMR_WEIGHTS", repo_root / "weights/minimax-remover"))
        sam3_repo = Path(os.environ.get("SAM3_REPO", repo_root / "third_party/sam3"))
        sam3_ckpt = Path(os.environ.get("SAM3_CKPT", repo_root / "weights/sam3/sam3.pt"))
        check("MiniMax-Remover repo", (mmr_repo / "pipeline_minimax_remover.py").is_file(), str(mmr_repo))
        check("MiniMax-Remover weights", (mmr_w / "transformer/diffusion_pytorch_model.safetensors").is_file() and (mmr_w / "vae/diffusion_pytorch_model.safetensors").is_file(), str(mmr_w))
        check("SAM3 repo", (sam3_repo / "sam3/model_builder.py").is_file(), str(sam3_repo))
        check("SAM3 checkpoint", sam3_ckpt.is_file(), str(sam3_ckpt))

    print("===============================================", flush=True)
    if ok:
        print("ALL CHECKS PASSED! Ready to run `bash run.sh`.", flush=True)
        return 0
    print("Some checks failed — see [FAIL] items above.", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
