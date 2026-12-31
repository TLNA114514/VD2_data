#!/usr/bin/env python3
"""Stage 1: Batched ViDiHand2 Inference (loads model ONCE per GPU shard).

Automatically uses Stage 0 MiniMax-Remover cleaned videos (`cleaned_videos/<episode_id>.mp4`)
when present, otherwise decodes the source video directly in memory (with exact KB4->pinhole
undistortion for fisheye datasets).
"""

from __future__ import annotations

import argparse
import gc
import json
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .discover import assign_shard
from .visualizer import decode_episode_frames, iter_stream_video_windows


def _fill_nan_seq(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = arr.copy()
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return np.zeros_like(out)
    for t in range(len(valid)):
        if not valid[t]:
            out[t] = out[int(idx[int(np.argmin(np.abs(idx - t)))])]
    return out


def decode_episode_rgb(ep: dict[str, Any], clean_mp4: Path | None) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Decode episode RGB `(T, H, W, 3)` uint8 in memory; returns `(video, intr4, fps, used_clean)`."""
    intr4 = np.asarray(ep["intrinsics"], dtype=np.float32)
    frames_rgb, fps, used_clean = decode_episode_frames(ep, clean_mp4=clean_mp4, color="rgb")
    if len(frames_rgb) < 5:
        raise RuntimeError(f"Decoded fewer than 5 frames ({len(frames_rgb)}) from {ep.get('video_path')}")
    return np.stack(frames_rgb, axis=0), intr4, fps, used_clean


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--vidihand-repo", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--resize", type=int, default=480)
    ap.add_argument("--vd2-ft-ckpt", type=Path, default=None, help="Optional fine-tuned/merged ViDiHand2 checkpoint dir (projector.safetensors + tower_lora.safetensors)")
    ap.add_argument("--use-cleaned", action="store_true", help="Prefer cleaned_videos/<ep_id>.mp4 from Stage 0")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    manifest: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    my_eps = [r for _, r in assign_shard(manifest, args.shard_id, args.num_shards)]

    out_root = args.output_dir.expanduser().resolve()
    tmp_dir = out_root / "tmp_vd2"
    clean_dir = out_root / "cleaned_videos"
    eps_dir = out_root / "episodes"
    err_dir = out_root / "errors"
    for d in (tmp_dir, eps_dir, err_dir):
        d.mkdir(parents=True, exist_ok=True)

    todo = [
        r for r in my_eps
        if args.overwrite
        or (
            not (eps_dir / r["episode_id"] / "mano_routeA.npz").is_file()
            and not (tmp_dir / f"{r['episode_id']}.npz").is_file()
        )
    ]
    print(
        f"[stage1-vd2 shard {args.shard_id}/{args.num_shards}] Host={socket.gethostname()} | "
        f"assigned={len(my_eps)} | todo={len(todo)} (total={len(manifest)})",
        flush=True,
    )
    if not todo:
        print(f"[stage1-vd2 shard {args.shard_id}] All assigned episodes already complete or cached.", flush=True)
        return 0

    sys.path.insert(0, str(args.vidihand_repo))
    from utils.mano import ManoModel
    from vidihand_v2.inference import load_model

    t_load0 = time.perf_counter()
    model = load_model(device=args.device)
    vd2_ckpt_tag = "pretrained"
    if args.vd2_ft_ckpt is not None:
        from safetensors.torch import load_file
        ckpt_dir = args.vd2_ft_ckpt.expanduser().resolve()
        proj_p = ckpt_dir / "projector.safetensors"
        lora_p = ckpt_dir / "tower_lora.safetensors"
        if not proj_p.is_file() or not lora_p.is_file():
            raise FileNotFoundError(f"Missing projector.safetensors or tower_lora.safetensors in {ckpt_dir}")
        sd = load_file(str(proj_p), device="cpu")
        n_h = 0
        for hname in ("projector", "reader", "mano_heat", "amodal", "evidence", "gate", "tprec", "rprec"):
            sub = {k[len(hname) + 1 :]: v for k, v in sd.items() if k.startswith(f"{hname}.")}
            if sub:
                getattr(model, hname).load_state_dict(sub, strict=True)
                n_h += 1
        ld = load_file(str(lora_p), device="cpu")
        t_params = dict(model.tower.named_parameters())
        for k, v in ld.items():
            if k not in t_params:
                raise KeyError(f"Unknown tower adapter key in {lora_p}: {k}")
            t_params[k].data.copy_(v.to(device=t_params[k].device, dtype=t_params[k].dtype))
        vd2_ckpt_tag = ckpt_dir.name
        print(
            f"[stage1-vd2 shard {args.shard_id}] Applied ViDiHand2 FT checkpoint '{vd2_ckpt_tag}' "
            f"from {ckpt_dir} ({n_h} heads, {len(ld)} tower tensors)",
            flush=True,
        )
    op_idx = list(ManoModel.openpose)
    print(f"[stage1-vd2 shard {args.shard_id}] Loaded ViDiHand2 ({vd2_ckpt_tag}) ONCE in {time.perf_counter()-t_load0:.2f}s", flush=True)

    def _infer_and_save(
        ep: dict[str, Any],
        video: np.ndarray,
        intr4: np.ndarray,
        fps: float,
        used_clean: bool,
        t_ep0: float,
        done_count: int,
    ) -> None:
        ep_id = ep["episode_id"]
        T, H, W, _ = video.shape
        fx, fy, cx, cy = [float(x) for x in intr4]
        K = np.repeat(np.array([[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]], dtype=np.float64), T, axis=0)
        start_f = int(ep.get("start_frame") or 0)
        sample = {"video": video, "K": K, "fps": float(fps), "source_frame_ids": np.arange(start_f, start_f + T, dtype=np.int64)}

        t_inf0 = time.perf_counter()
        pred = model(sample, mode="autoregressive", decode="clip", fit_mano=True, resize=int(args.resize))
        t_inf = time.perf_counter() - t_inf0

        mano_p = pred["mano"]
        joint_p = pred["joint"]
        valid = np.asarray(mano_p["valid"], dtype=bool)
        joints_mano_order = model.mano.mano2joint(mano_p)
        joints_op_raw = joints_mano_order[:, :, op_idx, :]
        joints_direct_op = np.asarray(joint_p["joints3d"], dtype=np.float32)[:, :, op_idx, :]
        go_raw = np.asarray(mano_p["global_orient"], dtype=np.float32)[:, :, 0, :, :]
        hp_raw = np.asarray(mano_p["hand_pose"], dtype=np.float32)
        bt_raw = np.asarray(mano_p["betas"], dtype=np.float32)

        joints_cam = np.zeros((T, 2, 21, 3), dtype=np.float32)
        joints_direct = np.zeros((T, 2, 21, 3), dtype=np.float32)
        go_re = np.zeros((T, 2, 3, 3), dtype=np.float32)
        hp_re = np.zeros((T, 2, 15, 3, 3), dtype=np.float32)
        betas_med = np.zeros((2, 10), dtype=np.float32)

        for hi in (0, 1):
            vm = valid[:, hi] & np.isfinite(joints_op_raw[:, hi, 0, 2])
            valid[:, hi] = vm
            joints_cam[:, hi] = _fill_nan_seq(joints_op_raw[:, hi], vm)
            vm_d = vm & np.isfinite(joints_direct_op[:, hi]).all(axis=(1, 2))
            joints_direct[:, hi] = _fill_nan_seq(joints_direct_op[:, hi], vm_d) if vm_d.any() else joints_cam[:, hi]
            go_re[:, hi] = _fill_nan_seq(go_raw[:, hi], vm)
            hp_re[:, hi] = _fill_nan_seq(hp_raw[:, hi], vm)
            betas_med[hi] = np.median(bt_raw[vm, hi], axis=0) if vm.any() else np.zeros((10,), dtype=np.float32)

        out_tmp = tmp_dir / f"{ep_id}.tmp.npz"
        out_final = tmp_dir / f"{ep_id}.npz"
        np.savez_compressed(
            out_tmp,
            joints_cam=joints_cam,
            joints_cam_direct=joints_direct,
            global_orient_rotmat_right_equiv=go_re,
            hand_pose_rotmat_right_equiv=hp_re,
            betas=betas_med,
            pred_valid=valid,
            intrinsics=intr4,
            image_hw=np.asarray([H, W], dtype=np.int32),
            fps=np.asarray(float(fps), dtype=np.float32),
            vd2_infer_s=np.asarray(float(t_inf), dtype=np.float32),
            used_hardware_cleaner=np.asarray(bool(used_clean)),
            vd2_ckpt=np.asarray(vd2_ckpt_tag),
        )
        out_tmp.rename(out_final)
        if done_count <= 3 or done_count % 10 == 0 or done_count == len(todo):
            eta = ((time.perf_counter() - t_shard0) / done_count) * (len(todo) - done_count)
            print(
                f"[stage1-vd2 shard {args.shard_id}] [{done_count:4d}/{len(todo)}] {ep_id} (T={T}, clean={used_clean}) "
                f"L={int(valid[:,0].sum())} R={int(valid[:,1].sum())} | ep={time.perf_counter()-t_ep0:.1f}s | ETA={eta/60:.1f}m",
                flush=True,
            )
        del sample, pred, mano_p, joint_p, joints_mano_order

    t_shard0 = time.perf_counter()
    n_ok = n_err = done_i = 0

    # Group pending windows sharing the same raw video_path so long `.h264` takes decode ONCE sequentially
    stream_groups: dict[str, list[dict[str, Any]]] = {}
    standalone_eps: list[dict[str, Any]] = []
    for ep in todo:
        clean_p = (clean_dir / f"{ep['episode_id']}.mp4") if args.use_cleaned else None
        has_clean = clean_p is not None and clean_p.is_file()
        can_stream = (
            (not has_clean)
            and ep.get("camera_model") != "kb4_fisheye"
            and ep.get("start_frame") is not None
            and ep.get("end_frame_exclusive") is not None
            and bool(ep.get("source_hw") or ep.get("image_hw"))
        )
        if can_stream:
            stream_groups.setdefault(str(ep["video_path"]), []).append(ep)
        else:
            standalone_eps.append(ep)

    for vid_str, grp in list(stream_groups.items()):
        if len(grp) < 2:
            standalone_eps.extend(grp)
            del stream_groups[vid_str]

    # 1. Single-pass streaming decode for multi-window takes (e.g. Quest/PICO raw/rgb.h264)
    for vid_str, grp in stream_groups.items():
        vid_p = Path(vid_str)
        src_hw = grp[0].get("source_hw") or grp[0].get("image_hw")
        H_src, W_src = int(src_hw[0]), int(src_hw[1])
        print(
            f"[stage1-vd2 shard {args.shard_id}] Single-pass streaming {len(grp)} windows from {vid_p.parent.parent.name}/{vid_p.name}",
            flush=True,
        )
        try:
            t_win0 = time.perf_counter()
            for ep, video in iter_stream_video_windows(vid_p, W_src, H_src, grp, color="rgb"):
                ep_id = ep["episode_id"]
                done_i += 1
                try:
                    if len(video) < 5:
                        raise RuntimeError(f"Decoded fewer than 5 frames ({len(video)}) for {ep_id}")
                    intr4 = np.asarray(ep["intrinsics"], dtype=np.float32)
                    fps = float(ep.get("fps", 30.0))
                    _infer_and_save(ep, video, intr4, fps, False, t_win0, done_i)
                    n_ok += 1
                except Exception as exc:
                    n_err += 1
                    (err_dir / f"stage1_{ep_id}.json").write_text(
                        json.dumps({"episode_id": ep_id, "video_path": ep.get("video_path"), "error": str(exc), "trace": traceback.format_exc()}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    print(f"[stage1-vd2 shard {args.shard_id}] ERROR {ep_id}: {exc}", flush=True)
                finally:
                    del video
                    gc.collect()
                    torch.cuda.empty_cache()
                    t_win0 = time.perf_counter()
        except Exception as exc:
            for ep in grp:
                ep_id = ep["episode_id"]
                if not (tmp_dir / f"{ep_id}.npz").is_file():
                    n_err += 1
                    (err_dir / f"stage1_{ep_id}.json").write_text(
                        json.dumps({"episode_id": ep_id, "video_path": vid_str, "error": str(exc), "trace": traceback.format_exc()}, indent=2) + "\n",
                        encoding="utf-8",
                    )
            print(f"[stage1-vd2 shard {args.shard_id}] STREAM ERROR {vid_str}: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Standalone / cleaned / KB4 episodes
    for ep in standalone_eps:
        ep_id = ep["episode_id"]
        done_i += 1
        t0 = time.perf_counter()
        try:
            clean_p = (clean_dir / f"{ep_id}.mp4") if args.use_cleaned else None
            video, intr4, fps, used_clean = decode_episode_rgb(ep, clean_p)
            _infer_and_save(ep, video, intr4, fps, used_clean, t0, done_i)
            n_ok += 1
            del video
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            n_err += 1
            (err_dir / f"stage1_{ep_id}.json").write_text(
                json.dumps({"episode_id": ep_id, "video_path": ep.get("video_path"), "error": str(exc), "trace": traceback.format_exc()}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[stage1-vd2 shard {args.shard_id}] ERROR {ep_id}: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    print(f"[stage1-vd2 shard {args.shard_id}] DONE: ok={n_ok}, err={n_err}, elapsed={(time.perf_counter()-t_shard0)/60:.2f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
