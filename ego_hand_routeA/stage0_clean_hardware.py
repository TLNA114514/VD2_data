#!/usr/bin/env python3
"""Optional Stage 0: SAM3 Hardware Masking (Hand-ROI Shielded) + MiniMax-Remover Video Inpainting.

Removes bulky black wrist data boxes, straps, and cables attached to close-up egocentric hands
while strictly preserving all unmasked pixels bit-exact via feathered mask compositing.

Supports `--substage both` (unified environment) or split `--substage sam3` / `--substage remover`
(for multi-environment HPC setups). Loads each model ONCE per GPU shard.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .discover import assign_shard
from .visualizer import decode_episode_frames, stamp_tile, write_video_ffmpeg


DEFAULT_HW_PROMPTS = (
    "black box on hand",
    "black wrist device",
    "black strap on wrist",
    "black cable on hand",
)


def decode_episode_bgr(ep: dict[str, Any]) -> tuple[list[np.ndarray], float]:
    """Decode episode video to list of BGR frames (supports MP4, raw .h264, window slices, and KB4 undistort)."""
    frames, fps, _ = decode_episode_frames(ep, clean_mp4=None, color="bgr")
    if len(frames) < 5:
        raise RuntimeError(f"Decoded fewer than 5 frames ({len(frames)}) from {ep.get('video_path')}")
    return frames, fps


def filter_components_near_hand_mask(
    hw_mask: np.ndarray,
    hand_mask: np.ndarray,
    margin_px: int = 90,
) -> np.ndarray:
    """Keep ONLY hardware mask connected components touching the dilated hand ROI (protects desk objects)."""
    if not hw_mask.any():
        return hw_mask
    if not hand_mask.any():
        return np.zeros_like(hw_mask, dtype=bool)
    # Fast dilation at 1/4 scale for large margin_px
    H, W = hw_mask.shape
    ds = 4
    hm_s = (cv2.resize(hand_mask.astype(np.uint8) * 255, (max(1, W // ds), max(1, H // ds)), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    r_s = max(1, int(round(margin_px / ds)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_s + 1, 2 * r_s + 1))
    roi_s = cv2.dilate(hm_s, k, iterations=1)
    roi = cv2.resize(roi_s, (W, H), interpolation=cv2.INTER_NEAREST) > 0

    n_lbl, lbls = cv2.connectedComponents(hw_mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(hw_mask, dtype=bool)
    for cid in range(1, n_lbl):
        comp = lbls == cid
        if (comp & roi).any():
            out |= comp
    return out


def composite_masked_region(
    orig_rgb: np.ndarray,
    inpaint_rgb: np.ndarray,
    mask_bool: np.ndarray,
    feather_px: int = 9,
) -> np.ndarray:
    """Strictly replace ONLY the feathered hardware mask region, keeping all other pixels bit-exact."""
    H, W = orig_rgb.shape[:2]
    if inpaint_rgb.shape[:2] != (H, W):
        inpaint_rgb = cv2.resize(inpaint_rgb, (W, H), interpolation=cv2.INTER_CUBIC)
    m = mask_bool.astype(np.float32)
    if feather_px > 0:
        k = feather_px if feather_px % 2 == 1 else feather_px + 1
        alpha = np.maximum(cv2.GaussianBlur(m, (k, k), 0), m)
    else:
        alpha = m
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    out = alpha * inpaint_rgb.astype(np.float32) + (1.0 - alpha) * orig_rgb.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def build_windows(total_frames: int, window_size: int = 81, overlap: int = 9) -> list[tuple[int, int]]:
    if total_frames <= window_size:
        return [(0, total_frames)]
    step = max(1, window_size - overlap)
    wins = []
    s = 0
    while s < total_frames:
        e = min(s + window_size, total_frames)
        wins.append((s, e))
        if e >= total_frames:
            break
        s += step
    return wins


def _run_sam3_prompt(
    sam3_model: Any,
    pil_list: list[Any],
    text_prompt: str,
    H: int,
    W: int,
    *,
    anchor_frames: list[int],
    score_thresh: float = 0.25,
    new_det_thresh: float = 0.30,
    max_obj_area_frac: float = 0.18,
) -> np.ndarray:
    import torch

    T = len(pil_list)
    orig = (
        sam3_model.score_threshold_detection,
        sam3_model.new_det_thresh,
        sam3_model.hotstart_delay,
        sam3_model.recondition_every_nth_frame,
    )
    sam3_model.score_threshold_detection = score_thresh
    sam3_model.new_det_thresh = new_det_thresh
    sam3_model.hotstart_delay = 0
    sam3_model.recondition_every_nth_frame = 16
    union = np.zeros((T, H, W), dtype=bool)
    max_px = float(max_obj_area_frac) * float(H * W)

    try:
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            st = sam3_model.init_state(
                resource_path=pil_list,
                offload_video_to_cpu=(T > 250),
                offload_state_to_cpu=False,
                async_loading_frames=False,
            )
            for pf in anchor_frames:
                if 0 <= pf < T:
                    sam3_model.add_prompt(st, frame_idx=int(pf), text_str=text_prompt)
            for fi, out_dict in sam3_model.propagate_in_video(
                st, start_frame_idx=0, max_frame_num_to_track=T, reverse=False
            ):
                masks = out_dict.get("out_binary_masks")
                if masks is None or len(masks) == 0:
                    continue
                m_np = masks.detach().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)
                if m_np.ndim == 4:
                    m_np = m_np[:, 0]
                for om in m_np:
                    b = om > 0
                    if b.shape != (H, W):
                        b = cv2.resize(b.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                    if 0 < float(b.sum()) <= max_px:
                        union[int(fi)] |= b
            del st
    finally:
        (
            sam3_model.score_threshold_detection,
            sam3_model.new_det_thresh,
            sam3_model.hotstart_delay,
            sam3_model.recondition_every_nth_frame,
        ) = orig
        gc.collect()
        torch.cuda.empty_cache()
    return union


def run_sam3_substage(
    my_eps: list[dict[str, Any]],
    out_root: Path,
    sam3_repo: Path,
    sam3_ckpt: Path,
    *,
    prompts: list[str],
    hand_margin_px: int = 90,
    dilate_px: int = 13,
    anchor_stride: int = 60,
    overwrite: bool = False,
) -> None:
    from PIL import Image
    import torch

    clean_dir = out_root / "cleaned_videos"
    mask_dir = out_root / "tmp_clean_masks"
    eps_dir = out_root / "episodes"
    err_dir = out_root / "errors"
    for d in (clean_dir, mask_dir, err_dir):
        d.mkdir(parents=True, exist_ok=True)

    todo = [
        ep for ep in my_eps
        if overwrite
        or (
            not (eps_dir / ep["episode_id"] / "mano_routeA.npz").is_file()
            and not (clean_dir / f"{ep['episode_id']}.mp4").is_file()
            and not (mask_dir / f"{ep['episode_id']}.npz").is_file()
        )
    ]
    if not todo:
        print("[stage0-sam3] All assigned episodes already masked or cleaned.", flush=True)
        return

    sys.path.insert(0, str(sam3_repo))
    from sam3.model_builder import build_sam3_video_model

    t0 = time.perf_counter()
    sam3_model = build_sam3_video_model(checkpoint_path=str(sam3_ckpt))
    sam3_model = sam3_model.to("cuda").eval()
    print(f"[stage0-sam3] Loaded SAM3 ONCE in {time.perf_counter()-t0:.2f}s (todo={len(todo)})", flush=True)

    for idx_i, ep in enumerate(todo, start=1):
        ep_id = ep["episode_id"]
        te = time.perf_counter()
        try:
            frames_bgr, fps = decode_episode_bgr(ep)
            T = len(frames_bgr)
            H, W = frames_bgr[0].shape[:2]
            pil_list = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr]

            anchors = sorted(set(range(0, T, max(1, anchor_stride))) | {max(0, T - 1)})
            if len(anchors) > 8:
                anchors = sorted({int(round(x)) for x in np.linspace(0, T - 1, 8)})

            # 1. Built-in SAM3 hand-ROI shield (protects background cables/ovens/laptops!)
            hand_roi = _run_sam3_prompt(
                sam3_model, pil_list, "hand", H, W,
                anchor_frames=anchors, score_thresh=0.25, new_det_thresh=0.30, max_obj_area_frac=0.45,
            )

            # 2. Hardware prompts
            hw_union = np.zeros((T, H, W), dtype=bool)
            for pr in prompts:
                hw_union |= _run_sam3_prompt(
                    sam3_model, pil_list, pr, H, W,
                    anchor_frames=anchors, score_thresh=0.25, new_det_thresh=0.30, max_obj_area_frac=0.18,
                )

            # 3. Filter strictly near hands + dilate
            ksize = max(1, 2 * int(dilate_px) + 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            dilated = np.zeros((T, H, W), dtype=bool)
            for fi in range(T):
                kept = filter_components_near_hand_mask(hw_union[fi], hand_roi[fi], margin_px=hand_margin_px)
                if kept.any():
                    dilated[fi] = cv2.dilate((kept.astype(np.uint8) * 255), kernel, iterations=1) > 127

            tmp_p = mask_dir / f"{ep_id}.tmp.npz"
            fin_p = mask_dir / f"{ep_id}.npz"
            np.savez_compressed(
                tmp_p,
                dilated_pack=np.packbits(dilated, axis=-1),
                image_hw=np.asarray([H, W], dtype=np.int32),
                fps=np.asarray(float(fps), dtype=np.float32),
                area_frac=np.asarray(float(dilated.mean()), dtype=np.float32),
            )
            tmp_p.rename(fin_p)
            print(
                f"[stage0-sam3] [{idx_i}/{len(todo)}] {ep_id} (T={T}) mask_area={100*dilated.mean():.2f}% ({time.perf_counter()-te:.1f}s)",
                flush=True,
            )
            del frames_bgr, pil_list, hand_roi, hw_union, dilated
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            (err_dir / f"stage0_sam3_{ep_id}.json").write_text(
                json.dumps({"episode_id": ep_id, "error": str(exc), "trace": traceback.format_exc()}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[stage0-sam3] ERROR {ep_id}: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    del sam3_model
    gc.collect()
    torch.cuda.empty_cache()


def run_remover_substage(
    my_eps: list[dict[str, Any]],
    out_root: Path,
    mmr_repo: Path,
    mmr_weights: Path,
    *,
    infer_res: int = 768,
    window_size: int = 81,
    overlap: int = 9,
    steps: int = 12,
    feather_px: int = 9,
    save_qa: bool = True,
    keep_masks: bool = False,
    overwrite: bool = False,
) -> None:
    import torch

    clean_dir = out_root / "cleaned_videos"
    mask_dir = out_root / "tmp_clean_masks"
    eps_dir = out_root / "episodes"
    err_dir = out_root / "errors"
    for d in (clean_dir, eps_dir, err_dir):
        d.mkdir(parents=True, exist_ok=True)

    todo = [
        ep for ep in my_eps
        if (mask_dir / f"{ep['episode_id']}.npz").is_file()
        and (
            overwrite
            or (
                not (eps_dir / ep["episode_id"] / "mano_routeA.npz").is_file()
                and not (clean_dir / f"{ep['episode_id']}.mp4").is_file()
            )
        )
    ]
    if not todo:
        print("[stage0-mmr] All assigned episodes already cleaned.", flush=True)
        return

    sys.path.insert(0, str(mmr_repo))
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import UniPCMultistepScheduler
    from pipeline_minimax_remover import Minimax_Remover_Pipeline
    from transformer_minimax_remover import Transformer3DModel

    device = torch.device("cuda:0")
    t0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(str(mmr_weights / "vae"), torch_dtype=torch.float16)
    transformer = Transformer3DModel.from_pretrained(str(mmr_weights / "transformer"), torch_dtype=torch.float16)
    scheduler = UniPCMultistepScheduler.from_pretrained(str(mmr_weights / "scheduler"))
    pipe = Minimax_Remover_Pipeline(transformer=transformer, vae=vae, scheduler=scheduler).to(device)
    print(f"[stage0-mmr] Loaded MiniMax-Remover ONCE in {time.perf_counter()-t0:.2f}s (todo={len(todo)})", flush=True)

    for idx_i, ep in enumerate(todo, start=1):
        ep_id = ep["episode_id"]
        mask_npz = mask_dir / f"{ep_id}.npz"
        te = time.perf_counter()
        try:
            frames_bgr, fps = decode_episode_bgr(ep)
            orig_rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr], axis=0)
            T, H, W, _ = orig_rgb.shape

            with np.load(mask_npz, allow_pickle=False) as dm:
                mh, mw = [int(x) for x in dm["image_hw"]]
                mask_bool = (np.unpackbits(dm["dilated_pack"], axis=-1)[..., :mw] > 0)[:T]
            if mask_bool.shape[1:] != (H, W):
                mask_bool = np.stack(
                    [cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in mask_bool],
                    axis=0,
                )

            if not mask_bool.any():
                comp_rgb = orig_rgb
            else:
                windows = build_windows(T, window_size=window_size, overlap=overlap)
                acc_f = np.zeros((T, H, W, 3), dtype=np.float32)
                acc_w = np.zeros((T, 1, 1, 1), dtype=np.float32)
                # Keep aspect ratio multiple of 16 around infer_res
                scale = float(infer_res) / float(max(H, W))
                ih = max(64, int(round(H * scale / 16.0)) * 16)
                iw = max(64, int(round(W * scale / 16.0)) * 16)

                for wi, (s, e) in enumerate(windows):
                    sub_rgb = orig_rgb[s:e]
                    sub_m = mask_bool[s:e]
                    n_real = e - s
                    if not sub_m.any():
                        out_u8 = sub_rgb
                    else:
                        pad_n = (4 - ((n_real - 1) % 4)) % 4
                        if pad_n > 0:
                            sub_rgb = np.concatenate([sub_rgb, np.repeat(sub_rgb[-1:], pad_n, axis=0)], axis=0)
                            sub_m = np.concatenate([sub_m, np.repeat(sub_m[-1:], pad_n, axis=0)], axis=0)
                        imgs_t = torch.from_numpy(sub_rgb.astype(np.float32) / 127.5 - 1.0)
                        masks_t = torch.from_numpy(sub_m.astype(np.float32)[..., None])
                        out_frames = pipe(
                            images=imgs_t,
                            masks=masks_t,
                            num_frames=len(sub_rgb),
                            height=ih,
                            width=iw,
                            num_inference_steps=int(steps),
                            generator=torch.Generator(device=device).manual_seed(42 + wi),
                            iterations=2,
                        ).frames[0]
                        out_u8 = np.clip(np.rint(out_frames[:n_real] * 255.0), 0, 255).astype(np.uint8)

                    w_vec = np.ones((n_real,), dtype=np.float32)
                    if wi > 0:
                        ov = min(overlap, n_real)
                        w_vec[:ov] = np.linspace(0.05, 1.0, ov, dtype=np.float32)
                    if wi < len(windows) - 1:
                        ov = min(overlap, n_real)
                        w_vec[-ov:] = np.minimum(w_vec[-ov:], np.linspace(1.0, 0.05, ov, dtype=np.float32))
                    for k in range(n_real):
                        fr_full = cv2.resize(out_u8[k], (W, H), interpolation=cv2.INTER_CUBIC)
                        acc_f[s + k] += fr_full.astype(np.float32) * w_vec[k]
                        acc_w[s + k] += w_vec[k]

                raw_rgb = np.clip(np.rint(acc_f / np.maximum(acc_w, 1e-6)), 0, 255).astype(np.uint8)
                comp_rgb = np.stack(
                    [composite_masked_region(orig_rgb[i], raw_rgb[i], mask_bool[i], feather_px=feather_px) for i in range(T)],
                    axis=0,
                )

            out_mp4 = clean_dir / f"{ep_id}.mp4"
            write_video_ffmpeg([cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in comp_rgb], out_mp4, fps)

            if save_qa:
                ep_out = eps_dir / ep_id
                ep_out.mkdir(parents=True, exist_ok=True)
                picks = sorted({int(round(x)) for x in np.linspace(0, T - 1, min(6, T))})
                rows = []
                for fi in picks:
                    orig_b = cv2.cvtColor(orig_rgb[fi], cv2.COLOR_RGB2BGR)
                    mask_vis = orig_b.copy()
                    mask_vis[mask_bool[fi]] = (0.45 * mask_vis[mask_bool[fi]] + 0.55 * np.array([0, 220, 255])).astype(np.uint8)
                    comp_b = cv2.cvtColor(comp_rgb[fi], cv2.COLOR_RGB2BGR)
                    tw = 320
                    th = max(64, int(round(tw * H / max(W, 1))))
                    rows.append(np.hstack([
                        stamp_tile(cv2.resize(orig_b, (tw, th)), f"{ep_id[:18]} f{fi} Raw", (255, 255, 255), tw, 0.42),
                        stamp_tile(cv2.resize(mask_vis, (tw, th)), f"SAM3 HW Mask ({100*mask_bool[fi].mean():.1f}%)", (0, 230, 255), tw, 0.42),
                        stamp_tile(cv2.resize(comp_b, (tw, th)), "MiniMax-Remover Clean", (100, 255, 130), tw, 0.42),
                    ]))
                if rows:
                    cv2.imwrite(str(ep_out / "hardware_clean_qa.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            if not keep_masks and mask_npz.is_file():
                mask_npz.unlink()
            print(f"[stage0-mmr] [{idx_i}/{len(todo)}] {ep_id} (T={T}) -> {out_mp4.name} ({time.perf_counter()-te:.1f}s)", flush=True)
            del frames_bgr, orig_rgb, comp_rgb, mask_bool
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            (err_dir / f"stage0_mmr_{ep_id}.json").write_text(
                json.dumps({"episode_id": ep_id, "error": str(exc), "trace": traceback.format_exc()}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[stage0-mmr] ERROR {ep_id}: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--substage", choices=["both", "sam3", "remover"], default="both")
    ap.add_argument("--sam3-repo", type=Path, default=None)
    ap.add_argument("--sam3-ckpt", type=Path, default=None)
    ap.add_argument("--mmr-repo", type=Path, default=None)
    ap.add_argument("--mmr-weights", type=Path, default=None)
    ap.add_argument("--prompts", nargs="+", default=list(DEFAULT_HW_PROMPTS),
                    help="Hardware text prompts (space-separated or comma-separated)")
    ap.add_argument("--hand-margin-px", type=int, default=90)
    ap.add_argument("--dilate-px", type=int, default=13)
    ap.add_argument("--anchor-stride", type=int, default=60)
    ap.add_argument("--infer-res", type=int, default=768)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    manifest: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    my_eps = [r for _, r in assign_shard(manifest, args.shard_id, args.num_shards)]

    prompts = [p.strip() for item in args.prompts for p in item.split(",") if p.strip()]
    if args.substage in ("both", "sam3"):
        if args.sam3_repo is None or args.sam3_ckpt is None:
            raise ValueError("--sam3-repo and --sam3-ckpt are required for SAM3 hardware masking")
        run_sam3_substage(
            my_eps, args.output_dir, args.sam3_repo, args.sam3_ckpt,
            prompts=prompts, hand_margin_px=args.hand_margin_px,
            dilate_px=args.dilate_px, anchor_stride=args.anchor_stride, overwrite=args.overwrite,
        )
    if args.substage in ("both", "remover"):
        if args.mmr_repo is None or args.mmr_weights is None:
            raise ValueError("--mmr-repo and --mmr-weights are required for MiniMax-Remover")
        run_remover_substage(
            my_eps, args.output_dir, args.mmr_repo, args.mmr_weights,
            infer_res=args.infer_res, steps=args.steps, overwrite=args.overwrite,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
