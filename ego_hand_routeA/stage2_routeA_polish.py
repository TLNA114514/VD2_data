#!/usr/bin/env python3
"""Stage 2: Batched Route A GPU Shared-Beta SO(3) Spike-Repair & Temporal MANO IK + Standardized Export."""

from __future__ import annotations

import argparse
import gc
import json
import socket
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .discover import assign_shard
from .geometry import (
    BONE_PAIRS,
    apply_bimanual_collision_guard,
    geodesic_deg_np,
    load_smplx_mano_right,
    load_tactile_contact_weights,
    project_bbox_xyxy,
    project_joints_2d,
    reflect_mirrored_left_geometry,
    rotmat_to_axis_angle_np,
)
from .optimizer import optimize_routeA_side
from .visualizer import render_episode_qa


def compute_self_qa_metrics(
    joints_cam: np.ndarray,
    hp_re: np.ndarray,
    go_re: np.ndarray,
    pred_valid: np.ndarray,
) -> dict[str, Any]:
    """Compute reference-free temporal & anatomical health QA metrics for an episode."""
    T = len(joints_cam)
    qa: dict[str, Any] = {"frames": int(T)}
    for hi, side in enumerate(("left", "right")):
        jp = joints_cam[:, hi].astype(np.float64)
        pv = pred_valid[:, hi].astype(bool) & np.isfinite(jp).all(axis=(1, 2)) & (jp[:, :, 2] > 0.05).all(axis=1)
        rec: dict[str, Any] = {
            "valid_frames": int(pv.sum()),
            "valid_ratio": round(float(pv.mean()), 4) if T > 0 else 0.0,
            "z_median_m": round(float(np.median(jp[pv, 0, 2])), 4) if pv.any() else None,
        }
        if int(pv.sum()) >= 5:
            cvs = []
            for a, b in BONE_PAIRS:
                L = np.linalg.norm(jp[pv, b] - jp[pv, a], axis=-1)
                m = float(L.mean())
                if m > 1e-4:
                    cvs.append(float(L.std()) / m * 100.0)
            rec["bone_len_cv_pct"] = round(float(np.mean(cvs)), 4) if cvs else None
        else:
            rec["bone_len_cv_pct"] = None
        if T >= 3:
            v3 = pv[2:] & pv[1:-1] & pv[:-2]
            acc = np.linalg.norm(jp[2:] - 2.0 * jp[1:-1] + jp[:-2], axis=-1) * 1000.0
            wz = np.abs(jp[2:, 0, 2] - 2.0 * jp[1:-1, 0, 2] + jp[:-2, 0, 2]) * 1000.0
            rec["acc_full_mm"] = round(float(acc[v3].mean()), 3) if v3.any() else None
            rec["wrist_z_acc_mm"] = round(float(wz[v3].mean()), 3) if v3.any() else None
        else:
            rec["acc_full_mm"] = None
            rec["wrist_z_acc_mm"] = None
        if T >= 2:
            v2 = pv[1:] & pv[:-1]
            R = hp_re[:T, hi].astype(np.float64)
            Rrel = np.matmul(np.transpose(R[:-1], (0, 1, 3, 2)), R[1:])
            ang = np.degrees(np.arccos(np.clip((Rrel[..., 0, 0] + Rrel[..., 1, 1] + Rrel[..., 2, 2] - 1.0) * 0.5, -1.0, 1.0)))
            if v2.any():
                ang_v = ang[v2]
                rec["pose_max_deg"] = round(float(ang_v.max()), 2)
                rec["pose_spikes_gt25"] = int((ang_v.max(axis=1) > 25.0).sum())
            else:
                rec["pose_max_deg"] = None
                rec["pose_spikes_gt25"] = 0
            gsteps = [geodesic_deg_np(go_re[t, hi], go_re[t - 1, hi]) for t in range(1, T) if v2[t - 1]]
            rec["flips_gt40"] = int(sum(1 for a in gsteps if a > 40.0))
            rec["palm_step_max_deg"] = round(float(max(gsteps)), 2) if gsteps else None
        qa[side] = rec
    return qa


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--mano-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--use-tactile", action="store_true")
    ap.add_argument("--no-verts", action="store_true")
    ap.add_argument("--qa-every", type=int, default=0)
    ap.add_argument("--render-qa-video", action="store_true")
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    manifest: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    my_indexed = assign_shard(manifest, args.shard_id, args.num_shards)

    out_root = args.output_dir.expanduser().resolve()
    tmp_dir = out_root / "tmp_vd2"
    clean_dir = out_root / "cleaned_videos"
    eps_dir = out_root / "episodes"
    err_dir = out_root / "errors"
    for d in (eps_dir, err_dir):
        d.mkdir(parents=True, exist_ok=True)

    todo = [
        (i, r) for i, r in my_indexed
        if (tmp_dir / f"{r['episode_id']}.npz").is_file()
        and (args.overwrite or not (eps_dir / r["episode_id"] / "mano_routeA.npz").is_file())
    ]
    print(f"[stage2-routeA shard {args.shard_id}/{args.num_shards}] Host={socket.gethostname()} | assigned={len(my_indexed)} | todo={len(todo)}", flush=True)
    if not todo:
        return 0

    dev = torch.device(args.device)
    layer, faces_r, hand_mean_rm = load_smplx_mano_right(args.mano_dir, dev)
    t_shard0 = time.perf_counter()
    n_ok = n_err = 0

    for idx_i, (global_i, ep) in enumerate(todo, start=1):
        ep_id = ep["episode_id"]
        tmp_npz = tmp_dir / f"{ep_id}.npz"
        ep_out = eps_dir / ep_id
        ep_out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            with np.load(tmp_npz, allow_pickle=False) as d:
                j_direct = np.asarray(d["joints_cam_direct"], dtype=np.float32)
                go_re = np.asarray(d["global_orient_rotmat_right_equiv"], dtype=np.float32)
                hp_re = np.asarray(d["hand_pose_rotmat_right_equiv"], dtype=np.float32)
                betas_in = np.asarray(d["betas"], dtype=np.float32)
                pred_valid = np.asarray(d["pred_valid"], dtype=bool)
                intr4 = np.asarray(d["intrinsics"], dtype=np.float32)
                H, W = [int(x) for x in d["image_hw"]]
                fps = float(d["fps"])
                vd2_infer_s = float(d["vd2_infer_s"])
                used_cleaner = bool(d["used_hardware_cleaner"]) if "used_hardware_cleaner" in d else False
                vd2_ckpt = str(d["vd2_ckpt"].item()) if "vd2_ckpt" in d else "pretrained"

            T = j_direct.shape[0]
            tac_npz_p = Path(ep["tactile_npz"]) if ep.get("tactile_npz") else None
            has_tac = tac_npz_p is not None and tac_npz_p.is_file()

            t_pol0 = time.perf_counter()
            results: dict[str, dict[str, Any]] = {}
            for side, hi, hflip in (("right", 1, False), ("left", 0, True)):
                if not pred_valid[:, hi].any():
                    results[side] = {
                        "verts_cam": np.zeros((T, 778, 3), dtype=np.float32),
                        "joints_cam": np.zeros((T, 21, 3), dtype=np.float32),
                        "faces": faces_r,
                        "betas": np.zeros((10,), dtype=np.float32),
                        "hand_pose_rotmat": np.broadcast_to(np.eye(3, dtype=np.float32), (T, 15, 3, 3)).copy(),
                        "global_orient_rotmat": np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy(),
                        "trans_cam": np.zeros((T, 3), dtype=np.float32),
                        "stats": {"skipped_no_valid": True},
                    }
                    continue
                j_side = j_direct[:, hi].copy()
                intr_side = intr4.copy()
                if hflip:
                    j_side[:, :, 0] *= -1.0
                    intr_side[2] = float(W - 1.0) - intr4[2]
                tac_side = load_tactile_contact_weights(tac_npz_p, side, T) if (args.use_tactile and has_tac) else None
                results[side] = optimize_routeA_side(
                    layer,
                    faces_r,
                    hand_mean_rm,
                    j_vd_canon=j_side,
                    go_init_rm=go_re[:, hi],
                    hp_init_rm=hp_re[:, hi],
                    beta_init=betas_in[hi],
                    valid_mask=pred_valid[:, hi],
                    intr4_side=intr_side,
                    device=dev,
                    tactile_contact=tac_side,
                    polish_window=5,
                )
            t_pol = time.perf_counter() - t_pol0

            restored_left = reflect_mirrored_left_geometry(
                results["left"]["verts_cam"], results["left"]["faces"], results["left"]["joints_cam"]
            )
            verts_cam = np.stack([restored_left["verts_cam"], results["right"]["verts_cam"]], axis=1).astype(np.float32)
            joints_cam = np.stack([restored_left["joints_cam"], results["right"]["joints_cam"]], axis=1).astype(np.float32)
            if pred_valid[:, 0].any() and pred_valid[:, 1].any():
                verts_cam, joints_cam, coll_stats = apply_bimanual_collision_guard(verts_cam, joints_cam)
            else:
                coll_stats = {"collision_frames": 0, "max_pen_mm": 0.0}

            faces = np.stack([restored_left["faces"], results["right"]["faces"]], axis=0).astype(np.int32)
            betas = np.stack([results["left"]["betas"], results["right"]["betas"]], axis=0).astype(np.float32)
            hp_out = np.stack([results["left"]["hand_pose_rotmat"], results["right"]["hand_pose_rotmat"]], axis=1).astype(np.float32)
            go_out = np.stack([results["left"]["global_orient_rotmat"], results["right"]["global_orient_rotmat"]], axis=1).astype(np.float32)
            trans_out = np.stack([results["left"]["trans_cam"], results["right"]["trans_cam"]], axis=1).astype(np.float32)

            go_aa = rotmat_to_axis_angle_np(go_out)
            hp_aa = rotmat_to_axis_angle_np(hp_out).reshape(T, 2, 45)
            joints_2d = project_joints_2d(joints_cam, intr4)
            wrist_pos_cam = joints_cam[:, :, 0, :].copy()

            bbox_xyxy = np.zeros((T, 2, 4), dtype=np.float32)
            for t in range(T):
                for hi in (0, 1):
                    if pred_valid[t, hi]:
                        bbox_xyxy[t, hi] = project_bbox_xyxy(verts_cam[t, hi], intr4, H, W)

            extra_align: dict[str, Any] = {}
            if has_tac and tac_npz_p is not None:
                with np.load(tac_npz_p, allow_pickle=False) as dt:
                    if "source_frame" in dt and len(dt["source_frame"]) == T:
                        for k in ("source_frame", "epoch_ns", "pts_us"):
                            if k in dt:
                                extra_align[k] = np.asarray(dt[k])
            if "source_frame" not in extra_align and ep.get("start_frame") is not None:
                s_f = int(ep["start_frame"])
                extra_align["source_frame"] = np.arange(s_f, s_f + T, dtype=np.int64)

            payload: dict[str, Any] = {
                "hands": np.asarray(["left", "right"]),
                "method": np.asarray("routeA_mmr_polished_v1" if used_cleaner else "routeA_vidihand2_polished_v1"),
                "vd2_ckpt": np.asarray(vd2_ckpt),
                "joints_cam": joints_cam,
                "joints_2d": joints_2d,
                "wrist_pos_cam": wrist_pos_cam,
                "faces": faces,
                "betas": betas,
                "global_orient_rotmat_right_equiv": go_out,
                "global_orient_aa_right_equiv": go_aa,
                "hand_pose_rotmat_right_equiv": hp_out,
                "hand_pose_aa_right_equiv": hp_aa,
                "trans_right_equiv": trans_out,
                "pred_valid": pred_valid,
                "bbox_xyxy": bbox_xyxy,
                "intrinsics": intr4,
                "image_hw": np.asarray([H, W], dtype=np.int32),
                "fps": np.asarray(fps, dtype=np.float32),
                **extra_align,
            }
            if not args.no_verts:
                payload["verts_cam"] = verts_cam

            out_tmp = ep_out / "mano_routeA.tmp.npz"
            out_final = ep_out / "mano_routeA.npz"
            np.savez_compressed(out_tmp, **payload)
            out_tmp.rename(out_final)

            do_qa = (args.qa_every > 0) and ((global_i % args.qa_every) == 0)
            if do_qa:
                clean_p = clean_dir / f"{ep_id}.mp4"
                qa_vid = clean_p if (used_cleaner and clean_p.is_file()) else Path(ep["video_path"])
                render_episode_qa(
                    ep, qa_vid, verts_cam, joints_cam, faces, pred_valid, intr4, ep_out,
                    is_already_pinhole=(used_cleaner and clean_p.is_file()),
                    render_strip=True, render_video=bool(args.render_qa_video),
                )
            elif args.overwrite:
                for stale_name in ("qa_strip.jpg", "qa_overlay.mp4"):
                    stale_p = ep_out / stale_name
                    if stale_p.is_file():
                        stale_p.unlink()

            qa = compute_self_qa_metrics(joints_cam, hp_out, go_out, pred_valid)
            summary = {
                "episode_id": ep_id,
                "window_id": ep.get("window_id", ep_id),
                "parent_episode_id": ep.get("parent_episode_id", ep_id),
                "layout": ep.get("layout"),
                "take_id": ep.get("take_id", ""),
                "start_frame": ep.get("start_frame"),
                "end_frame_exclusive": ep.get("end_frame_exclusive"),
                "video_path": ep.get("video_path"),
                "task": ep.get("task", ""),
                "action": ep.get("action", ""),
                "text": ep.get("text", ""),
                "used_hardware_cleaner": used_cleaner,
                "vd2_ckpt": vd2_ckpt,
                "camera_model": ep.get("camera_model"),
                "intrinsics": [round(float(x), 3) for x in intr4],
                "intrinsics_source": ep.get("intrinsics_source"),
                "image_hw": [H, W],
                "fps": round(fps, 4),
                "has_verts": not bool(args.no_verts),
                "has_timestamps": bool(extra_align),
                "used_tactile_weights": bool(args.use_tactile and has_tac),
                "qa_rendered": bool(do_qa),
                "timing_s": {
                    "vd2_infer_s": round(vd2_infer_s, 2),
                    "routeA_polish_s": round(t_pol, 2),
                    "stage2_total_s": round(time.perf_counter() - t0, 2),
                },
                "collision_guard": coll_stats,
                "qa": qa,
                "output_npz": str(out_final),
            }
            (ep_out / "routeA_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            if not args.keep_tmp and tmp_npz.is_file():
                tmp_npz.unlink()

            n_ok += 1
            if idx_i <= 3 or idx_i % 10 == 0 or idx_i == len(todo):
                eta = ((time.perf_counter() - t_shard0) / idx_i) * (len(todo) - idx_i)
                print(
                    f"[stage2-routeA shard {args.shard_id}] [{idx_i:4d}/{len(todo)}] {ep_id} (T={T}) | "
                    f"val={qa['left']['valid_ratio']:.2f}/{qa['right']['valid_ratio']:.2f} "
                    f"pMax={qa['left']['pose_max_deg']}/{qa['right']['pose_max_deg']}° | pol={t_pol:.1f}s | ETA={eta/60:.1f}m",
                    flush=True,
                )
            del results, verts_cam, joints_cam, payload
            if idx_i % 15 == 0:
                gc.collect()
                torch.cuda.empty_cache()
        except Exception as exc:
            n_err += 1
            (err_dir / f"stage2_{ep_id}.json").write_text(
                json.dumps({"episode_id": ep_id, "video_path": ep.get("video_path"), "error": str(exc), "trace": traceback.format_exc()}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[stage2-routeA shard {args.shard_id}] ERROR {ep_id}: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    print(f"[stage2-routeA shard {args.shard_id}] DONE: ok={n_ok}, err={n_err}, elapsed={(time.perf_counter()-t_shard0)/60:.2f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
