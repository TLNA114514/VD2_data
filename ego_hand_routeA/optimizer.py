"""Route A (`ViDiHand2-Polished`) whole-sequence GPU differentiable Shared-Beta SO(3) MANO IK optimizer."""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import (
    cauchy_loss_torch,
    compute_palm_incidence_np,
    mano_openpose_local_torch,
    repair_rotmat_spikes_so3,
    rot6d_to_rotmat_torch,
    rotmat_to_6d_torch,
    smooth_rotmat_sequence_so3,
    smooth_vec_sequence_savgol,
)


def optimize_routeA_side(
    layer: Any,
    faces: np.ndarray,
    hand_mean_rm: np.ndarray,
    *,
    j_vd_canon: np.ndarray,
    go_init_rm: np.ndarray,
    hp_init_rm: np.ndarray,
    beta_init: np.ndarray,
    valid_mask: np.ndarray,
    intr4_side: np.ndarray,
    device: Any,
    tactile_contact: np.ndarray | None = None,
    polish_window: int = 5,
    p1_iters: int = 55,
    p2_iters: int = 200,
) -> dict[str, Any]:
    """Eliminate per-frame LM axial-twist spikes & bone-length drift while preserving ViDiHand2 3D geometry."""
    import torch

    T = len(j_vd_canon)
    fx, fy, cx, cy = [float(x) for x in intr4_side]

    # 1. Pre-repair isolated 1-frame, 2-frame, and boundary LM spikes in SO(3) before optimization
    go_clean, go_rep = repair_rotmat_spikes_so3(go_init_rm, jump_deg=20.0, max_passes=3)
    hp_clean = np.empty_like(hp_init_rm, dtype=np.float32)
    hp_rep_total = 0
    for ji in range(15):
        hp_clean[:, ji], n_rep = repair_rotmat_spikes_so3(hp_init_rm[:, ji], jump_deg=20.0, max_passes=3)
        hp_rep_total += n_rep

    j_vd = j_vd_canon.astype(np.float32)
    trans_init = j_vd[:, 0, :].copy()
    z_vd = np.maximum(j_vd[:, :, 2], 0.05)
    kp2d_vd = np.stack([fx * j_vd[:, :, 0] / z_vd + cx, fy * j_vd[:, :, 1] / z_vd + cy], axis=-1).astype(np.float32)

    palm_inc = compute_palm_incidence_np(j_vd.astype(np.float64))
    side_factor = np.clip((0.45 - palm_inc) / 0.45, 0.0, 1.0).astype(np.float32)

    val_idx = np.flatnonzero(valid_mask)
    if len(val_idx) == 0:
        val_idx = np.arange(T)
    frontal_idx = val_idx[palm_inc[val_idx] >= 0.35]
    z_ref_seq = float(np.median(trans_init[frontal_idx if len(frontal_idx) >= 5 else val_idx, 2]))
    z_floor_val = float(max(0.28, min(0.38, 0.78 * z_ref_seq)))

    j_weights_np = np.ones((21,), dtype=np.float32)
    j_weights_np[0] = 1.40
    j_weights_np[1:5] = [1.10, 1.15, 1.20, 1.35]
    j_weights_np[[8, 12, 16, 20]] = 1.25
    j_weights_t = torch.tensor(j_weights_np, dtype=torch.float32, device=device).view(1, 21)

    pose_jw_np = np.ones((15,), dtype=np.float32)
    pose_jw_np[6:12] = 1.20
    pose_jw_np[12:15] = 1.65
    pose_jw_t = torch.tensor(pose_jw_np, dtype=torch.float32, device=device).view(1, 15)

    use_tactile = tactile_contact is not None and len(tactile_contact) >= T and float(np.max(tactile_contact[:T])) > 0.05
    if use_tactile:
        assert tactile_contact is not None
        tc_t = torch.tensor(np.clip(tactile_contact[:T].astype(np.float32), 0.0, 1.0), dtype=torch.float32, device=device)
        tc_vel_p = (1.0 + 1.1 * 0.5 * (tc_t[1:] + tc_t[:-1])) if T > 1 else torch.ones((1,), device=device)
        tc_acc_w = (1.0 + 0.8 * tc_t[1:-1]) if T > 2 else torch.ones((1,), device=device)
    else:
        tc_vel_p = torch.ones((max(1, T - 1),), dtype=torch.float32, device=device)
        tc_acc_w = torch.ones((max(1, T - 2),), dtype=torch.float32, device=device)

    j_vd_t = torch.tensor(j_vd, dtype=torch.float32, device=device)
    kp2d_vd_t = torch.tensor(kp2d_vd, dtype=torch.float32, device=device)
    go_prior_t = torch.tensor(go_clean, dtype=torch.float32, device=device)
    hand_mean_t = torch.tensor(hand_mean_rm, dtype=torch.float32, device=device).unsqueeze(0)
    beta_prior_t = torch.tensor(np.clip(beta_init.astype(np.float32), -2.5, 2.5), dtype=torch.float32, device=device)
    val_w_t = torch.tensor(valid_mask.astype(np.float32), dtype=torch.float32, device=device)
    side_factor_t = torch.tensor(side_factor, dtype=torch.float32, device=device)
    z_axis_scale = torch.tensor([1.0, 1.0, 2.5], dtype=torch.float32, device=device).view(1, 3)

    beta_var = beta_prior_t.clone().detach().requires_grad_(True)
    pose_6d = rotmat_to_6d_torch(torch.tensor(hp_clean, dtype=torch.float32, device=device)).detach().clone().requires_grad_(True)
    orient_6d = rotmat_to_6d_torch(go_prior_t).detach().clone().requires_grad_(True)
    trans_c = torch.tensor(trans_init, dtype=torch.float32, device=device, requires_grad=True)

    def _charbonnier_3d(diff: Any, eps: float = 0.004) -> Any:
        return torch.sqrt((diff ** 2).sum(dim=-1) + eps * eps) - eps

    def _compute_loss() -> tuple[Any, dict[str, float]]:
        pose_rm = rot6d_to_rotmat_torch(pose_6d)
        orient_rm = rot6d_to_rotmat_torch(orient_6d)
        j_loc, _ = mano_openpose_local_torch(layer, pose_rm, beta_var.view(1, 10).expand(T, 10))
        j_cam = torch.matmul(j_loc, orient_rm.transpose(1, 2)) + trans_c[:, None, :]
        jz = torch.clamp(j_cam[:, :, 2], min=0.05)
        j_proj = torch.stack([fx * j_cam[:, :, 0] / jz + cx, fy * j_cam[:, :, 1] / jz + cy], dim=-1)

        loss_beta = ((beta_var - beta_prior_t) ** 2).mean() + 0.25 * (beta_var ** 2).mean()
        cos_j = (pose_rm[:, :, 0, 0] + pose_rm[:, :, 1, 1] + pose_rm[:, :, 2, 2] - 1.0) * 0.5
        loss_anat = (torch.relu(-0.208 - cos_j) ** 2).mean()
        loss_mean = ((pose_rm - hand_mean_t) ** 2).mean()
        loss_z_floor = (torch.relu(float(z_floor_val) - trans_c[:, 2]) ** 2 * (0.25 + 1.75 * side_factor_t)).mean()

        loss_tp_vel = ((((pose_rm[1:] - pose_rm[:-1]) ** 2).mean(dim=(2, 3)) * pose_jw_t).mean(dim=1) * tc_vel_p).mean() if T > 1 else torch.zeros((), device=device)
        loss_tp_acc = ((((pose_rm[2:] - 2.0 * pose_rm[1:-1] + pose_rm[:-2]) ** 2).mean(dim=(2, 3)) * pose_jw_t).mean(dim=1) * tc_acc_w).mean() if T > 2 else torch.zeros((), device=device)
        loss_to_vel = ((orient_rm[1:] - orient_rm[:-1]) ** 2).mean() if T > 1 else torch.zeros((), device=device)
        loss_to_acc = ((orient_rm[2:] - 2.0 * orient_rm[1:-1] + orient_rm[:-2]) ** 2).mean() if T > 2 else torch.zeros((), device=device)
        dt2 = (trans_c[2:] - 2.0 * trans_c[1:-1] + trans_c[:-2]) * z_axis_scale if T > 2 else torch.zeros((1, 3), device=device)
        dt3 = (trans_c[3:] - 3.0 * trans_c[2:-1] + 3.0 * trans_c[1:-2] - trans_c[:-3]) * z_axis_scale if T > 3 else torch.zeros((1, 3), device=device)
        loss_tt_acc = ((dt2 ** 2).mean(dim=-1) * tc_acc_w).mean()
        loss_tt_jerk = (dt3 ** 2).mean()
        loss_jcam_acc = (((j_cam[2:] - 2.0 * j_cam[1:-1] + j_cam[:-2]) ** 2).mean(dim=(1, 2)) * tc_acc_w).mean() if T > 2 else torch.zeros((), device=device)

        denom = torch.clamp((j_weights_t * val_w_t[:, None]).sum(), min=1e-6)
        loss_3d = (_charbonnier_3d(j_cam - j_vd_t, eps=0.004) * j_weights_t * val_w_t[:, None]).sum() / denom
        res2d = torch.linalg.norm(j_proj - kp2d_vd_t, dim=-1)
        loss_2d = (cauchy_loss_torch(res2d, 8.0) * j_weights_t * val_w_t[:, None]).sum() / denom
        loss_orient_pr = (((orient_rm - go_prior_t) ** 2).mean(dim=(1, 2)) * val_w_t).mean()

        total = (
            130.0 * loss_3d
            + 0.45 * loss_2d
            + 0.25 * loss_orient_pr
            + 0.018 * loss_mean
            + 4.0 * loss_anat
            + 0.025 * loss_beta
            + 400.0 * loss_z_floor
            + 1.6 * loss_tp_vel
            + 3.6 * loss_tp_acc
            + 1.2 * loss_to_vel
            + 2.8 * loss_to_acc
            + 1800.0 * loss_tt_acc
            + 1000.0 * loss_tt_jerk
            + 160.0 * loss_jcam_acc
        )
        return total, {
            "loss_3d_mm": round(float(loss_3d.detach().item()) * 1000.0, 2),
            "loss_2d": round(float(loss_2d.detach().item()), 4),
            "loss_tp_acc": round(float(loss_tp_acc.detach().item()), 5),
            "loss_jcam_acc": round(float(loss_jcam_acc.detach().item()), 6),
        }

    # Phase 1: Global (orient, trans, shared beta) alignment
    opt1 = torch.optim.Adam([orient_6d, trans_c, beta_var], lr=0.022)
    for _ in range(int(p1_iters)):
        opt1.zero_grad(set_to_none=True)
        l1, _ = _compute_loss()
        l1.backward()
        opt1.step()
        with torch.no_grad():
            trans_c[:, 2].clamp_(0.14, 2.0)
            beta_var.clamp_(-2.5, 2.5)

    # Phase 2: Full joint (pose_6d, orient_6d, trans_c, shared beta) optimization
    opt2 = torch.optim.Adam([pose_6d, orient_6d, trans_c, beta_var], lr=0.015)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=int(p2_iters), eta_min=0.0025)
    final_parts: dict[str, float] = {}
    for _ in range(int(p2_iters)):
        opt2.zero_grad(set_to_none=True)
        l2, final_parts = _compute_loss()
        l2.backward()
        opt2.step()
        sched2.step()
        with torch.no_grad():
            trans_c[:, 2].clamp_(0.14, 2.0)
            beta_var.clamp_(-2.5, 2.5)

    with torch.no_grad():
        pose_raw_np = rot6d_to_rotmat_torch(pose_6d).cpu().numpy().astype(np.float32)
        orient_raw_np = rot6d_to_rotmat_torch(orient_6d).cpu().numpy().astype(np.float32)
        trans_raw_np = trans_c.cpu().numpy().astype(np.float32)
        beta_final_np = beta_var.cpu().numpy().astype(np.float32)

    orient_np = smooth_rotmat_sequence_so3(orient_raw_np, window=polish_window, polyorder=2)
    trans_np = smooth_vec_sequence_savgol(trans_raw_np, window=polish_window, polyorder=2)
    pose_np = np.empty_like(pose_raw_np)
    for ji in range(15):
        pose_np[:, ji] = smooth_rotmat_sequence_so3(pose_raw_np[:, ji], window=polish_window, polyorder=2)

    with torch.no_grad():
        j_loc_f, v_loc_f = mano_openpose_local_torch(
            layer,
            torch.tensor(pose_np, dtype=torch.float32, device=device),
            torch.tensor(beta_final_np, dtype=torch.float32, device=device).view(1, 10).expand(T, 10),
        )
        o_t = torch.tensor(orient_np, dtype=torch.float32, device=device)
        t_t = torch.tensor(trans_np, dtype=torch.float32, device=device)
        j_cam_f = (torch.matmul(j_loc_f, o_t.transpose(1, 2)) + t_t[:, None, :]).cpu().numpy().astype(np.float32)
        v_cam_f = (torch.matmul(v_loc_f, o_t.transpose(1, 2)) + t_t[:, None, :]).cpu().numpy().astype(np.float32)

    mpjpe_mm = float(np.linalg.norm(j_cam_f[val_idx] - j_vd[val_idx], axis=-1).mean() * 1000.0)
    return {
        "verts_cam": v_cam_f,
        "joints_cam": j_cam_f,
        "faces": faces,
        "betas": beta_final_np,
        "hand_pose_rotmat": pose_np,
        "global_orient_rotmat": orient_np,
        "trans_cam": trans_np,
        "stats": {
            "go_spikes_repaired": int(go_rep),
            "hp_spikes_repaired": int(hp_rep_total),
            "mpjpe_vs_vd2_mm": round(mpjpe_mm, 2),
            "tactile_used": bool(use_tactile),
            "z_median_m": round(float(np.median(j_cam_f[val_idx, :, 2])), 4),
            "final_losses": final_parts,
        },
    }
