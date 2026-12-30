"""Self-contained SO(3) kinematics, MANO FK, left-hand mirror geometry, and bimanual collision guard."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.signal import savgol_filter


TIP_VERTICES = (744, 320, 443, 554, 671)
OPENPOSE_IDX = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
BONE_PAIRS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
JOINT_NAMES_OP21 = (
    "Wrist",
    "Thumb_CMC", "Thumb_MCP", "Thumb_IP", "Thumb_Tip",
    "Index_MCP", "Index_PIP", "Index_DIP", "Index_Tip",
    "Middle_MCP", "Middle_PIP", "Middle_DIP", "Middle_Tip",
    "Ring_MCP", "Ring_PIP", "Ring_DIP", "Ring_Tip",
    "Pinky_MCP", "Pinky_PIP", "Pinky_DIP", "Pinky_Tip",
)


def geodesic_deg_np(R1: np.ndarray, R2: np.ndarray) -> float:
    """Exact geodesic angular distance (degrees) between two 3x3 SO(3) rotation matrices."""
    rel = np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)
    c = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def slerp_rotmat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Exact geodesic interpolation on SO(3) from R0 to R1 at fraction alpha in [0, 1]."""
    rel = np.asarray(R0, dtype=np.float64).T @ np.asarray(R1, dtype=np.float64)
    rv, _ = cv2.Rodrigues(rel)
    R_step, _ = cv2.Rodrigues(rv * float(alpha))
    return (np.asarray(R0, dtype=np.float64) @ R_step).astype(np.float32)


def repair_rotmat_spikes_so3(
    R_seq: np.ndarray,
    jump_deg: float = 20.0,
    max_passes: int = 3,
) -> tuple[np.ndarray, int]:
    """Repair isolated 1-frame, 2-frame, and boundary axial-twist spikes on a `(T, 3, 3)` SO(3) sequence."""
    out = np.asarray(R_seq, dtype=np.float32).copy()
    T = len(out)
    if T < 4:
        return out, 0
    repaired = 0
    for _ in range(int(max_passes)):
        changed = 0
        for t in range(1, T - 1):
            d_prev = geodesic_deg_np(out[t], out[t - 1])
            d_next = geodesic_deg_np(out[t], out[t + 1])
            d_span = geodesic_deg_np(out[t - 1], out[t + 1])
            if min(d_prev, d_next) > float(jump_deg) and d_span < 0.78 * max(d_prev, d_next):
                out[t] = slerp_rotmat(out[t - 1], out[t + 1], 0.5)
                changed += 1
        for t in range(1, T - 2):
            d_in = geodesic_deg_np(out[t], out[t - 1])
            d_out = geodesic_deg_np(out[t + 1], out[t + 2])
            d_span = geodesic_deg_np(out[t - 1], out[t + 2])
            if min(d_in, d_out) > float(jump_deg) and d_span < min(26.0, 0.75 * max(d_in, d_out)):
                out[t] = slerp_rotmat(out[t - 1], out[t + 2], 1.0 / 3.0)
                out[t + 1] = slerp_rotmat(out[t - 1], out[t + 2], 2.0 / 3.0)
                changed += 2
        if geodesic_deg_np(out[0], out[1]) > float(jump_deg) * 1.25 and geodesic_deg_np(out[1], out[2]) < float(jump_deg):
            out[0] = out[1].copy()
            changed += 1
        if geodesic_deg_np(out[T - 1], out[T - 2]) > float(jump_deg) * 1.25 and geodesic_deg_np(out[T - 2], out[T - 3]) < float(jump_deg):
            out[T - 1] = out[T - 2].copy()
            changed += 1
        repaired += changed
        if changed == 0:
            break
    return out, repaired


def smooth_rotmat_sequence_so3(R_seq: np.ndarray, window: int = 5, polyorder: int = 2) -> np.ndarray:
    """Zero-phase Savitzky-Golay smoothing on a `(T, 3, 3)` SO(3) sequence in unwrapped `so(3)` tangent space."""
    T = len(R_seq)
    if T < 5 or window < 3:
        return R_seq.copy()
    w = min(int(window), T if T % 2 == 1 else T - 1)
    if w <= polyorder:
        return R_seq.copy()

    log_cum = np.zeros((T, 3), dtype=np.float64)
    R0 = R_seq[0].astype(np.float64)
    prev_rv = np.zeros((3,), dtype=np.float64)
    for t in range(T):
        rel = R0.T @ R_seq[t].astype(np.float64)
        rv, _ = cv2.Rodrigues(rel)
        rv = rv.reshape(3)
        ang = float(np.linalg.norm(rv))
        if ang > 1e-8 and t > 0:
            alt = rv - (2.0 * np.pi / ang) * rv
            if np.linalg.norm(alt - prev_rv) < np.linalg.norm(rv - prev_rv):
                rv = alt
        log_cum[t] = rv
        prev_rv = rv

    sm = savgol_filter(log_cum, window_length=w, polyorder=polyorder, axis=0, mode="interp")
    out = np.empty_like(R_seq, dtype=np.float32)
    for t in range(T):
        R_rel, _ = cv2.Rodrigues(sm[t])
        out[t] = (R0 @ R_rel).astype(np.float32)
    return out


def smooth_vec_sequence_savgol(X: np.ndarray, window: int = 5, polyorder: int = 2) -> np.ndarray:
    T = len(X)
    if T < 5 or window < 3:
        return X.copy()
    w = min(int(window), T if T % 2 == 1 else T - 1)
    if w <= polyorder:
        return X.copy()
    return savgol_filter(X.astype(np.float64), window_length=w, polyorder=polyorder, axis=0, mode="interp").astype(np.float32)


def rotmat_to_axis_angle_np(R: np.ndarray) -> np.ndarray:
    """Exact SO(3) `(..., 3, 3)` rotation matrices -> `(..., 3)` Rodrigues axis-angle (radians)."""
    flat = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    out = np.empty((len(flat), 3), dtype=np.float32)
    for i in range(len(flat)):
        rv, _ = cv2.Rodrigues(flat[i])
        out[i] = rv.reshape(3)
    return out.reshape(R.shape[:-2] + (3,))


def rotmat_to_6d_torch(rotmat: Any) -> Any:
    import torch
    return torch.cat([rotmat[..., :, 0], rotmat[..., :, 1]], dim=-1)


def rot6d_to_rotmat_torch(val: Any) -> Any:
    import torch
    a1 = val[..., 0:3]
    a2 = val[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def cauchy_loss_torch(val: Any, scale: float) -> Any:
    import torch
    return torch.log1p((val / max(float(scale), 1e-8)) ** 2)


def compute_palm_incidence_np(joints: np.ndarray) -> np.ndarray:
    """Exact view-ray palm incidence `|dot(palm_normal, normalize(palm_center))|` in [0, 1]."""
    w = joints[:, 0]
    x = joints[:, 5] - w
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    yh = joints[:, 17] - w
    n = np.cross(x, yh)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    pc = (joints[:, 0] + joints[:, 5] + joints[:, 17]) / 3.0
    pnorm = np.linalg.norm(pc, axis=-1, keepdims=True)
    ray = np.where(pnorm > 1e-3, pc / np.maximum(pnorm, 1e-8), np.array([[0.0, 0.0, 1.0]], dtype=np.float64))
    return np.abs(np.sum(n * ray, axis=-1)).astype(np.float32)


def project_joints_2d(joints_cam: np.ndarray, intr4: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = [float(x) for x in intr4]
    z = np.maximum(joints_cam[..., 2], 0.05)
    u = fx * joints_cam[..., 0] / z + cx
    v = fy * joints_cam[..., 1] / z + cy
    return np.stack([u, v], axis=-1).astype(np.float32)


def project_bbox_xyxy(verts_cam: np.ndarray, intr4: np.ndarray, H: int, W: int, pad: float = 1.08) -> np.ndarray:
    fx, fy, cx, cy = [float(x) for x in intr4]
    z = np.maximum(verts_cam[:, 2], 0.05)
    u = fx * verts_cam[:, 0] / z + cx
    v = fy * verts_cam[:, 1] / z + cy
    x1, x2 = float(np.min(u)), float(np.max(u))
    y1, y2 = float(np.min(v)), float(np.max(v))
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1, 20.0) * pad
    return np.asarray(
        [
            np.clip(mx - 0.5 * side, 0.0, float(W - 1)),
            np.clip(my - 0.5 * side, 0.0, float(H - 1)),
            np.clip(mx + 0.5 * side, 0.0, float(W - 1)),
            np.clip(my + 0.5 * side, 0.0, float(H - 1)),
        ],
        dtype=np.float32,
    )


def reflect_mirrored_left_geometry(
    verts_mirrored: np.ndarray,
    faces_mirrored: np.ndarray,
    joints_mirrored: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact horizontal reflection diag(-1, 1, 1) from mirrored right-hand camera space to physical left hand."""
    verts_orig = np.asarray(verts_mirrored, dtype=np.float32).copy()
    verts_orig[..., 0] *= -1.0
    joints_orig = np.asarray(joints_mirrored, dtype=np.float32).copy()
    joints_orig[..., 0] *= -1.0
    faces_orig = np.asarray(faces_mirrored, dtype=np.int32)[:, [0, 2, 1]].copy()
    return {"verts_cam": verts_orig, "joints_cam": joints_orig, "faces": faces_orig}


def apply_bimanual_collision_guard(
    verts_cam: np.ndarray,
    joints_cam: np.ndarray,
    min_clearance_m: float = 0.008,
    max_shift_m: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Temporally smooth symmetric normal separation preventing Left/Right MANO interpenetration."""
    T = verts_cam.shape[0]
    shifts = np.zeros((T, 3), dtype=np.float64)
    pen_frames = 0
    max_pen_mm = 0.0
    for t in range(T):
        vl = verts_cam[t, 0, ::4].astype(np.float64)
        vr = verts_cam[t, 1, ::4].astype(np.float64)
        cl, cr = vl.mean(axis=0), vr.mean(axis=0)
        if np.linalg.norm(cr - cl) > 0.25:
            continue
        d = np.linalg.norm(vr[None, :, :] - vl[:, None, :], axis=-1)
        min_d = float(d.min())
        if min_d < float(min_clearance_m):
            pen = float(min_clearance_m) - min_d
            max_pen_mm = max(max_pen_mm, pen * 1000.0)
            pen_frames += 1
            sep_dir = cr - cl
            nrm = float(np.linalg.norm(sep_dir))
            sep_dir = (sep_dir / nrm) if nrm > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            shifts[t] = sep_dir * min(0.5 * pen, float(max_shift_m))

    if pen_frames == 0:
        return verts_cam, joints_cam, {"collision_frames": 0, "max_pen_mm": 0.0}

    sm_shifts = smooth_vec_sequence_savgol(shifts.astype(np.float32), window=7, polyorder=2)
    v_out = verts_cam.copy()
    j_out = joints_cam.copy()
    v_out[:, 0] -= sm_shifts[:, None, :]
    v_out[:, 1] += sm_shifts[:, None, :]
    j_out[:, 0] -= sm_shifts[:, None, :]
    j_out[:, 1] += sm_shifts[:, None, :]
    return v_out, j_out, {"collision_frames": int(pen_frames), "max_pen_mm": round(max_pen_mm, 2)}


def load_tactile_contact_weights(tactile_npz: Path, side: str, T: int) -> np.ndarray | None:
    """Convert TouchWAM `tactile_rgb.npz` pressure tensor into normalized `[0, 1]` contact weights `(T,)`."""
    if not tactile_npz.is_file():
        return None
    hi = 0 if side == "left" else 1
    with np.load(tactile_npz, allow_pickle=False) as d:
        arr = None
        for key in ("tactile", "pressure", "force", "glove_data"):
            if key in d:
                arr = np.asarray(d[key], dtype=np.float32)
                break
        if arr is None:
            for k in d.files:
                cand = d[k]
                if cand.ndim >= 2 and cand.shape[0] >= T and cand.shape[1] == 2:
                    arr = np.asarray(cand, dtype=np.float32)
                    break
        if arr is None or arr.shape[0] < T:
            return None
    v = np.nan_to_num(arr[:T, hi].reshape(T, -1), nan=0.0, posinf=0.0, neginf=0.0)
    if v.shape[1] == 0:
        return None
    base = np.percentile(v, 10, axis=0, keepdims=True)
    dv = np.maximum(0.0, v - base)
    k = min(15, dv.shape[1])
    top_f = np.sort(dv, axis=-1)[:, -k:].mean(axis=-1)
    p95 = float(np.percentile(top_f, 95))
    if p95 < 1e-4:
        return np.zeros((T,), dtype=np.float32)
    return np.clip((top_f - 0.15 * p95) / max(0.55 * p95, 1e-4), 0.0, 1.0).astype(np.float32)


def load_smplx_mano_right(mano_dir: Path, device: Any) -> tuple[Any, np.ndarray, np.ndarray]:
    """Load differentiable right-hand `smplx.MANOLayer` (full rotation matrices) + mean pose rotmats."""
    import smplx

    with contextlib.redirect_stdout(io.StringIO()):
        layer = smplx.MANOLayer(str(mano_dir.expanduser().resolve()), is_rhand=True, use_pca=False)
    layer = layer.to(device).eval().requires_grad_(False)
    faces = np.asarray(layer.faces, dtype=np.int32)
    hm_aa = layer.hand_mean.detach().cpu().numpy().reshape(15, 3).astype(np.float64)
    hm_rm = np.stack([cv2.Rodrigues(hm_aa[j])[0] for j in range(15)], axis=0).astype(np.float32)
    return layer, faces, hm_rm


def mano_openpose_local_torch(layer: Any, hand_pose_rotmat: Any, betas: Any) -> tuple[Any, Any]:
    """Differentiable wrist-centered right-hand MANO FK returning `(B, 21, 3)` OpenPose joints & `(B, 778, 3)` verts."""
    import torch

    B = hand_pose_rotmat.shape[0]
    eye = torch.eye(3, dtype=torch.float32, device=hand_pose_rotmat.device).view(1, 1, 3, 3).expand(B, 1, 3, 3)
    out = layer(global_orient=eye, hand_pose=hand_pose_rotmat.float(), betas=betas.float())
    verts = out.vertices
    j16 = out.joints
    tips = verts[:, list(TIP_VERTICES), :]
    j21_mano = torch.cat([j16, tips], dim=1)
    j21_op = j21_mano[:, list(OPENPOSE_IDX), :]
    wrist = j21_op[:, 0:1, :]
    return j21_op - wrist, verts - wrist
