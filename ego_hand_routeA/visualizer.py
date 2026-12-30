"""Zero-dependency OpenCV 3D mesh renderer, 21-joint OpenPose skeleton drawer, and QA video/strip writer."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def find_ffmpeg() -> str | None:
    """Locate ffmpeg via FFMPEG_BIN, PATH, or sibling to the active Python binary (e.g. conda env)."""
    env_bin = os.environ.get("FFMPEG_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    cand = shutil.which("ffmpeg")
    if cand:
        return cand
    sib = Path(sys.executable).resolve().parent / "ffmpeg"
    if sib.is_file():
        return str(sib)
    return None


def find_ffprobe() -> str | None:
    env_bin = os.environ.get("FFPROBE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    cand = shutil.which("ffprobe")
    if cand:
        return cand
    sib = Path(sys.executable).resolve().parent / "ffprobe"
    if sib.is_file():
        return str(sib)
    return None


def probe_video_ffprobe(video_path: Path) -> tuple[int, int, int, float] | None:
    """Probe (frames, width, height, fps) using ffprobe (works for raw Annex-B .h264 too)."""
    fp = find_ffprobe()
    if fp is None:
        return None
    cmd = [
        fp, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-of", "json",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=True)
        streams = json.loads(res.stdout).get("streams") or []
        if not streams:
            return None
        st = streams[0]
        w = int(st.get("width") or 0)
        h = int(st.get("height") or 0)
        if w <= 0 or h <= 0:
            return None
        nb = st.get("nb_frames")
        frames = int(nb) if (nb is not None and str(nb).isdigit()) else 0
        fps = 30.0
        rfr = str(st.get("r_frame_rate") or "")
        if "/" in rfr:
            num, den = rfr.split("/", 1)
            if float(den) > 0:
                val = float(num) / float(den)
                if 1.0 <= val <= 240.0:
                    fps = val
        return frames, w, h, fps
    except Exception:
        return None


_FFMPEG_PASSTHROUGH_CACHE: dict[str, list[str]] = {}


def _ffmpeg_passthrough_args(ffmpeg_bin: str) -> list[str]:
    """Return passthrough frame-sync flags compatible with both FFmpeg <=5 (`-vsync 0`) and FFmpeg >=6/8 (`-fps_mode passthrough`)."""
    if ffmpeg_bin not in _FFMPEG_PASSTHROUGH_CACHE:
        try:
            res = subprocess.run([ffmpeg_bin, "-hide_banner", "-h", "long"], capture_output=True, text=True, timeout=5)
            txt = (res.stdout or "") + (res.stderr or "")
            _FFMPEG_PASSTHROUGH_CACHE[ffmpeg_bin] = ["-fps_mode", "passthrough"] if "fps_mode" in txt else ["-vsync", "0"]
        except Exception:
            _FFMPEG_PASSTHROUGH_CACHE[ffmpeg_bin] = ["-fps_mode", "passthrough"]
    return list(_FFMPEG_PASSTHROUGH_CACHE[ffmpeg_bin])


def _decode_frames_via_ffmpeg(
    video_path: Path,
    w: int,
    h: int,
    *,
    start_frame: int = 0,
    end_frame_exclusive: int | None = None,
    color: str = "rgb",
) -> list[np.ndarray]:
    """Frame-exact rawvideo decode via ffmpeg (supports raw .h264 and [start, end) slices)."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError(f"ffmpeg is required to decode {video_path} (start={start_frame}, end={end_frame_exclusive})")

    pix_fmt = "rgb24" if color == "rgb" else "bgr24"
    cmd: list[str] = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    if video_path.suffix.lower() in (".h264", ".264"):
        cmd += ["-f", "h264"]
    elif video_path.suffix.lower() in (".hevc", ".h265", ".265"):
        cmd += ["-f", "hevc"]
    cmd += ["-i", str(video_path)]

    vf_parts: list[str] = []
    n_expected: int | None = None
    if end_frame_exclusive is not None:
        n_expected = max(0, int(end_frame_exclusive) - int(start_frame))
        if n_expected == 0:
            return []
        vf_parts.append(f"trim=start_frame={int(start_frame)}:end_frame={int(end_frame_exclusive)}")
    elif start_frame > 0:
        vf_parts.append(f"trim=start_frame={int(start_frame)}")

    if vf_parts:
        cmd += ["-vf", ",".join(vf_parts)]
    cmd += _ffmpeg_passthrough_args(ffmpeg_bin)
    if n_expected is not None:
        cmd += ["-frames:v", str(n_expected)]
    cmd += ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]

    frame_bytes = int(h) * int(w) * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    frames: list[np.ndarray] = []
    try:
        while True:
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) < frame_bytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy())
            if n_expected is not None and len(frames) >= n_expected:
                break
        proc.stdout.close()
        err_msg = proc.stderr.read().decode("utf-8", errors="replace").strip()
        ret = proc.wait()
        if ret != 0 and not frames:
            raise RuntimeError(f"ffmpeg decode failed ({ret}) for {video_path}: {err_msg}")
    except Exception:
        proc.kill()
        raise
    return frames


def iter_stream_video_windows(
    video_path: Path,
    w: int,
    h: int,
    windows: list[dict[str, Any]],
    *,
    color: str = "rgb",
):
    """Stream a single video (e.g. long raw Annex-B `.h264`) ONCE via ffmpeg and yield `(ep, frames_arr)` per window.

    Avoids O(N^2) redundant decoding when extracting dozens of `[start_frame, end_frame_exclusive)` windows
    from the same 18,000-frame raw `.h264` take. Handles overlapping windows cleanly with minimal RAM.
    """
    if not windows:
        return
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError(f"ffmpeg is required to stream {video_path}")

    pix_fmt = "rgb24" if color == "rgb" else "bgr24"
    ordered = sorted(windows, key=lambda ep: (int(ep["start_frame"]), int(ep["end_frame_exclusive"])))
    max_end = max(int(ep["end_frame_exclusive"]) for ep in ordered)

    cmd: list[str] = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    if video_path.suffix.lower() in (".h264", ".264"):
        cmd += ["-f", "h264"]
    elif video_path.suffix.lower() in (".hevc", ".h265", ".265"):
        cmd += ["-f", "hevc"]
    cmd += ["-i", str(video_path)]
    cmd += _ffmpeg_passthrough_args(ffmpeg_bin)
    cmd += ["-frames:v", str(max_end), "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]

    frame_bytes = int(h) * int(w) * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    starts_at: dict[int, list[dict[str, Any]]] = {}
    for ep in ordered:
        starts_at.setdefault(int(ep["start_frame"]), []).append(ep)
    active: dict[str, tuple[dict[str, Any], list[np.ndarray]]] = {}

    fi = 0
    try:
        while fi < max_end:
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) < frame_bytes:
                break

            for ep in starts_at.pop(fi, ()):
                active[str(ep["episode_id"])] = (ep, [])

            if active:
                frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
                done_ids: list[str] = []
                for eid, (ep, flist) in active.items():
                    flist.append(frame)
                    if fi + 1 >= int(ep["end_frame_exclusive"]):
                        done_ids.append(eid)
                for eid in done_ids:
                    ep_done, flist = active.pop(eid)
                    yield ep_done, np.stack(flist, axis=0)
            fi += 1

        # Flush any partially truncated trailing window if video ended slightly before end_frame_exclusive
        for _, (ep_rem, flist) in list(active.items()):
            if flist:
                yield ep_rem, np.stack(flist, axis=0)
        active.clear()
        proc.stdout.close()
        err_msg = proc.stderr.read().decode("utf-8", errors="replace").strip()
        ret = proc.wait()
        if ret != 0 and fi == 0:
            raise RuntimeError(f"ffmpeg stream decode failed ({ret}) for {video_path}: {err_msg}")
    except Exception:
        proc.kill()
        raise


def decode_episode_frames(
    ep: dict[str, Any],
    *,
    clean_mp4: Path | None = None,
    color: str = "rgb",
) -> tuple[list[np.ndarray], float, bool]:
    """Decode episode frames (supporting MP4, raw Annex-B .h264, [start, end) slices, and KB4 undistort).

    Returns `(frames_list, fps, used_clean)`.
    """
    fps = float(ep.get("fps", 30.0))
    used_clean = clean_mp4 is not None and clean_mp4.is_file()
    vid_p = clean_mp4 if used_clean else Path(ep["video_path"])
    ud = None if used_clean else open_kb4_undistort_maps(ep)

    start_f = 0 if used_clean else int(ep.get("start_frame") or 0)
    end_f_raw = None if used_clean else ep.get("end_frame_exclusive")
    end_f = int(end_f_raw) if end_f_raw is not None else None
    t_limit = int(ep.get("frames") or 0)
    if end_f is None and not used_clean and start_f > 0 and t_limit > 0:
        end_f = start_f + t_limit

    is_raw_stream = vid_p.suffix.lower() in (".h264", ".264", ".hevc", ".h265", ".265")
    need_ffmpeg = (not used_clean) and (is_raw_stream or start_f > 0 or end_f is not None)

    if need_ffmpeg:
        if ud is not None:
            _, _, w_src, h_src = ud
        else:
            src_hw = ep.get("source_hw") or ep.get("image_hw")
            if src_hw and len(src_hw) == 2 and int(src_hw[0]) > 0 and int(src_hw[1]) > 0:
                h_src, w_src = int(src_hw[0]), int(src_hw[1])
            else:
                probed = probe_video_ffprobe(vid_p)
                if probed is None:
                    raise RuntimeError(f"Could not determine frame dimensions for {vid_p}")
                _, w_src, h_src, _ = probed
        frames = _decode_frames_via_ffmpeg(
            vid_p, w_src, h_src,
            start_frame=start_f, end_frame_exclusive=end_f,
            color="bgr" if ud is not None else color,
        )
        if ud is not None:
            map1, map2, W_src, H_src = ud
            out_frames: list[np.ndarray] = []
            for bgr in frames:
                if bgr.shape[1] != W_src or bgr.shape[0] != H_src:
                    bgr = cv2.resize(bgr, (W_src, H_src), interpolation=cv2.INTER_LINEAR)
                bgr = cv2.remap(bgr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                out_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if color == "rgb" else bgr)
            frames = out_frames
        return frames, fps, used_clean

    max_t = t_limit if t_limit > 0 else 200000
    cap = cv2.VideoCapture(str(vid_p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {vid_p}")
    frames = []
    try:
        while len(frames) < max_t:
            ok, bgr = cap.read()
            if not ok:
                break
            if ud is not None:
                map1, map2, W_src, H_src = ud
                if bgr.shape[1] != W_src or bgr.shape[0] != H_src:
                    bgr = cv2.resize(bgr, (W_src, H_src), interpolation=cv2.INTER_LINEAR)
                bgr = cv2.remap(bgr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if color == "rgb" else bgr)
    finally:
        cap.release()
    return frames, fps, used_clean


BONE_GROUPS = (
    ("Thumb",  ((0, 1), (1, 2), (2, 3), (3, 4)),        (0, 215, 255)),
    ("Index",  ((0, 5), (5, 6), (6, 7), (7, 8)),        (80, 235, 90)),
    ("Middle", ((0, 9), (9, 10), (10, 11), (11, 12)),   (255, 215, 0)),
    ("Ring",   ((0, 13), (13, 14), (14, 15), (15, 16)), (255, 115, 45)),
    ("Pinky",  ((0, 17), (17, 18), (18, 19), (19, 20)), (235, 70, 215)),
)


def write_video_ffmpeg(frames_bgr: list[np.ndarray], out_path: Path, fps: float, crf: int = 17) -> None:
    """Write BGR frames to H.264 MP4 via ffmpeg if available, falling back to OpenCV VideoWriter."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames_bgr[0].shape[:2]
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")
        try:
            for f in frames_bgr:
                writer.write(np.ascontiguousarray(f))
        finally:
            writer.release()
        return

    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}",
        "-i", "-",
        "-an", "-vcodec", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f in frames_bgr:
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg exited non-zero for {out_path}")
    except Exception:
        proc.kill()
        raise


def stamp_tile(img: np.ndarray, text: str, color: tuple[int, int, int] = (255, 255, 255), bar_w: int = 360, scale: float = 0.45) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(bar_w, out.shape[1]), 24), (10, 10, 10), -1)
    cv2.putText(out, text, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return out


def add_legend_bar(width: int) -> np.ndarray:
    bar = np.full((30, width, 3), 18, dtype=np.uint8)
    x = 12
    cv2.putText(bar, "Skeleton:", (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
    x += 80
    for name, _, col in BONE_GROUPS:
        cv2.circle(bar, (x, 15), 5, col, -1, cv2.LINE_AA)
        cv2.putText(bar, name, (x + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        x += 82
    cv2.putText(bar, "| Mesh: Green=Left, Cyan=Right", (min(x + 8, max(12, width - 250)), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
    return bar


def draw_bimanual_skeleton(
    img_bgr: np.ndarray,
    joints_cam: np.ndarray,
    intr4: np.ndarray,
    valid: np.ndarray,
    thickness: int = 3,
    joint_radius: int = 5,
) -> np.ndarray:
    """Project 3D `(2, 21, 3)` camera-frame joints and render color-coded OpenPose-21 skeletons."""
    out = img_bgr.copy()
    H, W = out.shape[:2]
    fx, fy, cx, cy = [float(x) for x in intr4]
    wrist_cols = ((60, 255, 130), (0, 205, 255))

    for hi in (0, 1):
        if not bool(valid[hi]):
            continue
        J = joints_cam[hi].astype(np.float64)
        if not np.isfinite(J).all() or np.any(J[:, 2] <= 0.05):
            continue
        uv = np.stack([fx * J[:, 0] / J[:, 2] + cx, fy * J[:, 1] / J[:, 2] + cy], axis=-1)
        for _, bones, col in BONE_GROUPS:
            for a, b in bones:
                p1, p2 = uv[a], uv[b]
                if (-W <= p1[0] <= 2 * W) and (-H <= p1[1] <= 2 * H) and (-W <= p2[0] <= 2 * W) and (-H <= p2[1] <= 2 * H):
                    cv2.line(out, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), col, thickness, cv2.LINE_AA)
            for a, b in bones:
                for idx in (a, b):
                    px, py = int(round(uv[idx, 0])), int(round(uv[idx, 1]))
                    if 0 <= px < W and 0 <= py < H:
                        cv2.circle(out, (px, py), joint_radius, col, -1, cv2.LINE_AA)
                        cv2.circle(out, (px, py), joint_radius, (15, 15, 15), 1, cv2.LINE_AA)
        wx, wy = int(round(uv[0, 0])), int(round(uv[0, 1]))
        if 0 <= wx < W and 0 <= wy < H:
            cv2.circle(out, (wx, wy), joint_radius + 2, wrist_cols[hi], -1, cv2.LINE_AA)
    return out


def render_mesh_overlay_cv2(
    bgr: np.ndarray,
    verts_l: np.ndarray | None,
    faces_l: np.ndarray,
    verts_r: np.ndarray | None,
    faces_r: np.ndarray,
    intr4: np.ndarray,
    alpha: float = 0.62,
) -> np.ndarray:
    """Zero-dependency painter's-algorithm Lambertian-shaded bimanual 3D mesh overlay (shared depth sort)."""
    H, W = bgr.shape[:2]
    fx, fy, cx, cy = [float(x) for x in intr4]
    light = np.array([-0.25, -0.35, -0.90], dtype=np.float32)
    light /= np.linalg.norm(light)

    all_polys: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
    for verts, faces, base_col in (
        (verts_l, faces_l, np.array([145.0, 240.0, 115.0], dtype=np.float32)),
        (verts_r, faces_r, np.array([250.0, 195.0, 70.0], dtype=np.float32)),
    ):
        if verts is None or not np.isfinite(verts).all():
            continue
        V = verts.astype(np.float32)
        if float(V[:, 2].min()) <= 0.05:
            continue
        F = faces.astype(np.int32)
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        tri_z = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
        normals = np.cross(v1 - v0, v2 - v0)
        normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
        shade = 0.38 + 0.62 * np.abs(normals @ light)
        pts2d = np.stack([fx * V[:, 0] / V[:, 2] + cx, fy * V[:, 1] / V[:, 2] + cy], axis=-1)
        tri2d = np.round(pts2d[F]).astype(np.int32)
        in_view = (
            (tri2d[:, :, 0].max(axis=1) >= 0) & (tri2d[:, :, 0].min(axis=1) < W)
            & (tri2d[:, :, 1].max(axis=1) >= 0) & (tri2d[:, :, 1].min(axis=1) < H)
        )
        for idx in np.flatnonzero(in_view):
            c = np.clip(base_col * shade[idx], 0, 255).astype(np.uint8)
            all_polys.append((float(tri_z[idx]), tri2d[idx], (int(c[0]), int(c[1]), int(c[2]))))

    if not all_polys:
        return bgr.copy()

    all_polys.sort(key=lambda item: -item[0])
    canvas = bgr.copy()
    mask = np.zeros((H, W), dtype=np.uint8)
    for _, poly, col in all_polys:
        cv2.fillConvexPoly(canvas, poly, col, cv2.LINE_AA)
        cv2.fillConvexPoly(mask, poly, 255)
    out = bgr.copy()
    m = mask > 0
    out[m] = np.clip(alpha * canvas[m].astype(np.float32) + (1.0 - alpha) * bgr[m].astype(np.float32), 0, 255).astype(np.uint8)
    return out


def open_kb4_undistort_maps(ep: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    if ep.get("camera_model") != "kb4_fisheye":
        return None
    st = json.loads(Path(ep["kb4_static_json"]).read_text(encoding="utf-8"))
    K_cam0 = np.asarray(st["K_cam0"], dtype=np.float64).reshape(3, 3)
    D_cam0 = np.asarray(st["D_cam0"], dtype=np.float64).reshape(4, 1)
    W_src, H_src = [int(x) for x in st["image_size"]]
    out_size = int(ep.get("undistort_size", 1024))
    f_new = float(ep.get("undistort_focal", 560.0))
    cx = cy = 0.5 * float(out_size)
    K_pin = np.array([[f_new, 0.0, cx], [0.0, f_new, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K_cam0, D_cam0, np.eye(3), K_pin, (out_size, out_size), cv2.CV_32FC1)
    return map1, map2, W_src, H_src


def render_episode_qa(
    ep: dict[str, Any],
    video_path: Path,
    verts_cam: np.ndarray,
    joints_cam: np.ndarray,
    faces: np.ndarray,
    pred_valid: np.ndarray,
    intr4: np.ndarray,
    out_dir: Path,
    *,
    is_already_pinhole: bool = False,
    render_strip: bool = True,
    render_video: bool = False,
    tile_sz: int = 360,
) -> None:
    """Render 6-frame `Raw | 3D Mesh Overlay | 21-Joint Skeleton` QA strip and/or side-by-side QA MP4."""
    T = len(joints_cam)
    clean_p = video_path if is_already_pinhole else None
    try:
        frames_bgr, fps, _ = decode_episode_frames(ep, clean_mp4=clean_p, color="bgr")
    except Exception:
        return
    if not frames_bgr:
        return

    n_avail = min(T, len(frames_bgr))
    sample_idx = set(np.linspace(0, max(0, n_avail - 1), min(6, n_avail), dtype=int).tolist()) if render_strip else set()
    strip_rows = []
    video_frames = []

    for fi in range(n_avail):
        if not (render_video or (fi in sample_idx)):
            continue
        bgr = frames_bgr[fi]
        mesh_ov = render_mesh_overlay_cv2(
            bgr,
            verts_cam[fi, 0] if pred_valid[fi, 0] else None,
            faces[0],
            verts_cam[fi, 1] if pred_valid[fi, 1] else None,
            faces[1],
            intr4,
        )
        skel_ov = draw_bimanual_skeleton(bgr, joints_cam[fi], intr4, pred_valid[fi], thickness=3, joint_radius=5)

        if fi in sample_idx:
            H_img, W_img = bgr.shape[:2]
            tw = tile_sz
            th = max(64, int(round(tile_sz * H_img / max(W_img, 1))))
            t0 = stamp_tile(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA), f"{ep['episode_id'][:22]} f{fi} Input", (255, 255, 255), tw, 0.43)
            t1 = stamp_tile(cv2.resize(mesh_ov, (tw, th), interpolation=cv2.INTER_AREA), "Route A 3D Mesh Overlay", (100, 255, 130), tw, 0.43)
            t2 = stamp_tile(cv2.resize(skel_ov, (tw, th), interpolation=cv2.INTER_AREA), "Route A 21-Joint Skeleton", (80, 255, 255), tw, 0.43)
            strip_rows.append(np.hstack([t0, t1, t2]))

        if render_video:
            H_img, W_img = bgr.shape[:2]
            vw = min(W_img, 640)
            vh = max(64, int(round(vw * H_img / max(W_img, 1))))
            l_t = stamp_tile(cv2.resize(bgr, (vw, vh), interpolation=cv2.INTER_AREA), f"Input f{fi}", (255, 255, 255), vw, 0.54)
            r_t = stamp_tile(cv2.resize(mesh_ov, (vw, vh), interpolation=cv2.INTER_AREA), f"Route A MANO f{fi}", (80, 255, 255), vw, 0.54)
            video_frames.append(np.hstack([l_t, r_t]))

    if video_frames:
        write_video_ffmpeg(video_frames, out_dir / "qa_overlay.mp4", fps)
    if strip_rows:
        sheet = np.vstack(strip_rows + [add_legend_bar(strip_rows[0].shape[1])])
        cv2.imwrite(str(out_dir / "qa_strip.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
