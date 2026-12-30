#!/usr/bin/env python3
"""Universal episode discovery & camera-config resolver for ego_hand_routeA.

Supports:
  1. Pre-segmented `windows.jsonl` manifests (`--windows-jsonl` + `--dataset-root`) over Quest/PICO raw takes
  2. Quest/PICO egocentric tactile takes (`catalog.json` or `raw/rgb.h264` + `raw/metadata.json`, auto-chunked via `intervals.csv`)
  3. LeRobot KB4 fisheye episodes (`meta/info.json` + `meta/worldpose_static.json`) -> exact in-memory pinhole undistort
  4. TouchWAM / Quest-Tactile episode folders (`rgb.mp4` + optional `metadata.json` + `tactile_rgb.npz`)
  5. Standalone video files or nested directories of `.mp4` / `.mkv` / `.mov` / `.avi` / `.h264`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2

from .visualizer import probe_video_ffprobe


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".h264", ".264"}
KNOWN_CAMERA_PRESETS: dict[str, list[float]] = {
    "pico_1024": [1008.743, 1008.743, 512.0, 512.0],
    "pico_enterprise": [1008.743, 1008.743, 512.0, 512.0],
    "RGB_LEFT_PICO": [1008.743, 1008.743, 512.0, 512.0],
}


def _sanitize_id(rel: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "__", rel.strip("/"))
    return s or "episode_0000"


def _probe_video(video_path: Path, meta: dict[str, Any] | None = None) -> tuple[int, int, int, float]:
    # Fast path for raw Annex-B .h264 when metadata.json already supplies dimensions & frame count
    cam_m = (meta or {}).get("camera") if isinstance((meta or {}).get("camera"), dict) else {}
    aln_m = (meta or {}).get("alignment") if isinstance((meta or {}).get("alignment"), dict) else {}
    if video_path.suffix.lower() in (".h264", ".264"):
        mw = int(cam_m.get("width") or 0)
        mh = int(cam_m.get("height") or 0)
        mfps = float(aln_m.get("mean_fps") or cam_m.get("fps") or 30.0)
        mframes = int(aln_m.get("frames") or 0)
        if mframes <= 0 and meta and meta.get("source_last_frame") is not None and meta.get("source_first_frame") is not None:
            mframes = int(meta["source_last_frame"]) - int(meta["source_first_frame"]) + 1
        if mw > 0 and mh > 0:
            return mframes, mw, mh, mfps
        probed = probe_video_ffprobe(video_path)
        if probed is not None:
            return probed
        raise RuntimeError(f"Cannot probe raw H.264 stream (missing metadata.json & ffprobe): {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        probed = probe_video_ffprobe(video_path)
        if probed is not None:
            return probed
        raise RuntimeError(f"Cannot open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    cap.release()
    return frames, w, h, fps


def _extract_intrinsics_from_dict(obj: Any) -> list[float] | None:
    if not isinstance(obj, dict):
        return None
    if all(k in obj for k in ("fx", "fy", "cx", "cy")):
        try:
            return [float(obj["fx"]), float(obj["fy"]), float(obj["cx"]), float(obj["cy"])]
        except Exception:
            pass
    for key in ("K", "K_pinhole", "camera_matrix", "intrinsics_matrix", "intrinsic_matrix"):
        val = obj.get(key)
        if isinstance(val, list):
            if len(val) == 3 and all(isinstance(r, list) and len(r) == 3 for r in val):
                return [float(val[0][0]), float(val[1][1]), float(val[0][2]), float(val[1][2])]
            if len(val) == 9:
                return [float(val[0]), float(val[4]), float(val[2]), float(val[5])]
    intr = obj.get("intrinsics")
    if isinstance(intr, list) and len(intr) in (4, 5):
        # Accept [fx, fy, cx, cy] and Quest Camera2 [fx, fy, cx, cy, skew]
        return [float(x) for x in intr[:4]]
    if isinstance(intr, dict):
        res = _extract_intrinsics_from_dict(intr)
        if res is not None:
            return res
    for sub in ("camera", "video", "rgb", "rgb_camera", "cam0"):
        if isinstance(obj.get(sub), dict):
            res = _extract_intrinsics_from_dict(obj[sub])
            if res is not None:
                return res
    return None


def _resolve_pinhole_intrinsics(
    ep_dir: Path,
    meta: dict[str, Any] | None,
    w: int,
    h: int,
    *,
    cli_intrinsics: list[float] | None,
    default_fov_deg: float,
) -> tuple[list[float], str]:
    if cli_intrinsics is not None:
        return list(cli_intrinsics), "cli_explicit"

    for candidate in (
        meta,
        *(
            json.loads(p.read_text(encoding="utf-8"))
            for name in ("camera_intrinsics.json", "intrinsics.json", "calibration.json", "calib.json")
            for p in [ep_dir / name]
            if p.is_file()
        ),
    ):
        intr = _extract_intrinsics_from_dict(candidate)
        if intr is not None:
            return intr, "episode_metadata_json"

    cam_tags: list[str] = []
    if isinstance(meta, dict):
        if isinstance(meta.get("video"), dict) and meta["video"].get("camera"):
            cam_tags.append(str(meta["video"]["camera"]))
        if isinstance(meta.get("camera"), dict):
            for k in ("camera_id", "source", "model"):
                if meta["camera"].get(k):
                    cam_tags.append(str(meta["camera"][k]))
        elif meta.get("camera"):
            cam_tags.append(str(meta["camera"]))
        if meta.get("source"):
            cam_tags.append(str(meta["source"]))

    for cam_tag in cam_tags:
        if cam_tag in KNOWN_CAMERA_PRESETS and w == 1024 and h == 1024:
            return list(KNOWN_CAMERA_PRESETS[cam_tag]), f"preset:{cam_tag}"

    f = 0.5 * float(max(w, h)) / math.tan(math.radians(float(default_fov_deg)) * 0.5)
    return [round(f, 3), round(f, 3), 0.5 * float(w), 0.5 * float(h)], f"fov_fallback:{default_fov_deg}deg"


def _read_take_metadata(take_dir: Path, raw_video: Path) -> dict[str, Any] | None:
    for cand in (raw_video.parent / "metadata.json", take_dir / "raw" / "metadata.json", take_dir / "metadata.json"):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def _split_interval_chunks(start: int, end_excl: int, chunk_frames: int, min_frames: int) -> list[tuple[int, int]]:
    if chunk_frames <= 0 or (end_excl - start) <= chunk_frames:
        return [(start, end_excl)] if (end_excl - start) >= min_frames else []
    chunks: list[tuple[int, int]] = []
    s = start
    while s < end_excl:
        e = min(s + chunk_frames, end_excl)
        if (e - s) < min_frames and chunks:
            prev_s, _ = chunks[-1]
            chunks[-1] = (prev_s, e)
        elif (e - s) >= min_frames:
            chunks.append((s, e))
        s = e
    return chunks


def _read_intervals_csv(csv_path: Path, total_frames: int) -> list[tuple[int, int]]:
    if not csv_path.is_file():
        return [(0, total_frames)] if total_frames > 0 else []
    intervals: list[tuple[int, int]] = []
    try:
        with csv_path.open("r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                s = int(row["start"])
                # intervals.csv uses inclusive `end` (check `frames == end - start + 1`)
                e_inc = int(row["end"])
                n_f = int(row.get("frames") or (e_inc - s + 1))
                e_excl = s + n_f
                if e_excl > s:
                    intervals.append((s, e_excl))
    except Exception:
        return [(0, total_frames)] if total_frames > 0 else []
    return intervals or ([(0, total_frames)] if total_frames > 0 else [])


def assign_shard(
    manifest: list[dict[str, Any]],
    shard_id: int,
    num_shards: int,
) -> list[tuple[int, dict[str, Any]]]:
    """Deterministically shard manifest by `video_path` using greedy frame-load balancing.

    Keeping all windows from the same raw `.h264` take on the same shard enables single-pass
    streaming decode in Stage 1 (10-20x faster than per-window seeking) while balancing GPU load.
    """
    if num_shards <= 1:
        return list(enumerate(manifest))

    by_vid: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, ep in enumerate(manifest):
        key = str(ep.get("video_path") or ep.get("episode_id") or idx)
        by_vid.setdefault(key, []).append((idx, ep))

    groups = sorted(
        by_vid.items(),
        key=lambda kv: (-sum(max(1, int(ep.get("frames") or 300)) for _, ep in kv[1]), kv[0]),
    )
    shard_loads = [0] * int(num_shards)
    shard_buckets: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(int(num_shards))]
    for _, items in groups:
        load = sum(max(1, int(ep.get("frames") or 300)) for _, ep in items)
        best = min(range(int(num_shards)), key=lambda s: (shard_loads[s], s))
        shard_buckets[best].extend(items)
        shard_loads[best] += load

    return shard_buckets[int(shard_id)]


def discover_from_windows_jsonl(
    windows_jsonl: Path,
    dataset_root: Path,
    *,
    cli_intrinsics: list[float] | None = None,
    default_fov_deg: float = 65.0,
    video_glob: str | None = None,
    min_frames: int = 5,
) -> list[dict[str, Any]]:
    """Build manifest entries directly from a collaborator `windows.jsonl` file over Quest/PICO raw takes."""
    w_path = windows_jsonl.expanduser().resolve()
    d_root = dataset_root.expanduser().resolve()
    if not w_path.is_file():
        raise FileNotFoundError(f"windows.jsonl does not exist: {w_path}")
    if not d_root.is_dir():
        raise FileNotFoundError(f"dataset_root does not exist: {d_root}")

    take_cache: dict[Path, tuple[dict[str, Any] | None, int, int, float, list[float], str]] = {}
    records: list[dict[str, Any]] = []
    with w_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # Prefer `window_id` over `episode_id` because multi-action splits (e.g. wind/unwind)
            # can share the same parent `episode_id` while having unique `window_id`s.
            win_id = str(row.get("window_id") or "")
            parent_ep_id = str(row.get("episode_id") or "")
            ep_id = _sanitize_id(win_id or parent_ep_id)
            task = str(row.get("task") or "")
            take_id = str(row.get("take_id") or "")
            start_f = int(row["start_frame"])
            end_f = int(row["end_frame_exclusive"])
            n_frames = end_f - start_f
            if n_frames < min_frames:
                continue

            src_rgb = row.get("source_rgb")
            if src_rgb:
                vid_p = (d_root / src_rgb).resolve()
                take_dir = vid_p.parent.parent if vid_p.parent.name == "raw" else vid_p.parent
            elif task and take_id:
                take_dir = (d_root / task / take_id).resolve()
                vid_p = take_dir / "raw" / "rgb.h264"
                if not vid_p.is_file():
                    vid_p = take_dir / "rgb.mp4"
            else:
                continue

            if not vid_p.is_file():
                continue
            if video_glob and not (
                vid_p.match(video_glob) or Path(ep_id).match(video_glob) or (take_id and Path(take_id).match(video_glob))
            ):
                continue

            if vid_p not in take_cache:
                meta = _read_take_metadata(take_dir, vid_p)
                _, w, h, fps = _probe_video(vid_p, meta=meta)
                intr, intr_src = _resolve_pinhole_intrinsics(
                    vid_p.parent, meta, w, h, cli_intrinsics=cli_intrinsics, default_fov_deg=default_fov_deg
                )
                take_cache[vid_p] = (meta, w, h, fps, intr, intr_src)
            meta, w, h, fps, intr, intr_src = take_cache[vid_p]

            records.append({
                "episode_id": ep_id,
                "window_id": win_id or ep_id,
                "parent_episode_id": parent_ep_id or ep_id,
                "layout": "quest_pico_window",
                "episode_dir": str(take_dir),
                "take_id": take_id,
                "video_path": str(vid_p),
                "tactile_npz": None,
                "camera_model": "pinhole",
                "intrinsics": intr,
                "intrinsics_source": intr_src,
                "image_hw": [h, w],
                "source_hw": [h, w],
                "start_frame": start_f,
                "end_frame_exclusive": end_f,
                "frames": n_frames,
                "fps": float(fps),
                "task": task or str(row.get("action") or ""),
                "action": str(row.get("action") or ""),
                "text": str(row.get("text") or ""),
                "windows_jsonl": str(w_path),
            })

    records.sort(key=lambda r: (str(r["video_path"]), int(r["start_frame"]), str(r["episode_id"])))
    seen: dict[str, int] = {}
    for r in records:
        base = r["episode_id"]
        if base in seen:
            seen[base] += 1
            r["episode_id"] = f"{base}__dup{seen[base]}"
        else:
            seen[base] = 0
    return records


def discover_episodes(
    input_path: Path,
    *,
    cli_intrinsics: list[float] | None = None,
    default_fov_deg: float = 65.0,
    undistort_size: int = 1024,
    undistort_focal: float = 560.0,
    video_glob: str | None = None,
    min_frames: int = 5,
    chunk_frames: int = 900,
) -> list[dict[str, Any]]:
    root = input_path.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")

    if root.is_file():
        if root.suffix.lower() not in VIDEO_EXTS:
            raise ValueError(f"Unsupported video extension: {root}")
        meta_p = root.parent / "metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else None
        frames, w, h, fps = _probe_video(root, meta=meta)
        intr, intr_src = _resolve_pinhole_intrinsics(
            root.parent, meta, w, h, cli_intrinsics=cli_intrinsics, default_fov_deg=default_fov_deg
        )
        tac_p = root.parent / "tactile_rgb.npz"
        return [{
            "episode_id": _sanitize_id(root.stem),
            "layout": "single_video",
            "episode_dir": str(root.parent),
            "video_path": str(root),
            "tactile_npz": str(tac_p) if tac_p.is_file() else None,
            "camera_model": "pinhole",
            "intrinsics": intr,
            "intrinsics_source": intr_src,
            "image_hw": [h, w],
            "source_hw": [h, w],
            "frames": frames,
            "fps": float((meta or {}).get("video", {}).get("fps") or fps),
            "task": str((meta or {}).get("action") or (meta or {}).get("task") or (meta or {}).get("task_id") or ""),
        }]

    records: list[dict[str, Any]] = []
    claimed_dirs: set[Path] = set()

    # 0. Quest/PICO raw takes (`raw/rgb.h264`, optionally indexed by `catalog.json`)
    raw_h264_takes: list[tuple[Path, Path, str, str]] = []
    catalog_p = root / "catalog.json"
    if catalog_p.is_file():
        cat = json.loads(catalog_p.read_text(encoding="utf-8"))
        for tid, info in sorted((cat.get("takes") or {}).items()):
            folder = info.get("folder")
            rgb_rel = info.get("rgb") or "raw/rgb.h264"
            if not folder:
                continue
            take_dir = (root / folder).resolve()
            vid_p = (take_dir / rgb_rel).resolve()
            if vid_p.is_file():
                raw_h264_takes.append((take_dir, vid_p, str(tid), str(info.get("task") or Path(folder).parts[0])))
    if not raw_h264_takes:
        for vid_p in sorted(root.rglob("raw/rgb.h264")):
            take_dir = vid_p.parent.parent
            raw_h264_takes.append((take_dir, vid_p, take_dir.name, take_dir.parent.name if take_dir != root else ""))

    for take_dir, vid_p, take_id, task_tag in raw_h264_takes:
        if any(take_dir == cd or cd in take_dir.parents for cd in claimed_dirs):
            continue
        if video_glob and not vid_p.match(video_glob) and not take_dir.match(video_glob):
            continue
        meta = _read_take_metadata(take_dir, vid_p)
        try:
            tot_frames, w, h, fps = _probe_video(vid_p, meta=meta)
        except Exception:
            continue
        intr, intr_src = _resolve_pinhole_intrinsics(
            vid_p.parent, meta, w, h, cli_intrinsics=cli_intrinsics, default_fov_deg=default_fov_deg
        )
        intervals = _read_intervals_csv(take_dir / "intervals.csv", tot_frames)
        chunks: list[tuple[int, int]] = []
        for s0, e0 in intervals:
            chunks.extend(_split_interval_chunks(s0, e0, chunk_frames=chunk_frames, min_frames=min_frames))
        if not chunks and tot_frames == 0:
            chunks = [(0, 0)]
        for ci, (s_f, e_f) in enumerate(chunks):
            ep_id = _sanitize_id(take_id if len(chunks) == 1 else f"{take_id}__seg{ci:03d}")
            rec: dict[str, Any] = {
                "episode_id": ep_id,
                "layout": "quest_pico_h264_take",
                "episode_dir": str(take_dir),
                "take_id": take_id,
                "video_path": str(vid_p),
                "tactile_npz": None,
                "camera_model": "pinhole",
                "intrinsics": intr,
                "intrinsics_source": intr_src,
                "image_hw": [h, w],
                "source_hw": [h, w],
                "frames": (e_f - s_f) if e_f > s_f else tot_frames,
                "fps": float(fps),
                "task": str((meta or {}).get("task_id") or task_tag),
            }
            if e_f > s_f:
                rec["start_frame"] = s_f
                rec["end_frame_exclusive"] = e_f
            records.append(rec)
        claimed_dirs.add(take_dir)

    # 1. LeRobot KB4 fisheye episodes
    for info_p in sorted(root.rglob("meta/info.json")):
        ep_dir = info_p.parent.parent
        static_p = ep_dir / "meta/worldpose_static.json"
        vid_p = ep_dir / "videos/observation.images.cam0/chunk-000/file-000.mp4"
        if not vid_p.is_file():
            vid_p = ep_dir / "videos/observation.images.main/chunk-000/file-000.mp4"
        if not vid_p.is_file():
            continue
        if video_glob and not vid_p.match(video_glob) and not ep_dir.match(video_glob):
            continue
        info = json.loads(info_p.read_text(encoding="utf-8"))
        frames = int(info.get("total_frames", 0))
        fps = float(info.get("fps", 30.0))
        rel = str(ep_dir.relative_to(root)) if ep_dir != root else ep_dir.name
        if static_p.is_file():
            st = json.loads(static_p.read_text(encoding="utf-8"))
            if "K_cam0" in st and "D_cam0" in st:
                cx = cy = 0.5 * float(undistort_size)
                records.append({
                    "episode_id": _sanitize_id(rel),
                    "layout": "lerobot_kb4",
                    "episode_dir": str(ep_dir),
                    "video_path": str(vid_p),
                    "tactile_npz": None,
                    "camera_model": "kb4_fisheye",
                    "kb4_static_json": str(static_p),
                    "undistort_size": int(undistort_size),
                    "undistort_focal": float(undistort_focal),
                    "intrinsics": [float(undistort_focal), float(undistort_focal), cx, cy],
                    "intrinsics_source": "lerobot_kb4_to_pinhole",
                    "image_hw": [int(undistort_size), int(undistort_size)],
                    "frames": frames,
                    "fps": fps,
                    "task": "",
                })
                claimed_dirs.add(ep_dir)
                continue

        v_frames, w, h, v_fps = _probe_video(vid_p)
        intr, intr_src = _resolve_pinhole_intrinsics(
            ep_dir, info, w, h, cli_intrinsics=cli_intrinsics, default_fov_deg=default_fov_deg
        )
        records.append({
            "episode_id": _sanitize_id(rel),
            "layout": "lerobot_pinhole",
            "episode_dir": str(ep_dir),
            "video_path": str(vid_p),
            "tactile_npz": None,
            "camera_model": "pinhole",
            "intrinsics": intr,
            "intrinsics_source": intr_src,
            "image_hw": [h, w],
            "frames": frames or v_frames,
            "fps": fps or v_fps,
            "task": "",
        })
        claimed_dirs.add(ep_dir)

    # 2. TouchWAM / Quest-Tactile episode directories (`rgb.mp4`)
    for vid_p in sorted(root.rglob("rgb.mp4")):
        ep_dir = vid_p.parent
        if any(ep_dir == cd or cd in ep_dir.parents for cd in claimed_dirs):
            continue
        if video_glob and not vid_p.match(video_glob) and not ep_dir.match(video_glob):
            continue
        frames, w, h, fps = _probe_video(vid_p)
        if frames < min_frames:
            continue
        meta_p = ep_dir / "metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else None
        intr, intr_src = _resolve_pinhole_intrinsics(
            ep_dir, meta, w, h, cli_intrinsics=cli_intrinsics, default_fov_deg=default_fov_deg
        )
        tac_p = ep_dir / "tactile_rgb.npz"
        rel = str(ep_dir.relative_to(root)) if ep_dir != root else ep_dir.name
        records.append({
            "episode_id": _sanitize_id(rel),
            "layout": "touchwam_episode",
            "episode_dir": str(ep_dir),
            "video_path": str(vid_p),
            "tactile_npz": str(tac_p) if tac_p.is_file() else None,
            "camera_model": "pinhole",
            "intrinsics": intr,
            "intrinsics_source": intr_src,
            "image_hw": [h, w],
            "frames": int((meta or {}).get("video", {}).get("frames") or frames),
            "fps": float((meta or {}).get("video", {}).get("fps") or fps),
            "task": str((meta or {}).get("action") or (meta or {}).get("task") or ""),
        })
        claimed_dirs.add(ep_dir)

    # 3. Generic videos (skipping QA/overlay/cleaned intermediates)
    skip_tokens = ("overlay", "qa_", "compare_", "debug_", "preview_", "hardware_mask")
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        if any(p.parent == cd or cd in p.parents for cd in claimed_dirs):
            continue
        if any(tok in p.name.lower() for tok in skip_tokens):
            continue
        if video_glob and not p.match(video_glob):
            continue
        try:
            frames, w, h, fps = _probe_video(p)
        except Exception:
            continue
        if frames < min_frames:
            continue
        meta_p = p.parent / "metadata.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else None
        intr, intr_src = _resolve_pinhole_intrinsics(
            p.parent, meta, w, h, cli_intrinsics=cli_intrinsics, default_fov_deg=default_fov_deg
        )
        rel = str(p.with_suffix("").relative_to(root))
        tac_p = p.parent / "tactile_rgb.npz"
        records.append({
            "episode_id": _sanitize_id(rel),
            "layout": "generic_video",
            "episode_dir": str(p.parent),
            "video_path": str(p),
            "tactile_npz": str(tac_p) if tac_p.is_file() else None,
            "camera_model": "pinhole",
            "intrinsics": intr,
            "intrinsics_source": intr_src,
            "image_hw": [h, w],
            "frames": frames,
            "fps": fps,
            "task": str((meta or {}).get("action") or (meta or {}).get("task") or ""),
        })

    seen: dict[str, int] = {}
    for r in records:
        base = r["episode_id"]
        if base in seen:
            seen[base] += 1
            r["episode_id"] = f"{base}__dup{seen[base]}"
        else:
            seen[base] = 0
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=None, help="Video file, episode folder, or dataset root")
    ap.add_argument("--windows-jsonl", type=Path, default=None, help="Pre-segmented windows.jsonl over Quest/PICO takes")
    ap.add_argument("--dataset-root", type=Path, default=None, help="Dataset root referenced by --windows-jsonl")
    ap.add_argument("--out-manifest", type=Path, required=True)
    ap.add_argument("--intrinsics", default=None)
    ap.add_argument("--default-fov-deg", type=float, default=65.0)
    ap.add_argument("--undistort-size", type=int, default=1024)
    ap.add_argument("--undistort-focal", type=float, default=560.0)
    ap.add_argument("--video-glob", default=None)
    ap.add_argument("--min-frames", type=int, default=5)
    ap.add_argument("--chunk-frames", type=int, default=900, help="Max frames per chunk when slicing long raw .h264 takes (0=no split)")
    args = ap.parse_args()

    cli_intr = [float(x) for x in args.intrinsics.split(",")] if args.intrinsics else None
    if cli_intr is not None and len(cli_intr) != 4:
        raise ValueError("--intrinsics must be 4 comma-separated floats: fx,fy,cx,cy")

    if args.windows_jsonl is not None:
        d_root = args.dataset_root or args.input
        if d_root is None:
            raise ValueError("--dataset-root (or --input) is required with --windows-jsonl")
        eps = discover_from_windows_jsonl(
            args.windows_jsonl,
            d_root,
            cli_intrinsics=cli_intr,
            default_fov_deg=float(args.default_fov_deg),
            video_glob=args.video_glob,
            min_frames=int(args.min_frames),
        )
    else:
        if args.input is None:
            raise ValueError("--input is required when --windows-jsonl is not provided")
        eps = discover_episodes(
            args.input,
            cli_intrinsics=cli_intr,
            default_fov_deg=float(args.default_fov_deg),
            undistort_size=int(args.undistort_size),
            undistort_focal=float(args.undistort_focal),
            video_glob=args.video_glob,
            min_frames=int(args.min_frames),
            chunk_frames=int(args.chunk_frames),
        )
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(eps, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tot_f = sum(int(e.get("frames", 0)) for e in eps)
    print(f"[discover] {len(eps)} episodes ({tot_f:,} frames) -> {args.out_manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
