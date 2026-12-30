#!/usr/bin/env python3
"""Self-contained unit test suite for ego_hand_routeA (runs on CPU in <2s with zero weights)."""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ego_hand_routeA.geometry import (
    apply_bimanual_collision_guard,
    compute_palm_incidence_np,
    geodesic_deg_np,
    project_joints_2d,
    reflect_mirrored_left_geometry,
    repair_rotmat_spikes_so3,
    rotmat_to_axis_angle_np,
    smooth_rotmat_sequence_so3,
)
from ego_hand_routeA.discover import (
    _extract_intrinsics_from_dict,
    _resolve_pinhole_intrinsics,
    assign_shard,
    discover_episodes,
    discover_from_windows_jsonl,
)
from ego_hand_routeA.stage0_clean_hardware import build_windows, composite_masked_region, filter_components_near_hand_mask
from ego_hand_routeA.stage2_routeA_polish import compute_self_qa_metrics
from ego_hand_routeA.visualizer import (
    decode_episode_frames,
    draw_bimanual_skeleton,
    find_ffmpeg,
    iter_stream_video_windows,
    render_mesh_overlay_cv2,
    write_video_ffmpeg,
)
from clean_mano_pkl import clean_mano_pkl


def test_so3_spike_repair_and_smooth() -> None:
    T = 20
    R = np.stack([cv2.Rodrigues(np.array([0.0, 0.0, 0.05 * t]))[0] for t in range(T)], axis=0).astype(np.float32)
    R_corrupt = R.copy()
    R_corrupt[7] = cv2.Rodrigues(np.array([1.8, 0.0, 0.0]))[0]  # >100 deg 1-frame spike
    R_corrupt[13] = cv2.Rodrigues(np.array([0.0, 1.4, 0.0]))[0]  # 2-frame spike
    R_corrupt[14] = cv2.Rodrigues(np.array([0.0, 1.4, 0.0]))[0]
    repaired, n_rep = repair_rotmat_spikes_so3(R_corrupt, jump_deg=20.0)
    assert n_rep == 3, f"Expected 3 repaired spikes, got {n_rep}"
    assert geodesic_deg_np(repaired[7], R[7]) < 1.0
    assert geodesic_deg_np(repaired[13], R[13]) < 1.5
    sm = smooth_rotmat_sequence_so3(repaired, window=5)
    assert max(geodesic_deg_np(sm[t], R[t]) for t in range(T)) < 1.5


def test_rodrigues_and_reflection_and_collision() -> None:
    rng = np.random.default_rng(123)
    aa = rng.normal(size=(8, 2, 15, 3)) * 0.4
    R = np.empty((8, 2, 15, 3, 3), dtype=np.float32)
    for idx in np.ndindex(8, 2, 15):
        R[idx] = cv2.Rodrigues(aa[idx])[0]
    aa_rec = rotmat_to_axis_angle_np(R)
    for idx in np.ndindex(8, 2, 15):
        assert np.allclose(cv2.Rodrigues(aa_rec[idx].astype(np.float64))[0], R[idx], atol=1e-5)

    # Left reflection flips x and reverses triangle winding
    v = np.array([[[0.1, 0.2, 0.5], [0.2, 0.2, 0.5], [0.1, 0.3, 0.5]]], dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    j = np.array([[[0.1, 0.2, 0.5]]], dtype=np.float32)
    ref = reflect_mirrored_left_geometry(v, f, j)
    assert np.allclose(ref["verts_cam"][..., 0], -v[..., 0])
    assert ref["faces"][0].tolist() == [0, 2, 1]

    # Collision guard separates overlapping hands cleanly
    vc = np.zeros((10, 2, 778, 3), dtype=np.float32)
    vc[:, 0, :, 0] = -0.001; vc[:, 0, :, 2] = 0.45
    vc[:, 1, :, 0] = 0.001;  vc[:, 1, :, 2] = 0.45
    jc = np.zeros((10, 2, 21, 3), dtype=np.float32)
    jc[:, :, :, 2] = 0.45
    v_sep, _, st = apply_bimanual_collision_guard(vc, jc, min_clearance_m=0.008)
    assert st["collision_frames"] == 10 and (v_sep[:, 1, 0, 0] - v_sep[:, 0, 0, 0]).mean() > 0.007


def test_stage0_mask_filter_and_composite() -> None:
    # Two hardware blobs: one near hand (kept), one far on desk (rejected)
    hand = np.zeros((256, 256), dtype=bool)
    hand[180:230, 80:130] = True
    hw = np.zeros((256, 256), dtype=bool)
    hw[200:220, 125:145] = True  # touching hand -> KEEP
    hw[10:30, 10:30] = True      # distant desk cable -> REJECT
    kept = filter_components_near_hand_mask(hw, hand, margin_px=40)
    assert kept[210, 135] and not kept[20, 20]

    # Composite keeps unmasked pixels bit-exact
    orig = np.full((64, 64, 3), 100, dtype=np.uint8)
    inp = np.full((64, 64, 3), 220, dtype=np.uint8)
    m = np.zeros((64, 64), dtype=bool)
    m[28:36, 28:36] = True
    comp = composite_masked_region(orig, inp, m, feather_px=5)
    assert (comp[0, 0] == 100).all() and (comp[32, 32] == 220).all()
    assert build_windows(100, window_size=81, overlap=9) == [(0, 81), (72, 100)]


def test_visualizer_and_qa_and_mano_cleaner() -> None:
    bgr = np.zeros((256, 256, 3), dtype=np.uint8)
    intr = np.array([300.0, 300.0, 128.0, 128.0], dtype=np.float32)
    v = np.array([[-0.03, -0.03, 0.4], [0.03, -0.03, 0.4], [0.0, 0.03, 0.4]], dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    ov = render_mesh_overlay_cv2(bgr, v, f, v + np.array([0.05, 0, 0], dtype=np.float32), f, intr)
    assert ov.sum() > 0

    J = np.zeros((2, 21, 3), dtype=np.float32)
    J[..., 2] = 0.5
    J[0, :, 0] = -0.05
    J[1, :, 0] = 0.05
    sk = draw_bimanual_skeleton(bgr, J, intr, np.array([True, True]))
    assert sk.sum() > 0
    uv = project_joints_2d(J, intr)
    assert uv.shape == (2, 21, 2)
    inc = compute_palm_incidence_np(J)
    assert inc.shape == (2,)

    qa = compute_self_qa_metrics(
        np.repeat(J[None], 10, axis=0),
        np.broadcast_to(np.eye(3, dtype=np.float32), (10, 2, 15, 3, 3)).copy(),
        np.broadcast_to(np.eye(3, dtype=np.float32), (10, 2, 3, 3)).copy(),
        np.ones((10, 2), dtype=bool),
    )
    assert qa["left"]["valid_ratio"] == 1.0 and qa["right"]["flips_gt40"] == 0

    # Test clean_mano_pkl on synthetic pickle
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "raw.pkl"
        dst = Path(td) / "clean.pkl"
        dummy = {k: np.zeros((2, 3)) for k in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights", "f", "kintree_table")}
        with src.open("wb") as fp:
            pickle.dump(dummy, fp)
        clean_mano_pkl(src, dst)
        assert dst.is_file()


def test_quest_pico_discovery_and_window_decode() -> None:
    # 1. Quest Camera2 5-element intrinsics [fx, fy, cx, cy, skew]
    quest_meta = {
        "source": "quest_camera2",
        "camera": {
            "width": 1280, "height": 1280, "fps": 30,
            "intrinsics": [867.3473, 867.3473, 642.98663, 648.18933, 0],
            "distortion": [],
        },
        "alignment": {"frames": 1800, "mean_fps": 29.9},
        "task_id": "B1",
    }
    assert _extract_intrinsics_from_dict(quest_meta) == [867.3473, 867.3473, 642.98663, 648.18933]

    # 2. PICO Enterprise nested camera preset resolution
    pico_meta = {
        "source": "pico_enterprise",
        "camera": {"source": "pico_enterprise", "camera_id": "RGB_LEFT_PICO", "width": 1024, "height": 1024, "fps": 30},
        "alignment": {"frames": 1951, "mean_fps": 30.0},
        "task_id": "B2",
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        intr_p, src_p = _resolve_pinhole_intrinsics(root, pico_meta, 1024, 1024, cli_intrinsics=None, default_fov_deg=65.0)
        assert intr_p == [1008.743, 1008.743, 512.0, 512.0] and src_p.startswith("preset:")

        # 3. Raw .h264 catalog chunking + windows.jsonl (both source_rgb & task/take_id styles)
        t1 = root / "B1" / "B1_take1"
        t2 = root / "B2" / "B2_take1"
        (t1 / "raw").mkdir(parents=True)
        (t2 / "raw").mkdir(parents=True)
        (t1 / "raw" / "rgb.h264").write_bytes(b"\x00\x00\x00\x01")
        (t2 / "raw" / "rgb.h264").write_bytes(b"\x00\x00\x00\x01")
        (t1 / "raw" / "metadata.json").write_text(json.dumps(quest_meta), encoding="utf-8")
        (t2 / "raw" / "metadata.json").write_text(json.dumps(pico_meta), encoding="utf-8")
        (t1 / "intervals.csv").write_text("take_id,task,start,end,frames\nB1_take1,B1,0,1799,1800\n", encoding="utf-8")
        (root / "catalog.json").write_text(json.dumps({
            "takes": {
                "B1_take1": {"folder": "B1/B1_take1", "rgb": "raw/rgb.h264"},
                "B2_take1": {"folder": "B2/B2_take1", "rgb": "raw/rgb.h264"},
            }
        }), encoding="utf-8")

        chunked = discover_episodes(root, chunk_frames=900)
        assert len(chunked) == 5, f"Expected 2+3 chunks, got {len(chunked)}"
        assert chunked[0]["start_frame"] == 0 and chunked[0]["end_frame_exclusive"] == 900
        assert chunked[0]["intrinsics_source"] == "episode_metadata_json"
        assert chunked[2]["intrinsics_source"].startswith("preset:")

        w_jsonl = root / "windows.jsonl"
        w_jsonl.write_text(
            json.dumps({"window_id": "ep_q_wind", "episode_id": "ep_q", "task": "B1", "action": "wind", "take_id": "B1_take1", "start_frame": 10, "end_frame_exclusive": 60, "source_rgb": "B1/B1_take1/raw/rgb.h264"}) + "\n"
            + json.dumps({"window_id": "ep_q_unwind", "episode_id": "ep_q", "task": "B1", "action": "unwind", "take_id": "B1_take1", "start_frame": 60, "end_frame_exclusive": 120, "source_rgb": "B1/B1_take1/raw/rgb.h264"}) + "\n"
            + json.dumps({"episode_id": "ep_p", "task": "B2", "take_id": "B2_take1", "start_frame": 20, "end_frame_exclusive": 90}) + "\n",
            encoding="utf-8",
        )
        w_eps = discover_from_windows_jsonl(w_jsonl, root)
        assert len(w_eps) == 3
        ids = {e["episode_id"] for e in w_eps}
        assert ids == {"ep_q_wind", "ep_q_unwind", "ep_p"}, f"Unexpected ids: {ids}"
        sh0 = assign_shard(w_eps, 0, 2)
        sh1 = assign_shard(w_eps, 1, 2)
        assert len(sh0) + len(sh1) == 3
        # Both windows from B1_take1 must be kept on the same shard for single-pass streaming
        assert ({e["episode_id"] for _, e in sh0} == {"ep_q_wind", "ep_q_unwind"}) or ({e["episode_id"] for _, e in sh1} == {"ep_q_wind", "ep_q_unwind"})

        # 4. Exact window slicing + single-pass multi-window streaming via ffmpeg
        if find_ffmpeg() is not None:
            vid_p = root / "synth.mp4"
            frames = [np.full((64, 64, 3), i * 10, dtype=np.uint8) for i in range(20)]
            write_video_ffmpeg(frames, vid_p, fps=30.0)
            ep_slice = {"episode_id": "w1", "video_path": str(vid_p), "image_hw": [64, 64], "source_hw": [64, 64], "fps": 30.0, "start_frame": 5, "end_frame_exclusive": 13, "frames": 8}
            dec, _, _ = decode_episode_frames(ep_slice, color="bgr")
            assert len(dec) == 8, f"Expected 8 sliced frames, got {len(dec)}"
            assert abs(float(dec[0].mean()) - 50.0) < 5.0 and abs(float(dec[-1].mean()) - 120.0) < 5.0
            ep_slice2 = {"episode_id": "w2", "video_path": str(vid_p), "image_hw": [64, 64], "source_hw": [64, 64], "fps": 30.0, "start_frame": 10, "end_frame_exclusive": 18, "frames": 8}
            streamed = dict((e["episode_id"], arr) for e, arr in iter_stream_video_windows(vid_p, 64, 64, [ep_slice, ep_slice2], color="bgr"))
            assert streamed["w1"].shape == (8, 64, 64, 3) and streamed["w2"].shape == (8, 64, 64, 3)
            assert abs(float(streamed["w1"][0].mean()) - 50.0) < 5.0 and abs(float(streamed["w2"][-1].mean()) - 170.0) < 5.0


if __name__ == "__main__":
    test_so3_spike_repair_and_smooth()
    test_rodrigues_and_reflection_and_collision()
    test_stage0_mask_filter_and_composite()
    test_visualizer_and_qa_and_mano_cleaner()
    test_quest_pico_discovery_and_window_decode()
    print("ALL ego_hand_routeA UNIT TESTS PASSED!")
