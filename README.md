# EgoHand-RouteA: Detector-Free Bimanual 3D MANO Hand Reconstruction

> **Turnkey single-command pipeline** for monocular egocentric camera-frame 3D bimanual MANO hand reconstruction — engineered for **gloved & instrumented hands** (tactile gloves, wrist data boxes, cables) with **optional Stage 0 video hardware removal (`SAM3` + `MiniMax-Remover`)**.

---

## Architecture / 流程架构

```text
Input Video(s)  (Single MP4/MKV | TouchWAM/Quest dir | LeRobot KB4 fisheye dir)
      │
      ├─► [Optional Stage 0: --clean-hardware]  (For close-up bulky wrist boxes / cables)
      │       SAM3 Hand-ROI Shielded Hardware Mask  ──►  MiniMax-Remover (Wan2.1-1.3B, 12-step)
      │       (Bit-exact feathered compositing: unmasked hand & desk pixels stay 100% untouched)
      │
      ├─► [Stage 1: Detector-Free 4D Lifting]
      │       ViDiHand2 (arXiv:2611.30597, autoregressive clip mode, in-memory KB4 undistortion)
      │       + Optional `--vd2-ft-ckpt <dir>` drop-in glove domain-adaptation checkpoint (`Blend_W25`)
      │
      ├─► [Stage 2: Route A GPU MANO Polish]
      │       SO(3) Spike Pre-Repair + Whole-Sequence Shared-Beta Differentiable MANO IK
      │       + Zero-Phase so(3) Polish + Bimanual Collision Guard + Optional QA Strip/Video
      │
      └─► [Stage 3: Dataset Health Summary]
              mano_routeA.npz + routeA_summary.json + dataset_summary.json + dataset_health.csv
```

### Why Route A (`ViDiHand2-Polished`)?

Evaluated across the **entire 625-episode `TachinGlove_Pro-E` benchmark** (**266,994 frames / 2.47 hours @ 30fps**, **530,843 hardware EMF hand-frames** & **518,524 stereo camera-frame hand-frames**, 0 failed episodes):

| Metric (Full 625 Episodes) | Raw `ViDiHand2` | **Route A (`ViDiHand2-Polished`)** | Improvement |
|---|---:|---:|---|
| **Hardware EMF PA-MPJPE** (mm) ↓ | 12.80 | **12.80** (`p50=12.57`, **99.5% < 20 mm**) | Exact accuracy parity |
| **Stereo Cam3D MPJPE** (mm) ↓ | 30.87 | **30.85** (`p50=27.70`, **84.0% < 40 mm**) | -0.02 mm |
| **MCP-Centered Rel3D** (mm) ↓ | 18.80 | **18.80** (`p50=18.31`) | Pure finger articulation |
| **Palm-MCP Depth MAE** (mm) ↓ | 16.82 | **16.79** | -0.03 mm |
| **Local Pose Spikes `>25°`** (530k hf) ↓ | **2,246** | **22** (Right hand: **0**) | **-99.02% (102× fewer)** |
| **Severe Axial Flips `>40°`** ↓ | **647** | **9** (Right hand: **0**) | **-98.61% (72× fewer)** |
| **Per-Episode `poseMax` Mean / P95 / Max** ↓ | 29.0° / 73.5° / **179.6°** | **9.9° / 19.0° / 56.5°** | Eliminates 180° flips |
| **Global Palm Flips `>40°`** ↓ | 0 | **0** | Zero flips in 267k frames |
| **H100 Throughput** | 4.79 s/ep | **13.62 s/ep** (2.37 GPU·h / 2.47 h video) | **Faster than real-time** |

### Optional Glove Domain-Adaptation Checkpoint (`--vd2-ft-ckpt`)

Pass `--vd2-ft-ckpt <dir>` (containing `projector.safetensors` + `tower_lora.safetensors`) to load a drop-in glove-adapted `ViDiHand2` checkpoint (e.g., `Blend_W25`, zero extra inference latency, ~89 FPS on H100). On **9,579 real-world Quest/PICO tactile-glove episodes (2,139,542 frames, 0 errors)** across 3 splits:

| Metric (Full 9,579 Episodes / 2.14M Frames) | Pretrained `ViDiHand2` + Route A | **`Blend_W25` (`--vd2-ft-ckpt`) + Route A** | Improvement |
|---|---:|---:|---|
| **Wrist-Z Smoothness `mean_wrist_z_acc_mm`** ↓ | `0.121 / 0.144 / 0.209` | **`0.056 / 0.068 / 0.100`** | **-52.2% to -53.7%** |
| **21-Joint Smoothness `mean_acc_full_mm`** ↓ | `0.785 / 0.726 / 1.270` | **`0.620 / 0.577 / 1.038`** | **-18.3% to -21.0%** |
| **Local Pose Spikes `>25°`** ↓ | `1,754` | **`3`** | **-99.83%** |
| **Global Palm Flips `>40°`** ↓ | `10` | **`0`** | **-100.0%** |
| **Flagged Anomalous Episodes** ↓ | `234` | **`1`** | **-99.57%** |
| **Mean Valid Hand Ratio (`L / R`)** ↑ | `99.27–99.82%` / `98.79–99.65%` | **`99.97–99.99%` / `99.88–99.98%`** | Near-100% coverage |

### When to Enable `--clean-hardware` (Stage 0 `SAM3` + `MiniMax-Remover`)?

We benchmarked `Raw → Route A` vs `SAM3 + MiniMax-Remover → Route A` on **3 close-up wrist-box/cable episodes** (`ep01_plug`, `ep02_laptop`, `ep04_oven`; **1,842 EMF / 1,801 Stereo hand-frames**) AND on `c0027` (683f):

| Metric (3 Close-Up Dual-GT Episodes) | **Raw → Route A (Default)** | **`--clean-hardware` → Route A** | Takeaway |
|---|---:|---:|---|
| **Hardware EMF PA / S-PA (mm)** ↓ | 13.10 / 12.29 | **13.06 / 12.15** | Pure finger articulation slightly better |
| **Stereo PA-MPJPE (mm)** ↓ | 12.97 | **12.91** | Slightly cleaner hand shape (`ep01_plug L: 31.6→27.4 mm`) |
| **Stereo Cam3D MPJPE (mm)** ↓ | **30.77** | 36.80 | Inpainting wrist boxes with glove fabric visually widens wrist → monocular Z shifts `-9.4 mm` closer |
| **Wrist Z Bias / Palm Z MAE (mm)** ↓ | **-24.9 / 15.8** | -34.4 / 23.2 | Depth bias increases on close-up padded gloves |
| **Visible 2D Reproj (px @1024)** ↓ | **21.76** | 21.98 | Essentially tied (`ep04_oven L: 20.4→17.7 px`) |
| **H100 Runtime / 300f Clip** | **~14 s** | ~368 s (`~26×` slower) | Stage 0 SAM3 (~200s) + MiniMax-Remover (~150s) |

- **Live Close-Up Quest & PICO A/B (`/public/quest_tactile_airplane/`: Quest `B1` `1280×1280` 320f + PICO `B2` `1024×1024` 320f — bulky glowing-green boxes on hand backs & thick cables)**:
  - **Raw → Route A** achieves **`100.0%` valid frames** on all 4 hands, **`0` pose spikes `>25°`**, **`0` palm flips `>40°`**, `poseMax = 6.01°–10.80°`, `accFull = 0.44–1.55 mm/f²` in **`12–17 s/clip`**.
  - **`--clean-hardware` → Route A** visually removes boxes/cables cleanly (`SAM3` masks `6.08%` on Quest B1 & `2.30%` on PICO B2, `~355 s/clip`, `~26×` slower) and leaves pure finger shape almost identical (`PA diff = 1.87–4.27 mm`). However, whenever the tilted box protrudes on the hand's **2D silhouette boundary**, painting the box volume with glove fabric visually inflates apparent hand width, shifting monocular 3D depth **`-5.6 to -16.5 mm` closer** (and causing visible mesh bulge on tilted edges).
- **Recommended default (`--clean-hardware` OFF)**: Best silhouette & metric 3D accuracy (`Cam3D`), zero inpainting Z-closer drift, and **`~26×` faster** (`~14 s/ep` — 8 H100s process 2.4M frames in ~3.5 hours vs ~4 days with Stage 0).
- **When to enable `--clean-hardware` ON**:
  1. When you specifically want **clean cable/box-free RGB videos** (`cleaned_videos/*.mp4`) for downstream video/policy training.
  2. **Selectively** on rare heavy-occlusion episodes flagged in `dataset_health.csv` (`pose_spikes_gt25 > 0` or `valid_ratio < 0.90`). Built-in **SAM3 Hand-ROI proximity shield** (`--hand-margin-px 90`) protects background desk objects from accidental erasure.

---

## 1. One-Command Setup on a Fresh Linux GPU Machine / 全新环境一键安装

Requires **Linux + NVIDIA GPU (≥16 GB VRAM, ≥24 GB recommended for `--clean-hardware`)** and `git` + `conda` (or Python 3.10+ `venv`).  
**Zero `flash-attn`, zero `nvdiffrast`, zero `chumpy`, zero CUDA C++ compilation!**

### Step A: Download Official `MANO_RIGHT.pkl` (1-Time License Requirement)
Due to the Max Planck Institute license, `MANO_RIGHT.pkl` cannot be bundled in GitHub:
1. Register/log in at [https://mano.is.tue.mpg.de/](https://mano.is.tue.mpg.de/) and download `mano_v1_2.zip`.
2. Extract `models/MANO_RIGHT.pkl` to any local path (e.g. `~/MANO_RIGHT.pkl`).  
   *(Our `setup.sh` automatically strips legacy `chumpy` objects into pure NumPy — no `chumpy` install required!)*

### Step B: Run `setup.sh`

```bash
git clone https://github.com/TLNA114514/VD2_data.git ego_hand_routeA
cd ego_hand_routeA

# ── Option 1: Route A Core Only (~5.7 GB ViDiHand2 weights) ──
# China servers / clusters (uses hf-mirror.com + TUNA/SJTU mirrors):
bash setup.sh --mirror --mano-pkl ~/MANO_RIGHT.pkl

# International servers:
bash setup.sh --mano-pkl ~/MANO_RIGHT.pkl

# ── Option 2: Full Stack with Stage 0 MiniMax-Remover + SAM3 (+~6.0 GB) ──
# (Note: if SAM3 on HuggingFace requires auth, export HF_TOKEN=hf_xxx first)
bash setup.sh --mirror --with-remover --mano-pkl ~/MANO_RIGHT.pkl
```

> **CUDA version**: defaults to `--cuda cu128` (`torch 2.7.0`, H100/H200/RTX 40/50). For older CUDA 12.4 drivers, pass `--cuda cu124`.

### Verify Installation (5 seconds)
```bash
source config/env.sh
"$PYTHON_BIN" scripts/verify_install.py --with-remover
"$PYTHON_BIN" tests/test_pipeline.py
```

---

## 2. Quick Start / 一键运行

### Single Video or Folder of Videos (Single GPU)
```bash
# Fast Pure Route A (~14s / 300-frame clip on H100)
bash run.sh \
  --input /path/to/video_or_dataset_dir \
  --output ./outputs/run1 \
  --qa-every 1

# With optional glove-adapted ViDiHand2 checkpoint (drop-in, same speed)
bash run.sh \
  --input /path/to/video_or_dataset_dir \
  --output ./outputs/run1_w25 \
  --vd2-ft-ckpt /path/to/Blend_W25 \
  --qa-every 1

# Close-Up Rig with Bulky Wrist Boxes / Cables (enables Stage 0 SAM3 + MiniMax-Remover)
bash run.sh \
  --input /path/to/video_or_dataset_dir \
  --output ./outputs/run1_clean \
  --clean-hardware \
  --qa-every 1 \
  --render-qa-video
```

### Multi-GPU Slurm Cluster (Auto-Sharded, Resume-Safe)
```bash
bash slurm/submit_array.sh \
  --input /shared/data/my_dataset \
  --output /shared/outputs/my_run \
  --partition gpu \
  --gpus 8 \
  --qa-every 20 \
  --clean-hardware
```

### Quest/PICO Raw `.h264` Takes & Collaborator `windows.jsonl` (Multi-GPU Slurm)
```bash
# Option A: Directly consume pre-segmented collaborator windows.jsonl (frame-exact ffmpeg slicing, zero temp MP4s)
bash slurm/submit_array.sh \
  --windows-jsonl /public/quest_tactile_airplane/outputs/airplane/member1_full_20261229/windows.jsonl \
  --dataset-root /public/quest_tactile_airplane/ego_pretrain_20261226_v1 \
  --output /public/quest_tactile_airplane/outputs/jiangruiluo/member1_routeA \
  --partition gpu \
  --gpus 8 \
  --qa-every 50

# Option B: Auto-discover all raw/rgb.h264 takes via catalog.json (auto-chunked into 900-frame segments)
bash slurm/submit_array.sh \
  --input /public/quest_tactile_airplane/ego_pretrain_20261226_v1 \
  --output /public/quest_tactile_airplane/outputs/jiangruiluo/full_routeA \
  --chunk-frames 900 \
  --partition gpu \
  --gpus 8 \
  --qa-every 50
```

### Supported Input Formats (Auto-Detected)
1. **Pre-segmented `windows.jsonl` over Quest/PICO raw `.h264` takes** (`--windows-jsonl` + `--dataset-root`) — reads exact 5-element Quest Camera2 intrinsics or `pico_enterprise` `1024×1024` pinhole presets, decodes exact `[start_frame, end_frame_exclusive)` frames via `ffmpeg -vsync 0`
2. **Quest/PICO long-take directories (`catalog.json` / `raw/rgb.h264` + `raw/metadata.json` + `intervals.csv`)** — auto-chunked into `--chunk-frames` segments (default `900`)
3. **Single video file** (`.mp4`, `.mkv`, `.mov`, `.avi`, `.h264`)
4. **TouchWAM / Quest-Tactile episode folders** (`rgb.mp4` + optional `metadata.json` + optional `tactile_rgb.npz`)
5. **LeRobot KB4 fisheye episodes** (`meta/info.json` + `meta/worldpose_static.json` → exact in-memory `1024×1024, f=560` pinhole undistortion)
6. **Arbitrary nested video folders** (use `--intrinsics fx,fy,cx,cy` or `--default-fov-deg 65` when calibration JSON is absent)

---

## 3. Output Format & `mano_routeA.npz` Schema / 输出说明

```text
<OUTPUT_DIR>/
├── manifest.json                     # Discovered episodes + resolved camera intrinsics
├── dataset_summary.json              # Global runtime, smoothness & anomaly summary
├── dataset_health.csv                # Per-episode self-QA health table
├── cleaned_videos/<episode_id>.mp4   # [Only with --clean-hardware] MiniMax-Remover cleaned video
├── errors/                           # Isolated per-episode error logs (never aborts batch)
└── episodes/<episode_id>/
    ├── mano_routeA.npz               # Complete 3D joints, 2D projections, meshes & MANO params
    ├── routeA_summary.json           # Episode metadata & reference-free QA metrics
    ├── hardware_clean_qa.jpg         # [Only with --clean-hardware] Raw | SAM3 Mask | Cleaned
    ├── qa_strip.jpg                  # [With --qa-every N] 6-frame Raw | 3D Mesh | 21-Joint Skeleton
    └── qa_overlay.mp4                # [With --render-qa-video] Side-by-side Raw | 3D Mesh MP4
```

**Coordinate & Joint Conventions**:
- **Hand axis (`axis=1`)**: `0 = left`, `1 = right`.
- **Camera frame**: OpenCV pinhole (`+X` right, `+Y` down, `+Z` forward), units in **meters**.
- **21 Joints (OpenPose-21)**: `0` Wrist, `1–4` Thumb (`CMC..Tip`), `5–8` Index, `9–12` Middle, `13–16` Ring, `17–20` Pinky.

| Key in `mano_routeA.npz` | Shape | Dtype | Description |
|---|---|---|---|
| `vd2_ckpt` | `()` | `str` | ViDiHand2 checkpoint tag (`"pretrained"` or `--vd2-ft-ckpt` folder name, e.g. `"Blend_W25"`) |
| `joints_cam` | `(T, 2, 21, 3)` | `float32` | Physical camera-frame 3D joints (meters) |
| `joints_2d` | `(T, 2, 21, 2)` | `float32` | 2D pixel projections `(u, v)` under `intrinsics` |
| `wrist_pos_cam` | `(T, 2, 3)` | `float32` | Physical camera-frame wrist 3D positions (meters) |
| `verts_cam` *(omit with `--no-verts`)* | `(T, 2, 778, 3)` | `float32` | Physical camera-frame 3D MANO surface mesh vertices (meters) |
| `faces` | `(2, 1538, 3)` | `int32` | Outward-oriented triangle indices for Left & Right meshes |
| `betas` | `(2, 10)` | `float32` | Sequence-shared MANO shape parameters |
| `global_orient_aa_right_equiv` / `..._rotmat_right_equiv` | `(T, 2, 3)` / `(T, 2, 3, 3)` | `float32` | Smooth global wrist rotation (radians / SO(3), mirrored-right canonical space) |
| `hand_pose_aa_right_equiv` / `..._rotmat_right_equiv` | `(T, 2, 45)` / `(T, 2, 15, 3, 3)` | `float32` | Spike-repaired 15-joint finger pose (radians / SO(3), mirrored-right canonical space) |
| `trans_right_equiv` | `(T, 2, 3)` | `float32` | Wrist root translation in mirrored-right canonical space |
| `pred_valid` | `(T, 2)` | `bool` | Per-frame hand reconstruction validity mask |
| `bbox_xyxy` | `(T, 2, 4)` | `float32` | Tight 2D bounding boxes `[x1, y1, x2, y2]` |
| `intrinsics` / `image_hw` / `fps` | `(4,)` / `(2,)` / `()` | `float32`/`int32` | `[fx, fy, cx, cy]`, `[H, W]`, FPS |
| `source_frame`, `epoch_ns`, `pts_us` *(optional)* | `(T,)` | `int64` | Hardware timestamps preserved from paired `tactile_rgb.npz` |

```python
import numpy as np

d = np.load("outputs/run1/episodes/<episode_id>/mano_routeA.npz", allow_pickle=False)
joints_3d = d["joints_cam"]          # (T, 2, 21, 3) meters, 0=left 1=right
verts_3d  = d["verts_cam"]           # (T, 2, 778, 3) meters
pose_aa   = d["hand_pose_aa_right_equiv"]      # (T, 2, 45) radians
orient_aa = d["global_orient_aa_right_equiv"]  # (T, 2, 3) radians
valid     = d["pred_valid"]          # (T, 2) bool
```

---

## 4. Reusing Pre-Installed Cluster Environments (Zero Redownload)

If your HPC cluster already has Conda environments and cached weights, copy `config/env.example.sh` to `config/env.sh`, fill in the existing paths, and run `bash run.sh` or `bash slurm/submit_array.sh` directly without running `setup.sh`.

---

## Acknowledgments

Built upon [ViDiHand2](https://github.com/NTUYWANG103/ViDiHand), [MANO / smplx](https://mano.is.tue.mpg.de/), [MiniMax-Remover](https://github.com/zibojia/MiniMax-Remover), and [SAM3](https://github.com/facebookresearch/sam3).
