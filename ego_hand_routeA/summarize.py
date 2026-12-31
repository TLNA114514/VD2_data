#!/usr/bin/env python3
"""Aggregate per-episode self-QA summaries across a batch run and flag anomalous episodes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def summarize_run(output_dir: Path) -> dict[str, Any]:
    out_root = output_dir.expanduser().resolve()
    manifest_p = out_root / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else []
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out_root / "episodes").glob("*/routeA_summary.json"))]
    errors = sorted((out_root / "errors").glob("*.json")) if (out_root / "errors").is_dir() else []

    rows, flagged = [], []
    tot_frames = 0
    tot_vd2_s = tot_pol_s = 0.0
    pmax_all, acc_all, wzacc_all = [], [], []
    spikes_tot = flips_tot = 0
    ckpt_counts: dict[str, int] = {}

    for s in summaries:
        ck = str(s.get("vd2_ckpt") or "pretrained")
        ckpt_counts[ck] = ckpt_counts.get(ck, 0) + 1
        qa = s["qa"]
        ql, qr = qa["left"], qa["right"]
        T = int(qa["frames"])
        tot_frames += T
        tot_vd2_s += float(s["timing_s"]["vd2_infer_s"])
        tot_pol_s += float(s["timing_s"]["routeA_polish_s"])

        pmax = max([x for x in (ql.get("pose_max_deg"), qr.get("pose_max_deg")) if x is not None], default=None)
        if pmax is not None:
            pmax_all.append(pmax)
        for sq in (ql, qr):
            if sq.get("acc_full_mm") is not None:
                acc_all.append(float(sq["acc_full_mm"]))
            if sq.get("wrist_z_acc_mm") is not None:
                wzacc_all.append(float(sq["wrist_z_acc_mm"]))
            spikes_tot += int(sq.get("pose_spikes_gt25", 0))
            flips_tot += int(sq.get("flips_gt40", 0))

        reasons = []
        if max(ql["valid_ratio"], qr["valid_ratio"]) < 0.50:
            reasons.append("low_valid_ratio")
        if pmax is not None and pmax > 25.0:
            reasons.append(f"pose_spike_{pmax}deg")
        if (int(ql.get("flips_gt40", 0)) + int(qr.get("flips_gt40", 0))) > 0:
            reasons.append("palm_flip")

        row = {
            "episode_id": s["episode_id"],
            "window_id": s.get("window_id", s["episode_id"]),
            "task": s.get("task", ""),
            "action": s.get("action", ""),
            "take_id": s.get("take_id", ""),
            "start_frame": s.get("start_frame"),
            "end_frame_exclusive": s.get("end_frame_exclusive"),
            "frames": T,
            "fps": s["fps"],
            "cleaned_hw": s.get("used_hardware_cleaner", False),
            "valid_L": ql["valid_ratio"],
            "valid_R": qr["valid_ratio"],
            "z_med_L_m": ql["z_median_m"],
            "z_med_R_m": qr["z_median_m"],
            "acc_L_mm": ql["acc_full_mm"],
            "acc_R_mm": qr["acc_full_mm"],
            "pmax_L_deg": ql["pose_max_deg"],
            "pmax_R_deg": qr["pose_max_deg"],
            "spikes_gt25": int(ql.get("pose_spikes_gt25", 0)) + int(qr.get("pose_spikes_gt25", 0)),
            "flips_gt40": int(ql.get("flips_gt40", 0)) + int(qr.get("flips_gt40", 0)),
            "vd2_s": s["timing_s"]["vd2_infer_s"],
            "polish_s": s["timing_s"]["routeA_polish_s"],
            "flags": ";".join(reasons),
            "output_npz": s["output_npz"],
        }
        rows.append(row)
        if reasons:
            flagged.append(row)

    if rows:
        with (out_root / "dataset_health.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    report = {
        "pipeline": "ego_hand_routeA_v1",
        "vd2_ckpt_counts": ckpt_counts,
        "manifest_episodes": len(manifest),
        "completed_episodes": len(summaries),
        "error_files": len(errors),
        "total_frames": tot_frames,
        "gpu_hours": {
            "stage1_vd2": round(tot_vd2_s / 3600.0, 3),
            "stage2_routeA": round(tot_pol_s / 3600.0, 3),
            "total": round((tot_vd2_s + tot_pol_s) / 3600.0, 3),
        },
        "health_summary": {
            "mean_acc_full_mm": round(float(np.mean(acc_all)), 3) if acc_all else None,
            "mean_wrist_z_acc_mm": round(float(np.mean(wzacc_all)), 3) if wzacc_all else None,
            "pose_max_ep_mean_deg": round(float(np.mean(pmax_all)), 2) if pmax_all else None,
            "pose_max_ep_p95_deg": round(float(np.percentile(pmax_all, 95)), 2) if pmax_all else None,
            "pose_max_global_deg": round(float(max(pmax_all)), 2) if pmax_all else None,
            "total_pose_spikes_gt25": spikes_tot,
            "total_flips_gt40": flips_tot,
            "flagged_episodes_count": len(flagged),
        },
        "flagged_episodes": flagged[:50],
    }
    (out_root / "dataset_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_label_format_readme(out_root, report)
    print(f"[summarize] {len(summaries)}/{len(manifest)} episodes complete ({tot_frames:,} frames, {len(errors)} errors, {len(flagged)} flagged)", flush=True)
    return report


def _write_label_format_readme(out_root: Path, report: dict[str, Any]) -> None:
    """Write a self-contained bilingual `LABEL_FORMAT_README.md` documenting all exported labels."""
    txt = f"""# 3D Bimanual Hand MANO Labels (`ego_hand_routeA`) — 标签格式说明

本目录包含由 [`ego_hand_routeA`](https://github.com/TLNA114514/VD2_data)（`ViDiHand2` 4D 无检测器重建 + Route A 全局共享 `betas` 可微 MANO IK + SO(3) 尖刺修复 + 双手防穿模）生成的**相机系双手 3D 手部姿态、关节点与 MANO 网格标签**。

- **已完成片段数**：`{report['completed_episodes']}` / `{report['manifest_episodes']}`（总计 `{report['total_frames']:,}` 帧，错误文件 `{report['error_files']}`，健康告警 `{report['health_summary']['flagged_episodes_count']}`）
- **ViDiHand2 权重分布**：`{json.dumps(report.get('vd2_ckpt_counts', {}), ensure_ascii=False)}`

---

## 1. 目录结构

```text
{out_root.name}/
├── LABEL_FORMAT_README.md          # 本说明文档
├── manifest.json                   # 输入清单（记录每个片段对应的原片路径、起止帧与相机内参）
├── dataset_summary.json            # 全量统计（总帧数、耗时、平滑度、尖刺/翻转汇总）
├── dataset_health.csv              # 逐片段自检指标表（可直接筛选 valid_L/R、pmax、flags）
├── errors/                         # 异常日志（为空表示 0 失败）
└── episodes/<window_id>/           # 与 windows.jsonl 中的 window_id 一一对应
    ├── mano_routeA.npz             # 核心标签文件（3D 关节点、2D 投影、MANO 参数与网格顶点）
    ├── routeA_summary.json         # 该片段元信息（task/action/take_id/起止帧/内参/QA 指标）
    └── qa_strip.jpg                # （抽检片段）6 帧 原图 | 3D Mesh | 21 关节点骨架 质检图
```

---

## 2. `mano_routeA.npz` 字段详解

### 坐标系与索引约定（务必注意）
- **手部维度（`axis=1`，长度为 2）**：`0 = 左手 (left)`，`1 = 右手 (right)`。
- **物理相机坐标系（`joints_cam`、`verts_cam`、`wrist_pos_cam`）**：标准 OpenCV 针孔相机坐标系 —— **`+X` 向右、`+Y` 向下、`+Z` 朝前（远离相机）**，单位为 **米 (m)**。
- **21 个关节点顺序（OpenPose-21）**：
  - `0`: 手腕 Wrist
  - `1–4`: 大拇指 Thumb（`1` CMC, `2` MCP, `3` IP, `4` Tip）
  - `5–8`: 食指 Index（`5` MCP, `6` PIP, `7` DIP, `8` Tip）
  - `9–12`: 中指 Middle（`9` MCP, `10` PIP, `11` DIP, `12` Tip）
  - `13–16`: 无名指 Ring（`13` MCP, `14` PIP, `15` DIP, `16` Tip）
  - `17–20`: 小指 Pinky（`17` MCP, `18` PIP, `19` DIP, `20` Tip）
- **`*_right_equiv` MANO 参数约定**：
  - 本流水线仅依赖官方 `MANO_RIGHT.pkl`；左手是在水平镜像后的标准右手空间中拟合的。
  - **右手（`hi=1`）**：将 `betas[1]`, `global_orient_aa_right_equiv[:, 1]`, `hand_pose_aa_right_equiv[:, 1]`, `trans_right_equiv[:, 1]` 直接输入右手 MANO（`use_pca=False, flat_hand_mean=False`）即可直接得到 `verts_cam[:, 1]` 与 `joints_cam[:, 1]`。
  - **左手（`hi=0`）**：先用同一右手 MANO 层前向得到镜像空间顶点与关节点，再将 `X` 坐标取反（`x -> -x`）并将三角面片顺序反转（`faces[:, ::-1]`），即可精确复现已保存的物理左手 `verts_cam[:, 0]` 与 `joints_cam[:, 0]`（`verts_cam` 与 `joints_cam` 本身**已经是还原后的真实物理左手坐标**，可直接用于训练/可视化，无需再翻转）。

### 完整键值表

| Key | Shape | Dtype | 单位 / 含义 |
|---|---|---|---|
| `hands` | `(2,)` | `str` | `["left", "right"]` |
| `method` | `()` | `str` | 算法版本标识（`"routeA_vidihand2_polished_v1"`） |
| `vd2_ckpt` | `()` | `str` | 所使用的 ViDiHand2 权重标识（如 `"Blend_W25"` 或 `"pretrained"`） |
| `joints_cam` | `(T, 2, 21, 3)` | `float32` | 物理相机系 3D 关节点坐标（米，OpenPose-21 顺序） |
| `joints_2d` | `(T, 2, 21, 2)` | `float32` | 用 `intrinsics` 针孔投影到原图画面的 2D 像素坐标 `(u, v)` |
| `wrist_pos_cam` | `(T, 2, 3)` | `float32` | 物理相机系手腕 3D 坐标（等价于 `joints_cam[:, :, 0, :]`，米） |
| `verts_cam` | `(T, 2, 778, 3)` | `float32` | 物理相机系 3D MANO 手部网格顶点（米；若开启 `--no-verts` 则省略） |
| `faces` | `(2, 1538, 3)` | `int32` | 左右手外法向一致的三角面片索引（左手已反转绕序） |
| `betas` | `(2, 10)` | `float32` | 整段共享的 MANO 手部体型参数 |
| `global_orient_aa_right_equiv` | `(T, 2, 3)` | `float32` | 手腕全局旋转轴角（弧度，右手等效空间） |
| `global_orient_rotmat_right_equiv` | `(T, 2, 3, 3)` | `float32` | 手腕全局旋转矩阵 SO(3)（右手等效空间） |
| `hand_pose_aa_right_equiv` | `(T, 2, 45)` | `float32` | 15 个指关节旋转轴角（弧度，15×3，相对 MANO mean pose，右手等效空间） |
| `hand_pose_rotmat_right_equiv` | `(T, 2, 15, 3, 3)` | `float32` | 15 个指关节旋转矩阵 SO(3)（右手等效空间） |
| `trans_right_equiv` | `(T, 2, 3)` | `float32` | MANO 根平移向量（米，右手等效空间） |
| `pred_valid` | `(T, 2)` | `bool` | 逐帧每只手是否有效重建（`False` 帧为最近有效帧填充，训练时请按此 mask） |
| `bbox_xyxy` | `(T, 2, 4)` | `float32` | 逐帧手部 2D 紧致外接框 `[x1, y1, x2, y2]`（像素） |
| `intrinsics` | `(4,)` | `float32` | 针孔内参 `[fx, fy, cx, cy]`（无畸变；Quest 取自 `metadata.json`，PICO 为标定内参） |
| `image_hw` | `(2,)` | `int32` | 原视频分辨率 `[H, W]`（Quest `[1280, 1280]`，PICO `[1024, 1024]`） |
| `fps` | `()` | `float32` | 原视频帧率 |
| `source_frame` | `(T,)` | `int64` | 对应原录制 `raw/rgb.h264` 及 `alignment.csv` 的 0-indexed 原始帧号 `[start_frame, end_frame_exclusive)` |

---

## 3. 快速读取与对齐示例（Python）

```python
import json
from pathlib import Path
import numpy as np

ep_dir = Path("episodes/<window_id>")
d = np.load(ep_dir / "mano_routeA.npz", allow_pickle=False)
meta = json.loads((ep_dir / "routeA_summary.json").read_text(encoding="utf-8"))

joints_3d = d["joints_cam"]                   # (T, 2, 21, 3) meters, 0=left 1=right
joints_2d = d["joints_2d"]                    # (T, 2, 21, 2) pixels (u, v)
verts_3d  = d["verts_cam"]                    # (T, 2, 778, 3) meters
pose_aa   = d["hand_pose_aa_right_equiv"]     # (T, 2, 45) radians
orient_aa = d["global_orient_aa_right_equiv"] # (T, 2, 3) radians
betas     = d["betas"]                        # (2, 10)
valid     = d["pred_valid"]                   # (T, 2) bool
src_frame = d["source_frame"]                 # (T,) 0-based frame index into raw/rgb.h264 & alignment.csv

# 1. 过滤有效帧
left_valid_j3d = joints_3d[valid[:, 0], 0]    # (N_valid, 21, 3)

# 2. 用 3D 关节点验证针孔 2D 投影
fx, fy, cx, cy = d["intrinsics"]
u = fx * joints_3d[..., 0] / joints_3d[..., 2] + cx
v = fy * joints_3d[..., 1] / joints_3d[..., 2] + cy

# 3. 与触觉手套数据对齐：src_frame[t] 严格对应原录制 alignment.csv 中的 frame / source_frame 列
print(meta["take_id"], meta["task"], meta["action"], src_frame[0], "..", src_frame[-1])
```

---

## 4. 自检质控字段说明（`dataset_health.csv` / `routeA_summary.json`）

- `valid_L` / `valid_R`：左右手有效帧比例（`0.0–1.0`）。
- `acc_L_mm` / `acc_R_mm`：21 关节点 3D 二阶加速度均值（mm/frame²，越低越平滑，典型值 `0.5–2.0`）。
- `pmax_L_deg` / `pmax_R_deg`：整段内单帧最大局部指关节 SO(3) 测地旋转角（度；`>25°` 会计入 `spikes_gt25` 并触发 `flags`）。
- `flips_gt40`：相邻帧手掌全局旋转 `>40°` 翻转次数（正常应为 `0`）。
- `flags`：若为空表示通过全部自动质检；非空可据此快速定位少数重遮挡片段进行复查或局部重跑。
"""
    (out_root / "LABEL_FORMAT_README.md").write_text(txt, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    summarize_run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
