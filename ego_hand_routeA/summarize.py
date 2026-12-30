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

    for s in summaries:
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
    print(f"[summarize] {len(summaries)}/{len(manifest)} episodes complete ({tot_frames:,} frames, {len(errors)} errors, {len(flagged)} flagged)", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    summarize_run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
