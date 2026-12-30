#!/usr/bin/env python3
"""Fast multi-threaded resumable weight downloader for ego_hand_routeA (ViDiHand2 + optional MiniMax-Remover & SAM3).

Supports both official HuggingFace (`https://huggingface.co`) and China mirrors (`--mirror` -> `https://hf-mirror.com`
+ ModelScope fast CDN fallback for MiniMax-Remover 1.3B FP16 transformer with strict=True key verification).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def download_file_parallel(url: str, out_path: Path, workers: int = 8, min_bytes: int = 1024, token: str | None = None) -> None:
    """Resumable multi-range HTTP downloader with single-stream fallback."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "ego-hand-routeA-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, method="HEAD", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", "0"))
            accept_ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
    except Exception:
        total = 0
        accept_ranges = False

    if out_path.is_file() and total > 0 and out_path.stat().st_size == total:
        print(f"[dl] Cached OK: {out_path.name} ({total/1e6:.1f} MB)", flush=True)
        return
    if out_path.is_file() and total == 0 and out_path.stat().st_size >= min_bytes:
        print(f"[dl] Cached OK: {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)
        return

    t0 = time.perf_counter()
    if total < 16_000_000 or not accept_ranges or workers <= 1:
        print(f"[dl] Fetching {out_path.name} ...", flush=True)
        tmp = out_path.with_suffix(out_path.suffix + ".part")
        req_get = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req_get, timeout=120) as resp, tmp.open("wb") as f:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
        tmp.rename(out_path)
        print(f"[dl] DONE {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
        return

    chunk_sz = 8 * 1024 * 1024
    chunks = [(i, i * chunk_sz, min(total - 1, (i + 1) * chunk_sz - 1)) for i in range((total + chunk_sz - 1) // chunk_sz)]
    cdir = out_path.parent / f".{out_path.name}.chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    todo = [(idx, s, e) for idx, s, e in chunks if not ((cdir / f"{idx:05d}").is_file() and (cdir / f"{idx:05d}").stat().st_size == (e - s + 1))]
    print(f"[dl] {out_path.name}: {total/1e6:.1f} MB ({len(todo)}/{len(chunks)} chunks, {workers} threads)", flush=True)

    def _fetch(idx: int, s: int, e: int) -> int:
        cp = cdir / f"{idx:05d}"
        expected = e - s + 1
        for attempt in range(1, 7):
            try:
                h = dict(headers)
                h["Range"] = f"bytes={s}-{e}"
                with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                    data = r.read()
                if len(data) == expected:
                    cp.write_bytes(data)
                    return expected
            except Exception:
                if attempt == 6:
                    raise
                time.sleep(min(2 * attempt, 12))
        raise RuntimeError(f"Chunk {idx} failed for {url}")

    done_bytes = sum((e - s + 1) for idx, s, e in chunks if (cdir / f"{idx:05d}").is_file() and (cdir / f"{idx:05d}").stat().st_size == (e - s + 1))
    last_log = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch, idx, s, e) for idx, s, e in todo]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            now = time.perf_counter()
            if now - last_log >= 5.0 or done_bytes >= total:
                spd = done_bytes / max(now - t0, 1e-3) / 1e6
                print(f"[dl] {out_path.name}: {100.0*done_bytes/total:5.1f}% ({done_bytes/1e6:.1f}/{total/1e6:.1f} MB) @ {spd:.2f} MB/s", flush=True)
                last_log = now

    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with tmp.open("wb") as out_f:
        for idx, _, _ in chunks:
            out_f.write((cdir / f"{idx:05d}").read_bytes())
    tmp.rename(out_path)
    for p in cdir.iterdir():
        p.unlink()
    cdir.rmdir()
    print(f"[dl] DONE {out_path.name} ({total/1e6:.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)


def convert_kijai_mmr_transformer(raw_st: Path, final_st: Path, cfg_path: Path, mmr_repo: Path) -> None:
    """Convert ModelScope Kijai Wan2.1-MiniMaxRemover FP16 safetensors -> diffusers Transformer3DModel (strict=True)."""
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, str(mmr_repo))
    from transformer_minimax_remover import Transformer3DModel

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sd = load_file(str(raw_st), device="cpu")
    top_map = {
        "head.head.weight": "proj_out.weight",
        "head.head.bias": "proj_out.bias",
        "head.modulation": "scale_shift_table",
        "patch_embedding.weight": "patch_embedding.weight",
        "patch_embedding.bias": "patch_embedding.bias",
        "time_embedding.0.weight": "condition_embedder.time_embedder.linear_1.weight",
        "time_embedding.0.bias": "condition_embedder.time_embedder.linear_1.bias",
        "time_embedding.2.weight": "condition_embedder.time_embedder.linear_2.weight",
        "time_embedding.2.bias": "condition_embedder.time_embedder.linear_2.bias",
        "time_projection.1.weight": "condition_embedder.time_proj.weight",
        "time_projection.1.bias": "condition_embedder.time_proj.bias",
    }
    blk_map = {
        "ffn.0.weight": "ffn.net.0.proj.weight",
        "ffn.0.bias": "ffn.net.0.proj.bias",
        "ffn.2.weight": "ffn.net.2.weight",
        "ffn.2.bias": "ffn.net.2.bias",
        "modulation": "scale_shift_table",
        "self_attn.q.weight": "attn1.to_q.weight",
        "self_attn.q.bias": "attn1.to_q.bias",
        "self_attn.k.weight": "attn1.to_k.weight",
        "self_attn.k.bias": "attn1.to_k.bias",
        "self_attn.v.weight": "attn1.to_v.weight",
        "self_attn.v.bias": "attn1.to_v.bias",
        "self_attn.o.weight": "attn1.to_out.0.weight",
        "self_attn.o.bias": "attn1.to_out.0.bias",
        "self_attn.norm_q.weight": "attn1.norm_q.weight",
        "self_attn.norm_k.weight": "attn1.norm_k.weight",
    }
    new_sd = {}
    for k, v in sd.items():
        if k in top_map:
            new_sd[top_map[k]] = v
        elif k.startswith("blocks."):
            _, bi, rest = k.split(".", 2)
            new_sd[f"blocks.{bi}.{blk_map[rest]}"] = v
        else:
            raise KeyError(f"Unmapped key in Kijai checkpoint: {k}")

    model = Transformer3DModel.from_config(cfg)
    model.load_state_dict(new_sd, strict=True)
    save_file(new_sd, str(final_st), metadata={"format": "pt"})
    raw_st.unlink(missing_ok=True)
    print(f"[mmr-convert] Verified strict=True ({len(new_sd)} tensors) -> {final_st}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-dir", type=Path, required=True)
    ap.add_argument("--vidihand-repo", type=Path, required=True)
    ap.add_argument("--with-remover", action="store_true", help="Also download MiniMax-Remover & SAM3 weights")
    ap.add_argument("--mmr-repo", type=Path, default=None)
    ap.add_argument("--mirror", action="store_true", help="Use China mirrors (hf-mirror.com + ModelScope)")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    hf_base = "https://hf-mirror.com" if args.mirror else os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    w_dir = args.weights_dir.expanduser().resolve()
    vd_ckpt = args.vidihand_repo.expanduser().resolve() / "checkpoints/vidihand_v2"
    vd_ckpt.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/2] Downloading ViDiHand2 weights from {hf_base} (~5.7 GB) ===", flush=True)
    download_file_parallel(
        f"{hf_base}/WANG-XIXI/ViDiHand/resolve/main/vidihand_v2/projector.safetensors",
        vd_ckpt / "projector.safetensors",
        workers=min(args.workers, 8),
        token=args.hf_token,
    )
    download_file_parallel(
        f"{hf_base}/WANG-XIXI/ViDiHand/resolve/main/vidihand_v2/vdm.safetensors",
        vd_ckpt / "vdm.safetensors",
        workers=args.workers,
        token=args.hf_token,
    )

    if args.with_remover:
        mmr_dir = w_dir / "minimax-remover"
        print(f"=== [2/2] Downloading MiniMax-Remover weights (~2.6 GB) -> {mmr_dir} ===", flush=True)
        for rel in (
            "scheduler/scheduler_config.json",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "transformer/config.json",
        ):
            download_file_parallel(
                f"{hf_base}/zibojia/minimax-remover/resolve/main/{rel}",
                mmr_dir / rel,
                workers=args.workers,
                token=args.hf_token,
            )
        tr_final = mmr_dir / "transformer/diffusion_pytorch_model.safetensors"
        if not (tr_final.is_file() and tr_final.stat().st_size > 2_000_000_000):
            if args.mirror and args.mmr_repo is not None:
                raw_st = mmr_dir / "transformer/.kijai_raw_mmr.safetensors"
                download_file_parallel(
                    "https://modelscope.cn/models/Kijai/WanVideo_comfy/resolve/master/Wan2_1-MiniMaxRemover_1_3B_fp16.safetensors",
                    raw_st,
                    workers=args.workers,
                )
                convert_kijai_mmr_transformer(raw_st, tr_final, mmr_dir / "transformer/config.json", args.mmr_repo)
            else:
                download_file_parallel(
                    f"{hf_base}/zibojia/minimax-remover/resolve/main/transformer/diffusion_pytorch_model.safetensors",
                    tr_final,
                    workers=args.workers,
                    token=args.hf_token,
                )

        # SAM3 checkpoint (~3.45 GB)
        sam3_pt = w_dir / "sam3/sam3.pt"
        if not (sam3_pt.is_file() and sam3_pt.stat().st_size > 3_000_000_000):
            print(f"=== Downloading SAM3 checkpoint (~3.45 GB) -> {sam3_pt} ===", flush=True)
            sam3_urls = []
            if args.mirror:
                sam3_urls.append(("ModelScope mirror", "https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt", None))
            sam3_urls.append(("HuggingFace", f"{hf_base}/facebook/sam3/resolve/main/sam3.pt", args.hf_token))
            ok_sam = False
            for label, u, tok in sam3_urls:
                try:
                    print(f"[dl] Trying SAM3 from {label} ...", flush=True)
                    download_file_parallel(u, sam3_pt, workers=args.workers, token=tok)
                    ok_sam = True
                    break
                except Exception as e:
                    print(f"[dl] WARN {label} failed: {e}", flush=True)
            if not ok_sam:
                print(
                    "\n[ACTION REQUIRED] SAM3 (`facebook/sam3`) is gated on HuggingFace.\n"
                    "  1. Request access at https://huggingface.co/facebook/sam3\n"
                    "  2. Export HF_TOKEN=hf_xxx and re-run `bash setup.sh --with-remover`, OR\n"
                    f"  3. Place `sam3.pt` manually at: {sam3_pt}\n",
                    flush=True,
                )

    print("=== Weight download step finished ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
