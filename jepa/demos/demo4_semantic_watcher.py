#!/usr/bin/env python3
"""
Demo 4: Real-Time 5.8M JEPA Semantic Screen-Change / Anomaly Watcher
====================================================================
Continuously encodes a live macOS window (or screen region) using the ultra-fast
6.46 MB 5.8M macOS JEPA (~44 ms CPU!) and computes patch-level semantic drift
in latent space — ignoring minor pixel jitter while instantly catching popups,
tab switches, new messages, or page loads.

Usage:
    # Watch a window for 10 frames (demo mode)
    .venv/bin/python jepa/demos/demo4_semantic_watcher.py --app WeChat --frames 10

    # Continuous live watcher (Ctrl-C to stop)
    .venv/bin/python jepa/demos/demo4_semantic_watcher.py --app WeChat --frames 0
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.gguf_loader import load_student_from_gguf
from monitor_app_chat import resolve_app_window

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def capture_window(wid: str) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        p = tmp.name
    try:
        subprocess.run(["agent-desktop", "screenshot", "--window-id", wid, p], check=True, capture_output=True)
        return Image.open(p).convert("RGB")
    finally:
        if os.path.exists(p):
            os.remove(p)


def quadrant_name(patch_idx: int) -> str:
    r, c = divmod(patch_idx, 14)
    v = "Top" if r < 7 else "Bottom"
    h = "Left" if c < 7 else "Right"
    return f"{v}-{h} (r={r},c={c})"


def main() -> None:
    ap = argparse.ArgumentParser(description="Demo 4: Real-Time 5.8M JEPA Semantic Screen Watcher")
    ap.add_argument("--app", default="Finder", help="Target macOS app window to watch")
    ap.add_argument("--frames", type=int, default=6, help="Number of frames to watch (0 = infinite)")
    ap.add_argument("--interval", type=float, default=0.5, help="Seconds between frames")
    args = ap.parse_args()

    dev = torch.device("cpu")
    gguf_path = REPO_ROOT / "jepa" / "checkpoints" / "macos_5m" / "gui-jepa-student-5m-macos-q8_0.gguf"
    t0 = time.perf_counter()
    student = load_student_from_gguf(str(gguf_path), device=dev)
    print(f"[demo4] Loaded 5.8M macOS JEPA (6.46 MB) in {time.perf_counter()-t0:.2f}s")

    win = resolve_app_window(args.app)
    wid = win["id"]
    print(f"[demo4] Watching {args.app} ({wid}) | Ctrl-C to stop\n")

    @torch.no_grad()
    def encode(im: Image.Image):
        t_e = time.perf_counter()
        x = ((torch.from_numpy(np.array(im.resize((224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(dev)
        z = student.forward_features(x)
        if z.dim() == 3 and z.size(1) == 197:
            z = z[:, 1:, :]
        return z[0].float(), (time.perf_counter() - t_e) * 1e3

    z_prev = None
    frame = 0
    try:
        while args.frames == 0 or frame < args.frames:
            frame += 1
            im = capture_window(wid)
            z_cur, enc_ms = encode(im)
            if z_prev is None:
                print(f"  [frame {frame:03d}] baseline captured | encode={enc_ms:5.1f} ms ({1000.0/max(enc_ms,1):.1f} FPS capacity)")
            else:
                drift = 1.0 - F.cosine_similarity(z_cur, z_prev, dim=-1)  # (196,)
                mean_d = float(drift.mean().item())
                max_d = float(drift.max().item())
                hot_idx = int(drift.argmax().item())
                if mean_d > 0.06 or max_d > 0.25:
                    state = "MAJOR_EVENT"
                elif mean_d > 0.012 or max_d > 0.08:
                    state = "MINOR_UPDATE"
                else:
                    state = "IDLE"
                print(
                    f"  [frame {frame:03d}] {state:12s} | mean_drift={mean_d:.5f} | max_patch={max_d:.4f} "
                    f"@ {quadrant_name(hot_idx):20s} | encode={enc_ms:5.1f} ms"
                )
            z_prev = z_cur
            if args.frames == 0 or frame < args.frames:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[demo4] Stopped watcher.")


if __name__ == "__main__":
    main()
