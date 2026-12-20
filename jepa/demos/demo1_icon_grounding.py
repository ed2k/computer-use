#!/usr/bin/env python3
"""
Demo 1: Icon-Only / Pixel-Only Visual Grounding (Zero OCR, Zero Accessibility Text)
===================================================================================
Demonstrates pure visual JEPA grounding when accessibility labels and OCR are
completely absent (e.g., unlabeled toolbar icons, canvas controls, media buttons).

Captures a live macOS window, strips ALL text labels, generates candidate regions
from unlabeled UI boxes (or a uniform visual grid if a11y is opaque), and uses
the 5.8M or 22M macOS JEPA visual encoder + StructuralHead to locate icon targets.

Usage:
    .venv/bin/python jepa/demos/demo1_icon_grounding.py --app WeChat --model 5m
    .venv/bin/python jepa/demos/demo1_icon_grounding.py --app Finder --model 22m --grid-only
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import snapshot_to_jepa_step
from jepa.gguf_loader import load_gui_jepa_from_gguf, load_student_from_gguf
from jepa.gui_jepa.actions import A_DIM, MACOS_KINDS, encode_macos_action
from jepa.gui_jepa.models import StructuralHead
from jepa.gui_jepa.roi import roi_pool
from monitor_app_chat import resolve_app_window

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

DEFAULT_ICON_QUERIES = [
    "Click the search icon",
    "Click the close button",
    "Click the settings or menu icon",
    "Click the send or submit icon",
]


def img_to_tensor(im: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.array(im.convert("RGB").resize((224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


@torch.no_grad()
def encode_tiled_2x2(student: torch.nn.Module, im: Image.Image, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    w, h = im.size
    mx, my = w // 2, h // 2
    views = [im, im.crop((0, 0, mx, my)), im.crop((mx, 0, w, my)), im.crop((0, my, mx, h)), im.crop((mx, my, w, h))]
    batch = torch.stack([img_to_tensor(v) for v in views]).to(dev)
    z = student.forward_features(batch)
    if z.dim() == 3 and z.size(1) == 197:
        z = z[:, 1:, :]
    z = z.float()
    z_glob = z[0]
    tl, tr, bl, br = [z[i].reshape(14, 14, ED) for i in (1, 2, 3, 4)]
    z_28 = torch.cat([torch.cat([tl, tr], dim=1), torch.cat([bl, br], dim=1)], dim=0)
    z_14_p = z_28.reshape(14, 2, 14, 2, ED).mean(dim=(1, 3)).reshape(196, ED)
    return 0.5 * z_glob + 0.5 * z_14_p, z_28.reshape(784, ED)


def build_uniform_grid_boxes(rows: int = 6, cols: int = 8) -> torch.Tensor:
    """Fallback pure-pixel candidate boxes when an app has an opaque canvas (0 a11y nodes)."""
    boxes = []
    for r in range(rows):
        for c in range(cols):
            boxes.append([c / cols, r / rows, (c + 1) / cols, (r + 1) / rows])
    return torch.tensor(boxes, dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Demo 1: Pixel-Only / Icon-Only Visual Grounding with macOS JEPA")
    ap.add_argument("--app", default="Finder", help="Target macOS app window")
    ap.add_argument("--model", choices=["5m", "22m"], default="5m", help="Student encoder size (5m or 22m)")
    ap.add_argument("--grid-only", action="store_true", help="Ignore a11y boxes completely and ground on a 6x8 pixel grid")
    ap.add_argument("--queries", nargs="+", default=DEFAULT_ICON_QUERIES)
    ap.add_argument("--save", default=str(REPO_ROOT / "captures" / "demo1_icon_grounding.png"))
    args = ap.parse_args()

    dev = torch.device("cpu")
    ckpt_root = REPO_ROOT / "jepa" / "checkpoints"
    student_path = (
        ckpt_root / "macos_5m" / "gui-jepa-student-5m-macos-q8_0.gguf"
        if args.model == "5m"
        else ckpt_root / "macos_v3" / "gui-jepa-student-22m-macos-v3-q8_0.gguf"
    )

    t0 = time.perf_counter()
    student = load_student_from_gguf(str(student_path), device=dev)
    bundle = load_gui_jepa_from_gguf(str(ckpt_root / "gui-jepa-q8_0.gguf"), device=dev)
    ck = torch.load(str(ckpt_root / "macos_v3" / "macos_desktop_heads_v3.pt"), map_location=dev)
    bundle["wm_head"].load_state_dict(ck["wm_head"])
    bundle["wm_head"].eval()
    print(f"[demo1] Loaded {args.model.upper()} macOS JEPA + OS-Atlas grounding head in {time.perf_counter()-t0:.1f}s")

    # Capture target window
    win = resolve_app_window(args.app)
    wid = win["id"]
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        shot_path = tmp.name
    try:
        subprocess.run(["agent-desktop", "screenshot", "--window-id", wid, shot_path], check=True, capture_output=True)
        im = Image.open(shot_path).convert("RGB")
    finally:
        if os.path.exists(shot_path):
            os.remove(shot_path)

    if args.grid_only:
        cand_bounds = build_uniform_grid_boxes(6, 8)
        true_labels = [f"grid({i//8},{i%8})" for i in range(cand_bounds.size(0))]
    else:
        snap = json.loads(subprocess.check_output(["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds"], text=True))
        step = snapshot_to_jepa_step(snap, window_bounds=win["bounds"], require_ref=False)
        # Filter to compact icon/button-like boxes (area < 12% of screen) & STRIP ALL TEXT from JEPA!
        keep = []
        for i in range(step["cand_bounds"].size(0)):
            x0, y0, x1, y1 = step["cand_bounds"][i].tolist()
            if (x1 - x0) * (y1 - y0) < 0.12:
                keep.append(i)
        keep = keep[:40]
        cand_bounds = step["cand_bounds"][keep]
        true_labels = [step["cand_texts"][i] for i in keep]  # ONLY used for post-hoc verification printing!

    N = cand_bounds.size(0)
    t_enc = time.perf_counter()
    z_14, z_28 = encode_tiled_2x2(student, im, dev)
    enc_ms = (time.perf_counter() - t_enc) * 1e3

    # Build click actions purely from visual ROIs (NO text matcher, NO OCR!)
    acts = []
    rz_hi = []
    for i in range(N):
        x0, y0, x1, y1 = cand_bounds[i].tolist()
        acts.append(encode_macos_action("click", (x0 + x1) / 2, (y0 + y1) / 2))
        rz_hi.append(roi_pool(z_28, [x0, y0, x1, y1], grid=28))
    acts_t = torch.stack(acts).to(dev)
    rz_hi_t = torch.stack(rz_hi).to(dev)
    acts_full = torch.cat([acts_t, rz_hi_t], dim=-1)

    with torch.no_grad():
        z_preds = []
        for s in range(0, N, 32):
            e = min(N, s + 32)
            z_preds.append(z_14.unsqueeze(0) + bundle["predictor"](z_14.unsqueeze(0).expand(e - s, -1, -1), acts_full[s:e]))
        z_pred = torch.cat(z_preds, dim=0)
        roi_pred = torch.stack([0.5 * roi_pool(z_pred[i], cand_bounds[i].tolist(), grid=14) + 0.5 * rz_hi_t[i] for i in range(N)])
        glob_pred = z_pred.mean(1)
        kinds = torch.zeros(N, dtype=torch.long, device=dev)
        hv = torch.zeros(A_DIM + ED, device=dev)

    print(f"[demo1] Window: {args.app} ({im.size[0]}x{im.size[1]}) | {N} blind visual boxes | 2x2 tiled encode: {enc_ms:.1f} ms")
    print("[demo1] Scoring purely from PIXELS (zero OCR, zero text labels fed to JEPA):\n")

    vis = im.copy()
    draw = ImageDraw.Draw(vis)
    colors = ["#00FF88", "#FF5555", "#55AAFF", "#FFCC00"]
    W, H = vis.size

    for qi, q in enumerate(args.queries):
        with torch.no_grad():
            g_emb = bundle["clip"].encode([q])[0].to(dev)
            cond = torch.cat([g_emb, hv]).unsqueeze(0).expand(N, -1)
            scores = bundle["wm_head"](roi_pred, glob_pred, cond, kinds).float()
        top3 = torch.topk(scores, min(3, N)).indices.tolist()
        print(f"  Query: {q!r}")
        for rank, idx in enumerate(top3, 1):
            b = cand_bounds[idx].tolist()
            lbl = true_labels[idx].replace("\n", " ")[:48]
            print(f"    #{rank} (visual_score={scores[idx]:+6.2f}) box={[round(v, 2) for v in b]} | hidden_a11y={lbl!r}")
        # Draw top-1 box on visualization
        x0, y0, x1, y1 = cand_bounds[top3[0]].tolist()
        col = colors[qi % len(colors)]
        draw.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline=col, width=4)
        draw.text((x0 * W + 4, max(2, y0 * H - 16)), f"Q{qi+1}: {q[:22]}", fill=col)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.save)
        print(f"\n[demo1] Saved pixel-only grounding overlay -> {args.save}")


if __name__ == "__main__":
    main()
