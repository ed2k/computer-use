#!/usr/bin/env python3
"""
Demo 2: JEPA World-Model Action Verification & Auto-Retry
=========================================================
Showcases the core JEPA property: z_pred = z_t + predictor(z_t, a).
After executing an action, encodes the post-action screen z_{t+1} in ~44 ms
with our 5.8M macOS JEPA and measures:
  1. `semantic_drift = 1 - cos(z_{t+1}, z_t)` — did the screen actually change?
  2. `max_patch_delta` — localized change at the action ROI / screen patches.
  3. `world_model_fit = cos(z_{t+1}, z_pred)` — did the outcome match JEPA's prediction?

If `semantic_drift < threshold`, the verifier flags `NO_EFFECT` (e.g., when
WeChat Qt silently ignores a headless click or Return key) and triggers a fallback!

Usage:
    .venv/bin/python jepa/demos/demo2_action_verifier.py --app Finder --model 5m
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.gguf_loader import load_gui_jepa_from_gguf, load_student_from_gguf
from jepa.gui_jepa.actions import encode_macos_action
from jepa.gui_jepa.roi import roi_pool
from monitor_app_chat import resolve_app_window

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def img_to_tensor(im: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.array(im.convert("RGB").resize((224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0)


def capture_window(wid: str) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        p = tmp.name
    try:
        subprocess.run(["agent-desktop", "screenshot", "--window-id", wid, p], check=True, capture_output=True)
        return Image.open(p).convert("RGB")
    finally:
        if os.path.exists(p):
            os.remove(p)


class JepaActionVerifier:
    def __init__(self, model_size: str = "5m", dev: torch.device = torch.device("cpu")):
        self.dev = dev
        ckpt_root = REPO_ROOT / "jepa" / "checkpoints"
        student_path = (
            ckpt_root / "macos_5m" / "gui-jepa-student-5m-macos-q8_0.gguf"
            if model_size == "5m"
            else ckpt_root / "macos_v3" / "gui-jepa-student-22m-macos-v3-q8_0.gguf"
        )
        self.student = load_student_from_gguf(str(student_path), device=dev)
        bundle = load_gui_jepa_from_gguf(str(ckpt_root / "gui-jepa-q8_0.gguf"), device=dev)
        self.predictor = bundle["predictor"]

    @torch.no_grad()
    def encode(self, im: Image.Image) -> Tuple[torch.Tensor, float]:
        t0 = time.perf_counter()
        z = self.student.forward_features(img_to_tensor(im).to(self.dev))
        if z.dim() == 3 and z.size(1) == 197:
            z = z[:, 1:, :]
        return z[0].float(), (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def verify_transition(
        self,
        im_before: Image.Image,
        im_after: Image.Image,
        action_kind: str = "scroll",
        cx: float = 0.5,
        cy: float = 0.5,
        sdir: str | None = "down",
        drift_threshold: float = 0.015,
    ) -> Dict[str, float | str]:
        z_t, ms1 = self.encode(im_before)
        z_next, ms2 = self.encode(im_after)

        roi = roi_pool(z_t, [max(0, cx - 0.08), max(0, cy - 0.08), min(1, cx + 0.08), min(1, cy + 0.08)])
        act_vec = torch.cat([encode_macos_action(action_kind, cx, cy, sdir).to(self.dev), roi], dim=-1).unsqueeze(0)
        z_pred = (z_t.unsqueeze(0) + self.predictor(z_t.unsqueeze(0), act_vec))[0]

        patch_cos = F.cosine_similarity(z_t, z_next, dim=-1)
        mean_drift = float((1.0 - patch_cos).mean().item())
        max_patch_drift = float((1.0 - patch_cos).max().item())
        pred_cos = float(F.cosine_similarity(z_next, z_pred, dim=-1).mean().item())

        status = "TRANSITION_CONFIRMED" if (mean_drift >= drift_threshold or max_patch_drift >= 0.08) else "NO_EFFECT_RETRY"
        return {
            "status": status,
            "mean_drift": mean_drift,
            "max_patch_drift": max_patch_drift,
            "world_model_cos": pred_cos,
            "encode_ms": (ms1 + ms2) / 2.0,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Demo 2: JEPA World-Model Action Verification & Auto-Retry")
    ap.add_argument("--app", default="Finder", help="Target window to test no-op vs real transition")
    ap.add_argument("--model", choices=["5m", "22m"], default="5m")
    args = ap.parse_args()

    t0 = time.perf_counter()
    verifier = JepaActionVerifier(model_size=args.model)
    print(f"[demo2] Loaded {args.model.upper()} JEPA Action Verifier in {time.perf_counter()-t0:.1f}s")

    win = resolve_app_window(args.app)
    wid = win["id"]
    wb = win["bounds"]
    print(f"[demo2] Target window: {args.app} ({wid})\n")

    # Case A: Simulated silent failure (action had NO effect — identical/static window)
    im0 = capture_window(wid)
    time.sleep(0.3)
    im_noop = capture_window(wid)
    res_noop = verifier.verify_transition(im0, im_noop, action_kind="scroll", sdir="down")
    print(f"[Case A: Silent No-Op / Ignored Action]")
    print(f"  Verdict:         {res_noop['status']}")
    print(f"  Mean drift:      {res_noop['mean_drift']:.5f} | Max patch drift: {res_noop['max_patch_drift']:.4f}")
    print(f"  World-model cos: {res_noop['world_model_cos']:.4f} | Encode: {res_noop['encode_ms']:.1f} ms/frame")

    # Auto-retry triggered by NO_EFFECT_RETRY -> bring app to front & execute headed scroll (then restore)
    if res_noop["status"] == "NO_EFFECT_RETRY":
        print(f"\n[Auto-Retry] Verifier detected NO_EFFECT -> focusing {args.app} and executing fallback headed scroll...")
        subprocess.run(["open", "-a", args.app], check=False)
        time.sleep(0.35)
        lx = int(wb["x"] + wb["width"] * 0.5)
        ly = int(wb["y"] + wb["height"] * 0.5)
        subprocess.run(["agent-desktop", "mouse-wheel", "--headed", "--x", str(lx), "--y", str(ly), "--dy", "-15"], capture_output=True)
        time.sleep(0.45)
        im_scrolled = capture_window(wid)
        res_real = verifier.verify_transition(im0, im_scrolled, action_kind="scroll", sdir="down")
        print(f"[Case B: After Fallback Real Scroll]")
        print(f"  Verdict:         {res_real['status']}")
        print(f"  Mean drift:      {res_real['mean_drift']:.5f} | Max patch drift: {res_real['max_patch_drift']:.4f}")
        print(f"  World-model cos: {res_real['world_model_cos']:.4f} | Encode: {res_real['encode_ms']:.1f} ms/frame")
        # Restore original scroll position politely
        subprocess.run(["agent-desktop", "mouse-wheel", "--headed", "--x", str(lx), "--y", str(ly), "--dy", "10"], capture_output=True)


if __name__ == "__main__":
    main()
