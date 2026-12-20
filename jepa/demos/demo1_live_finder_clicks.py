#!/usr/bin/env python3
"""
Demo 1 (Live Interactive): Watch 5.8M macOS JEPA Click Through Finder
=====================================================================
Opens a fresh Finder window and uses our 5.8M macOS JEPA + OS-Atlas grounding
head + MiniLM matcher to locate and visibly click 5 UI targets in sequence:
  1. Click Desktop (sidebar)
  2. Click Documents (sidebar)
  3. Click Back (toolbar `<` icon)
  4. Click Search (toolbar magnifying-glass icon)
  5. Click Close (red traffic-light close button)
"""
from __future__ import annotations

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
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import snapshot_to_jepa_step
from jepa.gguf_loader import load_gui_jepa_from_gguf, load_student_from_gguf
from jepa.gui_jepa.actions import A_DIM, encode_macos_action
from jepa.gui_jepa.rankers import rerank_click
from jepa.gui_jepa.roi import roi_pool
from monitor_app_chat import resolve_app_window

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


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


def get_frontmost_finder_window() -> Dict[str, Any]:
    out = json.loads(subprocess.check_output(["agent-desktop", "list-windows"], text=True))
    cands = [
        w for w in out.get("data", [])
        if w.get("app_name") == "Finder" and w.get("accessible") and w.get("visible")
        and w.get("bounds", {}).get("width", 0) > 200 and w.get("bounds", {}).get("height", 0) > 200
    ]
    if not cands:
        return resolve_app_window("Finder")
    focused = [w for w in cands if w.get("is_focused")]
    return focused[0] if focused else cands[0]


def snap_and_shot(wid: str) -> Tuple[Dict[str, Any], Image.Image]:
    snap = json.loads(
        subprocess.check_output(["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds"], text=True)
    )
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        p = tmp.name
    try:
        subprocess.run(["agent-desktop", "screenshot", "--window-id", wid, p], check=True, capture_output=True)
        im = Image.open(p).convert("RGB")
    finally:
        if os.path.exists(p):
            os.remove(p)
    return snap, im


@torch.no_grad()
def jepa_pick_element(
    student: torch.nn.Module,
    bundle: Dict[str, Any],
    im: Image.Image,
    step: Dict[str, Any],
    goal: str,
    dev: torch.device,
    max_elems: int = 16,
) -> Tuple[int, float]:
    ctexts = step["cand_texts"]
    M = len(ctexts)
    # Pre-filter to top-`max_elems` candidates via MiniLM for fast CPU inference
    ce_all = bundle["matcher"](goal, ctexts).float()
    keep = torch.topk(ce_all, min(max_elems, M)).indices.tolist()

    z_14, z_28 = encode_tiled_2x2(student, im, dev)
    cb_sub = step["cand_bounds"][keep]
    N = len(keep)

    acts, rz_hi, metas = [], [], []
    for k_i, orig_i in enumerate(keep):
        x0, y0, x1, y1 = cb_sub[k_i].tolist()
        acts.append(encode_macos_action("click", (x0 + x1) / 2, (y0 + y1) / 2))
        rz_hi.append(roi_pool(z_28, [x0, y0, x1, y1], grid=28))
        metas.append({"kind": "click", "cand": orig_i})

    acts_t = torch.stack(acts).to(dev)
    rz_hi_t = torch.stack(rz_hi).to(dev)
    z_pred = z_14.unsqueeze(0) + bundle["predictor"](z_14.unsqueeze(0).expand(N, -1, -1), torch.cat([acts_t, rz_hi_t], dim=-1))
    roi_pred = torch.stack([0.5 * roi_pool(z_pred[j], cb_sub[j].tolist(), grid=14) + 0.5 * rz_hi_t[j] for j in range(N)])
    glob_pred = z_pred.mean(1)

    g_emb = bundle["clip"].encode([goal])[0].to(dev)
    cond = torch.cat([g_emb, torch.zeros(A_DIM + ED, device=dev)]).unsqueeze(0).expand(N, -1)
    kinds = torch.zeros(N, dtype=torch.long, device=dev)

    scores = bundle["wm_head"](roi_pred, glob_pred, cond, kinds).float() + ce_all[keep]
    best_local = int(scores.argmax().item())
    best_local = rerank_click(bundle["reranker"], goal, scores, metas, best_local, step, ctexts, beta=1.5, gate=0.5)
    return metas[best_local]["cand"], float(scores[best_local].item())


def main() -> None:
    dev = torch.device("cpu")
    ckpt_root = REPO_ROOT / "jepa" / "checkpoints"

    t0 = time.perf_counter()
    student = load_student_from_gguf(str(ckpt_root / "macos_5m" / "gui-jepa-student-5m-macos-q8_0.gguf"), device=dev)
    bundle = load_gui_jepa_from_gguf(str(ckpt_root / "gui-jepa-q8_0.gguf"), device=dev)
    ck = torch.load(str(ckpt_root / "macos_v3" / "macos_desktop_heads_v3.pt"), map_location=dev)
    bundle["wm_head"].load_state_dict(ck["wm_head"])
    bundle["reranker"].head.load_state_dict(ck["reranker_head"])
    bundle["wm_head"].eval()
    bundle["reranker"].eval()
    print(f"[demo1-live] Loaded 5.8M macOS JEPA + OS-Atlas grounding head in {time.perf_counter()-t0:.1f}s", flush=True)

    # Open a fresh Finder window on /tmp/jepa_finder_demo so closing it at step 5 is 100% safe
    Path("/tmp/jepa_finder_demo").mkdir(parents=True, exist_ok=True)
    subprocess.run(["osascript", "-e", 'tell application "Finder" to make new Finder window to POSIX file "/tmp/jepa_finder_demo"'], check=True)
    subprocess.run(["open", "-a", "Finder"], check=True)
    time.sleep(0.8)

    win = get_frontmost_finder_window()
    wid = win["id"]
    print(f"[demo1-live] Opened fresh Finder window {wid} (title={win.get('title')!r})\n", flush=True)

    steps = [
        ("Click Desktop in sidebar", "Desktop"),
        ("Click Documents in sidebar", "Documents"),
        ("Click Back button", "Back"),
        ("Click Search button", "Search"),
        ("Click close window button", "close"),
    ]

    for i, (goal, hint) in enumerate(steps, 1):
        win = get_frontmost_finder_window()
        wid = win["id"]
        wb = win["bounds"]
        snap, im = snap_and_shot(wid)
        step = snapshot_to_jepa_step(snap, window_bounds=wb, require_ref=False)
        t_s = time.perf_counter()
        cand_i, sc = jepa_pick_element(student, bundle, im, step, goal, dev)
        ms = (time.perf_counter() - t_s) * 1e3

        box = step["cand_bounds"][cand_i].tolist()
        lbl = step["cand_texts"][cand_i].replace("\n", " ")[:60]
        cx = int(wb["x"] + ((box[0] + box[2]) / 2.0) * wb["width"])
        cy = int(wb["y"] + ((box[1] + box[3]) / 2.0) * wb["height"])

        print(f"  Step {i}/5 | Goal={goal!r:28s} -> ({cx:4d},{cy:4d}) score={sc:+6.2f} ({ms:5.0f}ms) | {lbl}", flush=True)
        subprocess.run(["agent-desktop", "mouse-click", "--headed", f"--xy={cx},{cy}"], check=False, capture_output=True)
        time.sleep(1.0)

    print("\n[demo1-live] Completed all 5 live Finder clicks!", flush=True)


if __name__ == "__main__":
    main()
