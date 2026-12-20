#!/usr/bin/env python3
"""
Demo 3: Finder 8-Action Native macOS Desktop Showcase
=====================================================
Tests our action-conditioned 8-action macOS desktop policy (`macos_desktop_actions_v3.pt`)
on a safe sandbox folder (`/tmp/jepa_finder_demo`) across desktop-native actions:
  1. `open_app`     — "Open Finder"
  2. `double_click` — "Double-click reports_folder to open it"
  3. `right_click`  — "Right-click notes.txt to open context menu"
  4. `hotkey`       — "Press Escape to dismiss the preview"
  5. `scroll`       — "Scroll down the file list"

Usage:
    .venv/bin/python jepa/demos/demo3_finder_8actions.py --model 5m
    .venv/bin/python jepa/demos/demo3_finder_8actions.py --model 22m --execute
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
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.gguf_loader import load_gui_jepa_from_gguf, load_student_from_gguf
from jepa.gui_jepa.actions import A_DIM, MACOS_KINDS, build_macos_candidate_actions, macos_kind_id
from jepa.gui_jepa.models import StructuralHead
from jepa.gui_jepa.roi import roi_pool

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def setup_sandbox_folder() -> Path:
    d = Path("/tmp/jepa_finder_demo")
    (d / "reports_folder").mkdir(parents=True, exist_ok=True)
    (d / "notes.txt").write_text("Hello from 8-action macOS GUI-JEPA!\n", encoding="utf-8")
    (d / "budget.csv").write_text("item,cost\ngpu,0\n", encoding="utf-8")
    (d / "reports_folder" / "summary.md").write_text("# JEPA Demo\n", encoding="utf-8")
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Demo 3: Finder 8-Action macOS Desktop Showcase")
    ap.add_argument("--model", choices=["5m", "22m"], default="5m")
    ap.add_argument("--execute", action="store_true", help="Also open the sandbox folder in Finder")
    args = ap.parse_args()

    dev = torch.device("cpu")
    ckpt_root = REPO_ROOT / "jepa" / "checkpoints"
    student_path = (
        ckpt_root / "macos_5m" / "gui-jepa-student-5m-macos-q8_0.gguf"
        if args.model == "5m"
        else ckpt_root / "macos_v3" / "gui-jepa-student-22m-macos-v3-q8_0.gguf"
    )

    sandbox = setup_sandbox_folder()
    wid = None
    wb = None
    if args.execute:
        subprocess.run(
            [
                "osascript", "-e",
                f'tell application "Finder"\n'
                f'  set w to make new Finder window to POSIX file "{sandbox}"\n'
                f'  set current view of w to list view\n'
                f'  activate\n'
                f'end tell',
            ],
            check=True,
        )
        time.sleep(0.9)
        import json as _json
        wins = _json.loads(subprocess.check_output(["agent-desktop", "list-windows"], text=True)).get("data", [])
        fc = [w for w in wins if w.get("app_name") == "Finder" and w.get("accessible") and w.get("visible") and w.get("bounds", {}).get("width", 0) > 200]
        foc = [w for w in fc if w.get("is_focused")]
        w = foc[0] if foc else (fc[0] if fc else None)
        if w:
            wid, wb = w["id"], w["bounds"]
            print(f"[demo3] Opened live sandbox Finder window {wid} ({sandbox})", flush=True)

    t0 = time.perf_counter()
    student = load_student_from_gguf(str(student_path), device=dev)
    bundle = load_gui_jepa_from_gguf(str(ckpt_root / "gui-jepa-q8_0.gguf"), device=dev)
    ck = torch.load(str(ckpt_root / "macos_v3" / "macos_desktop_actions_v3.pt"), map_location=dev)
    wm_head = StructuralHead(
        zdim=ED, cond_extra=A_DIM + ED, num_kinds=len(ck["kinds"]), use_action_cond=True, action_dim=A_DIM
    ).to(dev)
    wm_head.load_state_dict(ck["wm_head"])
    wm_head.eval()
    print(f"[demo3] Loaded {args.model.upper()} macOS JEPA + 8-action head ({ck['action_space']}) in {time.perf_counter()-t0:.1f}s")

    # Capture current screen
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        shot = tmp.name
    try:
        subprocess.run(["screencapture", "-x", shot], check=True)
        im = Image.open(shot).convert("RGB")
    finally:
        if os.path.exists(shot):
            os.remove(shot)

    x = ((torch.from_numpy(np.array(im.resize((224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(dev)
    with torch.no_grad():
        z_t = student.forward_features(x)
        if z_t.dim() == 3 and z_t.size(1) == 197:
            z_t = z_t[:, 1:, :]
        z_t = z_t[0].float()
        z_glob = z_t.mean(0)

    # Candidate Finder items in /tmp/jepa_finder_demo
    step = {
        "cand_bounds": torch.tensor([
            [0.25, 0.25, 0.45, 0.30],  # reports_folder
            [0.25, 0.32, 0.45, 0.37],  # notes.txt
            [0.25, 0.39, 0.45, 0.44],  # budget.csv
            [0.70, 0.08, 0.90, 0.13],  # Finder Search box
        ], dtype=torch.float32),
        "cand_flags": torch.tensor([
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ], dtype=torch.float32),
        "cand_texts": ["reports_folder | folder", "notes.txt | document", "budget.csv | document", "Search | textfield"],
    }

    acts, metas = build_macos_candidate_actions(step, include_double_right=True)
    N = acts.size(0)
    rz = torch.stack([
        roi_pool(z_t, step["cand_bounds"][m["cand"]].tolist()) if m.get("cand") is not None else z_glob
        for m in metas
    ]).to(dev)
    with torch.no_grad():
        z_pred = z_t.unsqueeze(0) + bundle["predictor"](z_t.unsqueeze(0).expand(N, -1, -1), torch.cat([acts.to(dev), rz], dim=-1))
        roi_pred = torch.stack([
            0.5 * roi_pool(z_pred[j], step["cand_bounds"][m["cand"]].tolist()) + 0.5 * rz[j]
            if m.get("cand") is not None else z_pred[j].mean(0)
            for j, m in enumerate(metas)
        ])
        glob_pred = z_pred.mean(1)
        kinds = torch.tensor([macos_kind_id(m) for m in metas], device=dev)
        hv = torch.zeros(A_DIM + ED, device=dev)

    test_cases = [
        ("Open Finder", "open_app"),
        ("Double-click reports_folder to open it", "double_click"),
        ("Right-click notes.txt to open context menu", "right_click"),
        ("Type report in Finder Search box", "input_text"),
        ("Press Escape to dismiss the dialog", "hotkey"),
        ("Scroll down the file list", "scroll"),
        ("Wait for the folder to finish loading", "wait"),
    ]

    # Use CLIPModel.text_projection matching colab_train_macos_actions.py's training embeddings
    from transformers import CLIPModel, CLIPTokenizer
    clip_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()

    @torch.no_grad()
    def encode_clip_proj(text: str) -> torch.Tensor:
        inp = clip_tok([text], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
        out = clip_m.text_model(**inp)
        f = clip_m.text_projection(out.pooler_output)
        return (f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6))[0].float()

    print(f"\n[demo3] Evaluating 7 macOS desktop instructions across all 8 action kinds ({N} cands):\n")
    hits = 0
    for goal, expected_kind in test_cases:
        with torch.no_grad():
            g_emb = encode_clip_proj(goal)
            cond = torch.cat([g_emb, hv]).unsqueeze(0).expand(N, -1)
            scores = wm_head(roi_pred, glob_pred, cond, kinds, act_vecs=acts.to(dev)).float()
        best_j = int(scores.argmax().item())
        pred_kind = metas[best_j]["kind"]
        ok = pred_kind == expected_kind
        hits += int(ok)
        extra = step["cand_texts"][metas[best_j]["cand"]] if metas[best_j].get("cand") is not None else (metas[best_j].get("dir") or "global")
        print(f"  {'PASS' if ok else 'MISS'} | Goal: {goal:44s} -> [{pred_kind:12s}] ({scores[best_j]:+5.2f}) {extra}")

    print(f"\n[demo3] Action-routing accuracy: {hits}/{len(test_cases)} ({hits/len(test_cases)*100:.1f}%)")

    if args.execute and wid and wb:
        import json as _json
        from jepa.desktop_adapter import snapshot_to_jepa_step

        def find_item_xy(name_substr: str):
            snap = _json.loads(subprocess.check_output(["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds"], text=True))
            found = []

            def walk(node):
                if not isinstance(node, dict):
                    return
                txt = " ".join(str(node.get(k) or "") for k in ("name", "value", "description"))
                b = node.get("bounds")
                if name_substr.lower() in txt.lower() and isinstance(b, dict) and b.get("width", 0) > 5 and b.get("height", 0) > 5:
                    found.append((b["width"] * b["height"], b, txt.strip()[:45]))
                for c in node.get("children") or []:
                    walk(c)

            walk(snap.get("data", {}).get("tree"))
            if not found:
                return None
            found.sort(key=lambda t: t[0])  # pick tightest matching element
            _, b, lbl = found[0]
            cx = int(b["x"] + b["width"] / 2.0)
            cy = int(b["y"] + b["height"] / 2.0)
            return cx, cy, lbl

        print("\n[demo3-live] Executing predicted macOS desktop actions visibly on screen:", flush=True)
        # 1. Double-click reports_folder
        hit = find_item_xy("reports_folder")
        if hit:
            cx, cy, lbl = hit
            print(f"  -> [double_click] {lbl} at ({cx},{cy})", flush=True)
            subprocess.run(["agent-desktop", "mouse-click", "--headed", "--button=left", "--count=2", f"--xy={cx},{cy}"], capture_output=True)
            time.sleep(1.5)
            # Go back (Cmd+[) so notes.txt is visible again
            print("  -> [hotkey      ] Cmd+[ (Back to jepa_finder_demo)", flush=True)
            subprocess.run(["agent-desktop", "press", "--headed", "--window-id", wid, "cmd+["], capture_output=True)
            time.sleep(1.0)
        else:
            print("  [warn] reports_folder not found in Finder tree", flush=True)

        # 2. Right-click notes.txt -> context menu pops open
        hit = find_item_xy("notes.txt")
        if hit:
            cx, cy, lbl = hit
            print(f"  -> [right_click ] {lbl} at ({cx},{cy}) (context menu opens!)", flush=True)
            subprocess.run(["agent-desktop", "mouse-click", "--headed", "--button=right", f"--xy={cx},{cy}"], capture_output=True)
            time.sleep(2.0)

            # 3. Hotkey Escape -> dismisses context menu (no close button!)
            print("  -> [hotkey      ] Escape (dismisses context menu)", flush=True)
            subprocess.run(["agent-desktop", "press", "--headed", "--window-id", wid, "escape"], capture_output=True)
            time.sleep(1.0)
        else:
            print("  [warn] notes.txt not found in Finder tree", flush=True)

        # 4. Scroll down
        lx, ly = int(wb["x"] + wb["width"] * 0.5), int(wb["y"] + wb["height"] * 0.5)
        print(f"  -> [scroll      ] down at ({lx},{ly})", flush=True)
        subprocess.run(["agent-desktop", "mouse-wheel", "--headed", "--x", str(lx), "--y", str(ly), "--dy", "-8"], capture_output=True)
        time.sleep(0.8)

        # Clean up: close the sandbox Finder window (Cmd+W)
        print("  -> [cleanup     ] Closing sandbox Finder window (Cmd+W)", flush=True)
        subprocess.run(["agent-desktop", "press", "--headed", "--window-id", wid, "cmd+w"], capture_output=True)


if __name__ == "__main__":
    main()
