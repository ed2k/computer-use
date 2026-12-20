#!/usr/bin/env python3
"""
Inspect Screen Around Mouse with 22M Student GUI-JEPA
=====================================================
1. Reads the current macOS mouse cursor coordinates (mx, my) via CoreGraphics.
2. Captures a square region around the mouse (default: 448x448 pt).
3. Runs the 22M v2 DINO+SADL Student GUI-JEPA encoder (~30 ms on CPU) to produce
   a 14x14 patch latent map (196 x 1024).
4. Scores a set of UI/action probes at the cursor ROI using GUI-JEPA's
   `LatentPredictor` + `StructuralHead` (with optional macOS `desktop_heads.pt`)
   and prints:
     - Cursor coordinates & capture box
     - 14x14 ASCII patch-salience heatmap (with cursor crosshair)
     - Center-patch similarity & salient patch stats
     - Top ranked UI/action inferences at the mouse location
     - Optional side-by-side visualization PNG (`captures/mouse_jepa_infer.png`)

Usage:
    # Single capture around current mouse cursor
    .venv/bin/python jepa/inspect_around_mouse.py --once

    # Ask custom instructions/probes at the mouse location
    .venv/bin/python jepa/inspect_around_mouse.py --once \
        --probes "Click Search" "Click Send button" "Type message" "Open chat"

    # Continuous watch mode (updates every 1.5s as you move the mouse)
    .venv/bin/python jepa/inspect_around_mouse.py --watch --interval 1.5
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.gguf_loader import load_gui_jepa_from_gguf, load_student_from_gguf
from jepa.gui_jepa.actions import (
    A_DIM,
    KINDS,
    MACOS_KINDS,
    encode_action,
    encode_macos_action,
)
from jepa.gui_jepa.models import StructuralHead
from jepa.gui_jepa.roi import roi_pool

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

DEFAULT_PROBES = [
    "Click button",
    "Double-click to open",
    "Right-click for context menu",
    "Type text here",
    "Press Enter or Cmd+C hotkey",
    "Scroll down",
    "Open Finder app",
    "Wait for loading",
    "Click search bar",
    "Click menu or tab",
]


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


def get_mouse_position() -> Tuple[int, int]:
    """Read current macOS global mouse coordinates via CoreGraphics."""
    cg = ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/Frameworks/CoreGraphics.framework/CoreGraphics"
    )
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg.CGEventCreate.restype = ctypes.c_void_p
    cg.CGEventCreate.argtypes = [ctypes.c_void_p]
    cg.CGEventGetLocation.restype = _CGPoint
    cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
    cf.CFRelease.argtypes = [ctypes.c_void_p]

    ev = cg.CGEventCreate(None)
    pt = cg.CGEventGetLocation(ev)
    cf.CFRelease(ev)
    return int(round(pt.x)), int(round(pt.y))


def get_main_display_size() -> Tuple[int, int]:
    cg = ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/Frameworks/CoreGraphics.framework/CoreGraphics"
    )
    cg.CGMainDisplayID.restype = ctypes.c_uint32
    cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
    cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
    cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
    cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
    did = cg.CGMainDisplayID()
    return int(cg.CGDisplayPixelsWide(did)), int(cg.CGDisplayPixelsHigh(did))


def capture_around_mouse(box_size: int = 448) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int, int, int], Tuple[float, float]]:
    """Capture a `box_size x box_size` screenshot region centered on the mouse cursor.

    Returns:
        (PIL.Image, (mx, my), (rx, ry, rw, rh), (rel_mx, rel_my))
        where `(rel_mx, rel_my)` is the cursor's normalized `[0, 1]` position inside the crop.
    """
    mx, my = get_mouse_position()
    sw, sh = get_main_display_size()
    half = box_size // 2
    rx = max(0, min(sw - box_size, mx - half))
    ry = max(0, min(sh - box_size, my - half))
    rw = min(box_size, sw - rx)
    rh = min(box_size, sh - ry)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ["screencapture", "-x", "-R", f"{rx},{ry},{rw},{rh}", tmp_path],
            check=True,
            capture_output=True,
        )
        im = Image.open(tmp_path).convert("RGB")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    rel_x = max(0.0, min(1.0, (mx - rx) / max(1, rw)))
    rel_y = max(0.0, min(1.0, (my - ry) / max(1, rh)))
    return im, (mx, my), (rx, ry, rw, rh), (rel_x, rel_y)


def run_vision_ocr(im: Image.Image, rel_x: float, rel_y: float) -> List[Dict]:
    """Run macOS Apple Vision OCR on the captured crop around the mouse.

    Uses the compiled `jepa/vision_ocr_bin` binary (~150 ms) if available,
    falling back to `swift vision_ocr.swift`.
    """
    ocr_bin = REPO_ROOT / "jepa" / "vision_ocr_bin"
    swift_script = REPO_ROOT / "vision_ocr.swift"
    if ocr_bin.is_file():
        cmd_prefix = [str(ocr_bin)]
    elif swift_script.is_file():
        cmd_prefix = ["swift", str(swift_script)]
    else:
        return []

    w, h = im.size
    cx, cy = rel_x * w, rel_y * h
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        im.save(tmp_path)
        res = subprocess.run(
            cmd_prefix + [tmp_path],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        raw_items = json.loads(res.stdout.strip())
    except Exception:
        return []
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    out = []
    for it in raw_items:
        bx, by, bw, bh = float(it["x"]), float(it["y"]), float(it["w"]), float(it["h"])
        # Distance from cursor to nearest point on the OCR box (0 if cursor is inside the text box)
        dx = max(bx - cx, 0.0, cx - (bx + bw))
        dy = max(by - cy, 0.0, cy - (by + bh))
        dist = math.hypot(dx, dy)
        out.append(
            {
                "text": str(it["text"]).strip(),
                "dist_px": round(dist, 1),
                "under_cursor": dist <= 12.0,
                "norm_box": [
                    max(0.0, min(1.0, bx / max(1, w))),
                    max(0.0, min(1.0, by / max(1, h))),
                    max(0.0, min(1.0, (bx + bw) / max(1, w))),
                    max(0.0, min(1.0, (by + bh) / max(1, h))),
                ],
                "confidence": round(float(it.get("confidence", 0.0)), 2),
            }
        )
    out.sort(key=lambda d: d["dist_px"])
    return out


def render_ascii_heatmap(norms_14x14: np.ndarray, rel_x: float, rel_y: float) -> str:
    """Render a 14x14 ASCII salience grid with `@` at the cursor's patch."""
    ramp = " .:-=+*#%@"
    lo, hi = float(norms_14x14.min()), float(norms_14x14.max())
    norm01 = (norms_14x14 - lo) / max(hi - lo, 1e-6)
    cr = min(13, max(0, int(rel_y * 14)))
    cc = min(13, max(0, int(rel_x * 14)))

    lines = ["  ┌" + "──" * 14 + "┐"]
    for r in range(14):
        row_chars = []
        for c in range(14):
            if r == cr and c == cc:
                row_chars.append("++")
            else:
                ch = ramp[min(len(ramp) - 1, int(norm01[r, c] * (len(ramp) - 1)))]
                row_chars.append(ch * 2)
        lines.append("  │" + "".join(row_chars) + "│")
    lines.append("  └" + "──" * 14 + "┘  (++ = mouse cursor)")
    return "\n".join(lines)


def save_visualization(
    im: Image.Image,
    norms_14x14: np.ndarray,
    rel_x: float,
    rel_y: float,
    out_path: Path,
) -> None:
    """Save a side-by-side image: [captured region w/ crosshair | 14x14 JEPA salience heatmap]."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left = im.resize((336, 336), Image.BICUBIC)
    draw = ImageDraw.Draw(left)
    cx, cy = int(rel_x * 336), int(rel_y * 336)
    draw.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), outline=(255, 60, 60), width=2)
    draw.line((cx - 18, cy, cx + 18, cy), fill=(255, 60, 60), width=2)
    draw.line((cx, cy - 18, cx, cy + 18), fill=(255, 60, 60), width=2)

    lo, hi = float(norms_14x14.min()), float(norms_14x14.max())
    n01 = (norms_14x14 - lo) / max(hi - lo, 1e-6)
    r = np.clip(n01 * 2.0, 0.0, 1.0)
    g = np.clip((n01 - 0.35) * 1.6, 0.0, 1.0)
    b = np.clip(1.0 - np.abs(n01 - 0.35) * 2.2, 0.0, 1.0)
    heat = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    heat_img = Image.fromarray(heat).resize((336, 336), Image.BICUBIC)
    right = Image.blend(im.resize((336, 336), Image.BICUBIC), heat_img, alpha=0.55)

    canvas = Image.new("RGB", (336 * 2 + 8, 336), (20, 22, 28))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (344, 0))
    canvas.save(out_path)


def make_hud_preview(
    im: Image.Image,
    norms_14x14: np.ndarray,
    rel_x: float,
    rel_y: float,
    tile_size: int = 190,
) -> Image.Image:
    """Build a compact side-by-side PIL image for the floating bottom-right HUD."""
    left = im.resize((tile_size, tile_size), Image.BICUBIC)
    draw = ImageDraw.Draw(left)
    cx, cy = int(rel_x * tile_size), int(rel_y * tile_size)
    draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), outline=(255, 65, 65), width=2)
    draw.line((cx - 14, cy, cx + 14, cy), fill=(255, 65, 65), width=2)
    draw.line((cx, cy - 14, cx, cy + 14), fill=(255, 65, 65), width=2)

    lo, hi = float(norms_14x14.min()), float(norms_14x14.max())
    n01 = (norms_14x14 - lo) / max(hi - lo, 1e-6)
    r = np.clip(n01 * 2.0, 0.0, 1.0)
    g = np.clip((n01 - 0.35) * 1.6, 0.0, 1.0)
    b = np.clip(1.0 - np.abs(n01 - 0.35) * 2.2, 0.0, 1.0)
    heat = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    heat_img = Image.fromarray(heat).resize((tile_size, tile_size), Image.BICUBIC)
    right = Image.blend(im.resize((tile_size, tile_size), Image.BICUBIC), heat_img, alpha=0.55)

    canvas = Image.new("RGB", (tile_size * 2 + 6, tile_size), (18, 20, 26))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (tile_size + 6, 0))
    return canvas


def run_hud(args, student: torch.nn.Module, bundle: dict, dev: torch.device) -> None:
    """Run an always-on-top floating HUD pinned to the bottom-right corner of the screen."""
    import queue
    import threading
    import tkinter as tk
    from PIL import ImageTk

    sw, sh = get_main_display_size()
    win_w, win_h = 412, 540
    pos_x = max(0, sw - win_w - 16)
    pos_y = max(0, sh - win_h - 48)

    root = tk.Tk()
    mode_lbl = "Teacher 303M" if getattr(args, "use_teacher", False) else "Student 22M"
    root.title(f"GUI-JEPA Mouse Inspector ({mode_lbl})")
    root.configure(bg="#11141a")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")

    # Header bar
    hdr = tk.Frame(root, bg="#181c24", padx=10, pady=6)
    hdr.pack(fill="x")
    status_var = tk.StringVar(value="Move mouse anywhere on screen...")
    tk.Label(
        hdr, textvariable=status_var, bg="#181c24", fg="#58a6ff",
        font=("Menlo", 10, "bold"), anchor="w"
    ).pack(side="left", fill="x", expand=True)

    paused = {"value": False}
    pause_btn = tk.Button(hdr, text="Pause", width=6, font=("Helvetica", 10))

    def toggle_pause():
        paused["value"] = not paused["value"]
        pause_btn.config(text="Resume" if paused["value"] else "Pause")

    pause_btn.config(command=toggle_pause)
    pause_btn.pack(side="right", padx=(6, 0))

    # Live crop + JEPA heatmap preview
    img_label = tk.Label(root, bg="#11141a", pady=6)
    img_label.pack()
    photo_ref = {"img": None}

    # Optional live query bar
    q_frame = tk.Frame(root, bg="#11141a", padx=10, pady=2)
    q_frame.pack(fill="x")
    tk.Label(q_frame, text="Query:", bg="#11141a", fg="#8b949e", font=("Helvetica", 10)).pack(side="left")
    query_var = tk.StringVar(value=args.query or "")
    tk.Entry(
        q_frame, textvariable=query_var, bg="#1c212b", fg="#e6edf3",
        insertbackground="#e6edf3", relief="flat", font=("Helvetica", 11)
    ).pack(side="left", fill="x", expand=True, padx=(6, 0))

    # Text output box (controls + OCR text)
    out_box = tk.Text(
        root, bg="#161a22", fg="#e6edf3", font=("Menlo", 10),
        relief="flat", padx=8, pady=6, wrap="word", state="disabled"
    )
    out_box.pack(fill="both", expand=True, padx=10, pady=(6, 10))
    out_box.tag_config("hdr", foreground="#79c0ff", font=("Menlo", 10, "bold"))
    out_box.tag_config("hi", foreground="#3fb950", font=("Menlo", 10, "bold"))
    out_box.tag_config("muted", foreground="#8b949e")

    result_q: "queue.Queue" = queue.Queue(maxsize=1)
    stop_ev = threading.Event()

    def worker():
        while not stop_ev.is_set():
            if paused["value"]:
                time.sleep(0.15)
                continue
            try:
                mx, my = get_mouse_position()
                # Skip capturing when cursor is over the HUD itself
                if pos_x <= mx <= pos_x + win_w and pos_y <= my <= pos_y + win_h:
                    time.sleep(0.2)
                    continue

                im, (mx, my), (rx, ry, rw, rh), (rel_x, rel_y) = capture_around_mouse(args.box_size)
                res = infer_at_cursor(im, rel_x, rel_y, student, bundle, args.probes, dev)
                ocr_items = [] if args.no_ocr else run_vision_ocr(im, rel_x, rel_y)

                q_txt = query_var.get().strip()
                q_ranked = []
                if q_txt and ocr_items:
                    with torch.no_grad():
                        ce = bundle["matcher"](q_txt, [it["text"] for it in ocr_items]).float().cpu().tolist()
                    q_ranked = sorted(zip(ce, ocr_items), key=lambda t: t[0], reverse=True)[:4]

                preview = make_hud_preview(im, res["norms"], rel_x, rel_y, tile_size=190)
                if args.save_viz:
                    save_visualization(im, res["norms"], rel_x, rel_y, Path(args.save_viz))

                payload = {
                    "mx": mx, "my": my, "res": res,
                    "ocr": ocr_items, "query": q_txt, "q_ranked": q_ranked,
                    "preview": preview,
                }
                while not result_q.empty():
                    try:
                        result_q.get_nowait()
                    except queue.Empty:
                        break
                result_q.put(payload)
            except Exception as exc:
                while not result_q.empty():
                    try:
                        result_q.get_nowait()
                    except queue.Empty:
                        break
                result_q.put({"error": str(exc)})

            stop_ev.wait(max(0.2, args.interval))

    def poll_ui():
        # Keep window pinned at bottom-right & always on top
        root.attributes("-topmost", True)
        try:
            payload = result_q.get_nowait()
        except queue.Empty:
            root.after(120, poll_ui)
            return

        if "error" in payload:
            status_var.set(f"Error: {payload['error'][:45]}")
        else:
            res = payload["res"]
            status_var.set(
                f"Mouse ({payload['mx']},{payload['my']}) | JEPA {res['enc_ms']:.0f}ms | {len(payload['ocr'])} text"
            )
            photo = ImageTk.PhotoImage(payload["preview"])
            photo_ref["img"] = photo
            img_label.config(image=photo)

            out_box.config(state="normal")
            out_box.delete("1.0", "end")

            out_box.insert("end", "TOP CONTROLS / ACTIONS\n", "hdr")
            for rank, (sc, probe) in enumerate(res["probe_scores"][:4], 1):
                tag = "hi" if rank == 1 else ""
                out_box.insert("end", f"  #{rank} ({sc:+5.2f}) {probe}\n", tag)

            out_box.insert("end", "\nTEXT AROUND MOUSE\n", "hdr")
            if not payload["ocr"]:
                out_box.insert("end", "  (no text detected)\n", "muted")
            else:
                for it in payload["ocr"][:7]:
                    if it["under_cursor"]:
                        out_box.insert("end", f"  * {it['text']}  [CURSOR]\n", "hi")
                    else:
                        out_box.insert("end", f"  • {it['text']} ({it['dist_px']:.0f}px)\n")

            if payload["q_ranked"]:
                out_box.insert("end", f"\nQUERY MATCH: \"{payload['query']}\"\n", "hdr")
                for rank, (sc, it) in enumerate(payload["q_ranked"][:3], 1):
                    out_box.insert("end", f"  #{rank} ({sc:+5.2f}) {it['text']}\n", "hi" if rank == 1 else "")

            out_box.config(state="disabled")

        root.after(120, poll_ui)

    def on_close():
        stop_ev.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.bind("<Escape>", lambda _e: on_close())

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    root.after(150, poll_ui)
    root.mainloop()


@torch.no_grad()
def infer_at_cursor(
    im: Image.Image,
    rel_x: float,
    rel_y: float,
    student: torch.nn.Module,
    bundle: dict,
    probes: List[str],
    dev: torch.device,
):
    t0 = time.perf_counter()
    x_im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
    x = ((torch.from_numpy(np.array(x_im)).permute(2, 0, 1).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(dev)

    feats = student.forward_features(x)
    if feats.dim() == 3 and feats.size(1) == 197:
        feats = feats[:, 1:, :]
    z_t = feats[0]  # (196, 1024)
    enc_ms = (time.perf_counter() - t0) * 1e3

    # 14x14 patch salience (L2 norm) & similarity to cursor patch
    norms = z_t.float().norm(dim=-1).cpu().numpy().reshape(14, 14)
    cr = min(13, max(0, int(rel_y * 14)))
    cc = min(13, max(0, int(rel_x * 14)))
    cursor_patch = z_t[cr * 14 + cc]
    sim_to_cursor = F.cosine_similarity(z_t, cursor_patch.unsqueeze(0), dim=-1).cpu().numpy().reshape(14, 14)

    # Small ROI box around cursor (18% width/height of the 448x448 crop ≈ 80x80 pt)
    r_half = 0.09
    cursor_box = [
        max(0.0, rel_x - r_half),
        max(0.0, rel_y - r_half),
        min(1.0, rel_x + r_half),
        min(1.0, rel_y + r_half),
    ]
    roi_feat = roi_pool(z_t.cpu(), cursor_box).to(dev)

    use_macos_actions = bool(bundle.get("macos_action_space", False))
    use_action_cond = bool(getattr(bundle["wm_head"], "use_action_cond", False))

    if use_macos_actions:
        z_glob_mean = z_t.mean(0)
        act_specs = [
            ("click", encode_macos_action("click", rel_x, rel_y), roi_feat, True),
            ("double_click", encode_macos_action("double_click", rel_x, rel_y), roi_feat, True),
            ("right_click", encode_macos_action("right_click", rel_x, rel_y), roi_feat, True),
            ("input_text", encode_macos_action("input_text", rel_x, rel_y), roi_feat, True),
            ("hotkey", encode_macos_action("hotkey"), z_glob_mean, False),
            ("scroll", encode_macos_action("scroll", 0.5, 0.5, "down"), z_glob_mean, False),
            ("open_app", encode_macos_action("open_app"), z_glob_mean, False),
            ("wait", encode_macos_action("wait"), z_glob_mean, False),
        ]
        raw_acts = torch.stack([s[1] for s in act_specs], dim=0).to(dev)
        acts_full = torch.cat([raw_acts, torch.stack([s[2] for s in act_specs], dim=0).to(dev)], dim=-1)
        N = len(act_specs)
        z_pred = z_t.unsqueeze(0) + bundle["predictor"](z_t.unsqueeze(0).expand(N, -1, -1), acts_full)
        roi_preds = torch.stack(
            [
                (0.5 * roi_pool(z_pred[i], cursor_box) + 0.5 * roi_feat) if act_specs[i][3] else z_pred[i].mean(0)
                for i in range(N)
            ]
        )
        glob_preds = z_pred.mean(1)
        hv = torch.zeros(A_DIM + ED, device=dev)

        probe_scores = []
        for p in probes:
            pl = p.lower()
            if "double" in pl:
                kind = "double_click"
            elif "right" in pl or "context menu" in pl:
                kind = "right_click"
            elif "type" in pl or "input" in pl or "enter text" in pl:
                kind = "input_text"
            elif "hotkey" in pl or "cmd+" in pl or "press " in pl or "shortcut" in pl:
                kind = "hotkey"
            elif "scroll" in pl:
                kind = "scroll"
            elif "open " in pl and ("app" in pl or "finder" in pl or "switch" in pl):
                kind = "open_app"
            elif "wait" in pl:
                kind = "wait"
            else:
                kind = "click"
            a_i = MACOS_KINDS.index(kind)
            g_emb = bundle["clip"].encode([p])[0].to(dev)
            cond = torch.cat([g_emb, hv]).unsqueeze(0)
            sc = bundle["wm_head"](
                roi_preds[a_i : a_i + 1],
                glob_preds[a_i : a_i + 1],
                cond,
                torch.tensor([a_i], device=dev),
                act_vecs=raw_acts[a_i : a_i + 1] if use_action_cond else None,
            ).float().item()
            probe_scores.append((sc, f"[{kind}] {p}"))
    else:
        # Legacy AndroidControl 3-action path
        click_act = torch.cat([encode_action("click", rel_x, rel_y).to(dev), roi_feat], dim=-1)
        type_act = torch.cat([encode_action("input_text", rel_x, rel_y).to(dev), roi_feat], dim=-1)
        scroll_act = torch.cat([encode_action("scroll", 0.5, 0.5, "down").to(dev), torch.zeros_like(roi_feat)], dim=-1)
        acts_3 = torch.stack([click_act, type_act, scroll_act], dim=0)  # (3, A_DIM+ED)

        z_pred = z_t.unsqueeze(0) + bundle["predictor"](z_t.unsqueeze(0).expand(3, -1, -1), acts_3)
        roi_preds = torch.stack(
            [
                roi_pool(z_pred[0], cursor_box),
                roi_pool(z_pred[1], cursor_box),
                z_pred[2].mean(0),
            ]
        )
        glob_preds = z_pred.mean(1)
        hv = torch.zeros(A_DIM + ED, device=dev)

        probe_scores = []
        for p in probes:
            pl = p.lower()
            if "scroll" in pl:
                a_i, k_id = 2, KINDS.index("scroll")
            elif "type" in pl or "input" in pl or "enter text" in pl:
                a_i, k_id = 1, KINDS.index("input_text")
            else:
                a_i, k_id = 0, KINDS.index("click")

            g_emb = bundle["clip"].encode([p])[0].to(dev)
            cond = torch.cat([g_emb, hv]).unsqueeze(0)
            sc = bundle["wm_head"](
                roi_preds[a_i : a_i + 1],
                glob_preds[a_i : a_i + 1],
                cond,
                torch.tensor([k_id], device=dev),
            ).float().item()
            probe_scores.append((sc, p))

    probe_scores.sort(key=lambda t: t[0], reverse=True)
    total_ms = (time.perf_counter() - t0) * 1e3
    return {
        "enc_ms": enc_ms,
        "total_ms": total_ms,
        "norms": norms,
        "sim_to_cursor": sim_to_cursor,
        "cursor_norm": float(norms[cr, cc]),
        "mean_norm": float(norms.mean()),
        "similar_patch_frac": float((sim_to_cursor > 0.7).mean()),
        "probe_scores": probe_scores,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture screen around mouse and show GUI-JEPA inference.")
    ap.add_argument("--box-size", type=int, default=448, help="Capture square size in points around mouse (default: 448)")
    ap.add_argument("--once", action="store_true", help="Capture once and exit")
    ap.add_argument("--watch", action="store_true", help="Continuously capture around mouse in terminal")
    ap.add_argument("--hud", action="store_true", help="Open an always-on-top floating HUD at bottom-right corner")
    ap.add_argument("--interval", type=float, default=1.5, help="Seconds between captures in --watch/--hud mode")
    ap.add_argument("--probes", nargs="+", default=DEFAULT_PROBES, help="Probes/instructions to score at cursor")
    ap.add_argument("--no-ocr", action="store_true", help="Skip Apple Vision OCR text extraction around mouse")
    ap.add_argument("--query", default=None, help="Optional instruction to score against OCR text targets via JEPA")
    ap.add_argument(
        "--use-teacher",
        action="store_true",
        help="Use the 303M ViT-L/16 teacher encoder + original teacher heads instead of the 22M student",
    )
    ap.add_argument(
        "--student-gguf",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "macos_v3" / "gui-jepa-student-22m-macos-v3-q8_0.gguf"),
    )
    ap.add_argument(
        "--gguf",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "gui-jepa-q8_0.gguf"),
    )
    ap.add_argument(
        "--desktop-heads",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "macos_v3" / "macos_desktop_actions_v3.pt"),
        help="Optional macOS-adapted desktop heads checkpoint",
    )
    ap.add_argument(
        "--save-viz",
        default=str(REPO_ROOT / "captures" / "mouse_jepa_infer.png"),
        help="Path to save side-by-side crop + JEPA heatmap PNG (pass '' to disable)",
    )
    args = ap.parse_args()

    dev = torch.device("cpu")
    t_load = time.perf_counter()
    if args.use_teacher:
        print("[info] Loading 303M ViT-L/16 Teacher + GUI-JEPA heads (CPU)...", flush=True)
        bundle = load_gui_jepa_from_gguf(args.gguf, device=dev)
        encoder = bundle["vit"]
    else:
        print(f"[info] Loading 22M macOS v3 Student ({Path(args.student_gguf).name}) + GUI-JEPA heads (CPU)...", flush=True)
        encoder = load_student_from_gguf(args.student_gguf, device=dev)
        bundle = load_gui_jepa_from_gguf(args.gguf, device=dev)
        if args.desktop_heads and Path(args.desktop_heads).is_file():
            dh = torch.load(args.desktop_heads, map_location=dev)
            if dh.get("action_space", "").startswith("macos_"):
                nk = len(dh.get("kinds", MACOS_KINDS))
                use_ac = bool(dh.get("use_action_cond", False))
                new_head = StructuralHead(
                    cond_extra=A_DIM + ED, num_kinds=nk, use_action_cond=use_ac, action_dim=A_DIM
                ).to(dev)
                new_head.load_state_dict(dh["wm_head"])
                new_head.eval()
                bundle["wm_head"] = new_head
                bundle["macos_action_space"] = True
                print(
                    f"[info] Applied {Path(args.desktop_heads).name} "
                    f"(action_space={dh.get('action_space')}, val_acc={dh.get('val_after_acc', 0)*100:.1f}%, "
                    f"kind_acc={dh.get('val_kind_acc', 0)*100:.1f}%)",
                    flush=True,
                )
            else:
                bundle["wm_head"].load_state_dict(dh["wm_head"])
                print(f"[info] Applied {Path(args.desktop_heads).name} (val_acc={dh.get('val_after_acc', 0)*100:.1f}%)", flush=True)
    print(f"[info] Ready in {time.perf_counter() - t_load:.2f}s\n", flush=True)

    if args.hud:
        run_hud(args, encoder, bundle, dev)
        return

    run_once = args.once or (not args.watch)
    try:
        while True:
            im, (mx, my), (rx, ry, rw, rh), (rel_x, rel_y) = capture_around_mouse(args.box_size)
            res = infer_at_cursor(im, rel_x, rel_y, encoder, bundle, args.probes, dev)

            print("=" * 72)
            print(
                f"Mouse: ({mx}, {my}) | Crop: ({rx}, {ry}, {rw}x{rh}) | "
                f"Encode: {res['enc_ms']:.1f} ms | Total: {res['total_ms']:.1f} ms"
            )
            print(
                f"Cursor patch norm: {res['cursor_norm']:.2f} (crop mean={res['mean_norm']:.2f}) | "
                f"Coherent region (>0.7 cos): {res['similar_patch_frac']*100:.1f}% of crop"
            )
            print("=" * 72)
            print("14x14 JEPA Patch Salience Map:")
            print(render_ascii_heatmap(res["norms"], rel_x, rel_y))
            print("\nTop Inferred UI Probes at Mouse Cursor:")
            for rank, (sc, probe) in enumerate(res["probe_scores"][:6], 1):
                print(f"  #{rank} (score={sc:+6.2f})  {probe}")

            if not args.no_ocr:
                t_ocr = time.perf_counter()
                ocr_items = run_vision_ocr(im, rel_x, rel_y)
                ocr_ms = (time.perf_counter() - t_ocr) * 1e3
                print(f"\nText Around Mouse (Apple Vision OCR, {len(ocr_items)} lines in {ocr_ms:.0f} ms):")
                if not ocr_items:
                    print("  (No readable text detected in crop)")
                else:
                    for item in ocr_items[:10]:
                        tag = " <-- UNDER CURSOR" if item["under_cursor"] else f" ({item['dist_px']:.0f}px away)"
                        print(f"  • {item['text']}{tag}")

                    if args.query:
                        texts = [it["text"] for it in ocr_items]
                        with torch.no_grad():
                            ce = bundle["matcher"](args.query, texts).float().cpu().tolist()
                        ranked = sorted(zip(ce, ocr_items), key=lambda t: t[0], reverse=True)
                        print(f"\nJEPA Matcher Ranking for query \"{args.query}\":")
                        for rank, (sc, it) in enumerate(ranked[:5], 1):
                            print(f"  #{rank} (score={sc:+6.2f})  {it['text']}")

            if args.save_viz:
                save_visualization(im, res["norms"], rel_x, rel_y, Path(args.save_viz))
                print(f"\nSaved visual overlay -> {args.save_viz}")

            if run_once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped mouse JEPA inspector.")


if __name__ == "__main__":
    main()
