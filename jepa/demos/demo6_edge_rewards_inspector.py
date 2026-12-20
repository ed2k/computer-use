#!/usr/bin/env python3
"""
Demo 6 (Read-Only): Microsoft Edge Rewards Dashboard Inspector with v4b YOLO-JEPA
=================================================================================
Strictly READ-ONLY inspector (does NOT click tasks or automate searches).

Attaches to an open Microsoft Edge window on `rewards.bing.com` (or opens it
when `--open` is passed), uses our 22.41 MB v4b YOLO-JEPA + Edge Accessibility
+ Apple Vision OCR to read the dashboard, and prints a structured breakdown of:
  - Current points / level / streak info visible on screen
  - Available earning categories (Daily Set, Search progress, More Activities, Offers)
  - Detected clickable activity cards and how each one earns points manually

Usage:
    # Inspect an already-open Microsoft Edge window on rewards.bing.com
    .venv/bin/python jepa/demos/demo6_edge_rewards_inspector.py

    # Open rewards.bing.com in Microsoft Edge first, then inspect
    .venv/bin/python jepa/demos/demo6_edge_rewards_inspector.py --open
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.tiny_jepa_20m import encode_tiled_2x2_192, load_tiny_20m_from_gguf

POINTS_RE = re.compile(r"(\+\s*\d+|\d+\s*/\s*\d+|\d{1,3}(?:,\d{3})+\s*(?:pts|points)?)", re.I)


def find_edge_window() -> Optional[Dict[str, Any]]:
    out = json.loads(subprocess.check_output(["agent-desktop", "list-windows"], text=True))
    wins = [
        w for w in out.get("data", [])
        if w.get("app_name") == "Microsoft Edge"
        and w.get("visible")
        and w.get("bounds", {}).get("width", 0) > 300
        and w.get("bounds", {}).get("height", 0) > 250
    ]
    if not wins:
        return None
    for w in wins:
        if "reward" in (w.get("title") or "").lower():
            return w
    acc = [w for w in wins if w.get("accessible")]
    return acc[0] if acc else wins[0]


def capture_rect(win_bounds: Dict[str, float]) -> Image.Image:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        p = tmp.name
    try:
        rx, ry = int(round(win_bounds["x"])), int(round(win_bounds["y"]))
        rw, rh = int(round(win_bounds["width"])), int(round(win_bounds["height"]))
        subprocess.run(["screencapture", "-x", "-R", f"{rx},{ry},{rw},{rh}", p], check=True, capture_output=True)
        return Image.open(p).convert("RGB")
    finally:
        if os.path.exists(p):
            os.remove(p)


def collect_a11y_texts(wid: str) -> List[Dict[str, Any]]:
    try:
        snap = json.loads(
            subprocess.check_output(
                ["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        )
    except Exception:
        return []

    items: List[Dict[str, Any]] = []
    seen = set()

    def walk(node):
        if not isinstance(node, dict):
            return
        name = (node.get("name") or "").strip()
        role = (node.get("role") or "").lower()
        b = node.get("bounds") or {}
        if name and len(name) >= 2 and name not in seen and role in ("link", "button", "heading", "statictext", "group"):
            seen.add(name)
            items.append({"text": name, "role": role, "bounds": b})
        for ch in node.get("children") or []:
            walk(ch)

    walk(snap.get("data", {}).get("tree"))
    return items


def run_ocr(im: Image.Image) -> List[str]:
    ocr_bin = REPO_ROOT / "jepa" / "vision_ocr_bin"
    if not ocr_bin.is_file():
        return []
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        p = tmp.name
    try:
        im.save(p)
        raw = subprocess.check_output([str(ocr_bin), p], text=True, timeout=12, stderr=subprocess.DEVNULL)
        return [str(it.get("text", "")).strip() for it in json.loads(raw or "[]") if str(it.get("text", "")).strip()]
    except Exception:
        return []
    finally:
        if os.path.exists(p):
            os.remove(p)


def classify_reward_items(texts: List[str]) -> Dict[str, List[str]]:
    buckets: Dict[str, List[str]] = {
        "balance_and_streak": [],
        "daily_set_and_quizzes": [],
        "search_and_browse": [],
        "offers_and_activities": [],
    }
    for t in texts:
        low = t.lower()
        if any(k in low for k in ("available points", "streak", "level ", "today's points", "lifetime")):
            buckets["balance_and_streak"].append(t)
        elif any(k in low for k in ("daily set", "quiz", "poll", "trivia", "supersonic", "this or that")):
            buckets["daily_set_and_quizzes"].append(t)
        elif any(k in low for k in ("pc search", "mobile search", "edge bonus", "bing search", "search to earn")):
            buckets["search_and_browse"].append(t)
        elif POINTS_RE.search(t) or any(k in low for k in ("points", "pts", "earn", "punch card", "check in")):
            buckets["offers_and_activities"].append(t)
    return buckets


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only Microsoft Edge Rewards Dashboard Inspector (v4b YOLO-JEPA)")
    ap.add_argument("--open", action="store_true", help="Open https://rewards.bing.com in Microsoft Edge first")
    ap.add_argument("--save-viz", default=str(REPO_ROOT / "captures" / "demo6_edge_rewards.png"))
    ap.add_argument(
        "--gguf",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "macos_v4_yolo" / "gui-jepa-yolo-19m-macos-v4b-q8_0.gguf"),
    )
    args = ap.parse_args()

    if args.open:
        subprocess.run(["open", "-a", "Microsoft Edge", "https://rewards.bing.com"], check=False)
        time.sleep(3.0)

    win = find_edge_window()
    if not win:
        print("[edge-inspector] No visible Microsoft Edge window found. Open Edge (or pass --open) and retry.")
        return

    dev = torch.device("cpu")
    t0 = time.perf_counter()
    model, _, _ = load_tiny_20m_from_gguf(args.gguf, device=dev)
    print(f"[edge-inspector] Loaded v4b YOLO-JEPA in {(time.perf_counter()-t0)*1e3:.0f} ms")
    print(f"[edge-inspector] Inspecting Edge window: {win.get('title')!r} ({win['id']})\n")

    im = capture_rect(win["bounds"])
    h14, h28 = encode_tiled_2x2_192(model, im, dev)
    boxes, flags, _ = model.yolo_head.decode_boxes(h28, conf_thresh=0.25, iou_thresh=0.45, max_boxes=40)
    print(f"[yolo-jepa] Detected {boxes.size(0)} visual UI cards/controls on page (read-only)")

    a11y_items = collect_a11y_texts(win["id"])
    texts = [it["text"] for it in a11y_items]
    if len(texts) < 8:
        texts.extend(run_ocr(im))

    buckets = classify_reward_items(texts)

    print("\n================ MICROSOFT REWARDS BREAKDOWN (READ-ONLY) ================")
    for title, key in [
        ("Balance & Streak", "balance_and_streak"),
        ("Daily Set & Quizzes (click manually each day to keep streak)", "daily_set_and_quizzes"),
        ("Search & Edge Bonuses (normal Bing searches while signed in)", "search_and_browse"),
        ("Other Visible Point Offers / Activities", "offers_and_activities"),
    ]:
        print(f"\n[{title}]")
        vals = buckets[key]
        if not vals:
            print("  (none visible in current viewport — scroll down or sign in on rewards.bing.com)")
        else:
            for v in vals[:10]:
                print(f"  • {v[:95]}")

    if args.save_viz:
        vis = im.copy()
        draw = ImageDraw.Draw(vis)
        W, H = vis.size
        for i in range(boxes.size(0)):
            x0, y0, x1, y1 = boxes[i].tolist()
            draw.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline="#00FF88", width=3)
        Path(args.save_viz).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.save_viz)
        print(f"\n[edge-inspector] Saved annotated read-only overlay -> {args.save_viz}")


if __name__ == "__main__":
    main()
