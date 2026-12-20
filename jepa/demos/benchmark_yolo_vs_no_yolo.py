#!/usr/bin/env python3
"""
Head-to-Head Local CPU Benchmark: 18.28M All-in-One (No YOLO) vs. 18.65M v4b YOLO-JEPA
======================================================================================
Measures apples-to-apples on this Mac CPU:
  1. Model size (params & Q8_0 GGUF MB) and offline cold-load time
  2. Per-step latency breakdown (visual encode, box proposal, text+predictor+policy)
  3. Pure-pixel YOLO box coverage vs. macOS Accessibility (`agent-desktop snapshot`) boxes
  4. End-to-end 8-action + exact target accuracy (7 macOS desktop instructions)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import snapshot_to_jepa_step
from jepa.gui_jepa.actions import build_macos_candidate_actions
from jepa.tiny_jepa_20m import encode_tiled_2x2_192, load_tiny_20m_from_gguf
from monitor_app_chat import resolve_app_window


def box_iou_matrix(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    ix0 = torch.maximum(b1[:, None, 0], b2[None, :, 0])
    iy0 = torch.maximum(b1[:, None, 1], b2[None, :, 1])
    ix1 = torch.minimum(b1[:, None, 2], b2[None, :, 2])
    iy1 = torch.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
    a1 = (b1[:, 2] - b1[:, 0]).clamp(min=0) * (b1[:, 3] - b1[:, 1]).clamp(min=0)
    a2 = (b2[:, 2] - b2[:, 0]).clamp(min=0) * (b2[:, 3] - b2[:, 1]).clamp(min=0)
    return inter / (a1[:, None] + a2[None, :] - inter + 1e-6)


def capture_live_or_fallback(app_name: str = "Finder"):
    """Try live window capture + a11y snapshot; fall back cleanly if display is asleep."""
    try:
        win = resolve_app_window(app_name)
        wid, wb = win["id"], win["bounds"]
        t_a11y = time.perf_counter()
        snap = json.loads(
            subprocess.check_output(["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds"], text=True)
        )
        a11y_ms = (time.perf_counter() - t_a11y) * 1e3
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            p = tmp.name
        try:
            subprocess.run(["agent-desktop", "screenshot", "--window-id", wid, p], check=True, capture_output=True)
            im = Image.open(p).convert("RGB")
        finally:
            if os.path.exists(p):
                os.remove(p)
        step = snapshot_to_jepa_step(snap, window_bounds=wb, require_ref=False)
        return im, step, a11y_ms, f"Live {app_name} ({wid}, {im.size[0]}x{im.size[1]})"
    except Exception as e:
        img_p = sorted((REPO_ROOT / "captures").glob("*.png"))[0]
        im = Image.open(img_p).convert("RGB")
        return im, None, 0.0, f"Saved capture {img_p.name} ({im.size[0]}x{im.size[1]}; live skipped: {type(e).__name__})"


def run_action_suite(model, tok, h14, h28, dev):
    step = {
        "cand_bounds": torch.tensor([
            [0.25, 0.25, 0.45, 0.30],
            [0.25, 0.32, 0.45, 0.37],
            [0.25, 0.39, 0.45, 0.44],
            [0.70, 0.08, 0.90, 0.13],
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
    tests = [
        ("Open Finder", "open_app", None),
        ("Double-click reports_folder to open it", "double_click", "reports_folder"),
        ("Right-click notes.txt to open context menu", "right_click", "notes.txt"),
        ("Type report in Search box", "input_text", "Search"),
        ("Press Escape to dismiss the dialog", "hotkey", None),
        ("Scroll down the file list", "scroll", "down"),
        ("Wait for the page to finish loading", "wait", None),
    ]
    hits = 0
    times = []
    with torch.no_grad():
        for goal, exp_k, exp_t in tests:
            t0 = time.perf_counter()
            embs = model.encode_texts(tok, [goal] + step["cand_texts"], dev)
            sc, _, _ = model.score_candidates(h14, h28, acts, metas, step["cand_bounds"], step["cand_flags"], embs[0], embs[1:])
            times.append((time.perf_counter() - t0) * 1e3)
            j = int(sc.argmax().item())
            pk = metas[j]["kind"]
            pt = step["cand_texts"][metas[j]["cand"]] if metas[j].get("cand") is not None else (metas[j].get("dir") or "global")
            hits += int((pk == exp_k) and (exp_t is None or exp_t.lower() in pt.lower()))
    return hits, len(tests), sum(times) / len(times)


def main() -> None:
    dev = torch.device("cpu")
    ckpt_root = REPO_ROOT / "jepa" / "checkpoints"
    gguf_no_yolo = ckpt_root / "macos_all_in_one_19m" / "gui-jepa-all-in-one-19m-macos-q8_0.gguf"
    gguf_yolo = ckpt_root / "macos_v4_yolo" / "gui-jepa-yolo-19m-macos-v4b-q8_0.gguf"

    im, live_step, a11y_ms, src_desc = capture_live_or_fallback("Finder")
    print(f"[bench] Source: {src_desc} (a11y snapshot: {a11y_ms:.1f} ms)")

    results = {}
    for name, path in [("no_yolo_18.3m", gguf_no_yolo), ("with_yolo_v4b_18.7m", gguf_yolo)]:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        t0 = time.perf_counter()
        model, tok, meta = load_tiny_20m_from_gguf(path, device=dev)
        load_ms = (time.perf_counter() - t0) * 1e3
        n_params = sum(p.numel() for p in model.parameters()) / 1e6

        # Warmup + 3-run average visual encode
        _ = encode_tiled_2x2_192(model, im, dev)
        t_enc = time.perf_counter()
        for _ in range(3):
            h14, h28 = encode_tiled_2x2_192(model, im, dev)
        enc_ms = (time.perf_counter() - t_enc) * 1e3 / 3.0

        yolo_ms = 0.0
        n_yolo_boxes = 0
        iou30_cov = iou50_cov = None
        pure_pixel_policy_ms = 0.0
        if model.with_yolo_head:
            _ = model.yolo_head.decode_boxes(h28, conf_thresh=0.28, iou_thresh=0.45, max_boxes=32)
            t_y = time.perf_counter()
            for _ in range(5):
                y_boxes, y_flags, _ = model.yolo_head.decode_boxes(h28, conf_thresh=0.28, iou_thresh=0.45, max_boxes=32)
            yolo_ms = (time.perf_counter() - t_y) * 1e3 / 5.0
            n_yolo_boxes = y_boxes.size(0)

            # Time full pure-pixel policy pass on YOLO-proposed boxes (no text labels!)
            y_acts, y_metas = build_macos_candidate_actions({"cand_bounds": y_boxes, "cand_flags": y_flags}, include_double_right=False)
            t_p = time.perf_counter()
            with torch.no_grad():
                g_emb = model.encode_texts(tok, ["Click Search button"], dev)[0]
                _ = model.score_candidates(h14, h28, y_acts, y_metas, y_boxes, y_flags, g_emb, None)
            pure_pixel_policy_ms = (time.perf_counter() - t_p) * 1e3

            if live_step is not None and live_step["cand_bounds"].size(0) > 0 and n_yolo_boxes > 0:
                gt_b = live_step["cand_bounds"]
                # Filter to compact visible UI elements (area < 0.35)
                areas = (gt_b[:, 2] - gt_b[:, 0]) * (gt_b[:, 3] - gt_b[:, 1])
                gt_b = gt_b[areas < 0.35]
                if gt_b.size(0) > 0:
                    ious = box_iou_matrix(gt_b, y_boxes).max(dim=1).values
                    iou30_cov = float((ious >= 0.30).float().mean().item())
                    iou50_cov = float((ious >= 0.50).float().mean().item())

        hits, tot, policy_ms = run_action_suite(model, tok, h14, h28, dev)
        results[name] = {
            "params_m": round(n_params, 2),
            "gguf_mb": round(size_mb, 2),
            "load_ms": round(load_ms, 1),
            "encode_ms": round(enc_ms, 1),
            "box_ms": round(yolo_ms if model.with_yolo_head else a11y_ms, 1),
            "policy_ms": round(policy_ms, 1),
            "total_step_ms": round(enc_ms + (yolo_ms if model.with_yolo_head else a11y_ms) + policy_ms, 1),
            "pure_pixel_policy_ms": round(pure_pixel_policy_ms, 1),
            "n_yolo_boxes": n_yolo_boxes,
            "live_a11y_iou30": round(iou30_cov * 100, 1) if iou30_cov is not None else None,
            "live_a11y_iou50": round(iou50_cov * 100, 1) if iou50_cov is not None else None,
            "action_suite": f"{hits}/{tot} ({hits/tot*100:.1f}%)",
        }

    print("\n=== BENCHMARK SUMMARY (Intel Mac CPU) ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
