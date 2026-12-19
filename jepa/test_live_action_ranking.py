#!/usr/bin/env python3
"""
Live GUI-JEPA Action Ranking Demo (Dry-Run)
===========================================
Captures a live macOS window via `agent-desktop` (screenshot + accessibility
snapshot with bounds), encodes the screenshot with the frozen GUI-JEPA ViT-L/16
encoder, scores every enumerated candidate action against one or more natural-
language instructions, applies the type-gated ClickReranker, and prints the
top-k ranked `agent-desktop` actions (without executing them).

Usage:
    .venv/bin/python jepa/test_live_action_ranking.py \
        --app WeChat \
        --instructions "Click the Search box" "Open Chat History" "Open Contacts"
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
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import map_selected_action_to_ref, snapshot_to_jepa_step
from jepa.gui_jepa.actions import A_DIM, build_candidate_actions, kind_id
from jepa.gui_jepa.clip_text import CLIPTextEncoder
from jepa.gui_jepa.models import (
    CrossEncoderMatcher,
    DEFAULT_MATCHER,
    LatentPredictor,
    StructuralHead,
    load_encoder,
)
from jepa.gui_jepa.rankers import load_reranker, rerank_click
from jepa.gui_jepa.roi import batch_roi, roi_pool

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def resolve_window(app_name: Optional[str] = None, window_id: Optional[str] = None) -> Dict[str, Any]:
    wins = json.loads(subprocess.check_output(["agent-desktop", "list-windows"], text=True))["data"]
    if window_id:
        for w in wins:
            if w.get("id") == window_id:
                return w
        raise RuntimeError(f"Window ID '{window_id}' not found")

    cands = [w for w in wins if w.get("accessible") and (w.get("bounds") or {}).get("width", 0) >= 400]
    if app_name:
        matched = [w for w in cands if app_name.lower() in (w.get("app_name") or "").lower()]
        if matched:
            cands = matched
    if not cands:
        raise RuntimeError(f"No accessible window found (app={app_name})")
    cands.sort(
        key=lambda w: (
            bool(w.get("visible")),
            bool(w.get("is_focused")),
            float((w.get("bounds") or {}).get("width", 0)) * float((w.get("bounds") or {}).get("height", 0)),
        ),
        reverse=True,
    )
    return cands[0]


def pick_device(requested: Optional[str] = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_action(step: Dict[str, Any], metas: List[Dict[str, Any]], idx: int) -> str:
    kind, ref_id, meta = map_selected_action_to_ref(step, metas, idx)
    if kind in ("click", "input_text"):
        ci = meta["cand"]
        label = step["cand_texts"][ci]
        return f"{kind:10s} {ref_id or '':18s} ({meta['cx']:.2f}, {meta['cy']:.2f})  {label[:65]}"
    if kind == "scroll":
        return f"scroll     {'':18s} dir={meta['dir']}"
    return f"{kind:10s}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Dry-run GUI-JEPA action ranking on a live macOS window.")
    ap.add_argument("--app", default="WeChat", help="Target app name (default: WeChat)")
    ap.add_argument("--window-id", default=None, help="Optional explicit agent-desktop window ID")
    ap.add_argument(
        "--ckpt-root",
        default=str(REPO_ROOT / "jepa" / "checkpoints"),
        help="Path to downloaded LilCC/GUI-JEPA checkpoints",
    )
    ap.add_argument(
        "--instructions",
        nargs="+",
        default=[
            "Click the Search box",
            "Open Chat History",
            "Click Contacts",
            "Scroll down",
        ],
        help="One or more natural-language instructions to rank against the live window",
    )
    ap.add_argument("--top-k", type=int, default=5, help="Number of top candidates to print")
    ap.add_argument("--device", default=None, help="Torch device (default: auto cuda/mps/cpu)")
    args = ap.parse_args()

    dev = pick_device(args.device)
    ckpt_root = Path(args.ckpt_root)
    print(f"[info] Device: {dev}")

    # 1. Capture live window snapshot + screenshot
    win = resolve_window(app_name=args.app, window_id=args.window_id)
    wid = win["id"]
    print(f"[info] Target window: {wid} ({win['app_name']} — {win.get('title', '')})")

    t0 = time.perf_counter()
    snap = json.loads(
        subprocess.check_output(
            ["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds", "-i"],
            text=True,
        )
    )
    step = snapshot_to_jepa_step(snap, window_bounds=win["bounds"])
    acts, metas = build_candidate_actions(step)
    ctexts = step["cand_texts"]
    print(
        f"[info] Extracted {len(ctexts)} UI elements -> {acts.size(0)} candidate actions "
        f"in {(time.perf_counter() - t0) * 1e3:.0f} ms"
    )

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        shot_path = tmp.name
    try:
        subprocess.run(
            ["agent-desktop", "screenshot", "--window-id", wid, shot_path],
            check=True,
            capture_output=True,
            text=True,
        )
        im = Image.open(shot_path).convert("RGB").resize((224, 224))
    finally:
        if os.path.exists(shot_path):
            os.remove(shot_path)

    # 2. Load GUI-JEPA models
    t_load = time.perf_counter()
    vit = load_encoder(str(ckpt_root / "encoder" / "encoder_1.pt"), device=dev)
    clip = CLIPTextEncoder(device=dev)
    predictor = LatentPredictor(embed_dim=ED, action_dim=A_DIM + ED, num_patches_side=14, depth=3).to(dev)
    wm_head = StructuralHead(zdim=ED, cond_extra=A_DIM + ED).to(dev)
    matcher = CrossEncoderMatcher(
        dev,
        DEFAULT_MATCHER,
        lm_dir=str(ckpt_root / "policy" / "matcher_lm"),
    ).to(dev)
    ck = torch.load(str(ckpt_root / "policy" / "heads.pt"), map_location=dev)
    wm_head.load_state_dict(ck["wm_head"])
    matcher.head.load_state_dict(ck["matcher_head"])
    predictor.load_state_dict(ck["predictor"])
    reranker = load_reranker(str(ckpt_root / "click_reranker"), dev)

    for m in (vit, predictor, wm_head, matcher, reranker):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    print(f"[info] Loaded GUI-JEPA pipeline in {time.perf_counter() - t_load:.2f} s")

    # 3. Encode screenshot once + compute candidate-conditioned latents once
    t_enc = time.perf_counter()
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(dev)
    with torch.no_grad():
        feats = vit.forward_features(x)
        if feats.dim() == 3 and feats.size(1) == 197:
            feats = feats[:, 1:, :]
        z_t = feats[0]  # (196, 1024)

        N = acts.size(0)
        rz = batch_roi(z_t.cpu(), metas, step["cand_bounds"]).to(dev)
        for j, m in enumerate(metas):
            if m.get("cand") is None:
                rz[j].zero_()
        acts_full = torch.cat([acts.to(dev), rz], dim=-1)

        # Batch predictor in chunks to stay memory-friendly on CPU
        z_preds = []
        chunk = 16
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            zp = z_t.unsqueeze(0) + predictor(z_t.unsqueeze(0).expand(e - s, -1, -1), acts_full[s:e])
            z_preds.append(zp)
        z_pred = torch.cat(z_preds, dim=0)  # (N, 196, 1024)

        roi_pred = torch.stack(
            [
                roi_pool(z_pred[j], step["cand_bounds"][m["cand"]].tolist())
                if m.get("cand") is not None
                else z_pred[j].mean(0)
                for j, m in enumerate(metas)
            ]
        )
        glob_pred = z_pred.mean(1)
        kinds = torch.tensor([kind_id(m) for m in metas], device=dev)
        hv = torch.zeros(A_DIM + ED, device=dev)
    print(f"[info] Encoded screenshot + {N} candidate latents in {(time.perf_counter() - t_enc) * 1e3:.0f} ms")

    elem_js = [j for j, m in enumerate(metas) if m.get("cand") is not None and m["cand"] < len(ctexts)]

    # 4. Score each instruction
    for goal in args.instructions:
        t_q = time.perf_counter()
        with torch.no_grad():
            goal_emb = clip.encode([goal])[0].to(dev)
            cond = torch.cat([goal_emb, hv]).unsqueeze(0).expand(N, -1)
            scores = wm_head(roi_pred, glob_pred, cond, kinds).float()

            if elem_js:
                ce = matcher(goal, [ctexts[metas[j]["cand"]] for j in elem_js]).float()
                scores = scores.clone()
                scores[torch.tensor(elem_js, device=dev)] += ce

            argmax_idx = int(scores.argmax())
            final_idx = rerank_click(reranker, goal, scores, metas, argmax_idx, step, ctexts)

        elapsed_ms = (time.perf_counter() - t_q) * 1e3
        top_vals, top_idxs = torch.topk(scores, k=min(args.top_k, N))

        print("\n" + "=" * 78)
        print(f"Instruction: \"{goal}\"  ({elapsed_ms:.0f} ms)")
        print("=" * 78)
        for rank, (val, idx_t) in enumerate(zip(top_vals.tolist(), top_idxs.tolist()), 1):
            marker = "  <-- FINAL" if idx_t == final_idx else ""
            print(f"  #{rank} (score={val:+6.2f})  {format_action(step, metas, idx_t)}{marker}")
        if final_idx not in top_idxs.tolist():
            print(
                f"  [reranked] (score={scores[final_idx]:+6.2f})  "
                f"{format_action(step, metas, final_idx)}  <-- FINAL"
            )


if __name__ == "__main__":
    main()
