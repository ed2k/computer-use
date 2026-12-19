#!/usr/bin/env python3
"""Verify accuracy and size of the packaged GUI-JEPA GGUF against the original FP32 checkpoints."""
from __future__ import annotations

import json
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.desktop_adapter import snapshot_to_jepa_step
from jepa.gguf_loader import load_gui_jepa_from_gguf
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
from monitor_app_chat import resolve_app_window

ED = 1024
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


@torch.no_grad()
def run_bundle(bundle, im, step, instructions):
    dev = bundle["device"]
    vit = bundle["vit"]
    clip = bundle["clip"]
    predictor = bundle["predictor"]
    wm_head = bundle["wm_head"]
    matcher = bundle["matcher"]
    reranker = bundle["reranker"]

    acts, metas = build_candidate_actions(step)
    ctexts = step["cand_texts"]
    x = torch.from_numpy(np.array(im.convert("RGB").resize((224, 224)))).permute(2, 0, 1).float() / 255.0
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(dev)

    feats = vit.forward_features(x)
    if feats.dim() == 3 and feats.size(1) == 197:
        feats = feats[:, 1:, :]
    z_t = feats[0]

    N = acts.size(0)
    rz = batch_roi(z_t.cpu(), metas, step["cand_bounds"]).to(dev)
    for j, m in enumerate(metas):
        if m.get("cand") is None:
            rz[j].zero_()
    acts_full = torch.cat([acts.to(dev), rz], dim=-1)

    z_preds = []
    for s in range(0, N, 16):
        e = min(N, s + 16)
        z_preds.append(z_t.unsqueeze(0) + predictor(z_t.unsqueeze(0).expand(e - s, -1, -1), acts_full[s:e]))
    z_pred = torch.cat(z_preds, dim=0)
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
    elem_js = [j for j, m in enumerate(metas) if m.get("cand") is not None and m["cand"] < len(ctexts)]

    results = {}
    for goal in instructions:
        goal_emb = clip.encode([goal])[0].to(dev)
        cond = torch.cat([goal_emb, hv]).unsqueeze(0).expand(N, -1)
        scores = wm_head(roi_pred, glob_pred, cond, kinds).float()
        if elem_js:
            ce = matcher(goal, [ctexts[metas[j]["cand"]] for j in elem_js]).float()
            scores = scores.clone()
            scores[torch.tensor(elem_js, device=dev)] += ce
        argmax_idx = int(scores.argmax())
        final_idx = rerank_click(reranker, goal, scores, metas, argmax_idx, step, ctexts)
        results[goal] = (scores.cpu(), final_idx)

    return z_t.cpu(), results


def main() -> None:
    ckpt_root = REPO_ROOT / "jepa" / "checkpoints"
    gguf_path = ckpt_root / "gui-jepa-q8_0.gguf"
    dev = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")

    win = resolve_app_window("WeChat")
    wid = win["id"]
    snap = json.loads(
        subprocess.check_output(["agent-desktop", "snapshot", "--window-id", wid, "--include-bounds", "-i"], text=True)
    )
    step = snapshot_to_jepa_step(snap, window_bounds=win["bounds"])
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        shot_path = tmp.name
    try:
        subprocess.run(["agent-desktop", "screenshot", "--window-id", wid, shot_path], check=True, capture_output=True)
        im = Image.open(shot_path).convert("RGB")
    finally:
        if os.path.exists(shot_path):
            os.remove(shot_path)

    instructions = [
        "Click the Search box",
        "Click Contacts",
        "Click File Transfer",
        "Scroll down",
    ]

    # 1. Load & run GGUF Q8_0
    t0 = time.perf_counter()
    gguf_bundle = load_gui_jepa_from_gguf(gguf_path, device=dev)
    t_gguf_load = time.perf_counter() - t0
    z_q, res_q = run_bundle(gguf_bundle, im, step, instructions)
    del gguf_bundle

    # 2. Load & run original FP32
    t1 = time.perf_counter()
    vit = load_encoder(str(ckpt_root / "encoder" / "encoder_1.pt"), device=dev)
    clip = CLIPTextEncoder(device=dev)
    predictor = LatentPredictor(embed_dim=ED, action_dim=A_DIM + ED, num_patches_side=14, depth=3).to(dev)
    wm_head = StructuralHead(zdim=ED, cond_extra=A_DIM + ED).to(dev)
    matcher = CrossEncoderMatcher(dev, DEFAULT_MATCHER, lm_dir=str(ckpt_root / "policy" / "matcher_lm")).to(dev)
    ck = torch.load(str(ckpt_root / "policy" / "heads.pt"), map_location=dev)
    wm_head.load_state_dict(ck["wm_head"])
    matcher.head.load_state_dict(ck["matcher_head"])
    predictor.load_state_dict(ck["predictor"])
    reranker = load_reranker(str(ckpt_root / "click_reranker"), dev)
    for m in (vit, predictor, wm_head, matcher, reranker):
        m.eval()
    t_fp32_load = time.perf_counter() - t1

    fp32_bundle = {
        "device": dev,
        "vit": vit,
        "clip": clip,
        "predictor": predictor,
        "wm_head": wm_head,
        "matcher": matcher,
        "reranker": reranker,
    }
    z_f, res_f = run_bundle(fp32_bundle, im, step, instructions)

    # Compare
    cos_vit = float(F.cosine_similarity(z_f.flatten().unsqueeze(0), z_q.flatten().unsqueeze(0)).item())
    print(f"\nGGUF file size: {os.path.getsize(gguf_path) / (1024 * 1024):.1f} MB")
    print(f"Load time: GGUF={t_gguf_load:.2f}s vs FP32={t_fp32_load:.2f}s")
    print(f"ViT-L/16 latent cosine similarity (FP32 vs Q8_0): {cos_vit:.6f}")

    matches = 0
    for goal in instructions:
        sf, idx_f = res_f[goal]
        sq, idx_q = res_q[goal]
        mae = float((sf - sq).abs().mean().item())
        max_err = float((sf - sq).abs().max().item())
        same = idx_f == idx_q
        matches += int(same)
        print(f"  [{goal}] top1_match={same} (fp32={idx_f}, q8_0={idx_q}) | score_MAE={mae:.4f}, max_err={max_err:.4f}")
    print(f"Top-1 agreement: {matches}/{len(instructions)}")


if __name__ == "__main__":
    main()
