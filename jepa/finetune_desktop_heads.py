#!/usr/bin/env python3
"""
Fine-Tune GUI-JEPA Policy Heads (`StructuralHead` + `ClickReranker.head`) for macOS Desktop
===========================================================================================
Uses the frozen 22M v2 DINO+SADL Student with 2x2 Tiled High-Res Encoding (`28x28` patch grid)
and adapts only the lightweight policy heads (~1.2M params) on macOS desktop steps collected by
`jepa/record_macos_steps.py`. Runs in ~15 seconds on CPU!

Usage:
    .venv/bin/python jepa/finetune_desktop_heads.py \
        --steps jepa/desktop_data/steps.jsonl \
        --epochs 30 \
        --out jepa/checkpoints/desktop_heads/desktop_heads.pt
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.gguf_loader import load_gui_jepa_from_gguf, load_student_from_gguf
from jepa.gui_jepa.actions import A_DIM, build_candidate_actions, kind_id
from jepa.gui_jepa.rankers import click_cand_aux, rerank_click
from jepa.gui_jepa.roi import roi_pool
from jepa.tiled_encoder import batch_roi_tiled, encode_tiled

ED = 1024


def find_gt_action_idx(rec: Dict[str, Any], metas: List[Dict[str, Any]]) -> Optional[int]:
    kind = rec["gt_kind"]
    cand = rec["gt_cand_idx"]
    sdir = rec.get("gt_dir")
    for j, m in enumerate(metas):
        if m["kind"] != kind:
            continue
        if kind in ("click", "input_text") and m.get("cand") == cand:
            return j
        if kind == "scroll" and m.get("dir") == sdir:
            return j
        if kind not in ("click", "input_text", "scroll"):
            return j
    return None


@torch.no_grad()
def precompute_features(records: List[Dict[str, Any]], bundle: Dict[str, Any], student: torch.nn.Module, dev: torch.device):
    """Precompute frozen tiled visual latents, predictor outputs, CLIP & MiniLM embeddings once."""
    img_cache: Dict[str, Dict[str, Any]] = {}
    items = []

    for rec in records:
        img_path = rec["image_path"]
        step = {
            "cand_bounds": torch.tensor(rec["cand_bounds"], dtype=torch.float32),
            "cand_flags": torch.tensor(rec["cand_flags"], dtype=torch.float32),
            "cand_texts": rec["cand_texts"],
        }
        if img_path not in img_cache:
            im = Image.open(img_path).convert("RGB")
            z_14, z_28 = encode_tiled(student, im, device=dev)
            acts, metas = build_candidate_actions(step)
            N = acts.size(0)
            # High-res 28x28 ROI features for each candidate
            rz_hi = batch_roi_tiled(z_28.cpu(), metas, step["cand_bounds"]).to(dev)
            for j, m in enumerate(metas):
                if m.get("cand") is None:
                    rz_hi[j].zero_()
            acts_full = torch.cat([acts.to(dev), rz_hi], dim=-1)

            z_preds = []
            for s in range(0, N, 16):
                e = min(N, s + 16)
                zp = z_14.unsqueeze(0) + bundle["predictor"](
                    z_14.unsqueeze(0).expand(e - s, -1, -1), acts_full[s:e]
                )
                z_preds.append(zp)
            z_pred = torch.cat(z_preds, dim=0)
            # Blend predicted 14x14 ROI with crisp 28x28 tiled ROI
            roi_pred_14 = torch.stack(
                [
                    roi_pool(z_pred[j], step["cand_bounds"][m["cand"]].tolist())
                    if m.get("cand") is not None
                    else z_pred[j].mean(0)
                    for j, m in enumerate(metas)
                ]
            )
            roi_fused = 0.5 * roi_pred_14 + 0.5 * rz_hi
            glob_pred = z_pred.mean(1)
            kinds = torch.tensor([kind_id(m) for m in metas], device=dev)
            elem_js = [
                j for j, m in enumerate(metas) if m.get("cand") is not None and m["cand"] < len(step["cand_texts"])
            ]
            img_cache[img_path] = {
                "step": step,
                "metas": metas,
                "roi_fused": roi_fused.cpu(),
                "glob_pred": glob_pred.cpu(),
                "kinds": kinds.cpu(),
                "elem_js": elem_js,
            }

        c = img_cache[img_path]
        gt_idx = find_gt_action_idx(rec, c["metas"])
        if gt_idx is None:
            continue

        goal = rec["instruction"]
        goal_emb = bundle["clip"].encode([goal])[0].cpu()
        ctexts = c["step"]["cand_texts"]
        metas = c["metas"]

        # Frozen MiniLM matcher scores
        ce_scores = torch.zeros(len(metas), dtype=torch.float32)
        if c["elem_js"]:
            ce = bundle["matcher"](goal, [ctexts[metas[j]["cand"]] for j in c["elem_js"]]).float().cpu()
            ce_scores[torch.tensor(c["elem_js"])] = ce

        # Frozen MiniLM reranker CLS embeddings + 11-d aux features for click candidates
        cjs = [j for j, mm in enumerate(metas) if mm["kind"] == "click"]
        rerank_cls = None
        rerank_aux = None
        rerank_gt_local = None
        if len(cjs) >= 2:
            rtexts = [ctexts[metas[j]["cand"]] for j in cjs]
            cb, cf = c["step"]["cand_bounds"], c["step"]["cand_flags"]
            raux = torch.tensor(
                [click_cand_aux(cb[metas[j]["cand"]], cf[metas[j]["cand"]]) for j in cjs],
                dtype=torch.float32,
            )
            g = goal[:200] if goal else "[empty]"
            enc = bundle["reranker"].tok(
                [g] * len(rtexts),
                [(t or "[empty]")[:100] for t in rtexts],
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            ).to(dev)
            cls_emb = bundle["reranker"].lm(**enc).last_hidden_state[:, 0].cpu()
            rerank_cls = cls_emb
            rerank_aux = raux
            if gt_idx in cjs:
                rerank_gt_local = cjs.index(gt_idx)

        items.append(
            {
                "goal": goal,
                "gt_idx": gt_idx,
                "gt_kind": rec["gt_kind"],
                "roi_fused": c["roi_fused"],
                "glob_pred": c["glob_pred"],
                "kinds": c["kinds"],
                "goal_emb": goal_emb,
                "ce_scores": ce_scores,
                "cjs": cjs,
                "rerank_cls": rerank_cls,
                "rerank_aux": rerank_aux,
                "rerank_gt_local": rerank_gt_local,
            }
        )
    return items


@torch.no_grad()
def evaluate_items(items: List[Dict[str, Any]], wm_head: torch.nn.Module, reranker_head: torch.nn.Module, dev: torch.device):
    wm_head.eval()
    reranker_head.eval()
    hv = torch.zeros(A_DIM + ED, device=dev)
    base_ok = 0
    final_ok = 0
    for it in items:
        N = it["roi_fused"].size(0)
        cond = torch.cat([it["goal_emb"].to(dev), hv]).unsqueeze(0).expand(N, -1)
        scores = wm_head(it["roi_fused"].to(dev), it["glob_pred"].to(dev), cond, it["kinds"].to(dev)).float()
        scores = scores + it["ce_scores"].to(dev)
        pred_base = int(scores.argmax())
        base_ok += int(pred_base == it["gt_idx"])

        pred_final = pred_base
        cjs = it["cjs"]
        if it["rerank_cls"] is not None and pred_base in cjs:
            r = reranker_head(torch.cat([it["rerank_cls"].to(dev), it["rerank_aux"].to(dev)], dim=-1)).squeeze(-1)
            rz = (r - r.mean()) / (r.std() + 1e-6)
            base_c = scores[torch.tensor(cjs, device=dev)]
            new_local = int((base_c + rz).argmax())
            base_local = cjs.index(pred_base)
            if float(rz[new_local] - rz[base_local]) > 1.0:
                pred_final = cjs[new_local]
        final_ok += int(pred_final == it["gt_idx"])

    n = max(1, len(items))
    return base_ok / n, final_ok / n


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune GUI-JEPA policy heads for macOS desktop.")
    ap.add_argument("--steps", default=str(REPO_ROOT / "jepa" / "desktop_data" / "steps.jsonl"))
    ap.add_argument("--gguf", default=str(REPO_ROOT / "jepa" / "checkpoints" / "gui-jepa-q8_0.gguf"))
    ap.add_argument(
        "--student-gguf",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "student_20m" / "gui-jepa-student-20m-v2-q8_0.gguf"),
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(REPO_ROOT / "jepa" / "checkpoints" / "desktop_heads" / "desktop_heads.pt"))
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    dev = torch.device("cpu")

    records = [json.loads(line) for line in Path(args.steps).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) < 4:
        raise RuntimeError(f"Need at least 4 steps in {args.steps}, found {len(records)}")
    print(f"[data] Loaded {len(records)} macOS desktop steps from {args.steps}")

    t0 = time.perf_counter()
    bundle = load_gui_jepa_from_gguf(args.gguf, device=dev)
    student = load_student_from_gguf(args.student_gguf, device=dev)
    items = precompute_features(records, bundle, student, dev)
    print(f"[prep] Precomputed 2x2 tiled visual + text features for {len(items)} steps in {time.perf_counter()-t0:.1f}s")

    rng = random.Random(42)
    rng.shuffle(items)
    n_val = max(4, int(round(len(items) * 0.2)))
    val_items = items[:n_val]
    train_items = items[n_val:]
    print(f"[split] train={len(train_items)}, val={len(val_items)}")

    wm_head = bundle["wm_head"]
    reranker_head = bundle["reranker"].head
    for p in wm_head.parameters():
        p.requires_grad_(True)
    for p in reranker_head.parameters():
        p.requires_grad_(True)

    b0, f0 = evaluate_items(val_items, wm_head, reranker_head, dev)
    print(f"[before] Held-out val Top-1 accuracy: base={b0*100:.1f}% | +reranker={f0*100:.1f}%")

    opt = torch.optim.AdamW(
        list(wm_head.parameters()) + list(reranker_head.parameters()),
        lr=args.lr,
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    hv = torch.zeros(A_DIM + ED, device=dev)

    best_acc = f0
    best_state = {
        "wm_head": {k: v.detach().cpu().clone() for k, v in wm_head.state_dict().items()},
        "reranker_head": {k: v.detach().cpu().clone() for k, v in reranker_head.state_dict().items()},
    }

    t_tr = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        wm_head.train()
        reranker_head.train()
        rng.shuffle(train_items)
        loss_sum = 0.0
        for it in train_items:
            N = it["roi_fused"].size(0)
            cond = torch.cat([it["goal_emb"].to(dev), hv]).unsqueeze(0).expand(N, -1)
            scores = wm_head(it["roi_fused"].to(dev), it["glob_pred"].to(dev), cond, it["kinds"].to(dev)).float()
            scores = scores + it["ce_scores"].to(dev)
            loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([it["gt_idx"]], device=dev))

            if it["rerank_cls"] is not None and it["rerank_gt_local"] is not None:
                r = reranker_head(torch.cat([it["rerank_cls"].to(dev), it["rerank_aux"].to(dev)], dim=-1)).squeeze(-1)
                loss = loss + F.cross_entropy(r.unsqueeze(0), torch.tensor([it["rerank_gt_local"]], device=dev))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(wm_head.parameters()) + list(reranker_head.parameters()), 1.0)
            opt.step()
            loss_sum += float(loss.item())

        sched.step()
        b_acc, f_acc = evaluate_items(val_items, wm_head, reranker_head, dev)
        if f_acc >= best_acc:
            best_acc = f_acc
            best_state = {
                "wm_head": {k: v.detach().cpu().clone() for k, v in wm_head.state_dict().items()},
                "reranker_head": {k: v.detach().cpu().clone() for k, v in reranker_head.state_dict().items()},
            }
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"Epoch {ep:2d}/{args.epochs} | loss={loss_sum/len(train_items):.4f} "
                f"| val_base={b_acc*100:.1f}% val_final={f_acc*100:.1f}%"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **best_state,
            "val_before_acc": f0,
            "val_after_acc": best_acc,
            "tiled_grid": 28,
            "student_gguf": str(args.student_gguf),
        },
        str(out_path),
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[done] Fine-tuned in {time.perf_counter()-t_tr:.1f}s | val accuracy: "
        f"{f0*100:.1f}% -> {best_acc*100:.1f}% | saved {out_path} ({mb:.2f} MB)"
    )


if __name__ == "__main__":
    main()
