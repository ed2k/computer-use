#!/usr/bin/env python3
"""
Local Active-Learning Fine-Tuner for 5.5M Photo Classifier (100% Private / On-Device)
=====================================================================================
Fix misclassified photos right on your Mac CPU in ~15–30 seconds — your personal
photos NEVER leave your computer!

How to provide corrections (easiest workflow):
  Option A: If you already ran `classify_photos.py --sort-into ~/sorted`, simply
            drag any misclassified photos into the correct subfolder
            (`human/`, `document_text/`, `other/`) inside `~/sorted`.
  Option B: Create a folder with 1–3 subfolders (`human/`, `document_text/`, `other/`)
            and copy your misclassified photos (plus a few correct examples of each
            class so the model stays balanced) into their TRUE class folder.

Then run:
    .venv/bin/python jepa/photo_classifier/finetune_corrections.py ~/my_corrections

Add `--replace-default` to directly update `photo-classifier-5m-sadl-q8_0.gguf`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.photo_classifier.classify_photos import (
    IMAGE_EXTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PhotoClassifier5M,
)

CLASSES = ["human", "document_text", "other"]


class CorrectionDataset(Dataset):
    def __init__(self, items: List[Tuple[torch.Tensor, int]], train: bool = True):
        self.items = items
        self.train = train
        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomResizedCrop(224, scale=(0.78, 1.0), ratio=(0.85, 1.15), antialias=True),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        x_u8, y = self.items[idx]
        x = x_u8.float() / 255.0
        if self.train:
            x = self.aug(x)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x, torch.tensor(y, dtype=torch.long)


def load_corrections(root_dir: Path) -> List[Tuple[torch.Tensor, int, str]]:
    items = []
    for cls_idx, cls_name in enumerate(CLASSES):
        cdir = root_dir / cls_name
        if not cdir.is_dir():
            continue
        for p in sorted(cdir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize((224, 224), Image.BICUBIC)
                x_u8 = torch.from_numpy(np.array(im, dtype=np.uint8)).permute(2, 0, 1).contiguous()
                items.append((x_u8, cls_idx, p.name))
            except Exception as exc:
                print(f"  [skip] {p.name}: {exc}")
    return items


def export_gguf(model: PhotoClassifier5M, out_path: Path, metrics: Dict) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="photo_classifier_5m")
    w.add_string("general.name", out_path.stem)
    w.add_string("photo_clf.classes_json", json.dumps(CLASSES))
    w.add_string("photo_clf.metrics_json", json.dumps(metrics))
    sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    w.add_string("photo_clf.tensor_shapes_json", json.dumps({k: list(v.shape) for k, v in sd.items()}))
    for name, t in sd.items():
        arr = t.numpy().astype(np.float32)
        if t.ndim == 2 and t.numel() >= 4096 and t.shape[-1] % 32 == 0 and "patch_embed" not in name:
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return os.path.getsize(out_path) / (1024 * 1024)


@torch.no_grad()
def eval_items(model: PhotoClassifier5M, items: List[Tuple[torch.Tensor, int, str]], dev: torch.device) -> Tuple[float, int, int]:
    model.eval()
    ok = 0
    for x_u8, y, _ in items:
        x = ((x_u8.float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(dev)
        pred = int(model(x).argmax(dim=-1).item())
        ok += int(pred == y)
    return ok / max(1, len(items)), ok, len(items)


def main() -> None:
    ap = argparse.ArgumentParser(description="On-device fine-tuning of 5.5M Photo Classifier from user corrections")
    ap.add_argument("corrections_dir", help="Folder containing human/, document_text/, and/or other/ subfolders")
    ap.add_argument("--epochs", type=int, default=12, help="Fine-tuning epochs (default: 12)")
    ap.add_argument("--lr", type=float, default=1.5e-4, help="Learning rate for unfrozen last 2 ViT blocks")
    ap.add_argument("--anchor-weight", type=float, default=0.05, help="L2 weight-anchor to prevent forgetting base model")
    ap.add_argument("--base-pt", default=str(REPO_ROOT / "jepa" / "checkpoints" / "photo_clf_5m" / "photo_classifier_5m_best.pt"))
    ap.add_argument("--out-gguf", default=str(REPO_ROOT / "jepa" / "checkpoints" / "photo_clf_5m" / "photo-classifier-5m-sadl-custom-q8_0.gguf"))
    ap.add_argument("--replace-default", action="store_true", help="Overwrite default photo-classifier-5m-sadl-q8_0.gguf + .pt")
    args = ap.parse_args()

    root = Path(args.corrections_dir).expanduser()
    items = load_corrections(root)
    if len(items) < 2:
        print(f"[error] Found only {len(items)} images under {root}/{{human,document_text,other}}. Put corrected photos in those subfolders first.")
        sys.exit(1)

    counts = Counter(CLASSES[y] for _, y, _ in items)
    print(f"[finetune] Loaded {len(items)} labeled photos from {root}: {dict(counts)}")
    if len(counts) == 1:
        print("[warn] Only 1 class present! Add at least a few examples from the other classes so the model doesn't over-bias toward one class.")

    dev = torch.device("cpu")
    model = PhotoClassifier5M(num_classes=len(CLASSES)).to(dev)
    base_sd = torch.load(args.base_pt, map_location=dev)
    model.load_state_dict(base_sd, strict=True)

    acc0, ok0, tot = eval_items(model, items, dev)
    print(f"[finetune] Accuracy on your folder BEFORE fine-tuning: {ok0}/{tot} ({acc0*100:.1f}%)")

    # Freeze blocks 0..9; unfreeze only blocks 10..11 + norm + head to adapt quickly without forgetting
    for p in model.parameters():
        p.requires_grad_(False)
    unfrozen_vit = list(model.encoder.blocks[10].parameters()) + list(model.encoder.blocks[11].parameters()) + list(model.encoder.norm.parameters())
    for p in unfrozen_vit + list(model.head.parameters()):
        p.requires_grad_(True)

    # Save anchor copies of trainable parameters to prevent catastrophic forgetting
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    anchor = {n: p.detach().clone() for n, p in trainable}

    # Inverse-frequency class weights so small correction classes aren't ignored
    c_counts = [max(1, counts[c]) for c in CLASSES]
    w_cls = torch.tensor([sum(c_counts) / (len(CLASSES) * c) for c in c_counts], dtype=torch.float32, device=dev)
    w_cls = w_cls / w_cls.mean()

    ds = CorrectionDataset([(x, y) for x, y, _ in items], train=True)
    bs = min(16, max(2, len(items)))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)

    opt = torch.optim.AdamW([
        {"params": unfrozen_vit, "lr": args.lr, "weight_decay": 0.02},
        {"params": model.head.parameters(), "lr": args.lr * 4.0, "weight_decay": 0.01},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.encoder.blocks[10].train()
        model.encoder.blocks[11].train()
        model.encoder.norm.train()
        model.head.train()
        lsum = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            logits = model(xb)
            loss_ce = F.cross_entropy(logits, yb, weight=w_cls, label_smoothing=0.05)
            loss_anchor = sum(((p - anchor[n]) ** 2).mean() for n, p in trainable)
            loss = loss_ce + args.anchor_weight * loss_anchor
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
            opt.step()
            lsum += float(loss_ce.item())
        sched.step()
        if ep in (1, args.epochs // 2, args.epochs):
            a_ep, ok_ep, _ = eval_items(model, items, dev)
            print(f"  Epoch {ep:2d}/{args.epochs} | ce={lsum/len(loader):.4f} | folder_acc={ok_ep}/{tot} ({a_ep*100:.1f}%)")

    acc1, ok1, _ = eval_items(model, items, dev)
    print(f"[finetune] Done in {time.perf_counter()-t0:.1f}s | BEFORE={ok0}/{tot} ({acc0*100:.1f}%) -> AFTER={ok1}/{tot} ({acc1*100:.1f}%)")

    out_gguf = (
        REPO_ROOT / "jepa" / "checkpoints" / "photo_clf_5m" / "photo-classifier-5m-sadl-q8_0.gguf"
        if args.replace_default
        else Path(args.out_gguf)
    )
    out_pt = (
        Path(args.base_pt)
        if args.replace_default
        else out_gguf.with_suffix(".pt")
    )
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_pt)
    mb = export_gguf(model, out_gguf, {"best_val_acc": round(acc1, 4), "finetuned_on": len(items), "classes": CLASSES})
    print(f"[finetune] Saved updated weights -> {out_pt}")
    print(f"[finetune] Exported updated GGUF -> {out_gguf} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
