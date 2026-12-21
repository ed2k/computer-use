#!/usr/bin/env python3
"""Colab T4 Training: 5.6M ViT-Tiny + zju3dv/SADL 3-Class Photo Classifier.

Separates everyday photos into 3 classes:
  0: human          (people, portraits, groups — from COCO `person` images)
  1: document_text  (receipts, forms, documents, numbers, screenshots — from CORD-v2 + FUNSD + ScreenSpot)
  2: other          (landscapes, pets, food, objects — from COCO non-person + Food101 + Imagenette)

Architecture:
  - vit_tiny_patch16_224.augreg_in21k_ft_in1k (5.52M, embed_dim=192, depth=12, heads=3)
  - SADL auxiliary projector (192 -> 192 -> 192) regularized with `zju3dv/SADL` during training
    (dropped at inference so the exported GGUF is only ~6.0 MB!)
  - Linear classifier head (192 -> 3)

Exports:
  - /content/photo-classifier-5m-sadl-q8_0.gguf (~6.0 MB offline Q8_0 GGUF)
  - /content/photo_classifier_5m_best.pt        (~22 MB FP32 weights)
"""
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["INTACT_CAPACITY_FAST_LINALG"] = "1"
os.environ["INTACT_CAPACITY_REUSE_STATS"] = "1"
os.environ["INTACT_SKIP_SLOGDET_CHECKS"] = "1"

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

for pkg in ("gguf", "datasets"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import gguf
from datasets import load_dataset

sys.path.insert(0, "/content")
from sadl_regularizers import CanonicalCapacityMatching, GaussianQQRegularizer

CLASSES = ["human", "document_text", "other"]


class PhotoClassifier5M(nn.Module):
    def __init__(self, pretrained: bool = True, num_classes: int = 3):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            dynamic_img_size=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(192),
            nn.Dropout(0.15),
            nn.Linear(192, num_classes),
        )
        # Training-only SADL projector (keeps 192-d features isotropic & collapse-free)
        self.sadl_proj = nn.Sequential(
            nn.Linear(192, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Linear(192, 192),
        )

    def forward(self, x: torch.Tensor, return_sadl: bool = False):
        feats = self.encoder.forward_features(x)  # (B, 197, 192)
        cls = feats[:, 0, :]
        patch_mean = feats[:, 1:, :].mean(dim=1)
        h = 0.5 * cls + 0.5 * patch_mean
        logits = self.head(h)
        if return_sadl:
            z = self.sadl_proj(h)
            return logits, h, z
        return logits


class TensorAugDataset(Dataset):
    def __init__(self, x_u8: torch.Tensor, y: torch.Tensor, train: bool = True):
        self.x_u8 = x_u8  # (N, 3, 224, 224) uint8
        self.y = y
        self.train = train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.85, 1.15), antialias=True),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        ])

    def __len__(self):
        return self.x_u8.size(0)

    def __getitem__(self, idx):
        x = self.x_u8[idx].float() / 255.0
        if self.train:
            x = self.aug(x)
        x = (x - self.mean) / self.std
        return x, self.y[idx]


def img_to_u8(im: Image.Image) -> torch.Tensor:
    im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
    return torch.from_numpy(np.array(im, dtype=np.uint8)).permute(2, 0, 1).contiguous()


def stream_datasets():
    """Stream balanced, diverse everyday photos for all 3 classes directly into 224x224 uint8 tensors."""
    t0 = time.perf_counter()
    tr_x, tr_y, va_x, va_y = [], [], [], []

    def add_item(im, label, is_val):
        try:
            t = img_to_u8(im)
        except Exception:
            return False
        if is_val:
            va_x.append(t)
            va_y.append(label)
        else:
            tr_x.append(t)
            tr_y.append(label)
        return True

    # 1. COCO streaming -> `human` (has person, cat==0) AND `other` (no person)
    print("[data] Streaming detection-datasets/coco for human (class 0) & non-person other (class 2)...", flush=True)
    coco = load_dataset("detection-datasets/coco", split="train", streaming=True)
    n_hum = n_oth_coco = 0
    target_hum, target_oth_coco = 1600, 900
    for row in coco:
        cats = row.get("objects", {}).get("category", [])
        has_person = 0 in cats
        if has_person and n_hum < target_hum:
            if add_item(row["image"], 0, is_val=(n_hum < 220)):
                n_hum += 1
        elif (not has_person) and n_oth_coco < target_oth_coco:
            if add_item(row["image"], 2, is_val=(n_oth_coco < 120)):
                n_oth_coco += 1
        if n_hum >= target_hum and n_oth_coco >= target_oth_coco:
            break
    print(f"[data] COCO done: human={n_hum}, coco_other={n_oth_coco} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Food101 + Imagenette -> more diverse `other` (class 2)
    print("[data] Streaming ethz/food101 & johnowhitaker/imagenette2-320 for other (class 2)...", flush=True)
    n_food = 0
    for row in load_dataset("ethz/food101", split="train", streaming=True):
        if add_item(row["image"], 2, is_val=(n_food < 50)):
            n_food += 1
        if n_food >= 400:
            break
    n_inet = 0
    for row in load_dataset("johnowhitaker/imagenette2-320", split="train", streaming=True):
        if add_item(row["image"], 2, is_val=(n_inet < 50)):
            n_inet += 1
        if n_inet >= 300:
            break
    print(f"[data] Other extra done: food={n_food}, imagenette={n_inet} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Document / Text / Numbers (class 1): CORD-v2 receipts + FUNSD forms + ScreenSpot UI screenshots
    print("[data] Streaming cord-v2, funsd, ScreenSpot for document_text (class 1)...", flush=True)
    n_cord = 0
    for row in load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True):
        if add_item(row["image"], 1, is_val=(n_cord < 100)):
            n_cord += 1
        if n_cord >= 800:
            break
    n_funsd = 0
    for row in load_dataset("nielsr/funsd", split="train", streaming=True):
        if add_item(row["image"], 1, is_val=(n_funsd < 30)):
            n_funsd += 1
        if n_funsd >= 149:
            break
    n_ss = 0
    for row in load_dataset("rootsautomation/ScreenSpot", split="test", streaming=True):
        if add_item(row["image"], 1, is_val=(n_ss < 90)):
            n_ss += 1
        if n_ss >= 650:
            break
    print(f"[data] Document/Text done: cord={n_cord}, funsd={n_funsd}, screenspot={n_ss} ({time.perf_counter()-t0:.1f}s)", flush=True)

    X_tr = torch.stack(tr_x)
    Y_tr = torch.tensor(tr_y, dtype=torch.long)
    X_va = torch.stack(va_x)
    Y_va = torch.tensor(va_y, dtype=torch.long)
    print(f"[data] FINAL train={tuple(X_tr.shape)} {dict(Counter(tr_y))} | val={tuple(X_va.shape)} {dict(Counter(va_y))}", flush=True)
    return X_tr, Y_tr, X_va, Y_va


def export_classifier_gguf(model: PhotoClassifier5M, out_path: str, metrics: dict):
    w = gguf.GGUFWriter(out_path, arch="photo_classifier_5m")
    w.add_string("general.name", "photo-classifier-5m-sadl-q8_0")
    w.add_string("photo_clf.classes_json", json.dumps(CLASSES))
    w.add_string("photo_clf.metrics_json", json.dumps(metrics))
    # Drop training-only sadl_proj weights so inference GGUF is lean (~6 MB)
    sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items() if not k.startswith("sadl_proj.")}
    w.add_string("photo_clf.tensor_shapes_json", json.dumps({k: list(v.shape) for k, v in sd.items()}))
    n_q8 = n_f32 = 0
    for name, t in sd.items():
        arr = t.numpy().astype(np.float32)
        if t.ndim == 2 and t.numel() >= 4096 and t.shape[-1] % 32 == 0 and "patch_embed" not in name:
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            n_q8 += 1
        else:
            w.add_tensor(name, arr)
            n_f32 += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[gguf] Exported {out_path} ({mb:.2f} MB | {n_q8} Q8_0, {n_f32} F32 tensors)", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device}", flush=True)

    X_tr, Y_tr, X_va, Y_va = stream_datasets()
    tr_loader = DataLoader(TensorAugDataset(X_tr, Y_tr, train=True), batch_size=64, shuffle=True, num_workers=2, drop_last=True)
    va_loader = DataLoader(TensorAugDataset(X_va, Y_va, train=False), batch_size=64, shuffle=False, num_workers=2)

    model = PhotoClassifier5M(pretrained=True, num_classes=len(CLASSES)).to(device)
    inf_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("sadl_proj."))
    print(f"[model] PhotoClassifier5M inference params: {inf_params/1e6:.2f}M", flush=True)

    sadl = CanonicalCapacityMatching(
        output_regularizer=GaussianQQRegularizer(num_proj=128),
        output_weight=1.0, bridge_weight=0.09, mode="reference_excitation_free_energy",
    ).to(device)

    epochs = 15
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 2e-4},
        {"params": list(model.head.parameters()) + list(model.sadl_proj.parameters()), "lr": 1e-3},
    ], weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = -1.0
    best_per_class = {}
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        lsum = 0.0
        for step_i, (xb, yb) in enumerate(tr_loader):
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                logits, h, z = model(xb, return_sadl=True)
                loss_ce = F.cross_entropy(logits.float(), yb, label_smoothing=0.05)
            if step_i % 2 == 0:
                sadl_out = sadl(h.unsqueeze(1).float(), z.unsqueeze(0).float())
                loss = loss_ce + 0.02 * sadl_out["loss"]
            else:
                loss = loss_ce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            lsum += float(loss_ce.item())
        sched.step()

        # Validation
        model.eval()
        ok = tot = 0
        c_ok, c_tot = Counter(), Counter()
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(dim=-1)
                ok += int((preds == yb).sum().item())
                tot += yb.size(0)
                for p, y in zip(preds.tolist(), yb.tolist()):
                    c_tot[CLASSES[y]] += 1
                    if p == y:
                        c_ok[CLASSES[y]] += 1
        acc = ok / max(1, tot)
        per_c = {c: round(c_ok[c] / max(1, c_tot[c]), 4) for c in CLASSES}
        if acc > best_acc:
            best_acc = acc
            best_per_class = per_c
            torch.save({k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("sadl_proj.")}, "/content/photo_classifier_5m_best.pt")
        if ep in (1, 3, 5, 8, 10, 12, epochs):
            print(f"[train] Epoch {ep:2d}/{epochs} | ce={lsum/len(tr_loader):.4f} | val_acc={acc:.2%} | per_class={per_c}", flush=True)

    metrics = {
        "inference_params_m": round(inf_params / 1e6, 2),
        "best_val_acc": round(best_acc, 4),
        "val_per_class": best_per_class,
        "classes": CLASSES,
    }
    print(f"[done] Finished in {time.perf_counter()-t_tr:.1f}s | {metrics}", flush=True)
    sd = torch.load("/content/photo_classifier_5m_best.pt", map_location="cpu")
    model.load_state_dict(sd, strict=False)
    model.eval()
    export_classifier_gguf(model, "/content/photo-classifier-5m-sadl-q8_0.gguf", metrics)


if __name__ == "__main__":
    main()
