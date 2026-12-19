#!/usr/bin/env python3
"""
Train a 20M Student GUI-JEPA with GUI-JEPA (304M ViT-L/16) as Teacher + Official SADL
=====================================================================================
Combines:
  1. Knowledge Distillation from frozen GUI-JEPA ViT-L/16 teacher (`encoder_1.pt`)
     -> SmoothL1 + Cosine alignment on all 196 patch tokens `(B, 196, 1024)`.
  2. Official Supply And Demand Loss (SADL) from `zju3dv/SADL`
     (`CanonicalCapacityMatching` with `mode="reference_excitation_free_energy"` +
      `GaussianQQRegularizer`) on the student's encoder representation `H` and
     projected latent `Z`, preventing representation collapse.
  3. Automatic Q8_0 GGUF packaging of the trained 20M student (~21 MB).

Usage:
    .venv/bin/python jepa/train_sadl_student.py \
        --data-dir captures \
        --epochs 30 \
        --samples-per-image 4 \
        --out-dir jepa/checkpoints/student_20m
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import quantize as gguf_quantize
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa.gui_jepa.models import load_encoder
from jepa.sadl import CanonicalCapacityMatching, GaussianQQRegularizer
from jepa.student_jepa import StudentGuiJepa

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

KEEP_F32_SUBSTRINGS = ("pos_embed", "cls_token", "patch_embed", "norm", "bias", "projector.1")


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def img_to_tensor(im: Image.Image) -> torch.Tensor:
    im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def make_augmented_views(im: Image.Image, n_views: int, rng: random.Random) -> List[torch.Tensor]:
    """Generate 1 full view + (n_views - 1) random GUI crops / mild color jitters."""
    views = [img_to_tensor(im)]
    w, h = im.size
    for _ in range(max(0, n_views - 1)):
        scale = rng.uniform(0.65, 0.98)
        cw, ch = max(32, int(w * scale)), max(32, int(h * scale))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        crop = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.random() < 0.5:
            crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.9, 1.1))
        if rng.random() < 0.5:
            crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.9, 1.1))
        views.append(img_to_tensor(crop))
    return views


def apply_patch_mask(x: torch.Tensor, mask_ratio: float = 0.25, patch_size: int = 16) -> torch.Tensor:
    """Randomly zero a fraction of 16x16 patches (JEPA-style masked student input)."""
    if mask_ratio <= 0.0:
        return x
    B, C, H, W = x.shape
    gh, gw = H // patch_size, W // patch_size
    n_patches = gh * gw
    n_mask = int(round(n_patches * mask_ratio))
    if n_mask == 0:
        return x
    out = x.clone()
    for b in range(B):
        idx = torch.randperm(n_patches, device=x.device)[:n_mask]
        for p in idx.tolist():
            r, c = divmod(p, gw)
            out[b, :, r * patch_size : (r + 1) * patch_size, c * patch_size : (c + 1) * patch_size] = 0.0
    return out


@torch.no_grad()
def effective_rank(h: torch.Tensor) -> float:
    """Spectral effective rank exp(H(p)) of centered encoder representations (collapse diagnostic)."""
    x = h.detach().float().cpu().reshape(-1, h.shape[-1])
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = eigvals / eigvals.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def export_student_gguf(student: StudentGuiJepa, out_path: Path, quant: str = "q8_0") -> float:
    qtype = GGMLQuantizationType.Q8_0 if quant == "q8_0" else GGMLQuantizationType.F16
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_path), arch="gui-jepa-student")
    writer.add_name(f"GUI-JEPA-Student-20M-{quant.upper()}")
    writer.add_description(
        "20M-parameter Student GUI-JEPA distilled from 304M ViT-L/16 teacher with zju3dv/SADL."
    )
    writer.add_string("gui_jepa.quantization", quant)
    writer.add_uint32("gui_jepa.embed_dim", student.embed_dim)
    writer.add_uint32("gui_jepa.depth", student.depth)
    writer.add_uint32("gui_jepa.num_heads", student.num_heads)
    writer.add_uint32("gui_jepa.teacher_dim", student.teacher_dim)

    shape_manifest = {}
    n_q, n_f32 = 0, 0
    for name, tensor in student.state_dict().items():
        arr = tensor.detach().cpu().to(torch.float32).numpy()
        shape_manifest[name] = list(arr.shape)
        should_q = (
            arr.ndim == 2
            and arr.size >= 4096
            and (arr.shape[-1] % 32 == 0)
            and not any(s in name for s in KEEP_F32_SUBSTRINGS)
        )
        if should_q:
            qdata = gguf_quantize(arr, qtype)
            writer.add_tensor(name, qdata, raw_dtype=qtype)
            n_q += 1
        else:
            writer.add_tensor(name, arr, raw_dtype=GGMLQuantizationType.F32)
            n_f32 += 1

    writer.add_string("gui_jepa.tensor_shapes_json", json.dumps(shape_manifest))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[gguf] Exported {out_path} ({mb:.2f} MB | {n_q} Q8_0 tensors, {n_f32} F32 tensors)")
    return mb


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill a 20M Student GUI-JEPA using zju3dv/SADL.")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "captures"), help="Directory of GUI screenshots")
    ap.add_argument(
        "--teacher-ckpt",
        default=str(REPO_ROOT / "jepa" / "checkpoints" / "encoder" / "encoder_1.pt"),
        help="Path to frozen GUI-JEPA ViT-L/16 teacher checkpoint",
    )
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "jepa" / "checkpoints" / "student_20m"))
    ap.add_argument("--samples-per-image", type=int, default=4, help="Augmented views per screenshot")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mask-ratio", type=float, default=0.25, help="Student input patch mask ratio")
    ap.add_argument("--sadl-weight", type=float, default=0.05, help="Overall weight on SADL regularizer")
    ap.add_argument("--bridge-weight", type=float, default=0.09, help="SADL Supply bridge weight (lambda_S)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[info] Device: {dev}")

    # 1. Load screenshots and split train / val (85% / 15%)
    img_paths = sorted(
        [p for p in Path(args.data_dir).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    )
    if len(img_paths) < 4:
        raise RuntimeError(f"Need at least 4 screenshots in {args.data_dir}, found {len(img_paths)}")

    rng = random.Random(args.seed)
    rng.shuffle(img_paths)
    n_val = max(2, int(round(len(img_paths) * 0.15)))
    val_paths = img_paths[:n_val]
    train_paths = img_paths[n_val:]
    print(f"[data] Found {len(img_paths)} screenshots -> train={len(train_paths)}, val={len(val_paths)}")

    train_imgs: List[torch.Tensor] = []
    for p in train_paths:
        with Image.open(p) as im:
            train_imgs.extend(make_augmented_views(im, args.samples_per_image, rng))

    val_imgs: List[torch.Tensor] = []
    for p in val_paths:
        with Image.open(p) as im:
            val_imgs.append(img_to_tensor(im))

    x_train = torch.stack(train_imgs)  # (N_train, 3, 224, 224)
    x_val = torch.stack(val_imgs)      # (N_val, 3, 224, 224)
    print(f"[data] Prepared tensors: train={tuple(x_train.shape)}, val={tuple(x_val.shape)}")

    # 2. Precompute frozen GUI-JEPA ViT-L/16 teacher patch targets
    t0 = time.perf_counter()
    teacher = load_encoder(args.teacher_ckpt, device=dev)
    teacher.eval()

    @torch.no_grad()
    def encode_teacher(x_all: torch.Tensor) -> torch.Tensor:
        outs = []
        for s in range(0, x_all.size(0), 16):
            batch = x_all[s : s + 16].to(dev)
            feats = teacher.forward_features(batch)
            if feats.dim() == 3 and feats.size(1) == 197:
                feats = feats[:, 1:, :]
            outs.append(feats.cpu())
        return torch.cat(outs, dim=0)

    y_train = encode_teacher(x_train)  # (N_train, 196, 1024)
    y_val = encode_teacher(x_val)      # (N_val, 196, 1024)
    del teacher
    if dev.type == "mps":
        torch.mps.empty_cache()
    print(f"[teacher] Cached frozen ViT-L/16 targets in {time.perf_counter() - t0:.1f}s")

    # 3. Build 20M Student GUI-JEPA + Official zju3dv/SADL regularizer
    student = StudentGuiJepa(embed_dim=384, depth=11, num_heads=6, teacher_dim=1024).to(dev)
    n_params = student.num_parameters()
    print(f"[student] StudentGuiJepa parameters: {n_params:,} ({n_params / 1e6:.2f}M)")

    # Official zju3dv/SADL: Demand regularizer on Z + one-sided Supply bridge on H
    demand_reg = GaussianQQRegularizer(num_proj=256)
    sadl = CanonicalCapacityMatching(
        output_regularizer=demand_reg,
        output_weight=1.0,
        bridge_weight=args.bridge_weight,
        mode="reference_excitation_free_energy",
    )

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

    # 4. Training loop
    best_val_cos = -1.0
    history = []
    t_train = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        student.train()
        ep_distill = 0.0
        ep_sadl = 0.0
        ep_bridge = 0.0
        ep_supply = 0.0
        ep_demand = 0.0
        n_steps = 0

        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)

            xb_masked = apply_patch_mask(xb, mask_ratio=args.mask_ratio)
            h, z = student(xb_masked)  # h: (B, 196, 384), z: (B, 196, 1024)

            # Distillation loss against frozen GUI-JEPA ViT-L/16 teacher
            loss_l1 = F.smooth_l1_loss(z, yb)
            loss_cos = (1.0 - F.cosine_similarity(z, yb, dim=-1)).mean()
            loss_distill = loss_l1 + loss_cos

            # Official SADL: h_cls is (B, T=1, 384), projected_latents is (T=1, B, 1024)
            h_pool = h.mean(dim=1, keepdim=False).unsqueeze(1).float().cpu()  # (B, 1, 384)
            z_pool = z.mean(dim=1, keepdim=False).unsqueeze(0).float().cpu()  # (1, B, 1024)
            sadl_out = sadl(h_pool, z_pool)
            loss_sadl = sadl_out["loss"].to(dev)

            loss = loss_distill + args.sadl_weight * loss_sadl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()

            ep_distill += float(loss_distill.item())
            ep_sadl += float(loss_sadl.item())
            ep_bridge += float(sadl_out["rvp_loss"].item())
            ep_supply += float(sadl_out["mincut_capacity"].item())
            ep_demand += float(sadl_out["target_capacity"].item())
            n_steps += 1

        scheduler.step()

        # Validation
        student.eval()
        with torch.no_grad():
            h_val, z_val = student(x_val.to(dev))
            val_cos = float(F.cosine_similarity(z_val, y_val.to(dev), dim=-1).mean().item())
            val_l1 = float(F.smooth_l1_loss(z_val, y_val.to(dev)).item())
            erank = effective_rank(h_val)

        rec = {
            "epoch": epoch,
            "distill_loss": round(ep_distill / max(n_steps, 1), 4),
            "sadl_loss": round(ep_sadl / max(n_steps, 1), 4),
            "sadl_bridge": round(ep_bridge / max(n_steps, 1), 5),
            "supply_k": round(ep_supply / max(n_steps, 1), 4),
            "demand_q": round(ep_demand / max(n_steps, 1), 4),
            "val_cos": round(val_cos, 4),
            "val_l1": round(val_l1, 4),
            "h_erank": round(erank, 2),
        }
        history.append(rec)

        if val_cos > best_val_cos:
            best_val_cos = val_cos
            torch.save(
                {
                    "state_dict": student.state_dict(),
                    "config": {
                        "embed_dim": student.embed_dim,
                        "depth": student.depth,
                        "num_heads": student.num_heads,
                        "teacher_dim": student.teacher_dim,
                        "params": n_params,
                    },
                    "best_val_cos": best_val_cos,
                },
                str(out_dir / "student_20m.pt"),
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:2d}/{args.epochs} | distill={rec['distill_loss']:.4f} "
                f"sadl={rec['sadl_loss']:.4f} (bridge={rec['sadl_bridge']:.4f}, k={rec['supply_k']:.3f}, q={rec['demand_q']:.3f}) "
                f"| val_cos={val_cos:.4f} val_l1={val_l1:.4f} H_erank={erank:.1f}",
                flush=True,
            )

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[done] Training finished in {time.perf_counter() - t_train:.1f}s | best_val_cos={best_val_cos:.4f}")

    # Load best weights and export to Q8_0 GGUF
    best = torch.load(str(out_dir / "student_20m.pt"), map_location="cpu")
    student.load_state_dict(best["state_dict"])
    export_student_gguf(student, out_dir / "gui-jepa-student-20m-q8_0.gguf", quant="q8_0")


if __name__ == "__main__":
    main()
