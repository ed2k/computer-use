#!/usr/bin/env python3
"""
Controlled A/B Ablation: 20M Student GUI-JEPA WITHOUT SADL vs WITH zju3dv/SADL
==============================================================================
Exact same seed (42), exact same random initialization, exact same batch order,
same masks, same frozen 304M ViT-L/16 teacher targets, 25 epochs each:
  - Run A: sadl_weight = 0.0  (pure SmoothL1 + Cosine distillation)
  - Run B: sadl_weight = 0.05 (distillation + official zju3dv/SADL)
"""
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ["INTACT_CAPACITY_FAST_LINALG"] = "1"
os.environ["INTACT_CAPACITY_REUSE_STATS"] = "1"
os.environ["INTACT_SKIP_SLOGDET_CHECKS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, TensorDataset

for pkg in ("timm", "huggingface_hub", "datasets"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import timm
from datasets import load_dataset
from huggingface_hub import hf_hub_download

Path("sadl").mkdir(exist_ok=True)
if not Path("sadl/regularizers.py").is_file():
    subprocess.check_call(
        [
            "curl", "-sL",
            "https://raw.githubusercontent.com/zju3dv/SADL/main/src/model/collapse_study/regularizers.py",
            "-o", "sadl/regularizers.py",
        ]
    )
from sadl.regularizers import CanonicalCapacityMatching, GaussianQQRegularizer

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class StudentGuiJepa(nn.Module):
    def __init__(self, embed_dim=384, depth=11, num_heads=6, teacher_dim=1024):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            num_classes=0,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
        )
        self.encoder.global_pool = "token"
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, teacher_dim),
        )

    def forward(self, img):
        h = self.encoder.forward_features(img)
        if h.dim() == 3 and h.size(1) == 197:
            h = h[:, 1:, :]
        B, N, D = h.shape
        x = self.projector[0](h)
        x = self.projector[1](x.reshape(B * N, D)).reshape(B, N, D)
        x = self.projector[2](x)
        z = self.projector[3](x)
        return h, z


def img_to_tensor(im: Image.Image) -> torch.Tensor:
    im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def make_views(im: Image.Image, n_views: int, rng: random.Random):
    views = [img_to_tensor(im)]
    w, h = im.size
    for _ in range(max(0, n_views - 1)):
        scale = rng.uniform(0.65, 0.98)
        cw, ch = max(32, int(w * scale)), max(32, int(h * scale))
        x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
        crop = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.random() < 0.5:
            crop = ImageEnhance.Brightness(crop).enhance(rng.uniform(0.9, 1.1))
        views.append(img_to_tensor(crop))
    return views


def apply_patch_mask(x: torch.Tensor, mask_ratio: float = 0.25, ps: int = 16) -> torch.Tensor:
    B, C, H, W = x.shape
    gh, gw = H // ps, W // ps
    keep = (torch.rand(B, 1, gh, gw, device=x.device) >= mask_ratio).to(x.dtype)
    return x * keep.repeat_interleave(ps, dim=2).repeat_interleave(ps, dim=3)


@torch.no_grad()
def effective_rank(t: torch.Tensor) -> float:
    x = t.detach().float().reshape(-1, t.shape[-1])
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = eigvals / eigvals.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def run_experiment(name: str, sadl_weight: float, x_train, y_train, x_val, y_val, device, epochs: int = 25):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    student = StudentGuiJepa().to(device)
    sadl = CanonicalCapacityMatching(
        output_regularizer=GaussianQQRegularizer(num_proj=256),
        output_weight=1.0,
        bridge_weight=0.09,
        mode="reference_excitation_free_energy",
    ).to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    g = torch.Generator()
    g.manual_seed(42)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True, drop_last=True, generator=g)

    print(f"\n================ {name} (sadl_weight={sadl_weight}) ================", flush=True)
    t0 = time.perf_counter()
    best_cos = -1.0
    history = []

    for ep in range(1, epochs + 1):
        student.train()
        d_sum = b_sum = 0.0
        steps = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).float()
            xb_m = apply_patch_mask(xb, 0.25)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                h, z = student(xb_m)
                loss_distill = F.smooth_l1_loss(z.float(), yb) + (
                    1.0 - F.cosine_similarity(z.float(), yb, dim=-1)
                ).mean()

            if sadl_weight > 0.0:
                sadl_out = sadl(h.mean(dim=1).unsqueeze(1).float(), z.mean(dim=1).unsqueeze(0).float())
                loss = loss_distill + sadl_weight * sadl_out["loss"]
                b_sum += float(sadl_out["rvp_loss"].item())
            else:
                loss = loss_distill

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            d_sum += float(loss_distill.item())
            steps += 1

        sched.step()

        student.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                h_val, z_val = student(x_val.to(device))
            h_val, z_val = h_val.float().cpu(), z_val.float().cpu()
            val_cos = float(F.cosine_similarity(z_val, y_val.float(), dim=-1).mean().item())
            val_l1 = float(F.smooth_l1_loss(z_val, y_val.float()).item())
            h_er = effective_rank(h_val)
            z_er = effective_rank(z_val)

        best_cos = max(best_cos, val_cos)
        rec = (ep, d_sum / steps, b_sum / steps, val_cos, val_l1, h_er, z_er)
        history.append(rec)
        if ep in (1, 5, 10, 15, 20, epochs):
            print(
                f"  Epoch {ep:2d}/{epochs} | distill={rec[1]:.4f} bridge={rec[2]:.4f} "
                f"| val_cos={val_cos:.4f} val_l1={val_l1:.4f} | H_erank={h_er:5.1f} Z_erank={z_er:5.1f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"  -> {name} finished in {elapsed:.1f}s | best_val_cos={best_cos:.4f} | final H_erank={history[-1][5]:.1f}", flush=True)
    return history


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    # Stream 600 ScreenSpot screenshots -> 224x224 tensors (low RAM)
    ds = load_dataset("rootsautomation/ScreenSpot", split="test")
    rng = random.Random(42)
    idxs = list(range(min(600, len(ds))))
    rng.shuffle(idxs)
    val_set = set(idxs[:60])

    x_tr, x_va = [], []
    for i in range(min(600, len(ds))):
        im = ds[i].get("image")
        if im is None:
            continue
        im = im.convert("RGB")
        if i in val_set:
            x_va.append(img_to_tensor(im))
        else:
            x_tr.extend(make_views(im, 3, rng))
        im.close()

    x_train = torch.stack(x_tr)
    x_val = torch.stack(x_va)
    del x_tr, x_va

    # Cache frozen teacher targets once
    t0 = time.perf_counter()
    teacher_ckpt = hf_hub_download(repo_id="LilCC/GUI-JEPA", filename="encoder/encoder_1.pt")
    teacher = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0)
    teacher.global_pool = "token"
    sd = torch.load(teacher_ckpt, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    teacher.load_state_dict(sd, strict=False)
    teacher = teacher.to(device).eval()

    @torch.no_grad()
    def enc(xa):
        outs = []
        for s in range(0, xa.size(0), 64):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                f = teacher.forward_features(xa[s : s + 64].to(device))
            if f.dim() == 3 and f.size(1) == 197:
                f = f[:, 1:, :]
            outs.append(f.half().cpu())
        return torch.cat(outs, dim=0)

    y_train = enc(x_train)
    y_val = enc(x_val)
    del teacher
    torch.cuda.empty_cache()
    print(f"[teacher] Cached {x_train.size(0)+x_val.size(0)} targets in {time.perf_counter()-t0:.1f}s", flush=True)

    hist_a = run_experiment("Run A: NO SADL", 0.0, x_train, y_train, x_val, y_val, device, epochs=25)
    hist_b = run_experiment("Run B: WITH SADL", 0.05, x_train, y_train, x_val, y_val, device, epochs=25)

    print("\n================ A/B SUMMARY (Final Epoch 25) ================", flush=True)
    a, b = hist_a[-1], hist_b[-1]
    print(f"  NO SADL   : val_cos={a[3]:.4f} | val_l1={a[4]:.4f} | H_erank={a[5]:5.1f} | Z_erank={a[6]:5.1f}", flush=True)
    print(f"  WITH SADL : val_cos={b[3]:.4f} | val_l1={b[4]:.4f} | H_erank={b[5]:5.1f} | Z_erank={b[6]:5.1f}", flush=True)
    print(
        f"  DELTA (B-A): val_cos={b[3]-a[3]:+.4f} | val_l1={b[4]-a[4]:+.4f} "
        f"| H_erank={b[5]-a[5]:+.1f} | Z_erank={b[6]-a[6]:+.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
