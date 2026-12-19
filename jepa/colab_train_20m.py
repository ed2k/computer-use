#!/usr/bin/env python3
"""Self-contained T4 GPU distillation script for 20M Student GUI-JEPA + zju3dv/SADL."""
import json
import os
import random
import subprocess
import sys
import time
import zipfile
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

# Ensure dependencies
for pkg in ("timm", "gguf", "huggingface_hub", "datasets"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import timm
from datasets import load_dataset
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import quantize as gguf_quantize
from huggingface_hub import hf_hub_download

# Fetch official zju3dv/SADL regularizer (MIT)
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
KEEP_F32 = ("pos_embed", "cls_token", "patch_embed", "norm", "bias", "projector.1")


class StudentGuiJepa(nn.Module):
    def __init__(self, embed_dim=384, depth=11, num_heads=6, teacher_dim=1024):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.teacher_dim = teacher_dim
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
    """Fully vectorized random 16x16 patch masking on GPU (zero Python loops)."""
    if mask_ratio <= 0:
        return x
    B, C, H, W = x.shape
    gh, gw = H // ps, W // ps
    keep = (torch.rand(B, 1, gh, gw, device=x.device) >= mask_ratio).to(x.dtype)
    mask = keep.repeat_interleave(ps, dim=2).repeat_interleave(ps, dim=3)
    return x * mask


@torch.no_grad()
def effective_rank(h: torch.Tensor) -> float:
    x = h.detach().float().reshape(-1, h.shape[-1])
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = eigvals / eigvals.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    # 1. Load screenshots: local captures.zip (if uploaded) + ScreenSpot public GUI screenshots
    raw_images = []
    if Path("captures.zip").is_file():
        Path("uploaded_captures").mkdir(exist_ok=True)
        with zipfile.ZipFile("captures.zip", "r") as zf:
            zf.extractall("uploaded_captures")
        for p in sorted(Path("uploaded_captures").rglob("*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and not p.name.startswith("._"):
                try:
                    raw_images.append(Image.open(p).convert("RGB"))
                except Exception:
                    pass
    n_local = len(raw_images)

    try:
        ds = load_dataset("rootsautomation/ScreenSpot", split="test")
        for row in ds:
            im = row.get("image")
            if im is not None:
                raw_images.append(im.convert("RGB"))
            if len(raw_images) >= n_local + 600:
                break
    except Exception as exc:
        print(f"[warn] ScreenSpot download skipped: {exc}", flush=True)

    print(f"[data] Total screenshots: {len(raw_images)} (local={n_local}, public={len(raw_images)-n_local})", flush=True)

    rng = random.Random(42)
    indices = list(range(len(raw_images)))
    rng.shuffle(indices)
    n_val = max(10, int(len(indices) * 0.1))
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    views_per_img = 3 if len(raw_images) >= 200 else 6
    x_train = torch.stack([v for i in train_idx for v in make_views(raw_images[i], views_per_img, rng)])
    x_val = torch.stack([img_to_tensor(raw_images[i]) for i in val_idx])
    print(f"[data] Train={tuple(x_train.shape)}, Val={tuple(x_val.shape)}", flush=True)

    # 2. Download & run frozen 304M GUI-JEPA ViT-L/16 teacher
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
    def encode_teacher(x_all, bs=64):
        outs = []
        for s in range(0, x_all.size(0), bs):
            xb = x_all[s : s + bs].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                feats = teacher.forward_features(xb)
            if feats.dim() == 3 and feats.size(1) == 197:
                feats = feats[:, 1:, :]
            outs.append(feats.half().cpu())
        return torch.cat(outs, dim=0)

    y_train = encode_teacher(x_train)
    y_val = encode_teacher(x_val)
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[teacher] Encoded {x_train.size(0)+x_val.size(0)} images in {time.perf_counter()-t0:.1f}s", flush=True)

    # Save compact distillation dataset (uint8 RGB images + fp16 teacher latents) for future fine-tuning
    def to_u8(x_norm: torch.Tensor) -> torch.Tensor:
        return ((x_norm * IMAGENET_STD + IMAGENET_MEAN).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

    torch.save(
        {
            "x_train_u8": to_u8(x_train),
            "y_train_fp16": y_train,
            "x_val_u8": to_u8(x_val),
            "y_val_fp16": y_val,
            "imagenet_mean": IMAGENET_MEAN.squeeze().tolist(),
            "imagenet_std": IMAGENET_STD.squeeze().tolist(),
        },
        "distill_data.pt",
    )
    print(f"[data] Saved distill_data.pt ({os.path.getsize('distill_data.pt')/(1024*1024):.1f} MB)", flush=True)

    # 3. Train 20M Student GUI-JEPA with official zju3dv/SADL
    student = StudentGuiJepa(embed_dim=384, depth=11, num_heads=6, teacher_dim=1024).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[student] Parameters: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    sadl = CanonicalCapacityMatching(
        output_regularizer=GaussianQQRegularizer(num_proj=256),
        output_weight=1.0,
        bridge_weight=0.09,
        mode="reference_excitation_free_energy",
    ).to(device)

    epochs = 40
    batch_size = 32
    optimizer = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=True)

    best_val_cos = -1.0
    t_train = time.perf_counter()

    for epoch in range(1, epochs + 1):
        student.train()
        d_sum = s_sum = b_sum = k_sum = q_sum = 0.0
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

            sadl_out = sadl(h.mean(dim=1).unsqueeze(1).float(), z.mean(dim=1).unsqueeze(0).float())
            loss = loss_distill + 0.05 * sadl_out["loss"]

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            d_sum += loss_distill.item()
            s_sum += sadl_out["loss"].item()
            b_sum += sadl_out["rvp_loss"].item()
            k_sum += sadl_out["mincut_capacity"].item()
            q_sum += sadl_out["target_capacity"].item()
            steps += 1

        scheduler.step()

        student.eval()
        with torch.no_grad():
            hv_l, zv_l = [], []
            for s in range(0, x_val.size(0), 32):
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    hv, zv = student(x_val[s : s + 32].to(device))
                hv_l.append(hv.float().cpu())
                zv_l.append(zv.float().cpu())
            h_val = torch.cat(hv_l, dim=0)
            z_val = torch.cat(zv_l, dim=0)
            val_cos = float(F.cosine_similarity(z_val, y_val.float(), dim=-1).mean().item())
            val_l1 = float(F.smooth_l1_loss(z_val, y_val.float()).item())
            erank = effective_rank(h_val)

        if val_cos > best_val_cos:
            best_val_cos = val_cos
            torch.save(student.state_dict(), "student_20m_best.pt")

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs} | distill={d_sum/steps:.4f} "
                f"sadl={s_sum/steps:.4f} (bridge={b_sum/steps:.4f}, k={k_sum/steps:.3f}, q={q_sum/steps:.3f}) "
                f"| val_cos={val_cos:.4f} val_l1={val_l1:.4f} H_erank={erank:.1f}",
                flush=True,
            )

    train_s = time.perf_counter() - t_train
    print(f"[done] Trained {epochs} epochs in {train_s:.1f}s | best_val_cos={best_val_cos:.4f}", flush=True)

    # 4. Export Q8_0 GGUF (~21 MB)
    student.load_state_dict(torch.load("student_20m_best.pt", map_location="cpu"))
    student.cpu().eval()

    out_gguf = "gui-jepa-student-20m-q8_0.gguf"
    writer = GGUFWriter(out_gguf, arch="gui-jepa-student")
    writer.add_name("GUI-JEPA-Student-20M-Q8_0")
    writer.add_description("20M Student GUI-JEPA distilled from 304M ViT-L/16 teacher with zju3dv/SADL.")
    writer.add_string("gui_jepa.quantization", "q8_0")
    writer.add_uint32("gui_jepa.embed_dim", student.embed_dim)
    writer.add_uint32("gui_jepa.depth", student.depth)
    writer.add_uint32("gui_jepa.num_heads", student.num_heads)
    writer.add_uint32("gui_jepa.teacher_dim", student.teacher_dim)

    shapes = {}
    n_q = n_f32 = 0
    for name, tensor in student.state_dict().items():
        arr = tensor.detach().cpu().to(torch.float32).numpy()
        shapes[name] = list(arr.shape)
        if arr.ndim == 2 and arr.size >= 4096 and (arr.shape[-1] % 32 == 0) and not any(s in name for s in KEEP_F32):
            writer.add_tensor(name, gguf_quantize(arr, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
            n_q += 1
        else:
            writer.add_tensor(name, arr, raw_dtype=GGMLQuantizationType.F32)
            n_f32 += 1

    writer.add_string("gui_jepa.tensor_shapes_json", json.dumps(shapes))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    mb = os.path.getsize(out_gguf) / (1024 * 1024)
    print(f"[gguf] Exported {out_gguf}: {mb:.2f} MB ({n_q} Q8_0 tensors, {n_f32} F32 tensors)", flush=True)


if __name__ == "__main__":
    main()
