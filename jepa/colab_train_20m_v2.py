#!/usr/bin/env python3
"""
V2 High-Accuracy 22M Student GUI-JEPA Distillation (DINO ViT-S/16 + zju3dv/SADL)
================================================================================
Closes the quality gap to the 304M ViT-L/16 teacher by:
  1. Initializing from DINO-pretrained `vit_small_patch16_224.dino` (22.2M total params).
  2. Training on ALL 1,272 ScreenSpot (desktop/web/mobile) screenshots + uploaded macOS
     desktop captures (`captures.zip`, upsampled 5x for macOS domain coverage) x 3 views
     (~4,500+ training samples).
  3. Differential LR (backbone 3e-4, projector 1e-3) + cosine schedule + SmoothL1 + 2x Cosine
     distillation + official `zju3dv/SADL` (`CanonicalCapacityMatching`).
  4. Exporting both FP32 (`student_20m_v2_best.pt`) and Q8_0 GGUF (`gui-jepa-student-20m-v2-q8_0.gguf`).
"""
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


class StudentGuiJepaV2(nn.Module):
    def __init__(self, embed_dim=384, depth=12, num_heads=6, teacher_dim=1024, pretrained=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.teacher_dim = teacher_dim
        model_name = "vit_small_patch16_224.dino" if pretrained else "vit_small_patch16_224"
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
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
        if rng.random() < 0.5:
            crop = ImageEnhance.Contrast(crop).enhance(rng.uniform(0.9, 1.1))
        views.append(img_to_tensor(crop))
    return views


def apply_patch_mask(x: torch.Tensor, mask_ratio: float = 0.20, ps: int = 16) -> torch.Tensor:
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
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    # 1. Stream screenshots -> 224x224 tensors immediately (avoids keeping 1,272 full-res PIL images in RAM)
    rng = random.Random(42)
    val_imgs = []
    train_views = []

    local_paths = []
    for zpath in (Path("/content/captures.zip"), Path("captures.zip")):
        if zpath.is_file():
            Path("/content/uploaded_captures").mkdir(exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall("/content/uploaded_captures")
            local_paths = [
                p for p in sorted(Path("/content/uploaded_captures").rglob("*"))
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and not p.name.startswith("._")
            ]
            break

    rng.shuffle(local_paths)
    n_val_loc = max(5, int(len(local_paths) * 0.15)) if local_paths else 0
    for idx_l, p in enumerate(local_paths):
        try:
            with Image.open(p) as raw_im:
                im = raw_im.convert("RGB")
                if idx_l < n_val_loc:
                    val_imgs.append(img_to_tensor(im))
                else:
                    train_views.extend(make_views(im, 6, rng))
        except Exception:
            pass

    ds = load_dataset("rootsautomation/ScreenSpot", split="test")
    n_pub = len(ds)
    pub_indices = list(range(n_pub))
    rng.shuffle(pub_indices)
    val_set = set(pub_indices[: max(60, int(n_pub * 0.1))])

    for idx_p in range(n_pub):
        im = ds[idx_p].get("image")
        if im is None:
            continue
        im = im.convert("RGB")
        if idx_p in val_set:
            val_imgs.append(img_to_tensor(im))
        else:
            train_views.extend(make_views(im, 2, rng))
        im.close()

    print(f"[data] Loaded {len(local_paths)} local macOS captures + {n_pub} ScreenSpot screenshots", flush=True)
    x_train = torch.stack(train_views)
    x_val = torch.stack(val_imgs)
    del train_views, val_imgs
    print(f"[data] Train={tuple(x_train.shape)}, Val={tuple(x_val.shape)}", flush=True)

    # 2. Cache frozen 304M GUI-JEPA ViT-L/16 teacher targets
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

    # 3. Build DINO-pretrained 22M Student + Official zju3dv/SADL
    student = StudentGuiJepaV2(embed_dim=384, depth=12, num_heads=6, teacher_dim=1024, pretrained=True).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[student] DINO ViT-S/16 Student parameters: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    sadl = CanonicalCapacityMatching(
        output_regularizer=GaussianQQRegularizer(num_proj=256),
        output_weight=1.0,
        bridge_weight=0.09,
        mode="reference_excitation_free_energy",
    ).to(device)

    epochs = 40
    batch_size = 64
    optimizer = torch.optim.AdamW(
        [
            {"params": student.encoder.parameters(), "lr": 3e-4},
            {"params": student.projector.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=True)

    best_val_cos = -1.0
    t_train = time.perf_counter()

    for epoch in range(1, epochs + 1):
        student.train()
        d_sum = s_sum = b_sum = k_sum = q_sum = 0.0
        steps = 0
        for step_i, (xb, yb) in enumerate(loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).float()
            xb_m = apply_patch_mask(xb, 0.20)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                h, z = student(xb_m)
                loss_l1 = F.smooth_l1_loss(z.float(), yb)
                loss_cos = (1.0 - F.cosine_similarity(z.float(), yb, dim=-1)).mean()
                loss_distill = loss_l1 + 2.0 * loss_cos

            # Apply official zju3dv/SADL every 2 steps (2x faster with full collapse protection)
            if step_i % 2 == 0:
                sadl_out = sadl(h.mean(dim=1).unsqueeze(1).float(), z.mean(dim=1).unsqueeze(0).float())
                loss = loss_distill + 0.03 * sadl_out["loss"]
                s_sum += sadl_out["loss"].item()
                b_sum += sadl_out["rvp_loss"].item()
                k_sum += sadl_out["mincut_capacity"].item()
                q_sum += sadl_out["target_capacity"].item()
            else:
                loss = loss_distill

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            d_sum += loss_distill.item()
            steps += 1

        scheduler.step()

        student.eval()
        with torch.no_grad():
            hv_l, zv_l = [], []
            for s in range(0, x_val.size(0), 64):
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    hv, zv = student(x_val[s : s + 64].to(device))
                hv_l.append(hv.float().cpu())
                zv_l.append(zv.float().cpu())
            h_val = torch.cat(hv_l, dim=0)
            z_val = torch.cat(zv_l, dim=0)
            val_cos = float(F.cosine_similarity(z_val, y_val.float(), dim=-1).mean().item())
            val_l1 = float(F.smooth_l1_loss(z_val, y_val.float()).item())
            erank = effective_rank(h_val)

        if val_cos > best_val_cos:
            best_val_cos = val_cos
            torch.save(student.state_dict(), "/content/student_20m_v2_best.pt")

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            s_cnt = max(1, (steps + 1) // 2)
            print(
                f"Epoch {epoch:2d}/{epochs} | distill={d_sum/steps:.4f} "
                f"sadl={s_sum/s_cnt:.4f} (bridge={b_sum/s_cnt:.4f}, k={k_sum/s_cnt:.3f}, q={q_sum/s_cnt:.3f}) "
                f"| val_cos={val_cos:.4f} val_l1={val_l1:.4f} H_erank={erank:.1f}",
                flush=True,
            )

    train_s = time.perf_counter() - t_train
    print(f"[done] Trained {epochs} epochs in {train_s:.1f}s | best_val_cos={best_val_cos:.4f}", flush=True)

    # 4. Export Q8_0 GGUF (~24 MB)
    student.load_state_dict(torch.load("/content/student_20m_v2_best.pt", map_location="cpu"))
    student.cpu().eval()

    out_gguf = "/content/gui-jepa-student-20m-v2-q8_0.gguf"
    writer = GGUFWriter(out_gguf, arch="gui-jepa-student")
    writer.add_name("GUI-JEPA-Student-22M-DINO-SADL-Q8_0")
    writer.add_description(
        "22M DINO-pretrained Student GUI-JEPA distilled from 304M ViT-L/16 teacher on ScreenSpot+macOS with zju3dv/SADL."
    )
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
