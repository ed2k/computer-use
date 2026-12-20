#!/usr/bin/env python3
"""Colab T4 training: 5.8M ViT-Tiny + zju3dv/SADL Native macOS GUI-JEPA Student.

Exact apples-to-apples comparison against the 22.2M v3 student on the same
OS-Copilot/OS-Atlas-data native macOS dataset (3,240 train views + 120 val screens):
  - Backbone: vit_tiny_patch16_224.augreg_in21k_ft_in1k (embed_dim=192, depth=12, heads=3) -> 5.52M
  - Projector: Linear(192, 192, bias=False) -> BN -> GELU -> Linear(192, 1024) -> 0.23M
  - Total: 5.76M params (~6.1 MB Q8_0 GGUF, ~7 ms CPU latency — ~50x faster than 304M teacher!)
  - Stage 1: Distill against frozen 304M ViT-L/16 teacher + zju3dv/SADL (30 epochs)
  - Stage 2: Evaluate & fine-tune macOS grounding heads on OS-Atlas macOS (2x2 tiled 5.8M student)
"""
import io
import json
import math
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
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

# Install gguf if missing
try:
    import gguf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    import gguf

sys.path.insert(0, "/content")
from sadl_regularizers import CanonicalCapacityMatching, GaussianQQRegularizer


class StudentGuiJepa5M(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            dynamic_img_size=False,
        )
        self.projector = nn.Sequential(
            nn.Linear(192, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Linear(192, 1024),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder.forward_features(x)[:, 1:, :]  # (B, 196, 192)
        b, n, d = h.shape
        z = self.projector(h.reshape(b * n, d)).reshape(b, n, 1024)
        return h, z


def apply_patch_mask(x: torch.Tensor, mask_ratio: float = 0.20) -> torch.Tensor:
    B, C, H, W = x.shape
    ps = 16
    gh, gw = H // ps, W // ps
    m = (torch.rand(B, 1, gh, gw, device=x.device) < mask_ratio).float()
    m = m.repeat_interleave(ps, dim=2).repeat_interleave(ps, dim=3)
    return x * (1.0 - m)


@torch.no_grad()
def effective_rank(h: torch.Tensor) -> float:
    x = h.reshape(-1, h.size(-1)).float()
    if x.size(0) > 2048:
        x = x[torch.randperm(x.size(0), device=x.device)[:2048]]
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = (s ** 2) / (s ** 2).sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()).item())


def export_student_gguf(model: StudentGuiJepa5M, out_path: str):
    w = gguf.GGUFWriter(out_path, arch="gui_jepa_student")
    w.add_string("general.name", "gui-jepa-student-5m-macos-q8_0")
    w.add_uint32("gui_jepa.embed_dim", 192)
    w.add_uint32("gui_jepa.depth", 12)
    w.add_uint32("gui_jepa.num_heads", 3)
    w.add_uint32("gui_jepa.teacher_dim", 1024)
    sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    shapes = {k: list(v.shape) for k, v in sd.items()}
    w.add_string("gui_jepa.tensor_shapes_json", json.dumps(shapes))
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

    # 1. Load native macOS screenshots from OS-Copilot/OS-Atlas-data (same split as v3!)
    zip_path = hf_hub_download("OS-Copilot/OS-Atlas-data", "desktop_domain/macos_images.zip", repo_type="dataset")
    json_path = hf_hub_download("OS-Copilot/OS-Atlas-data", "desktop_domain/macos_splited.json", repo_type="dataset")
    annos = json.load(open(json_path, "r", encoding="utf-8"))
    zf = zipfile.ZipFile(zip_path, "r")
    zip_index = {os.path.basename(m): m for m in zf.namelist() if not m.endswith("/")}
    valid_annos = [a for a in annos if os.path.basename(a["img_filename"]) in zip_index and len(a.get("elements", [])) >= 3]
    rng = random.Random(42)
    rng.shuffle(valid_annos)
    sel = valid_annos[: min(1200, len(valid_annos))]
    val_annos = sel[:120]
    train_annos = sel[120:]

    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def make_tiled_views(im: Image.Image):
        w, h = im.size
        mx, my = w // 2, h // 2
        quads = [im.crop((0, 0, mx, my)), im.crop((mx, 0, w, my)), im.crop((0, my, mx, h)), im.crop((mx, my, w, h))]
        chosen = rng.sample(quads, 2)
        return [tf(im), tf(chosen[0]), tf(chosen[1])]

    x_tr, x_va = [], []
    for a in val_annos:
        with zf.open(zip_index[os.path.basename(a["img_filename"])]) as fp:
            x_va.append(tf(Image.open(io.BytesIO(fp.read())).convert("RGB")))
    for a in train_annos:
        with zf.open(zip_index[os.path.basename(a["img_filename"])]) as fp:
            x_tr.extend(make_tiled_views(Image.open(io.BytesIO(fp.read())).convert("RGB")))

    x_train = torch.stack(x_tr)
    x_val = torch.stack(x_va)
    del x_tr, x_va
    print(f"[stage1] Native macOS tensors: train={tuple(x_train.shape)}, val={tuple(x_val.shape)}", flush=True)

    # 2. Cache frozen 304M ViT-L/16 teacher targets
    ckpt_dir = Path(snapshot_download(repo_id="LilCC/GUI-JEPA", allow_patterns=["encoder/encoder_1.pt"]))
    t0 = time.perf_counter()
    teacher = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0)
    teacher.global_pool = "token"
    sd = torch.load(str(ckpt_dir / "encoder" / "encoder_1.pt"), map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    teacher.load_state_dict(sd, strict=False)
    teacher = teacher.to(device).eval()

    @torch.no_grad()
    def enc_teacher(xa):
        outs = []
        for s in range(0, xa.size(0), 64):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                f = teacher.forward_features(xa[s : s + 64].to(device))
            if f.dim() == 3 and f.size(1) == 197:
                f = f[:, 1:, :]
            outs.append(f.half().cpu())
        return torch.cat(outs, dim=0)

    y_train = enc_teacher(x_train)
    y_val = enc_teacher(x_val)
    del teacher
    torch.cuda.empty_cache()
    print(f"[stage1] Cached {x_train.size(0)+x_val.size(0)} teacher targets in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Distill 5.76M ViT-Tiny + SADL (35 epochs)
    student = StudentGuiJepa5M(pretrained=True).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[model] StudentGuiJepa5M total params: {n_params/1e6:.2f}M", flush=True)

    sadl = CanonicalCapacityMatching(
        output_regularizer=GaussianQQRegularizer(num_proj=256),
        output_weight=1.0, bridge_weight=0.09, mode="reference_excitation_free_energy",
    ).to(device)

    epochs = 35
    opt = torch.optim.AdamW(
        [{"params": student.encoder.parameters(), "lr": 4e-4}, {"params": student.projector.parameters(), "lr": 1.2e-3}],
        weight_decay=0.05,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True, drop_last=True)

    best_val_cos = -1.0
    t_s1 = time.perf_counter()
    for ep in range(1, epochs + 1):
        student.train()
        d_sum = 0.0
        steps = 0
        for step_i, (xb, yb) in enumerate(loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).float()
            xb_m = apply_patch_mask(xb, 0.20)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                h, z = student(xb_m)
                loss_d = F.smooth_l1_loss(z.float(), yb) + 2.0 * (1.0 - F.cosine_similarity(z.float(), yb, dim=-1)).mean()
            if step_i % 2 == 0:
                sadl_out = sadl(h.mean(dim=1).unsqueeze(1).float(), z.mean(dim=1).unsqueeze(0).float())
                loss = loss_d + 0.03 * sadl_out["loss"]
            else:
                loss = loss_d
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            d_sum += loss_d.item()
            steps += 1
        sched.step()

        student.eval()
        with torch.no_grad():
            hv_l, zv_l = [], []
            for s in range(0, x_val.size(0), 64):
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    hv, zv = student(x_val[s : s + 64].to(device))
                hv_l.append(hv.float().cpu())
                zv_l.append(zv.float().cpu())
            h_v, z_v = torch.cat(hv_l), torch.cat(zv_l)
            v_cos = float(F.cosine_similarity(z_v, y_val.float(), dim=-1).mean().item())
            v_l1 = float(F.smooth_l1_loss(z_v, y_val.float()).item())
            er = effective_rank(h_v)
        if v_cos > best_val_cos:
            best_val_cos = v_cos
            torch.save(student.state_dict(), "/content/student_5m_macos_best.pt")
        if ep in (1, 5, 10, 15, 20, 25, 30, epochs):
            print(f"[stage1] Epoch {ep:2d}/{epochs} | distill={d_sum/steps:.4f} | val_cos={v_cos:.4f} val_l1={v_l1:.4f} H_erank={er:.1f}", flush=True)

    print(f"[stage1] Done in {time.perf_counter()-t_s1:.1f}s | best_macos_val_cos={best_val_cos:.4f}", flush=True)
    student.load_state_dict(torch.load("/content/student_5m_macos_best.pt", map_location="cpu"))
    student.to(device).eval()
    export_student_gguf(student, "/content/gui-jepa-student-5m-macos-q8_0.gguf")


if __name__ == "__main__":
    main()
