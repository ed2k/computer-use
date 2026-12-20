#!/usr/bin/env python3
"""Colab T4 Stage B: Unfreeze last 2 ViT-Tiny blocks (blocks 10 & 11 + norm) for v4 YOLO-JEPA.

Starts from Stage A (`tiny_yolo_jepa_19m_macos_best.pt`, val_R@48 IoU>=0.5 = 35.9% / IoU>=0.3 = 51.3%).
Trick for blazing-fast T4 training (~40s for 25 epochs, <400 MB RAM):
  - Precompute frozen ViT blocks 0..9 activations ONCE per screen: `(4, 197, 192)` fp16 (~390 MB for 1,299 screens).
  - Unfreeze `visual.blocks.10`, `visual.blocks.11`, `visual.norm` (lr=1e-4) + `yolo_head` (lr=6e-4).
  - Add a gentle feature-anchor loss (`0.15 * SmoothL1(h_28_tuned, h_28_frozen)`) so the unfrozen blocks
    sharpen for small macOS UI boxes WITHOUT breaking the downstream 192-d `TinyLatentPredictor` & 8-action head!

Exports updated single ~22.4 MB offline Q8_0 GGUF:
  /content/gui-jepa-yolo-19m-macos-v4b-q8_0.gguf
"""
import io
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.ops import generalized_box_iou_loss, nms
from transformers import BertConfig, BertModel, BertTokenizer

try:
    import gguf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    import gguf

VDIM = 192
TDIM = 256
PDIM = 256
A_DIM = 16
AUX_DIM = 11
MACOS_KINDS = ["click", "double_click", "right_click", "input_text", "hotkey", "scroll", "open_app", "wait"]


def build_2d_sincos_pos_emb(h, w, embed_dim):
    grid_y, grid_x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    pos_y, pos_x = grid_y.reshape(-1), grid_x.reshape(-1)
    half = embed_dim // 2
    omega = 1.0 / (10000 ** (torch.arange(half // 2, dtype=torch.float32) / (half // 2)))
    out_y = torch.einsum("n,k->nk", pos_y, omega)
    out_y = torch.cat([out_y.sin(), out_y.cos()], dim=-1)
    out_x = torch.einsum("n,k->nk", pos_x, omega)
    out_x = torch.cat([out_x.sin(), out_x.cos()], dim=-1)
    return torch.cat([out_y, out_x], dim=-1)


class TinyLatentPredictor(nn.Module):
    def __init__(self, embed_dim=VDIM, action_dim=A_DIM + VDIM, depth=2, heads=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_proj = nn.Sequential(nn.Linear(action_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        pe = build_2d_sincos_pos_emb(14, 14, embed_dim)
        self.register_buffer("pos_emb", pe.unsqueeze(0))
        self.future_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)


class TinyYoloBoxHead(nn.Module):
    def __init__(self, in_dim=VDIM, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, 6, kernel_size=1),
        )

    def forward(self, fmap):
        return self.net(fmap)


class TinyMacosYoloJepa(nn.Module):
    def __init__(self, text_config):
        super().__init__()
        self.visual = timm.create_model(
            "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            pretrained=False, num_classes=0, global_pool="", dynamic_img_size=False,
        )
        self.text_encoder = BertModel(text_config)
        self.predictor = TinyLatentPredictor(embed_dim=VDIM, action_dim=A_DIM + VDIM, depth=2, heads=4)
        self.proj_v = nn.Sequential(nn.Linear(VDIM * 2, PDIM), nn.GELU(), nn.Linear(PDIM, PDIM))
        self.proj_t = nn.Sequential(nn.Linear(TDIM, PDIM), nn.GELU(), nn.Linear(PDIM, PDIM))
        self.act_proj = nn.Sequential(nn.Linear(A_DIM, 128), nn.GELU(), nn.Linear(128, PDIM))
        self.kind_head = nn.Linear(PDIM, len(MACOS_KINDS))
        self.kind_bias = nn.Parameter(torch.zeros(len(MACOS_KINDS)))
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.elem_head = nn.Sequential(
            nn.Linear(TDIM * 4 + AUX_DIM, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        )
        self.elem_weight = nn.Parameter(torch.tensor(1.5))
        self.yolo_head = TinyYoloBoxHead(in_dim=VDIM, hidden_dim=128)

    @torch.no_grad()
    def forward_until_block10(self, x):
        """Run frozen patch_embed + pos_embed + blocks[0..9]."""
        v = self.visual
        x = v.patch_embed(x)
        x = v._pos_embed(x)
        x = v.patch_drop(x)
        x = v.norm_pre(x)
        for i in range(10):
            x = v.blocks[i](x)
        return x  # (B, 197, 192)

    def forward_from_block10_to_h28(self, x_blk10):
        """x_blk10: (B, 4, 197, 192) -> h_28 fmap: (B, 192, 28, 28)."""
        B = x_blk10.size(0)
        x = x_blk10.reshape(B * 4, 197, VDIM)
        x = self.visual.blocks[10](x)
        x = self.visual.blocks[11](x)
        x = self.visual.norm(x)
        patches = x[:, 1:, :].reshape(B, 4, 14, 14, VDIM)
        top = torch.cat([patches[:, 0], patches[:, 1]], dim=2)  # (B, 14, 28, 192)
        bot = torch.cat([patches[:, 2], patches[:, 3]], dim=2)  # (B, 14, 28, 192)
        h_28 = torch.cat([top, bot], dim=1)  # (B, 28, 28, 192)
        return h_28.permute(0, 3, 1, 2).contiguous()


def build_yolo_target(boxes, edits, grid=28):
    tgt = torch.zeros(6, grid, grid, dtype=torch.float32)
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]), reverse=True)
    for i in order:
        x0, y0, x1, y1 = boxes[i]
        bw = max(0.01, min(1.0, x1 - x0))
        bh = max(0.01, min(1.0, y1 - y0))
        cx = max(0.0, min(0.9999, (x0 + x1) / 2.0))
        cy = max(0.0, min(0.9999, (y0 + y1) / 2.0))
        gx, gy = cx * grid, cy * grid
        ix, iy = min(grid - 1, int(gx)), min(grid - 1, int(gy))
        tgt[0, iy, ix] = 1.0
        tgt[1, iy, ix] = float(edits[i])
        tgt[2, iy, ix] = gx - ix
        tgt[3, iy, ix] = gy - iy
        tgt[4, iy, ix] = bw
        tgt[5, iy, ix] = bh
    return tgt


def focal_bce_with_logits(logits, targets, alpha=0.75, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    w = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


def decode_batch_boxes(pred, conf_thresh=0.28, iou_thresh=0.45, max_boxes=48):
    obj = torch.sigmoid(pred[0])
    dx, dy = torch.sigmoid(pred[2]), torch.sigmoid(pred[3])
    bw = torch.sigmoid(pred[4]).clamp(min=0.015, max=1.0)
    bh = torch.sigmoid(pred[5]).clamp(min=0.015, max=1.0)
    gy, gx = torch.meshgrid(torch.arange(28, device=pred.device, dtype=torch.float32), torch.arange(28, device=pred.device, dtype=torch.float32), indexing="ij")
    cx, cy = (gx + dx) / 28.0, (gy + dy) / 28.0
    boxes = torch.stack([(cx - bw / 2).clamp(0, 1), (cy - bh / 2).clamp(0, 1), (cx + bw / 2).clamp(0, 1), (cy + bh / 2).clamp(0, 1)], dim=-1).reshape(-1, 4)
    scores = obj.reshape(-1)
    mask = scores >= conf_thresh
    if mask.sum().item() == 0:
        topk = torch.topk(scores, 16).indices
        return boxes[topk], scores[topk]
    bm, sm = boxes[mask], scores[mask]
    keep = nms(bm, sm, iou_thresh)[:max_boxes]
    return bm[keep], sm[keep]


def box_iou_matrix(b1, b2):
    ix0 = torch.maximum(b1[:, None, 0], b2[None, :, 0])
    iy0 = torch.maximum(b1[:, None, 1], b2[None, :, 1])
    ix1 = torch.minimum(b1[:, None, 2], b2[None, :, 2])
    iy1 = torch.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
    a1 = (b1[:, 2] - b1[:, 0]).clamp(min=0) * (b1[:, 3] - b1[:, 1]).clamp(min=0)
    a2 = (b2[:, 2] - b2[:, 0]).clamp(min=0) * (b2[:, 3] - b2[:, 1]).clamp(min=0)
    return inter / (a1[:, None] + a2[None, :] - inter + 1e-6)


def export_v4_gguf(model: TinyMacosYoloJepa, tok_dir: Path, out_path: str, metrics: dict):
    w = gguf.GGUFWriter(out_path, arch="tiny_gui_jepa_20m")
    w.add_string("general.name", "gui-jepa-yolo-19m-macos-v4b-q8_0")
    w.add_string("gui_jepa.action_space", "macos_v4b_yolo_unfrozen2")
    w.add_string("gui_jepa.kinds_json", json.dumps(MACOS_KINDS))
    w.add_string("gui_jepa.metrics_json", json.dumps(metrics))
    w.add_string("gui_jepa.text_config_json", model.text_encoder.config.to_json_string())
    tok_files = {fn: (tok_dir / fn).read_text(encoding="utf-8") for fn in ("tokenizer.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json") if (tok_dir / fn).is_file()}
    w.add_string("gui_jepa.tokenizer_files_json", json.dumps(tok_files))
    sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    w.add_string("gui_jepa.tensor_shapes_json", json.dumps({k: list(v.shape) for k, v in sd.items()}))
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

    tok = BertTokenizer.from_pretrained("prajjwal1/bert-mini")
    tok_dir = Path("/content/bert_mini_tok")
    tok.save_pretrained(str(tok_dir))
    cfg = BertConfig.from_pretrained("prajjwal1/bert-mini")

    model = TinyMacosYoloJepa(cfg).to(device)
    model.load_state_dict(torch.load("/content/tiny_yolo_jepa_19m_macos_best.pt", map_location="cpu"), strict=True)
    print("[model] Loaded Stage A v4 YOLO-JEPA checkpoint (18.65M)", flush=True)

    # Freeze everything EXCEPT visual.blocks[10], visual.blocks[11], visual.norm, and yolo_head!
    for p in model.parameters():
        p.requires_grad_(False)
    unfrozen_vit_params = list(model.visual.blocks[10].parameters()) + list(model.visual.blocks[11].parameters()) + list(model.visual.norm.parameters())
    for p in unfrozen_vit_params:
        p.requires_grad_(True)
    for p in model.yolo_head.parameters():
        p.requires_grad_(True)
    print(f"[stageB] Unfrozen ViT blocks 10-11 + norm: {sum(p.numel() for p in unfrozen_vit_params)/1e6:.2f}M | yolo_head: {sum(p.numel() for p in model.yolo_head.parameters())/1e6:.2f}M", flush=True)

    # Precompute frozen blocks 0..9 outputs + frozen Stage-A anchor h_28 ONCE per screen
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    @torch.no_grad()
    def encode_blk10_and_anchor(im: Image.Image):
        model.eval()
        w, h = im.size
        mx, my = w // 2, h // 2
        views = [im.crop((0, 0, mx, my)), im.crop((mx, 0, w, my)), im.crop((0, my, mx, h)), im.crop((mx, my, w, h))]
        batch = torch.stack([tf(v) for v in views]).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            x10 = model.forward_until_block10(batch)  # (4, 197, 192)
            h28_ref = model.forward_from_block10_to_h28(x10.unsqueeze(0))[0]  # (192, 28, 28)
        return x10.half().cpu(), h28_ref.half().cpu()

    t0 = time.perf_counter()
    x10_list, ref_list, targets, raw_gt_boxes = [], [], [], []

    os_zip = hf_hub_download("OS-Copilot/OS-Atlas-data", "desktop_domain/macos_images.zip", repo_type="dataset")
    os_json = hf_hub_download("OS-Copilot/OS-Atlas-data", "desktop_domain/macos_splited.json", repo_type="dataset")
    zf_os = zipfile.ZipFile(os_zip)
    os_idx = {os.path.basename(m): m for m in zf_os.namelist() if not m.endswith("/")}
    annos = json.load(open(os_json, "r", encoding="utf-8"))
    rng = random.Random(42)
    rng.shuffle(annos)
    n_os = 0
    for a in annos:
        fn = os.path.basename(a["img_filename"])
        if fn not in os_idx:
            continue
        boxes, edits = [], []
        for el in a.get("elements", []):
            b = el.get("bbox")
            if not b or len(b) != 4:
                continue
            x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in b]
            if x1 > x0 + 0.005 and y1 > y0 + 0.005 and (x1 - x0) * (y1 - y0) < 0.65:
                dtype = str(el.get("data_type") or "").lower()
                is_ed = 1.0 if ("text" in dtype and ("field" in dtype or "area" in dtype or "search" in dtype)) else 0.0
                boxes.append([x0, y0, x1, y1])
                edits.append(is_ed)
        if len(boxes) < 3:
            continue
        try:
            with zf_os.open(os_idx[fn]) as fp:
                im = Image.open(io.BytesIO(fp.read())).convert("RGB")
                x10, h28_ref = encode_blk10_and_anchor(im)
        except Exception:
            continue
        x10_list.append(x10)
        ref_list.append(h28_ref)
        targets.append(build_yolo_target(boxes, edits, grid=28))
        raw_gt_boxes.append(torch.tensor(boxes, dtype=torch.float32))
        n_os += 1
        if n_os >= 1200:
            break
    print(f"[data] Cached {n_os} OS-Atlas macOS block-10 inputs in {time.perf_counter()-t0:.1f}s", flush=True)

    oa_zip = hf_hub_download("Writer/omniact", "data.zip", repo_type="dataset")
    oa_tr = json.load(open(hf_hub_download("Writer/omniact", "train.json", repo_type="dataset")))
    zf_oa = zipfile.ZipFile(oa_zip)
    oa_names = set(zf_oa.namelist())
    resolve_oa = lambda p: p if p in oa_names else (p.replace("data/", "", 1) if p.replace("data/", "", 1) in oa_names else None)
    seen_oa = set()
    EDIT_KW = ("search", "input", "text", "field", "type", "url", "address", "email", "box")
    for v in oa_tr.values():
        if v["task"].split("/")[2] != "desktop":
            continue
        ip, bp = resolve_oa(v["image"]), resolve_oa(v["box"])
        if not (ip and bp) or ip in seen_oa:
            continue
        seen_oa.add(ip)
        try:
            with zf_oa.open(ip) as fp:
                im = Image.open(io.BytesIO(fp.read())).convert("RGB")
                W, H = im.size
                x10, h28_ref = encode_blk10_and_anchor(im)
        except Exception:
            continue
        raw = json.loads(zf_oa.read(bp).decode("utf-8"))
        boxes, edits = [], []
        for item in raw.values():
            tl, br = item.get("top_left"), item.get("bottom_right")
            lbl = str(item.get("label") or "").lower()
            if tl and br and len(tl) == 2 and len(br) == 2:
                x0, y0 = max(0.0, min(1.0, float(tl[0]) / W)), max(0.0, min(1.0, float(tl[1]) / H))
                x1, y1 = max(0.0, min(1.0, float(br[0]) / W)), max(0.0, min(1.0, float(br[1]) / H))
                if x1 > x0 + 0.005 and y1 > y0 + 0.005 and (x1 - x0) * (y1 - y0) < 0.65:
                    boxes.append([x0, y0, x1, y1])
                    edits.append(1.0 if any(k in lbl for k in EDIT_KW) else 0.0)
        if len(boxes) >= 3:
            x10_list.append(x10)
            ref_list.append(h28_ref)
            targets.append(build_yolo_target(boxes, edits, grid=28))
            raw_gt_boxes.append(torch.tensor(boxes, dtype=torch.float32))
    print(f"[data] TOTAL={len(x10_list)} screens cached in {time.perf_counter()-t0:.1f}s", flush=True)

    # Exact same train/val split as Stage A (seed 42, 120 held-out val screens)
    idxs = list(range(len(x10_list)))
    rng.shuffle(idxs)
    va_idx, tr_idx = idxs[:120], idxs[120:]
    X_tr = torch.stack([x10_list[i] for i in tr_idx])
    R_tr = torch.stack([ref_list[i] for i in tr_idx])
    Y_tr = torch.stack([targets[i] for i in tr_idx])
    X_va = torch.stack([x10_list[i] for i in va_idx])
    R_va = torch.stack([ref_list[i] for i in va_idx])
    gt_va = [raw_gt_boxes[i] for i in va_idx]
    del x10_list, ref_list, targets

    gy, gx = torch.meshgrid(torch.arange(28, device=device, dtype=torch.float32), torch.arange(28, device=device, dtype=torch.float32), indexing="ij")

    @torch.no_grad()
    def eval_stageb():
        model.eval()
        hit50 = hit30 = tot_gt = tot_pred = 0
        cos_sum = 0.0
        n_b = 0
        for s in range(0, X_va.size(0), 16):
            xb = X_va[s : s + 16].to(device).float()
            rb = R_va[s : s + 16].to(device).float()
            h28 = model.forward_from_block10_to_h28(xb)
            cos_sum += float(F.cosine_similarity(h28.flatten(2), rb.flatten(2), dim=1).mean().item())
            n_b += 1
            preds = model.yolo_head(h28)
            for bi in range(preds.size(0)):
                pb, _ = decode_batch_boxes(preds[bi], conf_thresh=0.28, iou_thresh=0.45, max_boxes=48)
                gb = gt_va[s + bi].to(device)
                tot_gt += gb.size(0)
                tot_pred += pb.size(0)
                if pb.size(0) > 0 and gb.size(0) > 0:
                    ious = box_iou_matrix(gb, pb).max(dim=1).values
                    hit50 += int((ious >= 0.50).sum().item())
                    hit30 += int((ious >= 0.30).sum().item())
        return hit50 / max(1, tot_gt), hit30 / max(1, tot_gt), tot_pred / max(1, X_va.size(0)), cos_sum / max(1, n_b)

    r50_0, r30_0, avg_0, cos_0 = eval_stageb()
    print(f"[stageB] BEFORE unfreeze | R@48(IoU>=0.5)={r50_0:.1%} (IoU>=0.3)={r30_0:.1%} | avg_boxes={avg_0:.1f} | anchor_cos={cos_0:.4f}", flush=True)

    loader = DataLoader(TensorDataset(X_tr, R_tr, Y_tr), batch_size=16, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW([
        {"params": unfrozen_vit_params, "lr": 1.2e-4, "weight_decay": 0.02},
        {"params": model.yolo_head.parameters(), "lr": 6e-4, "weight_decay": 0.01},
    ])
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_r50 = r50_0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.visual.blocks[10].train()
        model.visual.blocks[11].train()
        model.visual.norm.train()
        model.yolo_head.train()
        lsum = 0.0
        for xb, rb, yb in loader:
            xb = xb.to(device, non_blocking=True).float()
            rb = rb.to(device, non_blocking=True).float()
            yb = yb.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                h28 = model.forward_from_block10_to_h28(xb)
                pred = model.yolo_head(h28)
                loss_anchor = F.smooth_l1_loss(h28.float(), rb) + (1.0 - F.cosine_similarity(h28.float().flatten(2), rb.flatten(2), dim=1).mean())
                loss_obj = focal_bce_with_logits(pred[:, 0].float(), yb[:, 0])
                pos = yb[:, 0] > 0.5
                if pos.any():
                    loss_edit = F.binary_cross_entropy_with_logits(pred[:, 1].float()[pos], yb[:, 1][pos])
                    p_dx = torch.sigmoid(pred[:, 2].float())
                    p_dy = torch.sigmoid(pred[:, 3].float())
                    p_bw = torch.sigmoid(pred[:, 4].float()).clamp(min=0.01, max=1.0)
                    p_bh = torch.sigmoid(pred[:, 5].float()).clamp(min=0.01, max=1.0)
                    p_cx = (gx.unsqueeze(0) + p_dx) / 28.0
                    p_cy = (gy.unsqueeze(0) + p_dy) / 28.0
                    p_boxes = torch.stack([
                        (p_cx - p_bw / 2).clamp(0, 1), (p_cy - p_bh / 2).clamp(0, 1),
                        (p_cx + p_bw / 2).clamp(0, 1), (p_cy + p_bh / 2).clamp(0, 1),
                    ], dim=-1)[pos]
                    t_cx = (gx.unsqueeze(0) + yb[:, 2]) / 28.0
                    t_cy = (gy.unsqueeze(0) + yb[:, 3]) / 28.0
                    t_boxes = torch.stack([
                        (t_cx - yb[:, 4] / 2).clamp(0, 1), (t_cy - yb[:, 5] / 2).clamp(0, 1),
                        (t_cx + yb[:, 4] / 2).clamp(0, 1), (t_cy + yb[:, 5] / 2).clamp(0, 1),
                    ], dim=-1)[pos]
                    loss_box = F.smooth_l1_loss(p_boxes, t_boxes) + 0.5 * generalized_box_iou_loss(p_boxes, t_boxes, reduction="mean")
                    loss = 2.0 * loss_obj + 2.5 * loss_box + 0.4 * loss_edit + 0.15 * loss_anchor
                else:
                    loss = 2.0 * loss_obj + 0.15 * loss_anchor

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unfrozen_vit_params + list(model.yolo_head.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            lsum += float(loss.item())
        sched.step()

        if ep in (1, 5, 10, 15, 20, epochs):
            r50, r30, avg_b, cos_a = eval_stageb()
            if r50 > best_r50:
                best_r50 = r50
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"[stageB] Epoch {ep:2d}/{epochs} | loss={lsum/len(loader):.4f} | R@48(IoU>=0.5)={r50:.1%} (IoU>=0.3)={r30:.1%} | avg_boxes={avg_b:.1f} | anchor_cos={cos_a:.4f}", flush=True)

    model.load_state_dict(best_sd)
    r50, r30, avg_b, cos_a = eval_stageb()
    metrics = {
        "total_params_m": 18.65,
        "stageA_val_R50": round(r50_0, 4),
        "stageB_val_R50": round(r50, 4),
        "stageB_val_R30": round(r30, 4),
        "anchor_cos_vs_stageA": round(cos_a, 4),
        "avg_boxes_per_screen": round(avg_b, 1),
    }
    print(f"[done] Stage B finished in {time.perf_counter()-t_tr:.1f}s | {metrics}", flush=True)
    torch.save(best_sd, "/content/tiny_yolo_jepa_19m_macos_v4b_best.pt")
    export_v4_gguf(model, tok_dir, "/content/gui-jepa-yolo-19m-macos-v4b-q8_0.gguf", metrics)


if __name__ == "__main__":
    main()
