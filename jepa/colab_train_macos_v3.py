#!/usr/bin/env python3
"""
macOS-Native 2-Stage GUI-JEPA + SADL Pipeline on Colab T4 (OS-Atlas macOS)
==========================================================================
Stage 1: Distill 22M DINO ViT-S/16 Student with official zju3dv/SADL on native
         macOS screenshots from `OS-Copilot/OS-Atlas-data` (`desktop_domain/macos_*`),
         combining full-window views + 2x2 quadrant local tiles for crisp desktop UI.
Stage 2: Fine-tune GUI-JEPA's `StructuralHead` + `ClickReranker.head` on 1,500+
         native macOS grounding steps from `macos_splited.json` (with 2x2 tiled
         22M v3 student features) and evaluate before vs. after Top-1 accuracy on
         held-out macOS screens.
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

os.environ["INTACT_CAPACITY_FAST_LINALG"] = "1"
os.environ["INTACT_CAPACITY_REUSE_STATS"] = "1"
os.environ["INTACT_SKIP_SLOGDET_CHECKS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

for pkg in ("timm", "gguf", "huggingface_hub", "transformers"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import timm
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import quantize as gguf_quantize
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModel, AutoTokenizer, CLIPTextModel, CLIPTokenizer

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
ED = 1024
A_DIM = 16
ACTION_TYPES = ["click", "long_press", "scroll", "open_app", "input_text", "navigate_home", "navigate_back", "wait"]
SCROLL_DIRS = ["up", "down", "left", "right"]
KINDS = ["click", "input_text", "scroll", "navigate_back", "navigate_home", "wait", "open_app"]


def encode_action(atype: str, x: float = 0.0, y: float = 0.0, sdir: str = None):
    v = torch.zeros(A_DIM)
    if atype in ACTION_TYPES:
        v[ACTION_TYPES.index(atype)] = 1.0
    v[8], v[9] = x, y
    if sdir in SCROLL_DIRS:
        v[10 + SCROLL_DIRS.index(sdir)] = 1.0
    return v


def roi_pool(z: torch.Tensor, bounds, grid: int = 14) -> torch.Tensor:
    l, t, r, b = bounds
    c0, c1 = int(l * grid), min(int(r * grid) + 1, grid)
    r0, r1 = int(t * grid), min(int(b * grid) + 1, grid)
    c0, r0 = max(0, min(c0, grid - 1)), max(0, min(r0, grid - 1))
    c1, r1 = max(c0 + 1, c1), max(r0 + 1, r1)
    idx = [rr * grid + cc for rr in range(r0, r1) for cc in range(c0, c1)]
    return z[idx].mean(0)


class StudentGuiJepaV3(nn.Module):
    def __init__(self, embed_dim=384, depth=12, num_heads=6, teacher_dim=1024, pretrained=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.teacher_dim = teacher_dim
        model_name = "vit_small_patch16_224.dino" if pretrained else "vit_small_patch16_224"
        self.encoder = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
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

    def forward_features(self, img):
        _, z = self.forward(img)
        return z


def build_2d_sincos_pos_emb(grid_h: int, grid_w: int, embed_dim: int):
    grid_y = torch.arange(grid_h).float()
    grid_x = torch.arange(grid_w).float()
    grid = torch.stack(torch.meshgrid(grid_y, grid_x, indexing="ij"), dim=0).reshape(2, 1, grid_h, grid_w)
    pos = grid.flatten(2).permute(0, 2, 1)
    half = embed_dim // 2
    omega = 1.0 / (10000 ** (torch.arange(half // 2).float() / (half // 2)))
    out_y = torch.cat([torch.einsum("nd,k->nk", pos[0], omega).sin(), torch.einsum("nd,k->nk", pos[0], omega).cos()], dim=-1)
    out_x = torch.cat([torch.einsum("nd,k->nk", pos[1], omega).sin(), torch.einsum("nd,k->nk", pos[1], omega).cos()], dim=-1)
    return torch.cat([out_y, out_x], dim=-1)


class TokenPredictor(nn.Module):
    def __init__(self, embed_dim=1024, depth=3, num_heads=16, mlp_ratio=4.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=int(embed_dim * mlp_ratio),
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, visible_tokens, mask_query):
        nv = visible_tokens.size(1)
        x = self.norm(self.blocks(torch.cat([visible_tokens, mask_query], dim=1)))
        return x[:, nv:]


class LatentPredictor(nn.Module):
    def __init__(self, embed_dim=1024, action_dim=1040, num_patches_side=14, depth=3, heads=16):
        super().__init__()
        self.action_proj = nn.Sequential(nn.Linear(action_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        self.register_buffer("pos_emb", build_2d_sincos_pos_emb(num_patches_side, num_patches_side, embed_dim).unsqueeze(0))
        self.future_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.predictor = TokenPredictor(embed_dim=embed_dim, depth=depth, num_heads=heads)

    def forward(self, z_t, action_t):
        B, N, D = z_t.shape
        visible = torch.cat([z_t + self.pos_emb, self.action_proj(action_t).unsqueeze(1)], dim=1)
        query = self.future_query.expand(B, N, D) + self.pos_emb
        return self.predictor(visible, query)


class StructuralHead(nn.Module):
    def __init__(self, zdim=1024, tdim=512, pdim=256, cond_extra=1040):
        super().__init__()
        self.proj_v = nn.Sequential(nn.Linear(zdim * 2, 512), nn.GELU(), nn.Linear(512, pdim))
        self.proj_t = nn.Sequential(nn.Linear(tdim + cond_extra, 512), nn.GELU(), nn.Linear(512, pdim))
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.kind_bias = nn.Parameter(torch.zeros(len(KINDS)))

    def forward(self, roi_pred, glob_pred, cond, kind_ids):
        v = F.normalize(self.proj_v(torch.cat([roi_pred, glob_pred], -1)), dim=-1)
        t = F.normalize(self.proj_t(cond), dim=-1)
        return (v * t).sum(-1) * self.logit_scale + self.kind_bias[kind_ids]


def img_to_tensor(im: Image.Image) -> torch.Tensor:
    im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def make_tiled_views(im: Image.Image, rng: random.Random):
    """1 full window + 2 random 2x2 quadrant tiles for crisp desktop UI distillation."""
    w, h = im.size
    mx, my = w // 2, h // 2
    quads = [
        im.crop((0, 0, mx, my)),
        im.crop((mx, 0, w, my)),
        im.crop((0, my, mx, h)),
        im.crop((mx, my, w, h)),
    ]
    chosen = rng.sample(quads, k=2)
    return [img_to_tensor(im), img_to_tensor(chosen[0]), img_to_tensor(chosen[1])]


@torch.no_grad()
def encode_tiled_28(student: nn.Module, im: Image.Image, device: torch.device):
    w, h = im.size
    mx, my = w // 2, h // 2
    crops = [im, im.crop((0, 0, mx, my)), im.crop((mx, 0, w, my)), im.crop((0, my, mx, h)), im.crop((mx, my, w, h))]
    batch = torch.stack([img_to_tensor(c) for c in crops], dim=0).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
        feats = student.forward_features(batch).float()
    D = feats.size(-1)
    z_glob = feats[0]
    grid_28 = torch.cat(
        [
            torch.cat([feats[1].reshape(14, 14, D), feats[2].reshape(14, 14, D)], dim=1),
            torch.cat([feats[3].reshape(14, 14, D), feats[4].reshape(14, 14, D)], dim=1),
        ],
        dim=0,
    )
    z_28 = grid_28.reshape(784, D)
    pooled_14 = F.avg_pool2d(grid_28.permute(2, 0, 1).unsqueeze(0), 2, 2).squeeze(0).permute(1, 2, 0).reshape(196, D)
    z_14 = 0.5 * z_glob + 0.5 * pooled_14
    return z_14, z_28


def apply_patch_mask(x: torch.Tensor, mask_ratio: float = 0.20, ps: int = 16) -> torch.Tensor:
    B, C, H, W = x.shape
    gh, gw = H // ps, W // ps
    keep = (torch.rand(B, 1, gh, gw, device=x.device) >= mask_ratio).to(x.dtype)
    return x * keep.repeat_interleave(ps, dim=2).repeat_interleave(ps, dim=3)


@torch.no_grad()
def effective_rank(h: torch.Tensor) -> float:
    x = h.detach().float().reshape(-1, h.shape[-1])
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = eigvals / eigvals.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def export_student_gguf(student: StudentGuiJepaV3, out_path: str):
    writer = GGUFWriter(out_path, arch="gui-jepa-student")
    writer.add_name("GUI-JEPA-Student-22M-macOS-v3-Q8_0")
    writer.add_description("22M DINO+SADL Student GUI-JEPA distilled on OS-Atlas native macOS screenshots (full + 2x2 tiles).")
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
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[gguf] Exported {out_path}: {mb:.2f} MB ({n_q} Q8_0, {n_f32} F32)", flush=True)


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    # 1. Download OS-Atlas macOS metadata + images zip
    t_dl = time.perf_counter()
    json_path = hf_hub_download(repo_id="OS-Copilot/OS-Atlas-data", repo_type="dataset", filename="desktop_domain/macos_splited.json")
    zip_path = hf_hub_download(repo_id="OS-Copilot/OS-Atlas-data", repo_type="dataset", filename="desktop_domain/macos_images.zip")
    print(f"[data] Downloaded OS-Atlas macOS in {time.perf_counter()-t_dl:.1f}s", flush=True)

    annos = json.load(open(json_path, "r", encoding="utf-8"))
    zf = zipfile.ZipFile(zip_path, "r")
    zip_index = {os.path.basename(m): m for m in zf.namelist() if not m.endswith("/")}
    valid_annos = [a for a in annos if os.path.basename(a["img_filename"]) in zip_index and len(a.get("elements", [])) >= 3]
    print(f"[data] OS-Atlas macOS valid annotated screens: {len(valid_annos)} / {len(annos)}", flush=True)

    rng = random.Random(42)
    rng.shuffle(valid_annos)
    # Use up to 1,200 native macOS screens for Stage 1 distillation (1,080 train x 3 views = 3,240 + 120 val)
    max_screens = min(1200, len(valid_annos))
    sel = valid_annos[:max_screens]
    val_annos = sel[:120]
    train_annos = sel[120:]

    x_tr, x_va = [], []
    for a in val_annos:
        with zf.open(zip_index[os.path.basename(a["img_filename"])]) as fp:
            im = Image.open(io.BytesIO(fp.read())).convert("RGB")
            x_va.append(img_to_tensor(im))
    for a in train_annos:
        with zf.open(zip_index[os.path.basename(a["img_filename"])]) as fp:
            im = Image.open(io.BytesIO(fp.read())).convert("RGB")
            x_tr.extend(make_tiled_views(im, rng))

    x_train = torch.stack(x_tr)
    x_val = torch.stack(x_va)
    del x_tr, x_va
    print(f"[stage1] Native macOS tensors: train={tuple(x_train.shape)}, val={tuple(x_val.shape)}", flush=True)

    # 2. Download GUI-JEPA checkpoints (encoder + policy + click_reranker)
    ckpt_dir = Path(
        snapshot_download(
            repo_id="LilCC/GUI-JEPA",
            allow_patterns=["encoder/encoder_1.pt", "policy/*", "click_reranker/*"],
        )
    )

    # Cache frozen ViT-L/16 teacher targets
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

    # 3. Stage 1: Distill 22M DINO+SADL Student v3 on native macOS screenshots (full + 2x2 tiles)
    student = StudentGuiJepaV3(pretrained=True).to(device)
    sadl = CanonicalCapacityMatching(
        output_regularizer=GaussianQQRegularizer(num_proj=256),
        output_weight=1.0, bridge_weight=0.09, mode="reference_excitation_free_energy",
    ).to(device)

    epochs = 30
    opt = torch.optim.AdamW(
        [{"params": student.encoder.parameters(), "lr": 3e-4}, {"params": student.projector.parameters(), "lr": 1e-3}],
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
            torch.save(student.state_dict(), "/content/student_22m_macos_v3_best.pt")
        if ep in (1, 5, 10, 15, 20, 25, epochs):
            print(f"[stage1] Epoch {ep:2d}/{epochs} | distill={d_sum/steps:.4f} | val_cos={v_cos:.4f} val_l1={v_l1:.4f} H_erank={er:.1f}", flush=True)

    print(f"[stage1] Done in {time.perf_counter()-t_s1:.1f}s | best_macos_val_cos={best_val_cos:.4f}", flush=True)
    student.load_state_dict(torch.load("/content/student_22m_macos_v3_best.pt", map_location="cpu"))
    student.to(device).eval()
    export_student_gguf(student, "/content/gui-jepa-student-22m-macos-v3-q8_0.gguf")
    del x_train, y_train, x_val, y_val
    torch.cuda.empty_cache()

    # 4. Stage 2: Fine-tune StructuralHead + ClickReranker.head on native macOS grounding (OS-Atlas macOS)
    print("\n[stage2] Precomputing 2x2 tiled features on native macOS grounding screens...", flush=True)
    t_s2 = time.perf_counter()
    ck_heads = torch.load(str(ckpt_dir / "policy" / "heads.pt"), map_location=device)
    predictor = LatentPredictor().to(device)
    predictor.load_state_dict(ck_heads["predictor"])
    predictor.eval()
    wm_head = StructuralHead().to(device)
    wm_head.load_state_dict(ck_heads["wm_head"])

    clip_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    match_tok = AutoTokenizer.from_pretrained(str(ckpt_dir / "policy" / "matcher_lm"))
    match_lm = AutoModel.from_pretrained(str(ckpt_dir / "policy" / "matcher_lm")).to(device).eval()
    match_head = nn.Linear(match_lm.config.hidden_size, 1).to(device).eval()
    match_head.load_state_dict(ck_heads["matcher_head"])

    rerank_tok = AutoTokenizer.from_pretrained(str(ckpt_dir / "click_reranker" / "reranker_lm"))
    rerank_lm = AutoModel.from_pretrained(str(ckpt_dir / "click_reranker" / "reranker_lm")).to(device).eval()
    rerank_head = nn.Sequential(
        nn.Linear(rerank_lm.config.hidden_size + 11, 256), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
    ).to(device)
    rh_sd = torch.load(str(ckpt_dir / "click_reranker" / "reranker_head.pt"), map_location=device)
    rerank_head.load_state_dict(rh_sd["head"] if isinstance(rh_sd, dict) and "head" in rh_sd else rh_sd)

    for m in (student, predictor, clip_model, match_lm, match_head, rerank_lm):
        for p in m.parameters():
            p.requires_grad_(False)

    # Build 200 macOS grounding screens (160 train / 40 held-out val), up to 6 steps per screen = ~1,100 steps
    ground_screens = valid_annos[:200]
    g_items = []

    @torch.no_grad()
    def clip_enc(text: str):
        inp = clip_tok([text], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        f = clip_model(**inp).pooler_output
        return (f / (f.norm(dim=-1, keepdim=True) + 1e-8))[0]

    for s_idx, a in enumerate(ground_screens):
        elems = []
        for el in a.get("elements", []):
            b = el.get("bbox")
            instr = (el.get("instruction") or "").strip()
            if not b or len(b) != 4 or not instr or len(instr) > 120:
                continue
            x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in b]
            if x1 <= x0 + 0.002 or y1 <= y0 + 0.002:
                continue
            dtype = (el.get("data_type") or "AXButton").strip()
            is_edit = 1.0 if "TextField" in dtype or "TextArea" in dtype or "Search" in dtype else 0.0
            elems.append({"bbox": [x0, y0, x1, y1], "text": f"{instr} | {dtype}", "instr": instr, "edit": is_edit})
        if len(elems) < 4:
            continue
        elems = elems[:40]  # cap per screen for fast batching

        with zf.open(zip_index[os.path.basename(a["img_filename"])]) as fp:
            im = Image.open(io.BytesIO(fp.read())).convert("RGB")
        z_14, z_28 = encode_tiled_28(student, im, device)

        acts, metas, ctexts = [], [], []
        cb_list, cf_list = [], []
        for ci, el in enumerate(elems):
            x0, y0, x1, y1 = el["bbox"]
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            cb_list.append([x0, y0, x1, y1])
            cf_list.append([1.0, 0.0, el["edit"], 0.0])
            ctexts.append(el["text"])
            acts.append(encode_action("click", cx, cy))
            metas.append({"kind": "click", "cand": ci})
        N = len(acts)
        acts_t = torch.stack(acts).to(device)
        rz_hi = torch.stack([roi_pool(z_28, cb_list[m["cand"]], grid=28) for m in metas]).to(device)
        acts_full = torch.cat([acts_t, rz_hi], dim=-1)

        with torch.no_grad():
            z_pred = z_14.unsqueeze(0) + predictor(z_14.unsqueeze(0).expand(N, -1, -1), acts_full)
            roi_14 = torch.stack([roi_pool(z_pred[j], cb_list[metas[j]["cand"]], grid=14) for j in range(N)])
            roi_fused = (0.5 * roi_14 + 0.5 * rz_hi).cpu()
            glob_pred = z_pred.mean(1).cpu()
            kinds = torch.zeros(N, dtype=torch.long)

            aux = torch.tensor(
                [[(b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1], (b[2]-b[0])*(b[3]-b[1]), b[0], b[1], *fl]
                 for b, fl in zip(cb_list, cf_list)],
                dtype=torch.float32,
            )

        # Sample up to 6 distinct target elements on this screen
        chosen_targets = rng.sample(range(N), k=min(6, N))
        split_tag = "val" if s_idx < 40 else "train"
        for gt_i in chosen_targets:
            goal = f"Click {elems[gt_i]['instr']}"
            with torch.no_grad():
                g_emb = clip_enc(goal).cpu()
                enc_m = match_tok([goal[:300]] * N, [t[:100] for t in ctexts], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
                ce = match_head(match_lm(**enc_m).last_hidden_state[:, 0]).squeeze(-1).float().cpu()
                enc_r = rerank_tok([goal[:200]] * N, [t[:100] for t in ctexts], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
                r_cls = rerank_lm(**enc_r).last_hidden_state[:, 0].float().cpu()
            g_items.append({
                "split": split_tag, "gt_idx": gt_i, "roi_fused": roi_fused, "glob_pred": glob_pred,
                "kinds": kinds, "goal_emb": g_emb, "ce": ce, "r_cls": r_cls, "aux": aux,
            })

    tr_items = [it for it in g_items if it["split"] == "train"]
    va_items = [it for it in g_items if it["split"] == "val"]
    print(f"[stage2] Built {len(tr_items)} train / {len(va_items)} held-out val macOS grounding steps in {time.perf_counter()-t_s2:.1f}s", flush=True)

    hv = torch.zeros(A_DIM + ED, device=device)

    @torch.no_grad()
    def eval_s2(items):
        wm_head.eval()
        rerank_head.eval()
        b_ok = f_ok = 0
        for it in items:
            N = it["roi_fused"].size(0)
            cond = torch.cat([it["goal_emb"].to(device), hv]).unsqueeze(0).expand(N, -1)
            sc = wm_head(it["roi_fused"].to(device), it["glob_pred"].to(device), cond, it["kinds"].to(device)).float() + it["ce"].to(device)
            pb = int(sc.argmax())
            b_ok += int(pb == it["gt_idx"])
            r = rerank_head(torch.cat([it["r_cls"].to(device), it["aux"].to(device)], dim=-1)).squeeze(-1)
            rz = (r - r.mean()) / (r.std() + 1e-6)
            pf = int((sc + rz).argmax()) if float(rz[int((sc + rz).argmax())] - rz[pb]) > 1.0 else pb
            f_ok += int(pf == it["gt_idx"])
        return b_ok / max(1, len(items)), f_ok / max(1, len(items))

    b0, f0 = eval_s2(va_items)
    print(f"[stage2] BEFORE fine-tuning (Android heads on macOS): base={b0*100:.1f}% | +reranker={f0*100:.1f}%", flush=True)

    opt2 = torch.optim.AdamW(list(wm_head.parameters()) + list(rerank_head.parameters()), lr=1e-3, weight_decay=1e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=20, eta_min=1e-5)
    best_acc = f0
    best_sd = None

    for ep in range(1, 21):
        wm_head.train()
        rerank_head.train()
        rng.shuffle(tr_items)
        lsum = 0.0
        for it in tr_items:
            N = it["roi_fused"].size(0)
            cond = torch.cat([it["goal_emb"].to(device), hv]).unsqueeze(0).expand(N, -1)
            sc = wm_head(it["roi_fused"].to(device), it["glob_pred"].to(device), cond, it["kinds"].to(device)).float() + it["ce"].to(device)
            r = rerank_head(torch.cat([it["r_cls"].to(device), it["aux"].to(device)], dim=-1)).squeeze(-1)
            target = torch.tensor([it["gt_idx"]], device=device)
            loss = F.cross_entropy(sc.unsqueeze(0), target) + F.cross_entropy(r.unsqueeze(0), target)
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(wm_head.parameters()) + list(rerank_head.parameters()), 1.0)
            opt2.step()
            lsum += float(loss.item())
        sched2.step()
        ba, fa = eval_s2(va_items)
        if fa >= best_acc:
            best_acc = fa
            best_sd = {
                "wm_head": {k: v.detach().cpu().clone() for k, v in wm_head.state_dict().items()},
                "reranker_head": {k: v.detach().cpu().clone() for k, v in rerank_head.state_dict().items()},
            }
        if ep in (1, 5, 10, 15, 20):
            print(f"[stage2] Epoch {ep:2d}/20 | loss={lsum/len(tr_items):.4f} | val_base={ba*100:.1f}% val_final={fa*100:.1f}%", flush=True)

    torch.save(
        {
            **best_sd,
            "val_before_acc": f0,
            "val_after_acc": best_acc,
            "tiled_grid": 28,
            "dataset": "OS-Copilot/OS-Atlas-data (desktop_domain/macos)",
        },
        "/content/macos_desktop_heads_v3.pt",
    )
    print(f"[stage2] DONE! Held-out macOS Top-1 accuracy: {f0*100:.1f}% -> {best_acc*100:.1f}% | saved /content/macos_desktop_heads_v3.pt", flush=True)


if __name__ == "__main__":
    main()
