#!/usr/bin/env python3
"""
All-in-One ~19M End-to-End macOS Computer-Use JEPA (~20 MB Single Q8_0 GGUF)
============================================================================
Self-contained, offline, CPU-fast (~100 ms/step) computer-use model combining:
  1. Visual Encoder:  5.52M ViT-Tiny (distilled on native macOS OS-Atlas w/ SADL, 192-d)
  2. Text Encoder:   11.17M shared `prajjwal1/bert-mini` (H=256, replaces CLIP 63M + 2x MiniLM 67M)
  3. World Model:     1.15M 2-layer `TinyLatentPredictor` operating natively in 192-d space
  4. Action Policy:   0.85M action-conditioned 8-action macOS head + bi-encoder element scorer
  -----------------------------------------------------------------------------------------
  TOTAL:            ~18.7M parameters (~20 MB single offline Q8_0 GGUF with embedded tokenizer)
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizer

from jepa.gui_jepa.actions import (
    A_DIM,
    MACOS_KINDS,
    build_macos_candidate_actions,
    macos_kind_id,
)
from jepa.gui_jepa.models import build_2d_sincos_pos_emb
from jepa.gui_jepa.rankers import AUX_DIM, click_cand_aux
from jepa.gui_jepa.roi import roi_pool

VDIM = 192
TDIM = 256
PDIM = 256
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class TinyLatentPredictor(nn.Module):
    """1.15M 2-layer action-conditioned world model operating natively in 192-d space."""

    def __init__(self, embed_dim: int = VDIM, action_dim: int = A_DIM + VDIM, depth: int = 2, heads: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        pe = build_2d_sincos_pos_emb(14, 14, embed_dim)
        self.register_buffer("pos_emb", pe.unsqueeze(0))
        self.future_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.future_query, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, h_t: torch.Tensor, action_t: torch.Tensor) -> torch.Tensor:
        B, N, D = h_t.shape
        a_emb = self.action_proj(action_t).unsqueeze(1)
        vis = torch.cat([h_t + self.pos_emb, a_emb], dim=1)
        qry = self.future_query.expand(B, N, D) + self.pos_emb
        x = torch.cat([vis, qry], dim=1)
        return self.norm(self.blocks(x))[:, vis.size(1) :]


class TinyYoloBoxHead(nn.Module):
    """~0.37M anchor-free YOLO UI-box detection head on JEPA's 28x28 visual feature map.

    Predicts per-cell (obj_logit, edit_logit, dx, dy, w, h) in <2 ms on CPU,
    eliminating the need for macOS Accessibility (`agent-desktop snapshot`) on canvas/opaque apps.
    """

    def __init__(self, in_dim: int = VDIM, hidden_dim: int = 128):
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

    def forward(self, h_28: torch.Tensor) -> torch.Tensor:
        """h_28: (B, 784, 192) or (784, 192) -> (B, 6, 28, 28)."""
        unbatched = h_28.dim() == 2
        if unbatched:
            h_28 = h_28.unsqueeze(0)
        B = h_28.size(0)
        fmap = h_28.reshape(B, 28, 28, -1).permute(0, 3, 1, 2).contiguous()
        return self.net(fmap)

    @torch.no_grad()
    def decode_boxes(
        self,
        h_28: torch.Tensor,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        max_boxes: int = 32,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (boxes (K, 4) norm [x0,y0,x1,y1], flags (K, 4), scores (K,))."""
        from torchvision.ops import nms

        pred = self.forward(h_28)[0]  # (6, 28, 28)
        obj = torch.sigmoid(pred[0])
        edit = torch.sigmoid(pred[1])
        dx = torch.sigmoid(pred[2])
        dy = torch.sigmoid(pred[3])
        bw = torch.sigmoid(pred[4]).clamp(min=0.015, max=1.0)
        bh = torch.sigmoid(pred[5]).clamp(min=0.015, max=1.0)

        gy, gx = torch.meshgrid(
            torch.arange(28, device=pred.device, dtype=torch.float32),
            torch.arange(28, device=pred.device, dtype=torch.float32),
            indexing="ij",
        )
        cx = (gx + dx) / 28.0
        cy = (gy + dy) / 28.0
        x0 = (cx - bw / 2.0).clamp(0.0, 1.0)
        y0 = (cy - bh / 2.0).clamp(0.0, 1.0)
        x1 = (cx + bw / 2.0).clamp(0.0, 1.0)
        y1 = (cy + bh / 2.0).clamp(0.0, 1.0)

        flat_obj = obj.reshape(-1)
        flat_edit = edit.reshape(-1)
        flat_boxes = torch.stack([x0, y0, x1, y1], dim=-1).reshape(-1, 4)

        mask = flat_obj >= conf_thresh
        if mask.sum().item() == 0:
            # Always return top-8 boxes even if confidence is low
            topk = torch.topk(flat_obj, min(8, flat_obj.numel())).indices
            boxes_k, scores_k, edit_k = flat_boxes[topk], flat_obj[topk], flat_edit[topk]
        else:
            boxes_m, scores_m, edit_m = flat_boxes[mask], flat_obj[mask], flat_edit[mask]
            keep = nms(boxes_m, scores_m, iou_thresh)[:max_boxes]
            boxes_k, scores_k, edit_k = boxes_m[keep], scores_m[keep], edit_m[keep]

        K = boxes_k.size(0)
        flags = torch.zeros((K, 4), device=pred.device, dtype=torch.float32)
        flags[:, 0] = 1.0  # clickable
        flags[:, 1] = 1.0  # right-clickable
        flags[:, 2] = (edit_k > 0.4).float()
        return boxes_k, flags, scores_k


class TinyMacosJepa20M(nn.Module):
    """Complete ~18.7M end-to-end macOS desktop computer-use model (optional integrated YOLO box head)."""

    def __init__(
        self,
        text_model_name: str = "prajjwal1/bert-mini",
        text_config: Optional[Any] = None,
        pretrained_backbone: bool = False,
        num_kinds: int = len(MACOS_KINDS),
        with_yolo_head: bool = False,
    ):
        super().__init__()
        self.num_kinds = num_kinds
        self.with_yolo_head = with_yolo_head
        # 1. Visual Encoder (5.52M)
        self.visual = timm.create_model(
            "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            pretrained=pretrained_backbone,
            num_classes=0,
            global_pool="",
            dynamic_img_size=False,
        )
        # 2. Shared Text Encoder (11.17M)
        if text_config is not None:
            self.text_encoder = AutoModel.from_config(text_config)
        elif pretrained_backbone:
            self.text_encoder = AutoModel.from_pretrained(text_model_name)
        else:
            cfg = AutoConfig.from_pretrained(text_model_name)
            self.text_encoder = AutoModel.from_config(cfg)

        # 3. Tiny World-Model Predictor (1.15M)
        self.predictor = TinyLatentPredictor(embed_dim=VDIM, action_dim=A_DIM + VDIM, depth=2, heads=4)

        # 4. Action-Conditioned 8-Action Policy Head + Fast Bi-Encoder Element Scorer (~0.85M)
        self.proj_v = nn.Sequential(nn.Linear(VDIM * 2, PDIM), nn.GELU(), nn.Linear(PDIM, PDIM))
        self.proj_t = nn.Sequential(nn.Linear(TDIM, PDIM), nn.GELU(), nn.Linear(PDIM, PDIM))
        self.act_proj = nn.Sequential(nn.Linear(A_DIM, 128), nn.GELU(), nn.Linear(128, PDIM))
        self.kind_head = nn.Linear(PDIM, num_kinds)
        self.kind_bias = nn.Parameter(torch.zeros(num_kinds))
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

        # Element text-geometry fusion scorer: [g, c, g*c, |g-c|, aux(11)] -> 1
        self.elem_head = nn.Sequential(
            nn.Linear(TDIM * 4 + AUX_DIM, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.elem_weight = nn.Parameter(torch.tensor(1.5))
        if with_yolo_head:
            self.yolo_head = TinyYoloBoxHead(in_dim=VDIM, hidden_dim=128)

    def encode_image_single(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 224, 224) -> (B, 196, 192)."""
        h = self.visual.forward_features(x)
        return h[:, 1:, :] if h.size(1) == 197 else h

    def encode_texts(self, tokenizer, texts: List[str], device: torch.device, max_len: int = 48) -> torch.Tensor:
        enc = tokenizer(
            [(t or "[empty]")[:120] for t in texts],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        out = self.text_encoder(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, dim=-1)

    def score_candidates(
        self,
        h_14: torch.Tensor,
        h_28: torch.Tensor,
        acts: torch.Tensor,
        metas: List[Dict[str, Any]],
        cand_bounds: torch.Tensor,
        cand_flags: torch.Tensor,
        g_emb: torch.Tensor,
        c_embs: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Score all N candidate actions (element + global) in one fast pass.

        Returns:
            total_scores: (N,)
            kind_logits:  (num_kinds,)
            elem_scores:  (M,) or None
        """
        dev = h_14.device
        N = acts.size(0)
        h_glob_mean = h_14.mean(0)
        rz_hi = torch.stack(
            [
                roi_pool(h_28, cand_bounds[m["cand"]].tolist(), grid=28)
                if m.get("cand") is not None
                else h_glob_mean
                for m in metas
            ]
        ).to(dev)
        acts_d = acts.to(dev)
        acts_full = torch.cat([acts_d, rz_hi], dim=-1)

        # Tiny 1.15M predictor runs all N candidates in one fast batch
        h_pred = h_14.unsqueeze(0) + self.predictor(h_14.unsqueeze(0).expand(N, -1, -1), acts_full)
        roi_pred = torch.stack(
            [
                0.5 * roi_pool(h_pred[j], cand_bounds[m["cand"]].tolist(), grid=14) + 0.5 * rz_hi[j]
                if m.get("cand") is not None
                else h_pred[j].mean(0)
                for j, m in enumerate(metas)
            ]
        )
        glob_pred = h_pred.mean(1)
        kind_ids = torch.tensor([macos_kind_id(m) for m in metas], dtype=torch.long, device=dev)

        t_raw = self.proj_t(g_emb.unsqueeze(0))  # (1, PDIM)
        kind_logits = self.kind_head(t_raw)[0]  # (num_kinds,)
        v_raw = self.proj_v(torch.cat([roi_pred, glob_pred], dim=-1)) + self.act_proj(acts_d)
        v_n = F.normalize(v_raw, dim=-1)
        t_n = F.normalize(t_raw, dim=-1).expand(N, -1)
        scores = (v_n * t_n).sum(-1) * self.logit_scale + self.kind_bias[kind_ids] + kind_logits[kind_ids]

        # Fast bi-encoder element matching fused onto element-targeted candidates (mean-centered per step)
        elem_scores = None
        if c_embs is not None and c_embs.size(0) > 0:
            M = c_embs.size(0)
            aux = torch.tensor(
                [click_cand_aux(cand_bounds[i], cand_flags[i]) for i in range(M)],
                dtype=torch.float32,
                device=dev,
            )
            g_exp = g_emb.unsqueeze(0).expand(M, -1)
            feat = torch.cat([g_exp, c_embs, g_exp * c_embs, (g_exp - c_embs).abs(), aux], dim=-1)
            elem_scores = self.elem_head(feat).squeeze(-1)  # (M,)
            if M >= 2:
                e_norm = (elem_scores - elem_scores.mean()) / (elem_scores.std() + 1e-6)
            else:
                e_norm = torch.zeros_like(elem_scores)
            elem_bonus = torch.zeros(N, device=dev)
            for j, m in enumerate(metas):
                ci = m.get("cand")
                if ci is not None and ci < M:
                    elem_bonus[j] = self.elem_weight * e_norm[ci]
            scores = scores + elem_bonus

        return scores, kind_logits, elem_scores


def export_tiny_20m_gguf(
    model: TinyMacosJepa20M,
    tokenizer_dir: str | Path,
    out_path: str | Path,
    metrics: Optional[Dict[str, Any]] = None,
) -> float:
    import gguf

    out_path = str(out_path)
    w = gguf.GGUFWriter(out_path, arch="tiny_gui_jepa_20m")
    w.add_string("general.name", "gui-jepa-all-in-one-19m-macos-q8_0")
    w.add_string("gui_jepa.action_space", "macos_v2_20m")
    w.add_string("gui_jepa.kinds_json", json.dumps(MACOS_KINDS))
    if metrics:
        w.add_string("gui_jepa.metrics_json", json.dumps(metrics))

    # Embed BERT config + tokenizer files directly inside GGUF for 100% offline loading
    w.add_string("gui_jepa.text_config_json", model.text_encoder.config.to_json_string())
    tok_files = {}
    for fn in ("tokenizer.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
        p = Path(tokenizer_dir) / fn
        if p.is_file():
            tok_files[fn] = p.read_text(encoding="utf-8")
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
    return mb


def load_tiny_20m_from_gguf(
    gguf_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[TinyMacosJepa20M, Any, Dict[str, Any]]:
    """Load the entire ~19M macOS computer-use pipeline from a single offline Q8_0 GGUF."""
    from gguf import GGUFReader
    from jepa.gguf_loader import _dequantize_tensor, _read_kv_str

    dev = device or torch.device("cpu")
    reader = GGUFReader(str(gguf_path), mode="r")
    text_cfg_dict = json.loads(_read_kv_str(reader, "gui_jepa.text_config_json"))
    text_cfg = BertConfig.from_dict(text_cfg_dict)
    tok_files = json.loads(_read_kv_str(reader, "gui_jepa.tokenizer_files_json"))
    shapes = json.loads(_read_kv_str(reader, "gui_jepa.tensor_shapes_json"))
    metrics = json.loads(_read_kv_str(reader, "gui_jepa.metrics_json") or "{}")

    with tempfile.TemporaryDirectory() as tmpd:
        for fn, content in tok_files.items():
            (Path(tmpd) / fn).write_text(content, encoding="utf-8")
        if (Path(tmpd) / "vocab.txt").is_file():
            tokenizer = BertTokenizer.from_pretrained(tmpd)
        else:
            tokenizer = AutoTokenizer.from_pretrained(tmpd)

    has_yolo = any(t.name.startswith("yolo_head.") for t in reader.tensors)
    model = TinyMacosJepa20M(text_config=text_cfg, pretrained_backbone=False, with_yolo_head=has_yolo)
    sd = {t.name: _dequantize_tensor(t, shapes.get(t.name)) for t in reader.tensors}
    model.load_state_dict(sd, strict=True)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer, metrics


@torch.no_grad()
def encode_tiled_2x2_192(model: TinyMacosJepa20M, im: Image.Image, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    w, h = im.size
    mx, my = w // 2, h // 2
    views = [im, im.crop((0, 0, mx, my)), im.crop((mx, 0, w, my)), im.crop((0, my, mx, h)), im.crop((mx, my, w, h))]
    batch = torch.stack([
        (torch.from_numpy(np.array(v.convert("RGB").resize((224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        for v in views
    ]).to(dev)
    h_out = model.encode_image_single(batch).float()
    h_glob = h_out[0]
    tl, tr, bl, br = [h_out[i].reshape(14, 14, VDIM) for i in (1, 2, 3, 4)]
    h_28 = torch.cat([torch.cat([tl, tr], dim=1), torch.cat([bl, br], dim=1)], dim=0)
    h_14_p = h_28.reshape(14, 2, 14, 2, VDIM).mean(dim=(1, 3)).reshape(196, VDIM)
    return 0.5 * h_glob + 0.5 * h_14_p, h_28.reshape(784, VDIM)
