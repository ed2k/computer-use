"""
Self-Contained GUI-JEPA GGUF Loader
===================================
Loads all 6 GUI-JEPA components (ViT-L/16 encoder, CLIP text tower, LatentPredictor,
StructuralHead, MiniLM CrossEncoderMatcher, MiniLM ClickReranker) directly from a
single `.gguf` file produced by `jepa/export_gguf.py` — no separate checkpoint folders
or Hugging Face network calls required.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize as gguf_dequantize
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
)

from jepa.gui_jepa.actions import A_DIM
from jepa.gui_jepa.models import (
    LatentPredictor,
    StructuralHead,
    make_vit,
)
from jepa.gui_jepa.rankers import AUX_DIM

ED = 1024


def _read_kv_str(reader: GGUFReader, key: str) -> Optional[str]:
    field = reader.fields.get(key)
    if field is None:
        return None
    parts = [field.parts[idx] for idx in field.data]
    raw = b"".join(p.tobytes() for p in parts)
    return raw.decode("utf-8")


def _materialize_files(reader: GGUFReader, meta_prefix: str, filenames: tuple, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for fname in filenames:
        key = f"gui_jepa.{meta_prefix}.{fname.replace('.', '_')}"
        content = _read_kv_str(reader, key)
        if content is not None:
            (dest / fname).write_text(content, encoding="utf-8")
    return dest


def _dequantize_tensor(tensor_entry, expected_shape: Optional[list] = None) -> torch.Tensor:
    qtype = tensor_entry.tensor_type
    data = tensor_entry.data
    if qtype == GGMLQuantizationType.F32:
        arr = np.asarray(data, dtype=np.float32).copy()
    elif qtype == GGMLQuantizationType.F16:
        arr = np.asarray(data, dtype=np.float16).astype(np.float32)
    else:
        arr = gguf_dequantize(data, qtype).astype(np.float32)
    if expected_shape is not None and list(arr.shape) != list(expected_shape):
        arr = arr.reshape(expected_shape)
    return torch.from_numpy(arr)


class GGUFCLIPTextEncoder:
    """Offline CLIP text encoder reconstructed from GGUF metadata + tensors."""

    def __init__(self, model: CLIPTextModel, tokenizer: CLIPTokenizer, device: torch.device, max_length: int = 77):
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.cache: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode(self, texts):
        out, new_idx, new_texts = [], [], []
        for i, t in enumerate(texts):
            if t in self.cache:
                out.append(self.cache[t])
            else:
                out.append(None)
                new_idx.append(i)
                new_texts.append(t)
        if new_texts:
            inputs = self.tokenizer(
                new_texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            feats = self.model(**inputs).pooler_output
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
            for k, i in enumerate(new_idx):
                v = feats[k].cpu()
                out[i] = v
                self.cache[new_texts[k]] = v
        return torch.stack(out, dim=0).to(self.device)


class GGUFCrossEncoderMatcher(nn.Module):
    def __init__(self, lm: nn.Module, tokenizer, device: torch.device):
        super().__init__()
        self.lm = lm
        self.tok = tokenizer
        self.head = nn.Linear(self.lm.config.hidden_size, 1)
        self.device = device

    def forward(self, query_text, cand_texts):
        pairs = [(query_text[:300], c or "[empty]") for c in cand_texts]
        enc = self.tok(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        ).to(self.device)
        out = self.lm(**enc).last_hidden_state[:, 0]
        return self.head(out).squeeze(-1)


class GGUFClickReranker(nn.Module):
    def __init__(self, lm: nn.Module, tokenizer, device: torch.device, aux_dim: int = AUX_DIM):
        super().__init__()
        self.lm = lm
        self.tok = tokenizer
        hidden = self.lm.config.hidden_size
        self.aux_dim = aux_dim
        self.head = nn.Sequential(
            nn.Linear(hidden + aux_dim, 256),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.device = device

    def forward(self, goal_text, cand_texts, aux):
        g = goal_text[:200] if goal_text else "[empty]"
        enc = self.tok(
            [g] * len(cand_texts),
            [(c or "[empty]")[:100] for c in cand_texts],
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        ).to(self.device)
        cls = self.lm(**enc).last_hidden_state[:, 0]
        return self.head(torch.cat([cls, aux.to(self.device).float()], -1)).squeeze(-1)


def load_gui_jepa_from_gguf(
    gguf_path: str | Path,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load the complete GUI-JEPA pipeline from a single `.gguf` file."""
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    reader = GGUFReader(str(gguf_path), mode="r")
    shape_manifest = json.loads(_read_kv_str(reader, "gui_jepa.tensor_shapes_json") or "{}")
    quant_name = _read_kv_str(reader, "gui_jepa.quantization") or "unknown"

    # Bucket dequantized tensors by component prefix
    buckets: Dict[str, Dict[str, torch.Tensor]] = {
        "enc": {},
        "predictor": {},
        "wm_head": {},
        "matcher_head": {},
        "match_lm": {},
        "rerank_h": {},
        "rerank_lm": {},
        "clip": {},
    }
    for t in reader.tensors:
        prefix, rest = t.name.split(".", 1)
        if prefix in buckets:
            buckets[prefix][rest] = _dequantize_tensor(t, shape_manifest.get(t.name))

    lm_files = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
    clip_tok_files = ("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        match_dir = _materialize_files(reader, "matcher_lm", lm_files, tmp / "matcher_lm")
        rerank_dir = _materialize_files(reader, "reranker_lm", lm_files, tmp / "reranker_lm")
        clip_dir = _materialize_files(reader, "clip_tok", clip_tok_files, tmp / "clip_tok")

        # 1. ViT-L/16 encoder
        vit = make_vit("vit_large_patch16_224", pretrained=False)
        vit.load_state_dict(buckets["enc"], strict=False)
        vit = vit.to(device).eval()

        # 2. CLIP text encoder (offline from GGUF)
        clip_cfg = CLIPTextConfig.from_dict(json.loads(_read_kv_str(reader, "gui_jepa.clip_config_json")))
        clip_model = CLIPTextModel(clip_cfg)
        clip_model.load_state_dict(buckets["clip"], strict=False)
        clip_tok = CLIPTokenizer.from_pretrained(str(clip_dir))
        clip = GGUFCLIPTextEncoder(clip_model, clip_tok, device=device)

        # 3. Predictor & StructuralHead
        predictor = LatentPredictor(embed_dim=ED, action_dim=A_DIM + ED, num_patches_side=14, depth=3)
        predictor.load_state_dict(buckets["predictor"])
        predictor = predictor.to(device).eval()

        wm_head = StructuralHead(zdim=ED, cond_extra=A_DIM + ED)
        wm_head.load_state_dict(buckets["wm_head"])
        wm_head = wm_head.to(device).eval()

        # 4. MiniLM matcher
        match_cfg = AutoConfig.from_pretrained(str(match_dir))
        match_lm = AutoModel.from_config(match_cfg)
        match_lm.load_state_dict(buckets["match_lm"], strict=False)
        match_tok = AutoTokenizer.from_pretrained(str(match_dir))
        matcher = GGUFCrossEncoderMatcher(match_lm, match_tok, device=device)
        matcher.head.load_state_dict(buckets["matcher_head"])
        matcher = matcher.to(device).eval()

        # 5. MiniLM click reranker
        rerank_meta = json.loads(_read_kv_str(reader, "gui_jepa.reranker_meta_json") or "{}")
        rerank_cfg = AutoConfig.from_pretrained(str(rerank_dir))
        rerank_lm = AutoModel.from_config(rerank_cfg)
        rerank_lm.load_state_dict(buckets["rerank_lm"], strict=False)
        rerank_tok = AutoTokenizer.from_pretrained(str(rerank_dir))
        reranker = GGUFClickReranker(
            rerank_lm, rerank_tok, device=device, aux_dim=rerank_meta.get("aux_dim", AUX_DIM)
        )
        reranker.head.load_state_dict(buckets["rerank_h"])
        reranker = reranker.to(device).eval()

    for m in (vit, predictor, wm_head, matcher, reranker):
        for p in m.parameters():
            p.requires_grad_(False)

    return {
        "device": device,
        "quantization": quant_name,
        "vit": vit,
        "clip": clip,
        "predictor": predictor,
        "wm_head": wm_head,
        "matcher": matcher,
        "reranker": reranker,
    }


def load_student_from_gguf(
    gguf_path: str | Path,
    device: Optional[torch.device] = None,
):
    """Load the distilled 20M StudentGuiJepa (~21 MB Q8_0 GGUF) as a drop-in encoder replacement."""
    from jepa.student_jepa import StudentGuiJepa

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    reader = GGUFReader(str(gguf_path), mode="r")
    shape_manifest = json.loads(_read_kv_str(reader, "gui_jepa.tensor_shapes_json") or "{}")

    def _u32(key: str, default: int) -> int:
        f = reader.fields.get(key)
        return int(f.parts[f.data[0]][0]) if f is not None else default

    student = StudentGuiJepa(
        embed_dim=_u32("gui_jepa.embed_dim", 384),
        depth=_u32("gui_jepa.depth", 11),
        num_heads=_u32("gui_jepa.num_heads", 6),
        teacher_dim=_u32("gui_jepa.teacher_dim", 1024),
    )
    sd = {t.name: _dequantize_tensor(t, shape_manifest.get(t.name)) for t in reader.tensors}
    student.load_state_dict(sd, strict=False)
    student = student.to(device).eval()
    for p in student.parameters():
        p.requires_grad_(False)
    return student
