#!/usr/bin/env python3
"""Colab T4 training: All-in-One ~19M End-to-End macOS Computer-Use JEPA (~20 MB GGUF).

Trains the ENTIRE pipeline end-to-end in a single ~18.7M model:
  - Frozen 5.52M ViT-Tiny visual encoder (initialized from our native macOS SADL 5.8M checkpoint)
  - Trainable 11.17M `prajjwal1/bert-mini` shared text encoder (replaces CLIP 63M + 2x MiniLM 67M!)
  - Trainable 1.15M 2-layer `TinyLatentPredictor` (192-d native visual space)
  - Trainable 0.85M action-conditioned 8-action macOS head + bi-encoder element scorer

Exports a single self-contained ~20 MB offline Q8_0 GGUF:
  /content/gui-jepa-all-in-one-19m-macos-q8_0.gguf
"""
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from transformers import BertModel, BertTokenizer

try:
    import gguf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    import gguf

# ---------------------------------------------------------------------------
# macOS 8-Action Space
# ---------------------------------------------------------------------------
MACOS_ACTION_TYPES = ["click", "double_click", "right_click", "input_text", "hotkey", "scroll", "open_app", "wait"]
MACOS_KINDS = list(MACOS_ACTION_TYPES)
SCROLL_DIRS = ["up", "down", "left", "right"]
A_DIM = 16
VDIM = 192
TDIM = 256
PDIM = 256
AUX_DIM = 11


def encode_macos_action(atype: str, x: float = 0.0, y: float = 0.0, sdir: str = None):
    v = torch.zeros(A_DIM)
    if atype in MACOS_ACTION_TYPES:
        v[MACOS_ACTION_TYPES.index(atype)] = 1.0
    v[8], v[9] = float(x), float(y)
    if sdir in SCROLL_DIRS:
        v[10 + SCROLL_DIRS.index(sdir)] = 1.0
    return v


def build_macos_candidate_actions(cb: torch.Tensor, cf: torch.Tensor):
    acts, metas = [], []
    for i in range(cb.size(0)):
        cx = float((cb[i, 0] + cb[i, 2]) / 2.0)
        cy = float((cb[i, 1] + cb[i, 3]) / 2.0)
        for k in ("click", "double_click", "right_click"):
            acts.append(encode_macos_action(k, cx, cy))
            metas.append({"kind": k, "cand": i, "cx": cx, "cy": cy})
        if cf[i, 2] > 0:
            acts.append(encode_macos_action("input_text", cx, cy))
            metas.append({"kind": "input_text", "cand": i, "cx": cx, "cy": cy})
    for d in SCROLL_DIRS:
        acts.append(encode_macos_action("scroll", 0.5, 0.5, d))
        metas.append({"kind": "scroll", "dir": d})
    for g in ("hotkey", "open_app", "wait"):
        acts.append(encode_macos_action(g))
        metas.append({"kind": g})
    return torch.stack(acts), metas


def macos_kind_id(m):
    k = m["kind"]
    return MACOS_KINDS.index(k) if k in MACOS_KINDS else 0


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


def roi_pool(z_grid, box, grid=28):
    x0, y0, x1, y1 = [float(v) for v in box]
    ix0 = max(0, min(grid - 1, int(math.floor(x0 * grid))))
    ix1 = max(ix0 + 1, min(grid, int(math.ceil(x1 * grid))))
    iy0 = max(0, min(grid - 1, int(math.floor(y0 * grid))))
    iy1 = max(iy0 + 1, min(grid, int(math.ceil(y1 * grid))))
    m = z_grid.reshape(grid, grid, -1)
    return m[iy0:iy1, ix0:ix1].reshape(-1, m.size(-1)).mean(0)


def click_cand_aux(cb_row, cf_row):
    x0, y0, x1, y1 = float(cb_row[0]), float(cb_row[1]), float(cb_row[2]), float(cb_row[3])
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
    return [cx, cy, w, h, w * h, x0, y0, float(cf_row[0]), float(cf_row[1]), float(cf_row[2]), float(cf_row[3])]


# ---------------------------------------------------------------------------
# All-in-One ~18.7M Model (exact key match with jepa/tiny_jepa_20m.py)
# ---------------------------------------------------------------------------
class TinyLatentPredictor(nn.Module):
    def __init__(self, embed_dim=VDIM, action_dim=A_DIM + VDIM, depth=2, heads=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_proj = nn.Sequential(nn.Linear(action_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        pe = build_2d_sincos_pos_emb(14, 14, embed_dim)
        self.register_buffer("pos_emb", pe.unsqueeze(0))
        self.future_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.future_query, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, h_t, action_t):
        B, N, D = h_t.shape
        a_emb = self.action_proj(action_t).unsqueeze(1)
        vis = torch.cat([h_t + self.pos_emb, a_emb], dim=1)
        qry = self.future_query.expand(B, N, D) + self.pos_emb
        x = torch.cat([vis, qry], dim=1)
        return self.norm(self.blocks(x))[:, vis.size(1) :]


class TinyMacosJepa20M(nn.Module):
    def __init__(self, text_model_name="prajjwal1/bert-mini", num_kinds=len(MACOS_KINDS)):
        super().__init__()
        self.num_kinds = num_kinds
        self.visual = timm.create_model(
            "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
            pretrained=False, num_classes=0, global_pool="", dynamic_img_size=False,
        )
        self.text_encoder = BertModel.from_pretrained(text_model_name)
        self.predictor = TinyLatentPredictor(embed_dim=VDIM, action_dim=A_DIM + VDIM, depth=2, heads=4)

        self.proj_v = nn.Sequential(nn.Linear(VDIM * 2, PDIM), nn.GELU(), nn.Linear(PDIM, PDIM))
        self.proj_t = nn.Sequential(nn.Linear(TDIM, PDIM), nn.GELU(), nn.Linear(PDIM, PDIM))
        self.act_proj = nn.Sequential(nn.Linear(A_DIM, 128), nn.GELU(), nn.Linear(128, PDIM))
        self.kind_head = nn.Linear(PDIM, num_kinds)
        self.kind_bias = nn.Parameter(torch.zeros(num_kinds))
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

        self.elem_head = nn.Sequential(
            nn.Linear(TDIM * 4 + AUX_DIM, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        )
        self.elem_weight = nn.Parameter(torch.tensor(1.5))

    def encode_image_single(self, x):
        h = self.visual.forward_features(x)
        return h[:, 1:, :] if h.size(1) == 197 else h

    def encode_texts(self, tokenizer, texts, device, max_len=48):
        enc = tokenizer(
            [(t or "[empty]")[:120] for t in texts],
            padding=True, truncation=True, max_length=max_len, return_tensors="pt",
        ).to(device)
        out = self.text_encoder(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, dim=-1)

    def score_candidates(self, h_14, h_28, acts, metas, cand_bounds, cand_flags, g_emb, c_embs, rz_hi_pre=None):
        dev = h_14.device
        N = acts.size(0)
        if rz_hi_pre is not None:
            rz_hi = rz_hi_pre
        else:
            h_glob_mean = h_14.mean(0)
            rz_hi = torch.stack([
                roi_pool(h_28, cand_bounds[m["cand"]].tolist(), grid=28) if m.get("cand") is not None else h_glob_mean
                for m in metas
            ]).to(dev)
        acts_d = acts.to(dev)
        acts_full = torch.cat([acts_d, rz_hi], dim=-1)

        h_pred = h_14.unsqueeze(0) + self.predictor(h_14.unsqueeze(0).expand(N, -1, -1), acts_full)
        roi_pred = torch.stack([
            0.5 * roi_pool(h_pred[j], cand_bounds[m["cand"]].tolist(), grid=14) + 0.5 * rz_hi[j]
            if m.get("cand") is not None else h_pred[j].mean(0)
            for j, m in enumerate(metas)
        ])
        glob_pred = h_pred.mean(1)
        kind_ids = torch.tensor([macos_kind_id(m) for m in metas], dtype=torch.long, device=dev)

        t_raw = self.proj_t(g_emb.unsqueeze(0))
        kind_logits = self.kind_head(t_raw)[0]
        v_raw = self.proj_v(torch.cat([roi_pred, glob_pred], dim=-1)) + self.act_proj(acts_d)
        v_n = F.normalize(v_raw, dim=-1)
        t_n = F.normalize(t_raw, dim=-1).expand(N, -1)
        scores = (v_n * t_n).sum(-1) * self.logit_scale + self.kind_bias[kind_ids] + kind_logits[kind_ids]

        elem_scores = None
        if c_embs is not None and c_embs.size(0) > 0:
            M = c_embs.size(0)
            aux = torch.tensor([click_cand_aux(cand_bounds[i], cand_flags[i]) for i in range(M)], dtype=torch.float32, device=dev)
            g_exp = g_emb.unsqueeze(0).expand(M, -1)
            feat = torch.cat([g_exp, c_embs, g_exp * c_embs, (g_exp - c_embs).abs(), aux], dim=-1)
            elem_scores = self.elem_head(feat).squeeze(-1)
            e_norm = (elem_scores - elem_scores.mean()) / (elem_scores.std() + 1e-6) if M >= 2 else torch.zeros_like(elem_scores)
            elem_bonus = torch.zeros(N, device=dev)
            for j, m in enumerate(metas):
                ci = m.get("cand")
                if ci is not None and ci < M:
                    elem_bonus[j] = self.elem_weight * e_norm[ci]
            scores = scores + elem_bonus

        return scores, kind_logits, elem_scores


# ---------------------------------------------------------------------------
# OmniAct Desktop Parser (same proven parser as colab_train_macos_actions.py)
# ---------------------------------------------------------------------------
EDITABLE_KW = ("search", "input", "text", "field", "type", "url", "address", "email", "password", "message", "note", "box", "query", "bar")
RE_CLICK = re.compile(r"pyautogui\.(click|doubleclick|rightclick)\(\s*([\d.]+)\s*,\s*([\d.]+)", re.I)
RE_WRITE = re.compile(r"pyautogui\.(write|typewrite)\(", re.I)
RE_HOTKEY = re.compile(r"pyautogui\.(hotkey|press)\(([^)]*)\)", re.I)
RE_SCROLL = re.compile(r"pyautogui\.(h?scroll)\(\s*(-?[\d.]+)", re.I)


def parse_omniact_task(txt: str):
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    goal, script_lines, in_script = "", [], False
    for ln in lines:
        low = ln.lower()
        if low.startswith("task:"):
            goal = ln.split(":", 1)[1].strip()
        elif low.startswith("output script"):
            in_script = True
        elif in_script:
            script_lines.append(ln)
    if not goal or not script_lines:
        return None
    first = script_lines[0]
    second = script_lines[1] if len(script_lines) > 1 else ""
    m = RE_CLICK.search(first)
    if m:
        fn = m.group(1).lower()
        x, y = float(m.group(2)), float(m.group(3))
        if fn == "doubleclick":
            return {"goal": goal, "kind": "double_click", "x": x, "y": y}
        if fn == "rightclick":
            return {"goal": goal, "kind": "right_click", "x": x, "y": y}
        if RE_WRITE.search(second):
            return {"goal": goal, "kind": "input_text", "x": x, "y": y}
        return {"goal": goal, "kind": "click", "x": x, "y": y}
    if RE_HOTKEY.search(first):
        return {"goal": goal, "kind": "hotkey"}
    m = RE_SCROLL.search(first)
    if m:
        fn, val = m.group(1).lower(), float(m.group(2))
        sdir = ("right" if val >= 0 else "left") if fn == "hscroll" else ("up" if val >= 0 else "down")
        return {"goal": goal, "kind": "scroll", "dir": sdir}
    return None


def match_point_to_box(px, py, boxes_px):
    inside = [(max(1.0, (x1 - x0) * (y1 - y0)), i) for i, (x0, y0, x1, y1) in enumerate(boxes_px) if x0 - 6 <= px <= x1 + 6 and y0 - 6 <= py <= y1 + 6]
    if inside:
        inside.sort()
        return inside[0][1]
    best_d, best_i = 1e9, -1
    for i, (x0, y0, x1, y1) in enumerate(boxes_px):
        d = math.hypot(px - (x0 + x1) / 2.0, py - (y0 + y1) / 2.0)
        if d < best_d:
            best_d, best_i = d, i
    return best_i if best_d <= 120.0 else -1


def load_omniact_steps(zf, split_dict, max_cands=24, seed=42):
    rng = random.Random(seed)
    names = set(zf.namelist())
    img_wh_cache, box_cache, steps = {}, {}, []
    resolve = lambda p: p if p in names else (p.replace("data/", "", 1) if p.replace("data/", "", 1) in names else None)

    for v in split_dict.values():
        if v["task"].split("/")[2] != "desktop":
            continue
        tp, ip, bp = resolve(v["task"]), resolve(v["image"]), resolve(v["box"])
        if not (tp and ip and bp):
            continue
        parsed = parse_omniact_task(zf.read(tp).decode("utf-8", errors="ignore"))
        if not parsed:
            continue
        if ip not in img_wh_cache:
            with zf.open(ip) as fp:
                img_wh_cache[ip] = Image.open(io.BytesIO(fp.read())).size
        W, H = img_wh_cache[ip]
        if bp not in box_cache:
            raw = json.loads(zf.read(bp).decode("utf-8"))
            elems = []
            for item in raw.values():
                tl, br = item.get("top_left"), item.get("bottom_right")
                lbl = str(item.get("label") or "").strip()
                if tl and br and len(tl) == 2 and len(br) == 2 and float(br[0]) > float(tl[0]) + 2 and float(br[1]) > float(tl[1]) + 2:
                    elems.append(((float(tl[0]), float(tl[1]), float(br[0]), float(br[1])), lbl or "[ui]"))
            box_cache[bp] = elems
        elems = box_cache[bp]
        if len(elems) < 3:
            continue
        boxes_px, labels = [e[0] for e in elems], [e[1] for e in elems]
        kind = parsed["kind"]
        gt_cand = match_point_to_box(parsed["x"], parsed["y"], boxes_px) if kind in ("click", "double_click", "right_click", "input_text") else -1
        if kind in ("click", "double_click", "right_click", "input_text") and gt_cand < 0:
            continue
        idxs = list(range(len(elems)))
        if len(idxs) > max_cands:
            pool = [i for i in idxs if i != gt_cand]
            keep = rng.sample(pool, max_cands - (1 if gt_cand >= 0 else 0))
            if gt_cand >= 0:
                keep.append(gt_cand)
            rng.shuffle(keep)
        else:
            keep = idxs
        new_gt = keep.index(gt_cand) if gt_cand >= 0 else -1
        cb, cf, ctexts = [], [], []
        for k_pos, orig_i in enumerate(keep):
            x0, y0, x1, y1 = boxes_px[orig_i]
            lbl = labels[orig_i]
            is_edit = 1.0 if (any(kw in lbl.lower() for kw in EDITABLE_KW) or (kind == "input_text" and k_pos == new_gt)) else 0.0
            cb.append([max(0.0, min(1.0, x0 / W)), max(0.0, min(1.0, y0 / H)), max(0.0, min(1.0, x1 / W)), max(0.0, min(1.0, y1 / H))])
            cf.append([1.0, 1.0, is_edit, 0.0])
            ctexts.append(lbl)
        steps.append({
            "img_path": ip, "goal": parsed["goal"], "kind": kind,
            "gt_cand": new_gt, "gt_dir": parsed.get("dir"),
            "cb": torch.tensor(cb, dtype=torch.float32), "cf": torch.tensor(cf, dtype=torch.float32), "ctexts": ctexts,
        })
    return steps


def add_balanced_aug(steps, seed=123, per_kind_target=220):
    rng = random.Random(seed)
    counts = Counter(s["kind"] for s in steps)
    aug = []
    HOTKEY_P = ["Copy with Cmd+C", "Paste using Cmd+V", "Close window with Cmd+W", "Save with Cmd+S", "Press Enter to confirm", "Press Escape to dismiss", "Undo with Cmd+Z", "Select all with Cmd+A"]
    OPEN_P = ["Open Finder", "Switch to Safari", "Launch System Settings", "Open Terminal", "Switch to WeChat", "Open Calendar app", "Launch Notes", "Open Activity Monitor"]
    WAIT_P = ["Wait for the page to load", "Wait for download to finish", "Pause while dialog refreshes", "Wait until operation completes"]
    SCROLL_P = {"down": ["Scroll down the list", "Scroll down to see more"], "up": ["Scroll up to top", "Scroll back up"], "left": ["Scroll left"], "right": ["Scroll right"]}
    for kind, tmpls in [("double_click", ["Double-click {}", "Open {} with a double click"]), ("right_click", ["Right-click {} for context menu", "Open context menu on {}"])]:
        for _ in range(max(0, per_kind_target - counts[kind])):
            b = rng.choice(steps)
            ci = rng.randrange(len(b["ctexts"]))
            aug.append({**b, "goal": rng.choice(tmpls).format(b["ctexts"][ci]), "kind": kind, "gt_cand": ci, "gt_dir": None})
    for i in range(max(0, per_kind_target - counts["scroll"])):
        b = rng.choice(steps)
        d = SCROLL_DIRS[i % 4]
        aug.append({**b, "goal": rng.choice(SCROLL_P[d]), "kind": "scroll", "gt_cand": -1, "gt_dir": d})
    for kind, ps in [("hotkey", HOTKEY_P), ("open_app", OPEN_P), ("wait", WAIT_P)]:
        for _ in range(max(0, per_kind_target - counts[kind])):
            b = rng.choice(steps)
            aug.append({**b, "goal": rng.choice(ps), "kind": kind, "gt_cand": -1, "gt_dir": None})
    return steps + aug


def find_gt_idx(step, metas):
    k = step["kind"]
    if k in ("click", "double_click", "right_click", "input_text"):
        return next((j for j, m in enumerate(metas) if m["kind"] == k and m.get("cand") == step["gt_cand"]), None)
    if k == "scroll":
        return next((j for j, m in enumerate(metas) if m["kind"] == "scroll" and m.get("dir") == step["gt_dir"]), None)
    return next((j for j, m in enumerate(metas) if m["kind"] == k), None)


def export_gguf(model: TinyMacosJepa20M, tok_dir: Path, out_path: str, metrics: dict):
    w = gguf.GGUFWriter(out_path, arch="tiny_gui_jepa_20m")
    w.add_string("general.name", "gui-jepa-all-in-one-19m-macos-q8_0")
    w.add_string("gui_jepa.action_space", "macos_v2_20m")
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

    # 1. Load OmniAct desktop dataset
    data_zip = hf_hub_download("Writer/omniact", "data.zip", repo_type="dataset")
    train_json = hf_hub_download("Writer/omniact", "train.json", repo_type="dataset")
    val_json = hf_hub_download("Writer/omniact", "val.json", repo_type="dataset")
    zf = zipfile.ZipFile(data_zip)

    raw_train = load_omniact_steps(zf, json.load(open(train_json)), max_cands=24, seed=42)
    raw_val = load_omniact_steps(zf, json.load(open(val_json)), max_cands=24, seed=99)
    rng = random.Random(42)
    rng.shuffle(raw_train)
    train_steps = add_balanced_aug([s for s in raw_train if s["kind"] == "click"][:450] + [s for s in raw_train if s["kind"] == "input_text"][:350] + [s for s in raw_train if s["kind"] not in ("click", "input_text")], seed=42, per_kind_target=160)
    rng.shuffle(raw_val)
    val_steps = add_balanced_aug([s for s in raw_val if s["kind"] == "click"][:160] + [s for s in raw_val if s["kind"] != "click"], seed=99, per_kind_target=30)
    print(f"[data] train={len(train_steps)} {dict(Counter(s['kind'] for s in train_steps))}", flush=True)
    print(f"[data] val={len(val_steps)} {dict(Counter(s['kind'] for s in val_steps))}", flush=True)

    # 2. Build ~18.7M All-in-One model & load our distilled 5.8M native macOS visual encoder
    model = TinyMacosJepa20M("prajjwal1/bert-mini").to(device)
    vis_sd = torch.load("/content/student_5m_macos_best.pt", map_location="cpu")
    enc_only = {k.replace("encoder.", "", 1): v for k, v in vis_sd.items() if k.startswith("encoder.")}
    model.visual.load_state_dict(enc_only, strict=True)
    for p in model.visual.parameters():
        p.requires_grad_(False)
    model.visual.eval()

    total_p = sum(p.numel() for p in model.parameters())
    vis_p = sum(p.numel() for p in model.visual.parameters())
    txt_p = sum(p.numel() for p in model.text_encoder.parameters())
    pred_p = sum(p.numel() for p in model.predictor.parameters())
    head_p = total_p - vis_p - txt_p - pred_p
    print(f"[model] TOTAL={total_p/1e6:.2f}M (visual={vis_p/1e6:.2f}M, text={txt_p/1e6:.2f}M, predictor={pred_p/1e6:.2f}M, heads={head_p/1e6:.2f}M)", flush=True)

    tok = BertTokenizer.from_pretrained("prajjwal1/bert-mini")
    tok_dir = Path("/content/bert_mini_tok")
    tok.save_pretrained(str(tok_dir))

    # 3. Precompute 2x2 tiled 192-d visual features ONCE per unique screen (only 99 screens -> ~8s!)
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    @torch.no_grad()
    def encode_tiled(im):
        w, h = im.size
        mx, my = w // 2, h // 2
        views = [im, im.crop((0, 0, mx, my)), im.crop((mx, 0, w, my)), im.crop((0, my, mx, h)), im.crop((mx, my, w, h))]
        batch = torch.stack([tf(v) for v in views]).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            h_out = model.encode_image_single(batch)
        h_out = h_out.float()
        h_glob = h_out[0]
        tl, tr, bl, br = [h_out[i].reshape(14, 14, VDIM) for i in (1, 2, 3, 4)]
        h_28 = torch.cat([torch.cat([tl, tr], dim=1), torch.cat([bl, br], dim=1)], dim=0)
        h_14_p = h_28.reshape(14, 2, 14, 2, VDIM).mean(dim=(1, 3)).reshape(196, VDIM)
        return (0.5 * h_glob + 0.5 * h_14_p).cpu(), h_28.reshape(784, VDIM).cpu()

    t0 = time.perf_counter()
    unique_imgs = sorted({s["img_path"] for s in train_steps + val_steps})
    img_feats = {}
    for ip in unique_imgs:
        with zf.open(ip) as fp:
            img_feats[ip] = encode_tiled(Image.open(io.BytesIO(fp.read())).convert("RGB"))
    print(f"[encode] Precomputed 192-d 2x2 tiled features for {len(unique_imgs)} screens in {time.perf_counter()-t0:.1f}s", flush=True)

    # Pre-build acts/metas/gt_idx for every step
    def prep(step_list):
        out = []
        for s in step_list:
            acts, metas = build_macos_candidate_actions(s["cb"], s["cf"])
            gt_idx = find_gt_idx(s, metas)
            if gt_idx is None:
                continue
            h14, h28 = img_feats[s["img_path"]]
            h_glob_mean = h14.mean(0)
            rz_hi = torch.stack([
                roi_pool(h28, s["cb"][m["cand"]].tolist(), grid=28) if m.get("cand") is not None else h_glob_mean
                for m in metas
            ]).half()
            out.append({**s, "acts": acts, "metas": metas, "gt_idx": gt_idx, "gt_kind_id": MACOS_KINDS.index(s["kind"]), "rz_hi": rz_hi})
        return out

    tr_data = prep(train_steps)
    va_data = prep(val_steps)

    @torch.no_grad()
    def evaluate(data_list):
        model.eval()
        ok = k_ok = 0
        pk_tot, pk_ok = Counter(), Counter()
        for ex in data_list:
            h14, h28 = img_feats[ex["img_path"]]
            all_txt = [ex["goal"]] + ex["ctexts"]
            embs = model.encode_texts(tok, all_txt, device)
            g_emb, c_embs = embs[0], embs[1:]
            scores, _, _ = model.score_candidates(
                h14.to(device), h28.to(device), ex["acts"], ex["metas"], ex["cb"], ex["cf"],
                g_emb, c_embs, rz_hi_pre=ex["rz_hi"].to(device).float(),
            )
            pred = int(scores.argmax().item())
            gk = ex["kind"]
            pk_tot[gk] += 1
            if ex["metas"][pred]["kind"] == gk:
                k_ok += 1
            if pred == ex["gt_idx"]:
                ok += 1
                pk_ok[gk] += 1
        n = max(1, len(data_list))
        per_k = {k: round(pk_ok[k] / max(1, pk_tot[k]), 3) for k in MACOS_KINDS if pk_tot[k] > 0}
        return ok / n, k_ok / n, per_k

    # 4. Joint End-to-End Training (12 epochs on T4, ~4 min!)
    opt = torch.optim.AdamW([
        {"params": model.text_encoder.parameters(), "lr": 1.5e-4},
        {"params": [p for n, p in model.named_parameters() if not n.startswith(("visual.", "text_encoder.")) and p.requires_grad], "lr": 6e-4},
    ], weight_decay=0.02)
    epochs = 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    a0, k0, pk0 = evaluate(va_data)
    print(f"[eval] BEFORE training | val_top1={a0:.1%} kind_acc={k0:.1%}", flush=True)

    best_acc = -1.0
    best_metrics = {}
    t_tr = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        model.visual.eval()
        rng.shuffle(tr_data)
        loss_sum = 0.0
        for ex in tr_data:
            h14, h28 = img_feats[ex["img_path"]]
            all_txt = [ex["goal"]] + ex["ctexts"]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                embs = model.encode_texts(tok, all_txt, device)
                g_emb, c_embs = embs[0], embs[1:]
                scores, kind_logits, elem_scores = model.score_candidates(
                    h14.to(device), h28.to(device), ex["acts"], ex["metas"], ex["cb"], ex["cf"],
                    g_emb, c_embs, rz_hi_pre=ex["rz_hi"].to(device).float(),
                )
                loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([ex["gt_idx"]], device=device))
                loss = loss + 0.5 * F.cross_entropy(kind_logits.unsqueeze(0), torch.tensor([ex["gt_kind_id"]], device=device))
                if ex["gt_cand"] >= 0 and elem_scores is not None:
                    loss = loss + 0.75 * F.cross_entropy(elem_scores.unsqueeze(0), torch.tensor([ex["gt_cand"]], device=device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.item())
        sched.step()

        va_acc, va_kind, va_pk = evaluate(va_data)
        if va_acc > best_acc:
            best_acc = va_acc
            best_metrics = {
                "total_params_m": round(total_p / 1e6, 2),
                "val_top1": round(va_acc, 4),
                "val_kind_acc": round(va_kind, 4),
                "val_per_kind": va_pk,
                "best_epoch": ep,
            }
            torch.save(model.state_dict(), "/content/tiny_jepa_19m_macos_best.pt")
        print(f"[train] Epoch {ep:2d}/{epochs} | loss={loss_sum/len(tr_data):.4f} | val_top1={va_acc:.1%} kind_acc={va_kind:.1%}", flush=True)

    print(f"[done] Finished in {time.perf_counter()-t_tr:.1f}s | best_val_top1={best_acc:.1%} | {best_metrics}", flush=True)
    model.load_state_dict(torch.load("/content/tiny_jepa_19m_macos_best.pt", map_location="cpu"))
    model.eval()
    export_gguf(model, tok_dir, "/content/gui-jepa-all-in-one-19m-macos-q8_0.gguf", best_metrics)


if __name__ == "__main__":
    main()
