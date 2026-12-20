#!/usr/bin/env python3
"""Colab T4 training: adapt GUI-JEPA v3 policy heads to the 8-action macOS desktop space.

Action space (MACOS_KINDS, fits in A_DIM = 16):
  0: click         (element left-click at cx, cy)
  1: double_click  (element double-click at cx, cy)
  2: right_click   (element context-menu right-click at cx, cy)
  3: input_text    (click & type into editable element at cx, cy)
  4: hotkey        (keyboard shortcut / key press, e.g. Cmd+C, Enter, Esc)
  5: scroll        (mouse wheel scroll up/down/left/right)
  6: open_app      (open / switch macOS application)
  7: wait          (wait / no-op)

Uses:
  - Frozen v3 native macOS 22M DINO+SADL visual encoder (/content/student_22m_macos_v3_best.pt)
    with 2x2 tiled high-res encoding (28x28 patch grid + 14x14 global)
  - Writer/omniact desktop tasks (5,362 train / 786 val across macOS & desktop apps)
  - Fine-tunes StructuralHead(num_kinds=8) + ClickReranker.head -> /content/macos_desktop_actions_v3.pt
"""
import io
import json
import math
import os
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------------------
# macOS Desktop Action Space (8 kinds, 16-d action vector)
# ---------------------------------------------------------------------------
MACOS_ACTION_TYPES = [
    "click",
    "double_click",
    "right_click",
    "input_text",
    "hotkey",
    "scroll",
    "open_app",
    "wait",
]
MACOS_KINDS = list(MACOS_ACTION_TYPES)
SCROLL_DIRS = ["up", "down", "left", "right"]
A_DIM = 16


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
        acts.append(encode_macos_action("click", cx, cy))
        metas.append({"kind": "click", "cand": i, "cx": cx, "cy": cy})
        acts.append(encode_macos_action("double_click", cx, cy))
        metas.append({"kind": "double_click", "cand": i, "cx": cx, "cy": cy})
        acts.append(encode_macos_action("right_click", cx, cy))
        metas.append({"kind": "right_click", "cand": i, "cx": cx, "cy": cy})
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


# ---------------------------------------------------------------------------
# Model Definitions (matching jepa/gui_jepa & student_22m_macos_v3_best.pt)
# ---------------------------------------------------------------------------
class StudentGuiJepaV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_small_patch16_224.dino",
            pretrained=False,
            num_classes=0,
            global_pool="",
            dynamic_img_size=False,
        )
        self.projector = nn.Sequential(
            nn.Linear(384, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.GELU(),
            nn.Linear(384, 1024),
        )

    def forward(self, x):
        h = self.encoder.forward_features(x)[:, 1:, :]
        b, n, d = h.shape
        z = self.projector(h.reshape(b * n, d)).reshape(b, n, 1024)
        return h, z


def build_2d_sincos_pos_emb(h, w, embed_dim):
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    pos_y, pos_x = grid_y.reshape(-1), grid_x.reshape(-1)
    half = embed_dim // 2
    omega = 1.0 / (10000 ** (torch.arange(half // 2, dtype=torch.float32) / (half // 2)))
    out_y = torch.einsum("n,k->nk", pos_y, omega)
    out_y = torch.cat([out_y.sin(), out_y.cos()], dim=-1)
    out_x = torch.einsum("n,k->nk", pos_x, omega)
    out_x = torch.cat([out_x.sin(), out_x.cos()], dim=-1)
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
        x = torch.cat([visible_tokens, mask_query], dim=1)
        return self.norm(self.blocks(x))[:, nv:]


class LatentPredictor(nn.Module):
    def __init__(self, embed_dim=1024, action_dim=1040, num_patches_side=14, depth=3, heads=16):
        super().__init__()
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim)
        )
        pe = build_2d_sincos_pos_emb(num_patches_side, num_patches_side, embed_dim)
        self.register_buffer("pos_emb", pe.unsqueeze(0))
        self.future_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.predictor = TokenPredictor(embed_dim=embed_dim, depth=depth, num_heads=heads)

    def forward(self, z_t, action_t):
        B, N, D = z_t.shape
        action_emb = self.action_proj(action_t).unsqueeze(1)
        visible = torch.cat([z_t + self.pos_emb, action_emb], dim=1)
        query = self.future_query.expand(B, N, D) + self.pos_emb
        return self.predictor(visible, query)


class StructuralHead(nn.Module):
    def __init__(self, zdim=1024, tdim=512, pdim=256, cond_extra=1040, num_kinds=len(MACOS_KINDS),
                 use_action_cond=True, action_dim=A_DIM):
        super().__init__()
        self.proj_v = nn.Sequential(nn.Linear(zdim * 2, 512), nn.GELU(), nn.Linear(512, pdim))
        self.proj_t = nn.Sequential(nn.Linear(tdim + cond_extra, 512), nn.GELU(), nn.Linear(512, pdim))
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.kind_bias = nn.Parameter(torch.zeros(num_kinds))
        self.use_action_cond = use_action_cond
        if use_action_cond:
            self.act_proj = nn.Sequential(nn.Linear(action_dim, 128), nn.GELU(), nn.Linear(128, pdim))
            self.kind_head = nn.Linear(pdim, num_kinds)

    def forward(self, roi_pred, glob_pred, cond, kind_ids, act_vecs=None):
        v_raw = self.proj_v(torch.cat([roi_pred, glob_pred], -1))
        t_raw = self.proj_t(cond)
        if self.use_action_cond and act_vecs is not None:
            v_raw = v_raw + self.act_proj(act_vecs)
        v = F.normalize(v_raw, dim=-1)
        t = F.normalize(t_raw, dim=-1)
        score = (v * t).sum(-1) * self.logit_scale + self.kind_bias[kind_ids]
        if self.use_action_cond:
            kind_logits = self.kind_head(t_raw)
            score = score + kind_logits[torch.arange(kind_ids.size(0), device=kind_ids.device), kind_ids]
        return score

    def predict_kind_logits(self, cond_single):
        return self.kind_head(self.proj_t(cond_single))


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
# OmniAct Desktop Parser -> 8-Action macOS Desktop Steps
# ---------------------------------------------------------------------------
EDITABLE_KW = ("search", "input", "text", "field", "type", "url", "address", "email", "password", "message", "note", "box", "query", "bar")

RE_CLICK = re.compile(r"pyautogui\.(click|doubleclick|rightclick)\(\s*([\d.]+)\s*,\s*([\d.]+)", re.I)
RE_WRITE = re.compile(r"pyautogui\.(write|typewrite)\(", re.I)
RE_HOTKEY = re.compile(r"pyautogui\.(hotkey|press)\(([^)]*)\)", re.I)
RE_SCROLL = re.compile(r"pyautogui\.(h?scroll)\(\s*(-?[\d.]+)", re.I)


def parse_omniact_task(txt: str):
    """Parse Task string + first action (merging click + write -> input_text)."""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    goal = ""
    script_lines = []
    in_script = False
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

    m = RE_HOTKEY.search(first)
    if m:
        return {"goal": goal, "kind": "hotkey"}

    m = RE_SCROLL.search(first)
    if m:
        fn = m.group(1).lower()
        val = float(m.group(2))
        if fn == "hscroll":
            sdir = "right" if val >= 0 else "left"
        else:
            sdir = "up" if val >= 0 else "down"
        return {"goal": goal, "kind": "scroll", "dir": sdir}

    return None


def match_point_to_box(px: float, py: float, boxes_px):
    """Return index of box containing (px, py) or nearest center within 120px."""
    inside = []
    for i, (x0, y0, x1, y1) in enumerate(boxes_px):
        if x0 - 6 <= px <= x1 + 6 and y0 - 6 <= py <= y1 + 6:
            area = max(1.0, (x1 - x0) * (y1 - y0))
            inside.append((area, i))
    if inside:
        inside.sort()
        return inside[0][1]
    best_d, best_i = 1e9, -1
    for i, (x0, y0, x1, y1) in enumerate(boxes_px):
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        d = math.hypot(px - cx, py - cy)
        if d < best_d:
            best_d, best_i = d, i
    return best_i if best_d <= 120.0 else -1


def load_omniact_steps(zf: zipfile.ZipFile, split_dict: dict, max_cands=36, seed=42):
    """Parse OmniAct desktop entries into structured macOS-action steps."""
    rng = random.Random(seed)
    names = set(zf.namelist())
    img_wh_cache = {}
    box_cache = {}
    steps = []

    def resolve(p):
        if p in names:
            return p
        p2 = p.replace("data/", "", 1)
        return p2 if p2 in names else None

    for v in split_dict.values():
        if v["task"].split("/")[2] != "desktop":
            continue
        tp = resolve(v["task"])
        ip = resolve(v["image"])
        bp = resolve(v["box"])
        if not (tp and ip and bp):
            continue

        parsed = parse_omniact_task(zf.read(tp).decode("utf-8", errors="ignore"))
        if not parsed:
            continue

        if ip not in img_wh_cache:
            with zf.open(ip) as fp:
                im = Image.open(io.BytesIO(fp.read()))
                img_wh_cache[ip] = im.size  # (W, H)
        W, H = img_wh_cache[ip]

        if bp not in box_cache:
            raw = json.loads(zf.read(bp).decode("utf-8"))
            elems = []
            for item in raw.values():
                tl = item.get("top_left")
                br = item.get("bottom_right")
                lbl = str(item.get("label") or "").strip()
                if not tl or not br or len(tl) != 2 or len(br) != 2:
                    continue
                x0, y0 = float(tl[0]), float(tl[1])
                x1, y1 = float(br[0]), float(br[1])
                if x1 > x0 + 2 and y1 > y0 + 2:
                    elems.append(((x0, y0, x1, y1), lbl or "[ui]"))
            box_cache[bp] = elems

        elems = box_cache[bp]
        if len(elems) < 3:
            continue

        boxes_px = [e[0] for e in elems]
        labels = [e[1] for e in elems]
        kind = parsed["kind"]
        gt_cand = -1

        if kind in ("click", "double_click", "right_click", "input_text"):
            gt_cand = match_point_to_box(parsed["x"], parsed["y"], boxes_px)
            if gt_cand < 0:
                continue

        # Subsample candidates to <= max_cands keeping gt_cand
        idxs = list(range(len(elems)))
        if len(idxs) > max_cands:
            pool = [i for i in idxs if i != gt_cand]
            keep = rng.sample(pool, max_cands - (1 if gt_cand >= 0 else 0))
            if gt_cand >= 0:
                keep.append(gt_cand)
            rng.shuffle(keep)
        else:
            keep = idxs

        new_gt_cand = keep.index(gt_cand) if gt_cand >= 0 else -1
        cb, cf, ctexts = [], [], []
        for k_pos, orig_i in enumerate(keep):
            x0, y0, x1, y1 = boxes_px[orig_i]
            lbl = labels[orig_i]
            nx0, ny0 = max(0.0, min(1.0, x0 / W)), max(0.0, min(1.0, y0 / H))
            nx1, ny1 = max(0.0, min(1.0, x1 / W)), max(0.0, min(1.0, y1 / H))
            low = lbl.lower()
            is_edit = 1.0 if (any(kw in low for kw in EDITABLE_KW) or (kind == "input_text" and k_pos == new_gt_cand)) else 0.0
            cb.append([nx0, ny0, nx1, ny1])
            cf.append([1.0, 1.0, is_edit, 0.0])
            ctexts.append(lbl)

        steps.append({
            "img_path": ip,
            "goal": parsed["goal"],
            "kind": kind,
            "gt_cand": new_gt_cand,
            "gt_dir": parsed.get("dir"),
            "cb": torch.tensor(cb, dtype=torch.float32),
            "cf": torch.tensor(cf, dtype=torch.float32),
            "ctexts": ctexts,
            "app": v["task"].split("/")[3],
        })
    return steps


def add_balanced_macos_action_aug(steps: list, seed: int = 123, per_kind_target: int = 180):
    """Synthesize realistic macOS desktop action variations on real OmniAct screens for
    actions underrepresented in OmniAct (double_click, right_click, scroll, hotkey, open_app, wait).
    """
    rng = random.Random(seed)
    counts = Counter(s["kind"] for s in steps)
    if not steps:
        return steps
    aug = []

    HOTKEY_PROMPTS = [
        "Copy the selected item with Cmd+C",
        "Paste from clipboard using Cmd+V",
        "Close the current window with Cmd+W",
        "Save the document with Cmd+S",
        "Press Enter to confirm",
        "Press Escape to dismiss the dialog",
        "Undo the last change with Cmd+Z",
        "Select all items using Cmd+A",
        "Open Spotlight search with Cmd+Space",
        "Switch to the next window with Cmd+Tab",
    ]
    OPEN_APP_PROMPTS = [
        "Open Finder",
        "Switch to Safari",
        "Launch System Settings",
        "Open Terminal",
        "Switch to WeChat",
        "Open Calendar app",
        "Launch Notes",
        "Open Activity Monitor",
    ]
    WAIT_PROMPTS = [
        "Wait for the page to finish loading",
        "Wait a moment for the download to complete",
        "Pause while the dialog refreshes",
        "Wait until the operation finishes",
    ]
    SCROLL_PROMPTS = {
        "down": ["Scroll down to see more items", "Scroll down the list", "Move down the page"],
        "up": ["Scroll up to the top", "Scroll back up the list", "Move up the page"],
        "left": ["Scroll left across the panel", "Pan left"],
        "right": ["Scroll right to view more columns", "Pan right"],
    }

    # double_click & right_click on real UI elements
    for kind, templates in [
        ("double_click", ["Double-click {}", "Double click on {} to open it", "Open {} with a double click"]),
        ("right_click", ["Right-click {} to open context menu", "Open the context menu on {}", "Control-click on {}"]),
    ]:
        need = max(0, per_kind_target - counts[kind])
        for _ in range(need):
            base = rng.choice(steps)
            ci = rng.randrange(len(base["ctexts"]))
            lbl = base["ctexts"][ci]
            aug.append({
                "img_path": base["img_path"],
                "goal": rng.choice(templates).format(lbl),
                "kind": kind,
                "gt_cand": ci,
                "gt_dir": None,
                "cb": base["cb"],
                "cf": base["cf"],
                "ctexts": base["ctexts"],
                "app": base["app"],
            })

    # scroll
    need_scroll = max(0, per_kind_target - counts["scroll"])
    for i in range(need_scroll):
        base = rng.choice(steps)
        sdir = SCROLL_DIRS[i % 4]
        aug.append({
            "img_path": base["img_path"],
            "goal": rng.choice(SCROLL_PROMPTS[sdir]),
            "kind": "scroll",
            "gt_cand": -1,
            "gt_dir": sdir,
            "cb": base["cb"],
            "cf": base["cf"],
            "ctexts": base["ctexts"],
            "app": base["app"],
        })

    # hotkey, open_app, wait
    for kind, prompts in [("hotkey", HOTKEY_PROMPTS), ("open_app", OPEN_APP_PROMPTS), ("wait", WAIT_PROMPTS)]:
        need = max(0, per_kind_target - counts[kind])
        for _ in range(need):
            base = rng.choice(steps)
            aug.append({
                "img_path": base["img_path"],
                "goal": rng.choice(prompts),
                "kind": kind,
                "gt_cand": -1,
                "gt_dir": None,
                "cb": base["cb"],
                "cf": base["cf"],
                "ctexts": base["ctexts"],
                "app": base["app"],
            })

    return steps + aug


def find_gt_idx(step, metas):
    k = step["kind"]
    if k in ("click", "double_click", "right_click", "input_text"):
        for j, m in enumerate(metas):
            if m["kind"] == k and m.get("cand") == step["gt_cand"]:
                return j
        return None
    if k == "scroll":
        for j, m in enumerate(metas):
            if m["kind"] == "scroll" and m.get("dir") == step["gt_dir"]:
                return j
        return None
    for j, m in enumerate(metas):
        if m["kind"] == k:
            return j
    return None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device}", flush=True)

    # 1. Load OmniAct desktop train & val
    data_zip = hf_hub_download("Writer/omniact", "data.zip", repo_type="dataset")
    train_json = hf_hub_download("Writer/omniact", "train.json", repo_type="dataset")
    val_json = hf_hub_download("Writer/omniact", "val.json", repo_type="dataset")
    zf = zipfile.ZipFile(data_zip)

    raw_train = load_omniact_steps(zf, json.load(open(train_json)), max_cands=36, seed=42)
    raw_val = load_omniact_steps(zf, json.load(open(val_json)), max_cands=36, seed=99)
    print(f"[omniact] raw desktop train={len(raw_train)} {dict(Counter(s['kind'] for s in raw_train))}", flush=True)
    print(f"[omniact] raw desktop val={len(raw_val)} {dict(Counter(s['kind'] for s in raw_val))}", flush=True)

    # Cap raw train clicks to 1,200 so training is balanced & fast (~3 min on T4)
    rng = random.Random(42)
    rng.shuffle(raw_train)
    train_clicks = [s for s in raw_train if s["kind"] == "click"][:1200]
    train_non_clicks = [s for s in raw_train if s["kind"] != "click"]
    train_steps = add_balanced_macos_action_aug(train_clicks + train_non_clicks, seed=42, per_kind_target=250)

    rng.shuffle(raw_val)
    val_clicks = [s for s in raw_val if s["kind"] == "click"][:240]
    val_non_clicks = [s for s in raw_val if s["kind"] != "click"]
    val_steps = add_balanced_macos_action_aug(val_clicks + val_non_clicks, seed=99, per_kind_target=40)

    print(f"[dataset] final train={len(train_steps)} {dict(Counter(s['kind'] for s in train_steps))}", flush=True)
    print(f"[dataset] final val={len(val_steps)} {dict(Counter(s['kind'] for s in val_steps))}", flush=True)

    # 2. Encode unique screenshots ONCE with frozen v3 native macOS 22M student (2x2 tiled)
    student = StudentGuiJepaV3().to(device)
    student.load_state_dict(torch.load("/content/student_22m_macos_v3_best.pt", map_location=device))
    student.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    @torch.no_grad()
    def encode_tiled_2x2(im: Image.Image):
        w, h = im.size
        mx, my = w // 2, h // 2
        views = [
            im,
            im.crop((0, 0, mx, my)),
            im.crop((mx, 0, w, my)),
            im.crop((0, my, mx, h)),
            im.crop((mx, my, w, h)),
        ]
        batch = torch.stack([tf(v) for v in views]).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            _, z = student(batch)
        z = z.float()
        z_glob = z[0]
        tl, tr, bl, br = [z[i].reshape(14, 14, 1024) for i in (1, 2, 3, 4)]
        z_28 = torch.cat([torch.cat([tl, tr], dim=1), torch.cat([bl, br], dim=1)], dim=0)
        z_14_p = z_28.reshape(14, 2, 14, 2, 1024).mean(dim=(1, 3)).reshape(196, 1024)
        return (0.5 * z_glob + 0.5 * z_14_p).cpu(), z_28.reshape(784, 1024).cpu()

    unique_imgs = sorted({s["img_path"] for s in train_steps + val_steps})
    t0 = time.perf_counter()
    img_feats = {}
    for ip in unique_imgs:
        with zf.open(ip) as fp:
            im = Image.open(io.BytesIO(fp.read())).convert("RGB")
            img_feats[ip] = encode_tiled_2x2(im)
    del student
    torch.cuda.empty_cache()
    print(f"[encode] Encoded {len(unique_imgs)} unique OmniAct desktop screens (2x2 tiled) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Load frozen GUI-JEPA LatentPredictor + CLIP + MiniLM
    ckpt_dir = Path(
        snapshot_download(
            repo_id="LilCC/GUI-JEPA",
            allow_patterns=["policy/*", "click_reranker/*"],
        )
    )
    ck_heads = torch.load(str(ckpt_dir / "policy" / "heads.pt"), map_location=device)
    predictor = LatentPredictor().to(device)
    predictor.load_state_dict(ck_heads["predictor"])
    predictor.eval()

    from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPTokenizer
    clip_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    rerank_dir = ckpt_dir / "click_reranker"
    rmeta = json.load(open(rerank_dir / "meta.json"))
    rtok = AutoTokenizer.from_pretrained(str(rerank_dir / "reranker_lm"))
    rlm = AutoModel.from_pretrained(str(rerank_dir / "reranker_lm")).to(device).eval()
    rhead_sd = torch.load(str(rerank_dir / "reranker_head.pt"), map_location=device)

    @torch.no_grad()
    def encode_clip(text: str):
        inp = clip_tok([text], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out = clip_model.text_model(**inp)
        f = clip_model.text_projection(out.pooler_output)
        return (f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6))[0].float().cpu()

    # Precompute predictor outputs ONCE per unique screen (99 screens instead of 4,213 steps = ~40x faster!)
    @torch.no_grad()
    def precompute_screen_predictors(step_list):
        screen_cache = {}
        # Group steps by img_path; use full box list per unique screen (up to 36 boxes)
        # Wait: each step has its own subsampled cb/cf, so let's make all steps on the same screen share the SAME screen candidate set!
        return screen_cache

    # Better: normalize steps so every step on the same screen shares one canonical (cb, cf, ctexts)
    # OR even simpler: deduplicate predictor calls by (img_path, action_vec_bytes)!
    @torch.no_grad()
    def build_cache(step_list, pred_memo: dict):
        cached = []
        for idx_s, s in enumerate(step_list):
            acts, metas = build_macos_candidate_actions(s["cb"], s["cf"])
            gt_idx = find_gt_idx(s, metas)
            if gt_idx is None:
                continue
            ip = s["img_path"]
            z_14, z_28 = img_feats[ip]
            z_14_d = z_14.to(device)
            z_28_d = z_28.to(device)
            z_glob_mean = z_14_d.mean(0)

            # Check which actions for this screen are not yet in pred_memo
            keys = []
            miss_j = []
            miss_acts = []
            miss_rz = []
            for j, m in enumerate(metas):
                ci = m.get("cand")
                if ci is not None:
                    box_key = tuple(round(float(v), 4) for v in s["cb"][ci].tolist())
                    k = (ip, m["kind"], box_key)
                else:
                    k = (ip, m["kind"], m.get("dir"))
                keys.append(k)
                if k not in pred_memo:
                    miss_j.append(j)
                    miss_acts.append(acts[j])
                    rz_j = roi_pool(z_28_d, s["cb"][ci], grid=28) if ci is not None else z_glob_mean
                    miss_rz.append(rz_j)

            if miss_j:
                M = len(miss_j)
                acts_m = torch.stack(miss_acts).to(device)
                rz_m = torch.stack(miss_rz)
                acts_full = torch.cat([acts_m, rz_m], dim=-1)
                # Batch in chunks of 64 to keep T4 VRAM & latency optimal
                for c0 in range(0, M, 64):
                    c1 = min(M, c0 + 64)
                    chunk_a = acts_full[c0:c1]
                    z_t_exp = z_14_d.unsqueeze(0).expand(c1 - c0, -1, -1)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        z_tilde = z_t_exp + predictor(z_t_exp, chunk_a)
                    z_tilde = z_tilde.float()
                    glob_c = z_tilde.mean(1)
                    for off in range(c1 - c0):
                        j = miss_j[c0 + off]
                        m = metas[j]
                        ci = m.get("cand")
                        if ci is not None:
                            r14 = roi_pool(z_tilde[off], s["cb"][ci], grid=14)
                            roi_v = (0.5 * r14 + 0.5 * rz_m[c0 + off]).half().cpu()
                        else:
                            roi_v = glob_c[off].half().cpu()
                        pred_memo[keys[j]] = (roi_v, glob_c[off].half().cpu())

            roi_t = torch.stack([pred_memo[k][0] for k in keys])
            glob_t = torch.stack([pred_memo[k][1] for k in keys])
            cond_t = torch.cat([encode_clip(s["goal"]), torch.zeros(1040)], dim=0)
            kinds_t = torch.tensor([macos_kind_id(m) for m in metas], dtype=torch.long)

            c_cls = None
            c_aux = None
            if len(s["ctexts"]) >= 2:
                enc = rtok(
                    [s["goal"][:200]] * len(s["ctexts"]),
                    [(t or "[empty]")[:100] for t in s["ctexts"]],
                    padding=True, truncation=True, max_length=96, return_tensors="pt",
                ).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    c_cls = rlm(**enc).last_hidden_state[:, 0].half().cpu()
                c_aux = torch.tensor([click_cand_aux(s["cb"][i], s["cf"][i]) for i in range(len(s["ctexts"]))], dtype=torch.float32)

            cached.append({
                "roi": roi_t,
                "glob": glob_t,
                "acts": acts.half().cpu(),
                "cond": cond_t,
                "kinds": kinds_t,
                "gt_idx": gt_idx,
                "gt_kind": s["kind"],
                "gt_kind_id": MACOS_KINDS.index(s["kind"]),
                "gt_cand": s["gt_cand"],
                "metas": metas,
                "c_cls": c_cls,
                "c_aux": c_aux,
            })
            if (idx_s + 1) % 500 == 0:
                print(f"[cache] processed {idx_s+1}/{len(step_list)} (unique predictor evals={len(pred_memo)})", flush=True)
        return cached

    t_c = time.perf_counter()
    pred_memo = {}
    tr_cache = build_cache(train_steps, pred_memo)
    va_cache = build_cache(val_steps, pred_memo)
    del predictor, clip_model, rlm, img_feats, pred_memo
    torch.cuda.empty_cache()
    print(f"[cache] Built train={len(tr_cache)}, val={len(va_cache)} in {time.perf_counter()-t_c:.1f}s", flush=True)

    # 4. Initialize StructuralHead(num_kinds=8) from pretrained heads.pt + ClickReranker.head
    wm_head = StructuralHead(num_kinds=len(MACOS_KINDS)).to(device)
    pre_wm = ck_heads["wm_head"]
    wm_head.proj_v.load_state_dict({k.replace("proj_v.", ""): v for k, v in pre_wm.items() if k.startswith("proj_v.")})
    wm_head.proj_t.load_state_dict({k.replace("proj_t.", ""): v for k, v in pre_wm.items() if k.startswith("proj_t.")})
    wm_head.logit_scale.data.copy_(pre_wm["logit_scale"])
    # Initialize kind_bias cleanly to 0 for the 8 macOS desktop kinds
    wm_head.kind_bias.data.zero_()

    r_head = nn.Sequential(
        nn.Linear(384 + rmeta.get("aux_dim", 11), 256), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
    ).to(device)
    r_head.load_state_dict(rhead_sd["head"] if isinstance(rhead_sd, dict) and "head" in rhead_sd else rhead_sd)

    @torch.no_grad()
    def eval_split(cache):
        wm_head.eval()
        r_head.eval()
        base_ok = final_ok = kind_ok = 0
        per_kind_tot = Counter()
        per_kind_ok = Counter()
        for ex in cache:
            N = ex["roi"].size(0)
            sc = wm_head(
                ex["roi"].to(device).float(),
                ex["glob"].to(device).float(),
                ex["cond"].to(device).float().unsqueeze(0).expand(N, -1),
                ex["kinds"].to(device),
                act_vecs=ex["acts"].to(device).float(),
            )
            pred = int(sc.argmax().item())
            if pred == ex["gt_idx"]:
                base_ok += 1

            final_pred = pred
            picked_kind = ex["metas"][pred]["kind"]
            if picked_kind in ("click", "double_click", "right_click", "input_text") and ex["c_cls"] is not None:
                cjs = [j for j, mm in enumerate(ex["metas"]) if mm["kind"] == picked_kind]
                if len(cjs) >= 2 and pred in cjs:
                    r = r_head(torch.cat([ex["c_cls"].to(device).float(), ex["c_aux"].to(device).float()], -1)).squeeze(-1)
                    c_idxs = [ex["metas"][j]["cand"] for j in cjs]
                    r_sel = r[c_idxs]
                    rz = (r_sel - r_sel.mean()) / (r_sel.std() + 1e-6)
                    base_c = sc[torch.tensor(cjs, device=device)]
                    new_loc = int((base_c + 2.0 * rz).argmax().item())
                    old_loc = cjs.index(pred)
                    if float(rz[new_loc] - rz[old_loc]) > 0.5:
                        final_pred = cjs[new_loc]

            gk = ex["gt_kind"]
            per_kind_tot[gk] += 1
            if ex["metas"][final_pred]["kind"] == gk:
                kind_ok += 1
            if final_pred == ex["gt_idx"]:
                final_ok += 1
                per_kind_ok[gk] += 1

        n = max(1, len(cache))
        per_kind_acc = {k: round(per_kind_ok[k] / max(1, per_kind_tot[k]), 3) for k in MACOS_KINDS if per_kind_tot[k] > 0}
        return base_ok / n, final_ok / n, kind_ok / n, per_kind_acc

    b0, f0, k0, pk0 = eval_split(va_cache)
    print(f"[eval] BEFORE fine-tuning | base={b0:.1%} final={f0:.1%} kind_acc={k0:.1%}", flush=True)
    print(f"[eval] BEFORE per-kind: {pk0}", flush=True)

    opt = torch.optim.AdamW(list(wm_head.parameters()) + list(r_head.parameters()), lr=5e-4, weight_decay=1e-2)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_final = -1.0
    best_state = None
    t_ft = time.perf_counter()
    for ep in range(1, epochs + 1):
        wm_head.train()
        r_head.train()
        rng.shuffle(tr_cache)
        loss_sum = 0.0
        for ex in tr_cache:
            N = ex["roi"].size(0)
            sc = wm_head(
                ex["roi"].to(device).float(),
                ex["glob"].to(device).float(),
                ex["cond"].to(device).float().unsqueeze(0).expand(N, -1),
                ex["kinds"].to(device),
                act_vecs=ex["acts"].to(device).float(),
            )
            loss = F.cross_entropy(sc.unsqueeze(0), torch.tensor([ex["gt_idx"]], device=device))
            # Auxiliary action-kind routing loss so click/double_click/right_click/scroll separate cleanly
            k_logits = wm_head.predict_kind_logits(ex["cond"].to(device).float().unsqueeze(0))
            loss = loss + 0.5 * F.cross_entropy(k_logits, torch.tensor([ex["gt_kind_id"]], device=device))

            if ex["gt_kind"] in ("click", "double_click", "right_click", "input_text") and ex["gt_cand"] >= 0 and ex["c_cls"] is not None:
                r = r_head(torch.cat([ex["c_cls"].to(device).float(), ex["c_aux"].to(device).float()], -1)).squeeze(-1)
                loss = loss + 0.5 * F.cross_entropy(r.unsqueeze(0), torch.tensor([ex["gt_cand"]], device=device))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(wm_head.parameters()) + list(r_head.parameters()), 1.0)
            opt.step()
            loss_sum += float(loss.item())
        sched.step()

        vb, vf, vk, vpk = eval_split(va_cache)
        if vf > best_final:
            best_final = vf
            best_state = {
                "action_space": "macos_v2_actcond",
                "use_action_cond": True,
                "kinds": MACOS_KINDS,
                "wm_head": {k: v.cpu() for k, v in wm_head.state_dict().items()},
                "reranker_head": {k: v.cpu() for k, v in r_head.state_dict().items()},
                "val_before_acc": f0,
                "val_after_acc": vf,
                "val_kind_acc": vk,
                "val_per_kind_acc": vpk,
                "tiled_grid": 28,
                "dataset": "Writer/omniact (desktop) + balanced macOS 8-action augmentation",
            }
        if ep in (1, 5, 10, 15, 20, epochs):
            print(f"[ft] Epoch {ep:2d}/{epochs} | loss={loss_sum/len(tr_cache):.4f} | val_base={vb:.1%} val_final={vf:.1%} kind_acc={vk:.1%}", flush=True)

    torch.save(best_state, "/content/macos_desktop_actions_v3.pt")
    print(f"[done] Finished in {time.perf_counter()-t_ft:.1f}s | best_val_final={best_final:.1%} (before={f0:.1%})", flush=True)
    print(f"[done] BEST per-kind val acc: {best_state['val_per_kind_acc']}", flush=True)
    print(f"[done] Saved /content/macos_desktop_actions_v3.pt ({os.path.getsize('/content/macos_desktop_actions_v3.pt')/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
