"""
2x2 Tiled High-Resolution Encoder for Desktop GUIs (Effective 448x448 -> 28x28 Grid)
====================================================================================
Instead of shrinking a large desktop window down to 224x224 (which blurs small icons
and thin buttons), splits the screenshot into:
  - 4 quadrant tiles (each resized to 224x224) -> stitched into a 28x28 patch grid
  - 1 global full-window view (224x224)        -> 14x14 global patch grid

All 5 views are encoded in a single batched pass through the 22M StudentGuiJepa
(~60-90 ms on CPU, still 4-6x faster than a single 304M teacher pass).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from jepa.gui_jepa.roi import roi_pool

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _pil_to_chw(im: Image.Image) -> torch.Tensor:
    im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0


def build_tiled_batch(im: Image.Image) -> torch.Tensor:
    """Return a (5, 3, 224, 224) normalized batch: [global, TL, TR, BL, BR]."""
    im = im.convert("RGB")
    w, h = im.size
    mx, my = w // 2, h // 2
    crops = [
        im,                          # 0: global full window
        im.crop((0, 0, mx, my)),     # 1: top-left
        im.crop((mx, 0, w, my)),     # 2: top-right
        im.crop((0, my, mx, h)),     # 3: bottom-left
        im.crop((mx, my, w, h)),     # 4: bottom-right
    ]
    batch = torch.stack([_pil_to_chw(c) for c in crops], dim=0)
    return (batch - IMAGENET_MEAN) / IMAGENET_STD


@torch.no_grad()
def encode_tiled(
    encoder: nn.Module,
    im: Image.Image,
    device: torch.device,
    global_blend: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode `im` with 2x2 tiling + global view in one batched pass.

    Returns:
      - `z_14`: `(196, 1024)` fused 14x14 grid (compatible with GUI-JEPA `LatentPredictor`)
      - `z_28`: `(784, 1024)` stitched 28x28 high-res grid (for crisp `roi_pool(..., grid=28)`)
    """
    batch = build_tiled_batch(im).to(device)  # (5, 3, 224, 224)
    feats = encoder.forward_features(batch)
    if feats.dim() == 3 and feats.size(1) == 197:
        feats = feats[:, 1:, :]  # (5, 196, D)
    D = feats.size(-1)

    z_glob = feats[0]  # (196, D)
    # Reshape 4 quadrants (14, 14, D) and stitch into (28, 28, D)
    tl = feats[1].reshape(14, 14, D)
    tr = feats[2].reshape(14, 14, D)
    bl = feats[3].reshape(14, 14, D)
    br = feats[4].reshape(14, 14, D)

    top = torch.cat([tl, tr], dim=1)     # (14, 28, D)
    bot = torch.cat([bl, br], dim=1)     # (14, 28, D)
    grid_28 = torch.cat([top, bot], dim=0)  # (28, 28, D)
    z_28 = grid_28.reshape(784, D)

    # Downsample 28x28 -> 14x14 via 2x2 avg pool and blend with global 14x14
    pooled_14 = (
        F.avg_pool2d(grid_28.permute(2, 0, 1).unsqueeze(0), kernel_size=2, stride=2)
        .squeeze(0)
        .permute(1, 2, 0)
        .reshape(196, D)
    )
    z_14 = global_blend * z_glob + (1.0 - global_blend) * pooled_14
    return z_14, z_28


def batch_roi_tiled(
    z_28: torch.Tensor,
    metas: List[Dict[str, Any]],
    cand_bounds: torch.Tensor,
) -> torch.Tensor:
    """Per-candidate high-res ROI features pooled over the 28x28 stitched patch grid."""
    g = z_28.mean(0)
    out = []
    for m in metas:
        if m.get("cand") is not None:
            out.append(roi_pool(z_28, cand_bounds[m["cand"]].tolist(), grid=28))
        else:
            out.append(g)
    return torch.stack(out)
