"""
20M-Parameter Student GUI-JEPA (Drop-in Replacement for 304M ViT-L/16 Encoder)
==============================================================================
Architecture:
  - Encoder: 11-layer ViT-Small (`patch_size=16, img_size=224, embed_dim=384, num_heads=6`)
    -> produces `H` of shape `(B, 196, 384)` (~19.6M params)
  - Projector: `LayerNorm -> Linear(384, 384) -> GELU -> Linear(384, 1024)` (with optional BN path for SADL)
    -> produces `Z` of shape `(B, 196, 1024)` (~0.54M params)

Total parameters: ~20.1M (15x fewer params than 304M ViT-L/16 teacher; ~21 MB in Q8_0 GGUF).
Output `Z` has the exact `(B, 196, 1024)` patch-token shape expected by GUI-JEPA's
`LatentPredictor`, `StructuralHead`, and `roi_pool`.
"""
from __future__ import annotations

from typing import Tuple

import timm
import torch
import torch.nn as nn


class StudentGuiJepa(nn.Module):
    def __init__(
        self,
        embed_dim: int = 384,
        depth: int = 11,
        num_heads: int = 6,
        teacher_dim: int = 1024,
        pretrained_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.teacher_dim = teacher_dim
        self.depth = depth
        self.num_heads = num_heads

        self.encoder = timm.create_model(
            "vit_small_patch16_224",
            pretrained=pretrained_backbone,
            num_classes=0,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
        )
        self.encoder.global_pool = "token"

        # Projector maps student encoder representation H (384-d) -> teacher latent space Z (1024-d)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, teacher_dim),
        )

    def encode_h(self, img: torch.Tensor) -> torch.Tensor:
        """Return encoder patch tokens H: (B, 196, embed_dim)."""
        feats = self.encoder.forward_features(img)
        if feats.dim() == 3 and feats.size(1) == 197:
            feats = feats[:, 1:, :]
        return feats

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Project H: (B, N, embed_dim) -> Z: (B, N, teacher_dim)."""
        B, N, D = h.shape
        x = self.projector[0](h)  # Linear(D, D)
        x = self.projector[1](x.reshape(B * N, D)).reshape(B, N, D)  # BatchNorm1d
        x = self.projector[2](x)  # GELU
        z = self.projector[3](x)  # Linear(D, teacher_dim)
        return z

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (H, Z) where H=(B, 196, 384) and Z=(B, 196, 1024)."""
        h = self.encode_h(img)
        z = self.project(h)
        return h, z

    def forward_features(self, img: torch.Tensor) -> torch.Tensor:
        """Drop-in compatibility with GUI-JEPA's `vit.forward_features(img)` -> (B, 196, 1024)."""
        _, z = self.forward(img)
        return z

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
