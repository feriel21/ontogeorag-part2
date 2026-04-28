"""Native ViT encoder matching the timm/MAE convention used by SFM.

Sheng et al.'s SFM checkpoint follows the original Masked Autoencoder
implementation (He et al. 2022, github.com/facebookresearch/mae), which
uses timm's ViT layout. Key names look like:

    cls_token, pos_embed
    patch_embed.proj.weight
    blocks.0.norm1.weight
    blocks.0.attn.qkv.weight       (Q, K, V concatenated, shape 3D x D)
    blocks.0.attn.proj.weight
    blocks.0.norm2.weight
    blocks.0.mlp.fc1.weight
    blocks.0.mlp.fc2.weight
    norm.weight                    (final norm before head)
    decoder_*                       (we don't load these — encoder only)

This module implements exactly that architecture so the SFM checkpoint
loads natively without key translation.

We deliberately do NOT use timm. timm is a heavy dependency and the
SFM uses a small enough subset of ViT features that we can write the
encoder directly in ~150 lines.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """2D image → patch tokens via a single Conv2d. Matches timm naming."""

    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_chans: int = 1, embed_dim: int = 768):
        super().__init__()
        # SFM was pretrained with in_chans=1 (single-channel seismic patches).
        # The checkpoint shows: patch_embed.proj.weight = (768, 1, 16, 16)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, embed_dim, H/P, W/P) -> (B, N, embed_dim)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class Attention(nn.Module):
    """Multi-head self-attention with timm's qkv-concatenated layout."""

    def __init__(self, dim: int = 768, num_heads: int = 12,
                 qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        # The checkpoint stores Q, K, V concatenated:
        #   attn.qkv.weight: (3*dim, dim) = (2304, 768)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)        # (3, B, H, N, D_head)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class MLP(nn.Module):
    """timm-style 2-layer MLP with GELU. Names: fc1, fc2."""

    def __init__(self, dim: int = 768, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """One Transformer block. timm naming: norm1, attn, norm2, mlp."""

    def __init__(self, dim: int = 768, num_heads: int = 12,
                 mlp_ratio: float = 4.0, qkv_bias: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SFMViTEncoder(nn.Module):
    """ViT-Base encoder matching the SFM checkpoint layout.

    Parameters chosen to match the inspection output:
        - patch_embed.proj.weight: (768, 1, 16, 16) → embed_dim=768, in_chans=1
        - 12 blocks (we'll detect from the checkpoint)
        - cls_token: (1, 1, 768)
        - pos_embed: (1, 197, 768)  → 1 cls + 14*14=196 patches @ 224 input
    """

    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_chans: int = 1, embed_dim: int = 768,
                 depth: int = 12, num_heads: int = 12,
                 mlp_ratio: float = 4.0, qkv_bias: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W). Returns (B, N+1, embed_dim) — cls token at index 0."""
        x = self.patch_embed(x)                             # (B, N, D)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)                       # (B, N+1, D)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x

    def encode_cls(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience: forward and return only the CLS token. (B, embed_dim)."""
        return self.forward(x)[:, 0, :]


def load_sfm_base(checkpoint_path: str,
                  device: str = "cpu") -> tuple[SFMViTEncoder, dict]:
    """Build SFM-Base encoder, load weights, return (model, load_report).

    Returns
    -------
    model : SFMViTEncoder, in eval mode, parameters frozen
    load_report : dict with diagnostic fields:
        - n_loaded, n_expected, pct_loaded
        - missing_keys, unexpected_keys, ignored_decoder_keys

    Raises
    ------
    RuntimeError if <90% of expected weights load.
    """
    import logging
    logger = logging.getLogger(__name__)

    # Build the architecture
    model = SFMViTEncoder(
        img_size=224, patch_size=16, in_chans=1,
        embed_dim=768, depth=12, num_heads=12,
        mlp_ratio=4.0, qkv_bias=True,
    )

    # Load the checkpoint and pull the encoder state
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        full_sd = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        full_sd = ckpt["state_dict"]
    else:
        full_sd = ckpt  # assume flat

    # Filter: drop decoder keys; we only need the encoder
    encoder_keys = set(model.state_dict().keys())
    decoder_keys = [k for k in full_sd.keys() if "decoder" in k or k == "mask_token"]
    sd_for_load = {k: v for k, v in full_sd.items()
                   if k in encoder_keys}

    missing, unexpected = model.load_state_dict(sd_for_load, strict=False)

    n_expected = len(model.state_dict())
    n_loaded = n_expected - len(missing)
    pct = 100.0 * n_loaded / n_expected

    report = {
        "n_loaded": n_loaded,
        "n_expected": n_expected,
        "pct_loaded": pct,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "ignored_decoder_keys": decoder_keys,
        "checkpoint_path": checkpoint_path,
    }

    if pct < 90.0:
        raise RuntimeError(
            f"SFM weight load is partial: only {pct:.1f}% of encoder weights "
            f"matched. Missing: {missing[:10]}{'...' if len(missing)>10 else ''}. "
            "This means the checkpoint architecture does not match SFMViTEncoder. "
            "Inspect the checkpoint and adjust the encoder definition."
        )

    # Freeze
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model.to(device)

    return model, report