"""Frozen Seismic Foundation Model encoder.

Design choices, all deliberate:
  - Frozen, always. eval() + requires_grad=False. The smoke test asks
    "does the pretrained model produce useful embeddings?", not "can we
    fine-tune it?". Fine-tuning is a separate question and the data we
    have does not support it (see Part II dataset doc, §4.1).
  - L2-normalized output by default. Cosine similarity is the downstream
    metric and L2-normalization makes inner products equal cosines.
  - Reports loaded vs missing weights at load time. If <50% of expected
    weights load, this is a checkpoint mismatch and we should know loudly,
    not silently produce garbage embeddings.

Backends:
  - "sfm": Sheng et al. 2023 ViT-Base checkpoint. Required for the actual
    smoke test. Download from
    https://github.com/shenghanlin/SeismicFoundationModel
  - "vit_mae": facebook/vit-mae-base. Stand-in for development. Useful if
    the cluster is offline or the SFM checkpoint isn't available yet, but
    NOT a valid backend for the real smoke test — the conclusions wouldn't
    transfer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from tqdm import tqdm


@dataclass
class EncoderConfig:
    backend: str                    # "sfm" or "vit_mae"
    sfm_checkpoint_path: str | None
    fallback_hf_model: str
    batch_size: int
    l2_normalize: bool


class FrozenSeismicEncoder:
    def __init__(self, cfg: EncoderConfig, device: str | None = None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if self.cfg.backend == "sfm_native":
            self.model, self.embedding_dim = self._load_sfm_native()
        elif self.cfg.backend == "sfm":
            self.model, self.embedding_dim = self._load_sfm()
        elif self.cfg.backend == "vit_mae":
            self.model, self.embedding_dim = self._load_vit_mae_standin()
        else:
            raise ValueError(
                f"Unknown encoder backend: {self.cfg.backend!r}. "
                "Use 'sfm_native' for the real SFM checkpoint (recommended), "
                "'sfm' for the HuggingFace-translation path (legacy), "
                "or 'vit_mae' as a stand-in."
            )

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.to(self.device)

        logger.info("Encoder ready: backend={}, device={}, dim={}",
                    self.cfg.backend, self.device, self.embedding_dim)

    # ------------------------------------------------------------------
    # Native SFM loader — handles timm/MAE convention directly
    # ------------------------------------------------------------------
    def _load_sfm_native(self):
        """Load SFM via the native timm-style ViT encoder.

        This is the recommended path. The SFM checkpoint uses timm/MAE
        layer naming (cls_token, pos_embed, blocks.N.attn.qkv.weight, etc.)
        which our SFMViTEncoder matches directly. No key translation needed.
        """
        from .sfm_native import load_sfm_base

        ckpt = self.cfg.sfm_checkpoint_path
        if not ckpt or not Path(ckpt).is_file():
            raise FileNotFoundError(
                f"SFM backend selected but checkpoint not found at {ckpt}. "
                "Set encoder.sfm_checkpoint_path to the SFM-Base.pth file."
            )
        logger.info("Loading SFM checkpoint natively from {}", ckpt)
        model, report = load_sfm_base(ckpt, device="cpu")
        logger.info("SFM native load: {}/{} ({:.1f}%) — {} decoder keys ignored",
                    report["n_loaded"], report["n_expected"],
                    report["pct_loaded"], len(report["ignored_decoder_keys"]))
        if report["missing_keys"]:
            logger.warning("Missing keys ({}): {}",
                           len(report["missing_keys"]),
                           report["missing_keys"][:5])
        if report["unexpected_keys"]:
            logger.warning("Unexpected keys ({}): {}",
                           len(report["unexpected_keys"]),
                           report["unexpected_keys"][:5])
        return model, model.embed_dim

    # ------------------------------------------------------------------
    # Real SFM checkpoint loader
    # ------------------------------------------------------------------
    def _load_sfm(self) -> tuple[torch.nn.Module, int]:
        from transformers import AutoModel

        ckpt = self.cfg.sfm_checkpoint_path
        if not ckpt or not Path(ckpt).is_file():
            raise FileNotFoundError(
                f"SFM backend selected but checkpoint not found at {ckpt}. "
                "Download from https://github.com/shenghanlin/SeismicFoundationModel "
                "and set encoder.sfm_checkpoint_path in the config."
            )

        # Sheng et al. 2023 use a ViT-Base architecture (12 layers, 768 dim,
        # 12 heads, patch size 16). This matches facebook/vit-mae-base, so we
        # initialize the architecture from there and then overwrite the weights.
        logger.info("Initializing ViT-Base architecture from {}",
                    self.cfg.fallback_hf_model)
        model = AutoModel.from_pretrained(self.cfg.fallback_hf_model)

        logger.info("Loading SFM weights from {}", ckpt)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)

        # Different SFM releases wrap the weights under different top-level keys.
        # Try common variants and pick the one with the best load success.
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        best_loaded = -1
        best_state = state
        best_strip = ""
        for prefix in ("", "encoder.", "module.encoder.", "model.encoder.",
                        "module.", "model.", "vit."):
            trial = {(k[len(prefix):] if prefix and k.startswith(prefix) else k): v
                     for k, v in state.items()}
            try:
                missing, unexpected = model.load_state_dict(trial, strict=False)
                loaded = len(model.state_dict()) - len(missing)
                if loaded > best_loaded:
                    best_loaded = loaded
                    best_state = trial
                    best_strip = prefix
            except Exception:
                continue

        # Apply the best-matching state once more (load_state_dict is idempotent
        # but applying the best variant explicitly is clearer)
        missing, unexpected = model.load_state_dict(best_state, strict=False)
        total = len(model.state_dict())
        loaded = total - len(missing)
        pct = 100.0 * loaded / total
        logger.info("SFM weights loaded: {}/{} ({:.1f}%); strip={!r}; "
                    "missing={}; unexpected={}",
                    loaded, total, pct, best_strip, len(missing), len(unexpected))

        if pct < 50.0:
            raise RuntimeError(
                f"SFM weight load is suspicious: only {pct:.1f}% of weights "
                "matched. Check that the checkpoint matches ViT-Base architecture. "
                "Inspect model.state_dict() keys vs checkpoint keys."
            )
        if pct < 90.0:
            logger.warning("SFM load is partial ({:.1f}%). Smoke-test results "
                           "will be unreliable. Investigate before trusting them.", pct)

        # Detect output dim with a dummy forward
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            out = model(pixel_values=x)
            dim = int(out.last_hidden_state.shape[-1])
        return model, dim

    # ------------------------------------------------------------------
    # ViT-MAE stand-in (development only)
    # ------------------------------------------------------------------
    def _load_vit_mae_standin(self) -> tuple[torch.nn.Module, int]:
        from transformers import AutoModel
        logger.warning(
            "Using ViT-MAE stand-in ({}). This is for plumbing tests only — "
            "the conclusions of the smoke test do NOT transfer to the real SFM. "
            "Re-run with backend='sfm' once the checkpoint is available.",
            self.cfg.fallback_hf_model,
        )
        model = AutoModel.from_pretrained(self.cfg.fallback_hf_model)
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            out = model(pixel_values=x)
            dim = int(out.last_hidden_state.shape[-1])
        return model, dim

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, patches: np.ndarray, show_progress: bool = True) -> np.ndarray:
        """Encode patches → (N, embedding_dim) L2-normalized float32.

        Channel handling depends on backend:
          - sfm_native : SFM was pretrained with in_chans=1. Input must be
                         single-channel. If we receive (N, H, W) we add a
                         channel dim; if we receive (N, 3, H, W) we average
                         to single channel.
          - sfm / vit_mae : HuggingFace ViT-MAE expects 3 channels. We
                           replicate single-channel patches to 3 channels.
        """
        if self.cfg.backend == "sfm_native":
            # Single-channel path
            if patches.ndim == 3:
                # (N, H, W) → (N, 1, H, W)
                x_np = patches[:, None, :, :]
            elif patches.ndim == 4:
                if patches.shape[1] == 1:
                    x_np = patches
                elif patches.shape[1] == 3:
                    # Average 3 replicated channels back to 1
                    x_np = patches.mean(axis=1, keepdims=True)
                else:
                    raise ValueError(f"Unexpected channel count: {patches.shape}")
            else:
                raise ValueError(f"Expected (N,H,W) or (N,C,H,W), got {patches.shape}")
        else:
            # 3-channel path for HuggingFace backends
            if patches.ndim == 3:
                x_np = np.repeat(patches[:, None, :, :], 3, axis=1)
            elif patches.ndim == 4 and patches.shape[1] == 1:
                x_np = np.repeat(patches, 3, axis=1)
            elif patches.ndim == 4 and patches.shape[1] == 3:
                x_np = patches
            else:
                raise ValueError(f"Expected (N,H,W) or (N,3,H,W), got {patches.shape}")

        if x_np.shape[-1] != 224 or x_np.shape[-2] != 224:
            raise ValueError(
                f"Patches must be 224×224, got {x_np.shape[-2:]}. "
                "Adjust preprocess.patch_time_samples / patch_traces in config."
            )

        N = len(x_np)
        bs = self.cfg.batch_size
        out = np.empty((N, self.embedding_dim), dtype=np.float32)

        iterator = range(0, N, bs)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding",
                             total=(N + bs - 1) // bs)

        for i in iterator:
            batch = torch.from_numpy(x_np[i:i + bs]).float().to(self.device)
            if self.cfg.backend == "sfm_native":
                # Native model returns (B, N+1, D); CLS token is at index 0
                out_tensor = self.model(batch)
                cls = out_tensor[:, 0, :]
            else:
                # HuggingFace model
                result = self.model(pixel_values=batch)
                cls = result.last_hidden_state[:, 0, :]
            if self.cfg.l2_normalize:
                cls = F.normalize(cls, dim=-1)
            out[i:i + bs] = cls.cpu().numpy()

        logger.info("Encoded {} patches → {}", N, out.shape)
        return out