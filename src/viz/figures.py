"""Figures for the smoke test."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger


def plot_similarity_matrix(sim: np.ndarray,
                            categories: list[str],
                            out_path: Path | str,
                            title: str = "SFM smoke test — patch similarity matrix"
                            ) -> Path:
    """Render the cosine similarity matrix with category boundaries.

    A passing smoke test should show clear block-diagonal structure:
    bright squares along the diagonal (high within-category similarity)
    and darker off-diagonal regions (lower between-category similarity).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = sim.shape[0]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(sim, vmin=0, vmax=1, cmap="viridis", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label("Cosine similarity")

    # Find category boundaries to draw separator lines
    boundaries = []
    for i in range(1, n):
        if categories[i] != categories[i - 1]:
            boundaries.append(i)

    for b in boundaries:
        ax.axhline(b - 0.5, color="white", lw=1.2)
        ax.axvline(b - 0.5, color="white", lw=1.2)

    # Tick labels: one tick per patch, label = category abbreviated
    short = {"layered": "L", "chaotic": "C", "transparent": "T",
             "deep_noise": "N"}
    tick_labels = [f"{short.get(c, '?')}{i}" for i, c in enumerate(categories)]
    ax.set_xticks(range(n))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(tick_labels, fontsize=7)
    ax.set_title(title, fontsize=11)

    # Category labels above the boundary lines
    starts = [0] + boundaries + [n]
    for k in range(len(starts) - 1):
        mid = (starts[k] + starts[k + 1]) / 2 - 0.5
        cat = categories[starts[k]]
        ax.text(mid, -1.5, cat, ha="center", va="bottom",
                fontsize=10, weight="bold")
        ax.text(-1.5, mid, cat, ha="right", va="center",
                fontsize=10, weight="bold", rotation=90)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved similarity matrix figure: {}", out_path)
    return out_path


def plot_patch_grid(patches: np.ndarray,
                     categories: list[str],
                     out_path: Path | str) -> Path:
    """Display all smoke-test patches as a grid for visual inspection."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(patches)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.6 * rows))
    axes = np.atleast_2d(axes).flatten()

    for i, (patch, cat) in enumerate(zip(patches, categories)):
        ax = axes[i]
        vmax = float(np.percentile(np.abs(patch), 99))
        if vmax < 1e-6:
            vmax = 1.0
        ax.imshow(patch, cmap="seismic", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(f"{i}: {cat}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved patch grid: {}", out_path)
    return out_path
