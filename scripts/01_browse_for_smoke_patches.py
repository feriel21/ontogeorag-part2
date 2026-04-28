#!/usr/bin/env python3
"""Step 1 (optional): browse a section to choose smoke-test patches.

This script renders a section, overlays a grid of candidate patch positions
(at 224×224 with 50% overlap), labels each with a numeric ID, and saves the
figure to docs/. You then read off the IDs that correspond to the patch
types you want and write them into a YAML file.

If you'd rather skip the manual selection, copy the curated default:
    cp configs/smoke_patches_default.yaml configs/smoke_patches.yaml

Usage:
    python scripts/01_browse_for_smoke_patches.py --line Inline_2240
"""
from __future__ import annotations

import sys
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from loguru import logger        # noqa: E402
from seismic_io import read_survey  # noqa: E402


@click.command()
@click.option("--line", required=True, help="Line name, e.g. Inline_2240")
@click.option("--raw-dir", default="data",
              help="Folder with SEG-Y files (default: 'data' for Suriname)")
@click.option("--pattern", default="bmfza4-5_*",
              help="Glob pattern (default: Suriname)")
@click.option("--out-dir", default="docs")
@click.option("--patch-size", default=224, type=int)
@click.option("--twt-max-ms", default=3500, type=float)
def main(line: str, raw_dir: str, pattern: str, out_dir: str,
         patch_size: int, twt_max_ms: float) -> None:
    lines = read_survey(Path(raw_dir).resolve(), pattern=pattern,
                         expected_dt_ms=4.0)
    target = next((l for l in lines if l.name == line), None)
    if target is None:
        logger.error("Line {!r} not found. Available: {}",
                     line, [l.name for l in lines])
        sys.exit(1)

    sig_samples = int(twt_max_ms / target.dt_ms)
    img = target.data.T[:sig_samples]
    nonzero = img[np.abs(img) > 0]
    vmax = float(np.percentile(np.abs(nonzero), 99))

    out_path = Path(out_dir) / f"browse_{line}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.imshow(img, cmap="seismic", vmin=-vmax, vmax=vmax, aspect="auto",
              extent=[0, img.shape[1], twt_max_ms, 0])

    # Overlay candidate patches at 50% overlap
    step = patch_size // 2
    candidate_id = 0
    for r0 in range(0, img.shape[1] - patch_size + 1, step):
        for s0 in range(0, sig_samples - patch_size + 1, step):
            cx = r0 + patch_size / 2
            cy = (s0 + patch_size / 2) * target.dt_ms
            ax.text(cx, cy, str(candidate_id), fontsize=6, color="black",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white",
                              ec="black", alpha=0.7, lw=0.3))
            candidate_id += 1

    ax.set_xlabel("Trace number")
    ax.set_ylabel("TWT (ms)")
    ax.set_title(f"{line} — patch grid (224x224 @ 50% overlap, {candidate_id} positions)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved patch grid to {}", out_path)
    logger.info("Inspect the figure, then write your chosen patches to "
                "configs/smoke_patches.yaml using the format from "
                "configs/smoke_patches_default.yaml.")


if __name__ == "__main__":
    main()