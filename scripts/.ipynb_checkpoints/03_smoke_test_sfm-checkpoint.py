#!/usr/bin/env python3
"""Step 3: the SFM smoke test.

Encode patches with the frozen SFM, compute the similarity matrix, save the
metrics needed for the pass/fail decision in step 4.

Usage:
    python scripts/03_smoke_test_sfm.py \
        --patches data/smoke_test/patches.npz \
        --checkpoint models/sfm_vit_base.pth \
        --output data/smoke_test/result.json

Or with the ViT-MAE stand-in (development only):
    python scripts/03_smoke_test_sfm.py \
        --patches data/smoke_test/patches.npz \
        --backend vit_mae \
        --output data/smoke_test/result.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from encode import EncoderConfig, FrozenSeismicEncoder
from loguru import logger
from viz import plot_similarity_matrix


@click.command()
@click.option("--patches", required=True, help="Input .npz from step 2")
@click.option("--checkpoint", default=None,
              help="Path to SFM checkpoint (.pth). Required if --backend=sfm.")
@click.option("--backend", default="sfm_native",
              type=click.Choice(["sfm_native", "sfm", "vit_mae"]),
              help="'sfm_native' is the recommended backend for the real SFM "
                   "checkpoint (timm-style). 'sfm' uses HuggingFace translation "
                   "(legacy). 'vit_mae' is for plumbing only.")
@click.option("--output", required=True, help="Output JSON path")
@click.option("--batch-size", default=8, type=int)
def main(patches: str, checkpoint: str | None, backend: str,
         output: str, batch_size: int) -> None:
    # Load patches + categories
    data = np.load(patches, allow_pickle=True)
    arr = data["patches"]
    categories = list(data["categories"])
    logger.info("Loaded {} patches, {} categories: {}",
                len(arr), len(set(categories)), sorted(set(categories)))

    # Encoder
    enc_cfg = EncoderConfig(
        backend=backend,
        sfm_checkpoint_path=checkpoint,
        fallback_hf_model="facebook/vit-mae-base",
        batch_size=batch_size,
        l2_normalize=True,
    )
    encoder = FrozenSeismicEncoder(enc_cfg)

    # Encode
    embeddings = encoder.encode(arr)

    # Cosine similarity (embeddings already L2-normalized → inner product = cosine)
    sim = embeddings @ embeddings.T
    np.fill_diagonal(sim, 1.0)

    # Per-category similarity statistics
    cats = np.array(categories)
    unique = sorted(set(cats))

    # Within-category mean (off-diagonal only)
    within = {}
    for c in unique:
        mask = cats == c
        idx = np.flatnonzero(mask)
        if len(idx) < 2:
            within[c] = float("nan")
            continue
        block = sim[np.ix_(idx, idx)]
        # Off-diagonal mean only
        n = len(idx)
        offdiag_sum = block.sum() - n  # diagonal is 1.0 each
        offdiag_count = n * n - n
        within[c] = float(offdiag_sum / offdiag_count) if offdiag_count > 0 else float("nan")

    # Between-category mean for each pair
    between = {}
    for i, ci in enumerate(unique):
        for cj in unique[i + 1:]:
            mi = np.flatnonzero(cats == ci)
            mj = np.flatnonzero(cats == cj)
            block = sim[np.ix_(mi, mj)]
            between[f"{ci}__{cj}"] = float(block.mean())

    # Block-structure score: mean(within) - mean(between).
    # Positive and large → clean block structure → pass.
    valid_within = [v for v in within.values() if not np.isnan(v)]
    mean_within = float(np.mean(valid_within)) if valid_within else float("nan")
    mean_between = float(np.mean(list(between.values()))) if between else float("nan")
    block_score = mean_within - mean_between

    # Per-patch nearest-neighbor category match: for each patch, is its
    # nearest non-self neighbor in the same category?
    sim_no_diag = sim.copy()
    np.fill_diagonal(sim_no_diag, -np.inf)
    nn = sim_no_diag.argmax(axis=1)
    nn_match = float(np.mean([cats[nn[i]] == cats[i] for i in range(len(cats))]))

    result = {
        "backend": backend,
        "checkpoint": checkpoint,
        "n_patches": int(len(arr)),
        "categories": unique,
        "category_counts": {c: int((cats == c).sum()) for c in unique},
        "embedding_dim": int(embeddings.shape[1]),
        "within_category_similarity": within,
        "between_category_similarity": between,
        "mean_within": mean_within,
        "mean_between": mean_between,
        "block_score": block_score,
        "nn_category_match_rate": nn_match,
    }

    out = Path(output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Saved metrics: {}", out)

    # Save the similarity matrix figure
    fig_path = out.parent / "similarity_matrix.png"
    plot_similarity_matrix(sim, categories, fig_path,
                            title=f"SFM smoke test ({backend}) — "
                                  f"block_score={block_score:.3f}, "
                                  f"NN match={nn_match:.0%}")

    # Also save the raw embeddings for follow-up analysis
    np.savez(out.parent / "embeddings.npz",
             embeddings=embeddings,
             categories=cats,
             similarity_matrix=sim)
    logger.info("Saved embeddings: {}", out.parent / "embeddings.npz")

    # Headline summary
    logger.info("=" * 70)
    logger.info("SMOKE TEST METRICS")
    logger.info("=" * 70)
    logger.info("mean within-category similarity   : {:.3f}", mean_within)
    logger.info("mean between-category similarity  : {:.3f}", mean_between)
    logger.info("block score (within − between)    : {:.3f}", block_score)
    logger.info("NN-category match rate            : {:.0%}", nn_match)
    logger.info("")
    logger.info("Run scripts/04_interpret_smoke_test.py {} for the verdict.",
                output)


if __name__ == "__main__":
    main()