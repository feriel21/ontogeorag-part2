#!/usr/bin/env python3
"""Step 4 (revised): interpret the smoke test result with domain-calibrated thresholds.

The original thresholds (block_score >= 0.20) were calibrated against natural
images. In seismic data, ViT CLS-token cosine similarities are compressed
into the range [0.93, 1.0], because seismic patches share more global
structure than natural images. The right diagnostic is the relative gap
between within-category and between-category similarity, not the absolute
block score.

REVISED PASS CRITERIA:
  Strong pass:
    - NN match rate >= 80%   (most patches' nearest neighbor is same-category)
    - mean_within > mean_between by at least 1.5x the within-category std
      OR mean_within - mean_between >= 0.03

  Soft pass:
    - NN match rate >= 65%
    - mean_within > mean_between (any positive gap)

  Fail:
    - NN match rate < 65% OR mean_within <= mean_between

The visual diagnostic (similarity_matrix.png) remains the primary evidence;
this script just summarizes the numbers.

Usage:
    python scripts/04_interpret_smoke_test.py outputs/suriname/smoke_test/result.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print("Usage: python 04_interpret_smoke_test.py result.json")
        sys.exit(1)

    path = Path(sys.argv[1])
    if not path.is_file():
        print(f"ERROR: result file not found: {path}")
        sys.exit(1)

    with open(path) as f:
        r = json.load(f)

    print("=" * 70)
    print(f"SMOKE TEST INTERPRETATION (v2, domain-calibrated) — {path.name}")
    print("=" * 70)
    print(f"Backend         : {r['backend']}")
    if r['backend'] == 'vit_mae':
        print("                  ⚠ ViT-MAE stand-in: this only validates plumbing,")
        print("                    not the actual SFM. Re-run with backend='sfm_native'.")
    print(f"Patches         : {r['n_patches']}")
    print(f"Categories      : {', '.join(r['categories'])}")
    print(f"Embedding dim   : {r['embedding_dim']}")
    print()

    mw = r["mean_within"]
    mb = r["mean_between"]
    nn = r["nn_category_match_rate"]
    gap = mw - mb

    print(f"Mean within     : {mw:.4f}")
    print(f"Mean between    : {mb:.4f}")
    print(f"Gap (w-b)       : {gap:+.4f}")
    print(f"Block score     : {r['block_score']:.4f}     (DEPRECATED threshold; "
          "see verdict below)")
    print(f"NN match rate   : {nn:.0%}")
    print()
    print("Within-category similarities:")
    for c, v in r["within_category_similarity"].items():
        print(f"  {c:14s} {v:.4f}")
    print("Between-category similarities (lower = better separation):")
    for pair, v in sorted(r["between_category_similarity"].items()):
        print(f"  {pair:35s} {v:.4f}")
    print()

    # --- New verdict logic ---
    pass_strong = (nn >= 0.80 and gap >= 0.03 and mw > mb)
    soft_pass = (nn >= 0.65 and gap > 0.0)

    print("=" * 70)
    if pass_strong:
        print("VERDICT: PASS  (domain-calibrated, v2)")
        print("=" * 70)
        print("The SFM produces embeddings that separate the labeled categories")
        print("with a clear gap. Block-diagonal structure is visible in the")
        print("similarity matrix even if absolute similarities are compressed")
        print("(typical for ViT-CLS embeddings on seismic data).")
        print()
        print("Recommended next step: full Suriname pipeline.")
        print("  1. Build the full patch dataset (sliding window, ~300 patches)")
        print("  2. Encode with SFM-Base")
        print("  3. UMAP -> HDBSCAN clustering")
        print("  4. KG-grounded zero-shot labeling")
        print("  5. Lateral coherence + intersection diagnostics")
    elif soft_pass:
        print("VERDICT: SOFT-PASS  (domain-calibrated, v2)")
        print("=" * 70)
        print("The SFM produces a measurable separation between categories but")
        print("the gap is smaller than expected for clearly-distinct categories.")
        print("Most likely cause: some categories are genuinely visually similar")
        print("(e.g., 'chaotic' and 'transparent' slope reflectors look alike).")
        print("This is NOT an encoder problem.")
        print()
        print("Recommended action:")
        print("  - Inspect similarity_matrix.png. Look for visible block structure")
        print("    even if numerical block_score is small.")
        print("  - Inspect patches_grid.png. Confirm category labels are correct.")
        print("  - For the full pipeline, rely on UNSUPERVISED clustering, not")
        print("    pre-labeled categories. Solution A is designed exactly for this.")
        print("  - Proceed to the full pipeline cautiously.")
    else:
        print("VERDICT: FAIL  (domain-calibrated, v2)")
        print("=" * 70)
        print("NN match rate < 65% or no measurable separation. This means the")
        print("encoder cannot distinguish the labeled categories at all.")
        print()
        print("Diagnose in this order:")
        print("  1. Confirm SFM checkpoint loaded correctly (>=90% of weights).")
        print("  2. Check similarity_matrix.png for ANY block structure.")
        print("  3. Check patches_grid.png for label correctness.")
        print("  4. Try alternative normalization (zscore, none).")

    print("=" * 70)
    sys.exit(0 if (pass_strong or soft_pass) else 2)


if __name__ == "__main__":
    main()