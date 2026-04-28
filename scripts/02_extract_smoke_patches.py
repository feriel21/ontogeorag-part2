#!/usr/bin/env python3
"""Step 2: extract smoke-test patches per a YAML spec.

Usage:
    python scripts/02_extract_smoke_patches.py \
        --config configs/smoke_patches.yaml \
        --output data/smoke_test/patches.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import click
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from loguru import logger
from preprocess import extract_patch_at
from seismic_io import read_survey
from viz import plot_patch_grid


@click.command()
@click.option("--config", required=True, help="YAML with patch coordinates")
@click.option("--raw-dir", default="data",
              help="Folder with SEG-Y files (default: 'data' for Suriname)")
@click.option("--pattern", default="bmfza4-5_*",
              help="Glob pattern (default: Suriname)")
@click.option("--output", required=True, help="Output .npz path")
@click.option("--patch-size", default=224, type=int)
@click.option("--normalization", default="percentile_99")
def main(config: str, raw_dir: str, pattern: str, output: str,
         patch_size: int, normalization: str) -> None:
    cfg_path = Path(config).resolve()
    with open(cfg_path) as f:
        spec = yaml.safe_load(f)
    if "categories" not in spec:
        logger.error("Config must contain 'categories' key. See "
                     "configs/smoke_patches_default.yaml for the format.")
        sys.exit(1)

    lines = read_survey(Path(raw_dir).resolve(), pattern=pattern,
                         expected_dt_ms=4.0)
    line_by_name = {l.name: l for l in lines}

    patches = []
    metas = []
    categories = []
    skipped = 0

    for entry in spec["categories"]:
        name = entry["line"]
        if name not in line_by_name:
            logger.error("Patch references unknown line {!r}; available: {}",
                         name, list(line_by_name.keys()))
            sys.exit(2)
        try:
            patch, meta = extract_patch_at(
                line_by_name[name],
                trace_start=int(entry["trace_start"]),
                sample_start=int(entry["sample_start"]),
                patch_traces=patch_size,
                patch_time=patch_size,
                normalization=normalization,
            )
        except ValueError as e:
            logger.warning("Skipping patch ({}) — {}", entry, e)
            skipped += 1
            continue

        meta["category"] = entry["category"]
        meta["notes"] = entry.get("notes", "")
        patches.append(patch)
        metas.append(meta)
        categories.append(entry["category"])

    if not patches:
        logger.error("No patches extracted. Check coordinates in {}", cfg_path)
        sys.exit(3)

    arr = np.stack(patches)
    out = Path(output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Save patches + categories. metas is a Python object so use np.savez with
    # an allow_pickle workaround: store as object array.
    np.savez(out,
             patches=arr,
             categories=np.array(categories),
             metas=np.array(metas, dtype=object),
             allow_pickle=True)
    logger.info("Saved {} patches to {} (skipped {})",
                len(patches), out, skipped)
    logger.info("Category counts:")
    for c in sorted(set(categories)):
        logger.info("  {:14s} {}", c, sum(1 for x in categories if x == c))

    # QC figure: visual inspection of all extracted patches
    fig_out = out.parent / "patches_grid.png"
    plot_patch_grid(arr, categories, fig_out)
    logger.info("")
    logger.info("INSPECT {} BEFORE PROCEEDING.", fig_out)
    logger.info("If any patch looks wrong (e.g. a 'chaotic' patch is actually "
                "layered), edit the YAML and re-run this step.")


if __name__ == "__main__":
    main()