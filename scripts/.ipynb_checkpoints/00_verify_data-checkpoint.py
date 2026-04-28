#!/usr/bin/env python3
"""Step 0: verify the SEG-Y files read correctly.

Usage:
    python scripts/00_verify_data.py
    python scripts/00_verify_data.py --raw-dir data/raw

Prints one line per file with the key metrics. Fails if any file is
unreadable or geometry is unexpected. Run this BEFORE anything else.
"""
from __future__ import annotations

import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from loguru import logger
from seismic_io import read_survey


@click.command()
@click.option("--raw-dir", default="data",
              help="Folder with SEG-Y files (default: 'data' for Suriname; "
                   "use '0_2D' for NSR)")
@click.option("--pattern", default="bmfza4-5_*",
              help="Glob pattern (default: Suriname; for NSR use 'NSR*-PRCMIG*')")
@click.option("--expected-dt-ms", default=4.0, type=float)
def main(raw_dir: str, pattern: str, expected_dt_ms: float) -> None:
    raw = Path(raw_dir).resolve()
    if not raw.is_dir():
        logger.error("Raw directory not found: {}", raw)
        sys.exit(1)

    lines = read_survey(raw, pattern=pattern, expected_dt_ms=expected_dt_ms)

    logger.info("=" * 70)
    logger.info("DATA VERIFICATION SUMMARY")
    logger.info("=" * 70)
    for line in lines:
        live = int(line.live_mask.sum())
        logger.info(
            "{:24s} {}t × {}s | dt={:.1f}ms | fmt={} | live={} | hash={}",
            line.name, line.n_traces, line.n_samples, line.dt_ms,
            line.format_code, live, line.source_hash,
        )

    logger.info("")
    logger.info("All {} files readable. Proceed to step 1 or 2.", len(lines))


if __name__ == "__main__":
    main()