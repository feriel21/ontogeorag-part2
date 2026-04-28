"""Patch extraction.

For the smoke test we extract specific patches at specified coordinates,
not the full sliding-window tiling. This file provides:

  - extract_patch_at(line, trace_start, sample_start, ...) : single patch
  - normalize_patch(patch, strategy) : preprocessing applied uniformly
"""
from __future__ import annotations

import numpy as np
from loguru import logger

from seismic_io import SeismicLine


def normalize_patch(patch: np.ndarray, strategy: str = "percentile_99") -> np.ndarray:
    """Per-patch normalization. Same as the full pipeline will use later."""
    if strategy == "percentile_99":
        p99 = float(np.percentile(np.abs(patch), 99))
        if p99 < 1e-8:
            return patch.astype(np.float32)
        return ((patch - np.median(patch)) / p99).astype(np.float32)
    if strategy == "zscore":
        std = float(patch.std())
        if std < 1e-8:
            return patch.astype(np.float32)
        return ((patch - patch.mean()) / std).astype(np.float32)
    if strategy == "none":
        return patch.astype(np.float32)
    raise ValueError(f"Unknown normalization: {strategy}")


def extract_patch_at(line: SeismicLine,
                     trace_start: int,
                     sample_start: int,
                     patch_traces: int = 224,
                     patch_time: int = 224,
                     normalization: str = "percentile_99",
                     ) -> tuple[np.ndarray, dict]:
    """Extract a single patch at the specified position. Returns (patch, meta).

    The patch is shaped (patch_time, patch_traces) — time on the vertical axis,
    traces on the horizontal axis, matching the conventional seismic display
    and the SFM input convention.
    """
    if trace_start < 0 or trace_start + patch_traces > line.n_traces:
        raise ValueError(
            f"trace_start={trace_start} + patch_traces={patch_traces} "
            f"exceeds line.n_traces={line.n_traces} for {line.name}"
        )
    if sample_start < 0 or sample_start + patch_time > line.n_samples:
        raise ValueError(
            f"sample_start={sample_start} + patch_time={patch_time} "
            f"exceeds line.n_samples={line.n_samples} for {line.name}"
        )

    # data is (n_traces, n_samples). Slice and transpose to (samples, traces).
    raw = line.data[trace_start:trace_start + patch_traces,
                     sample_start:sample_start + patch_time].T

    # Quality info
    dead_fraction = float(np.mean(np.abs(raw) < 1e-10))
    raw_std = float(raw.std())

    if dead_fraction > 0.5:
        logger.warning(
            "{}: patch at trace {}, sample {} has {:.0%} dead pixels",
            line.name, trace_start, sample_start, dead_fraction,
        )

    normed = normalize_patch(raw, strategy=normalization)

    meta = {
        "line_name": line.name,
        "source_hash": line.source_hash,
        "trace_start": int(trace_start),
        "trace_end": int(trace_start + patch_traces - 1),
        "sample_start": int(sample_start),
        "sample_end": int(sample_start + patch_time - 1),
        "twt_start_ms": float(sample_start * line.dt_ms),
        "twt_end_ms": float((sample_start + patch_time - 1) * line.dt_ms),
        "dead_fraction": dead_fraction,
        "raw_std": raw_std,
        "normalization": normalization,
    }
    return normed, meta
