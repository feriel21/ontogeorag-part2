"""SEG-Y reading with full provenance.

Handles both IEEE float (format code 5, used by IFPEN bmfza4-5) and
IBM float (format code 1, used by TGS NSR). segyio decodes both
transparently; the data attribute below is always float32 in numpy.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import segyio
from loguru import logger


@dataclass
class SeismicLine:
    """One 2D seismic line with all metadata for downstream provenance."""
    name: str
    source_path: Path
    source_hash: str
    data: np.ndarray          # (n_traces, n_samples) float32
    dt_ms: float
    twt_max_ms: float
    x_coords: np.ndarray
    y_coords: np.ndarray
    live_mask: np.ndarray
    crs: str = "EPSG:32622"   # WGS84 UTM 22N for bmfza4-5; will differ for NSR
    format_code: int = 5
    meta: dict = field(default_factory=dict)

    @property
    def n_traces(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[1])


def _short_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _extract_trace_coords(f: segyio.SegyFile) -> tuple[np.ndarray, np.ndarray]:
    scalar = f.header[0][segyio.TraceField.SourceGroupScalar] or 1
    if scalar < 0:
        scale = 1.0 / abs(scalar)
    else:
        scale = float(scalar)
    xs = np.array([h[segyio.TraceField.SourceX] for h in f.header[:]],
                  dtype=np.float64) * scale
    ys = np.array([h[segyio.TraceField.SourceY] for h in f.header[:]],
                  dtype=np.float64) * scale
    return xs, ys


def _line_name_from_path(path: Path) -> str:
    """Extract a clean line name. Works for both bmfza4-5_..._Inline_2240__... and
    NSR09-XXXXX-PRCMIG_sgy.val styles."""
    stem = path.stem
    # Suriname pattern: bmfza4-5_..._Inline_2240__2D_Converted__1
    if "Inline_" in stem or "Xline_" in stem or "XLine_" in stem or "Crossline_" in stem:
        for kw in ("Inline_", "XLine_", "Xline_", "Crossline_"):
            if kw in stem:
                idx = stem.index(kw)
                tail = stem[idx:].split("__")[0]
                return tail
    # NSR pattern: NSR09-11072-PRCMIG.sgy or .val
    parts = stem.split(".")[0].split("-")
    if len(parts) >= 3 and parts[0].startswith("NSR"):
        return f"{parts[0]}_{parts[1]}"
    return stem


def read_segy(path: Path | str, expected_dt_ms: float | None = None) -> SeismicLine:
    """Read one SEG-Y file. Robust to IEEE and IBM float formats."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SEG-Y file not found: {path}")

    logger.info("Reading SEG-Y: {}", path.name)
    with segyio.open(str(path), "r", ignore_geometry=True) as f:
        data = segyio.tools.collect(f.trace[:]).astype(np.float32)
        dt_us = int(f.bin[segyio.BinField.Interval])
        dt_ms = dt_us / 1000.0
        format_code = int(f.format)
        xs, ys = _extract_trace_coords(f)

    if expected_dt_ms is not None and abs(dt_ms - expected_dt_ms) > 1e-3:
        logger.warning("dt mismatch for {}: file={:.3f} ms, expected={:.3f} ms",
                       path.name, dt_ms, expected_dt_ms)

    live_mask = np.any(np.abs(data) > 0, axis=1)
    name = _line_name_from_path(path)
    twt_max_ms = data.shape[1] * dt_ms

    return SeismicLine(
        name=name,
        source_path=path,
        source_hash=_short_sha256(path),
        data=data,
        dt_ms=dt_ms,
        twt_max_ms=twt_max_ms,
        x_coords=xs,
        y_coords=ys,
        live_mask=live_mask,
        format_code=format_code,
        meta={"filename": path.name, "file_size": path.stat().st_size},
    )


def read_survey(raw_dir: Path | str, pattern: str = "*",
                expected_dt_ms: float | None = None) -> list[SeismicLine]:
    """Read all SEG-Y files matching `pattern` in `raw_dir`."""
    raw_dir = Path(raw_dir)
    paths = sorted(raw_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern!r} in {raw_dir}")
    lines = [read_segy(p, expected_dt_ms=expected_dt_ms) for p in paths]
    logger.info("Loaded {} lines: {}", len(lines), [l.name for l in lines])
    return lines
