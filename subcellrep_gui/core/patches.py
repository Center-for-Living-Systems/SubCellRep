"""Raw image -> cell mask -> candidate patch grid, replicating the patchprep pipeline.

Coordinates: ``cx, cy`` are the patch centre in the *original* image (pixel-edge
convention: the patch covers ``[cx - ps/2, cx + ps/2)``).  ``x_c, y_c`` are the same
point in the padded frame that patchprep uses (``x_c = cx + pad_size``), kept so
labels can be matched to legacy patch filenames.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import zlib

import numpy as np
import pandas as pd

from .project import PatchSettings, Project


def load_image(input_dir: str | Path, relpath: str, file_type: str) -> np.ndarray:
    """Load one image as float32 (C, H, W)."""
    from .scan import split_position
    name, pos = split_position(relpath)
    path = Path(input_dir) / name
    if file_type == "czi":
        import czifile
        arr = czifile.imread(str(path))
    elif file_type == "nd2":
        from .scan import read_nd2
        arr = read_nd2(path, pos)
    elif file_type == "tif":
        import tifffile
        arr = tifffile.imread(str(path))
    else:
        arr = np.load(path)
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) after squeeze, got {arr.shape} for {relpath}")
    return arr.astype(np.float32)


# -- cell mask ------------------------------------------------------------

def _mask_key(seg_channel: int, s: PatchSettings) -> str:
    params = [seg_channel, s.seg_threshold, s.seg_close_size, s.seg_min_size_final]
    return hashlib.sha1(json.dumps(params).encode()).hexdigest()[:10]


def cell_mask(project: Project, relpath: str, img: np.ndarray) -> np.ndarray:
    """Label image (0 = background) of the cell(s), cached under ``<project>/cache/masks``.

    Uses the same segmentation as patchprep's on-the-fly mode.
    """
    from subcellae.dataprep.patch_prep import segment_cell_mask

    ch = project.seg_channel_index()
    if ch is None or ch >= img.shape[0]:
        raise ValueError("No valid segmentation channel (set a marker or cell mask channel).")
    s = project.patch
    cache = Path(project.output_dir) / "cache" / "masks" / project.cache_subdir / (
        relpath.replace("/", "__") + f".{_mask_key(ch, s)}.npy")
    if cache.is_file():
        return np.load(cache)
    seg = segment_cell_mask(
        img[ch].astype(float), threshold=s.seg_threshold, close_size=s.seg_close_size,
        min_size_final=s.seg_min_size_final).astype(np.uint8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, seg)
    return seg


# -- candidate patches ----------------------------------------------------

def _window_mean(integral: np.ndarray, y0, y1, x0, x1) -> np.ndarray:
    total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return total / ((y1 - y0) * (x1 - x0))


def candidate_patches(seg: np.ndarray, s: PatchSettings) -> pd.DataFrame:
    """Grid patches passing patchprep's three nested mask-coverage tests.

    Level 1: 4ps x 4ps window mean >= mask_ratio/64
    Level 2: 2ps x 2ps window mean >= mask_ratio/32
    Level 3: ps x ps (final patch) mean >= mask_ratio
    All windows are centred on the grid point (x_c, y_c) in the padded frame.
    """
    ps, pad = s.patch_size, s.pad_size
    seg_p = np.pad(seg.astype(np.float64), pad)  # label values (0/1/2) as in patchprep
    H, W = seg_p.shape
    x_num, y_num = W // ps, H // ps
    x_0 = int((W - x_num * ps) / 2)
    y_0 = int((H - y_num * ps) / 2)
    xi, yi = np.meshgrid(np.arange(x_num), np.arange(y_num), indexing="ij")
    x_c = np.trunc(x_0 + (xi - 0.5) * ps).astype(int).ravel()   # int() truncates like patchprep
    y_c = np.trunc(y_0 + (yi - 0.5) * ps).astype(int).ravel()

    d = 2 * ps
    inside = (y_c - d >= 0) & (x_c - d >= 0) & (y_c + d < H) & (x_c + d < W)
    x_c, y_c = x_c[inside], y_c[inside]

    integral = np.zeros((H + 1, W + 1))
    integral[1:, 1:] = seg_p.cumsum(0).cumsum(1)
    lvl1 = _window_mean(integral, y_c - d, y_c + d, x_c - d, x_c + d)
    lvl2 = _window_mean(integral, y_c - ps, y_c + ps, x_c - ps, x_c + ps)
    y3, x3 = y_c - ps + ps // 2, x_c - ps + ps // 2
    lvl3 = _window_mean(integral, y3, y3 + ps, x3, x3 + ps)
    keep = (lvl1 >= s.mask_ratio / 64) & (lvl2 >= s.mask_ratio / 32) & (lvl3 >= s.mask_ratio)

    df = pd.DataFrame({"cx": x_c[keep] - pad, "cy": y_c[keep] - pad,
                       "x_c": x_c[keep], "y_c": y_c[keep], "ps": ps})
    return df.sort_values(["cy", "cx"]).reset_index(drop=True)


def crop_patch(img: np.ndarray, cx: int, cy: int, ps: int) -> np.ndarray:
    """(C, ps, ps) crop centred on (cx, cy); parts outside the image are zero."""
    C, H, W = img.shape
    y0, x0 = cy - ps // 2, cx - ps // 2
    out = np.zeros((C, ps, ps), dtype=img.dtype)
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(H, y0 + ps), min(W, x0 + ps)
    if ye > ys and xe > xs:
        out[:, ys - y0:ye - y0, xs - x0:xe - x0] = img[:, ys:ye, xs:xe]
    return out


def display_scale(channel: np.ndarray, pct: float = 99.9) -> float:
    """Intensity mapped to white when displaying a channel (99.9th percentile)."""
    hi = float(np.percentile(channel, pct))
    return hi if hi > 0 else float(channel.max()) or 1.0


def to_uint8(arr: np.ndarray, hi: float) -> np.ndarray:
    return (np.clip(arr, 0, hi) / hi * 255.0).astype(np.uint8)


def random_patch_rows(relpath: str, n_patches: int, pct: float, seed: int = 0) -> np.ndarray:
    """Rows of the candidate table flagged for compulsory annotation (``pct`` % of them, at least one).

    The choice depends only on (seed, image, patch count), so it is the same for every annotator, label set
    and session; raising ``pct`` only adds patches (the draws are nested).
    """
    if n_patches == 0 or pct <= 0:
        return np.array([], dtype=int)
    k = min(n_patches, max(1, int(round(n_patches * pct / 100.0))))
    rng = np.random.default_rng([int(seed), zlib.crc32(relpath.encode())])
    return np.sort(rng.permutation(n_patches)[:k])
