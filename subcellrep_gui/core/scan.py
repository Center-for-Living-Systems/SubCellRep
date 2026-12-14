"""Scan an input folder and probe image metadata (shape, channels, pixel size)."""

from __future__ import annotations

import functools
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

EXTENSIONS = {
    "czi": (".czi",),
    "nd2": (".nd2",),
    "tif": (".tif", ".tiff"),
    "npy": (".npy",),
}


@dataclass
class ProbeResult:
    """What we could learn from one image file without loading all pixels."""
    filename: str
    n_channels: int
    height: int
    width: int
    channel_names: List[str] = field(default_factory=list)  # may be empty
    pixel_size_xy_um: Optional[float] = None  # None if not in metadata


def list_files(input_dir: str | Path, file_type: str, recursive: bool = True) -> List[str]:
    """Sorted paths (POSIX, relative to *input_dir*) of files matching *file_type*.

    With ``recursive`` the whole tree is searched, skipping hidden folders.
    """
    if file_type not in EXTENSIONS:
        raise ValueError(f"file_type must be one of {list(EXTENSIONS)}, got {file_type!r}")
    exts = EXTENSIONS[file_type]
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")
    found: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in filenames:
            if Path(fn).suffix.lower() in exts and not fn.startswith("."):
                rel = (Path(dirpath) / fn).relative_to(root).as_posix()
                if file_type == "nd2":
                    found.extend(_nd2_images(root / rel, rel))
                else:
                    found.append(rel)
        if not recursive:
            break
    return sorted(found)


# An .nd2 file can hold many stage positions (axis P).  Each position is one image, named
# ``<file>.nd2#p012``; every other format is one image per file.
_POS = re.compile(r"#p(\d+)$")


def split_position(relpath: str):
    """('<file>', position or None) of an image name."""
    m = _POS.search(relpath)
    return (relpath[:m.start()], int(m.group(1))) if m else (relpath, None)


@functools.lru_cache(maxsize=512)
def _n_positions(path: str, mtime: float) -> int:
    import nd2
    with nd2.ND2File(path) as f:
        return int(f.sizes.get("P", 1))


def _nd2_images(path: Path, rel: str) -> List[str]:
    try:
        n = _n_positions(str(path), path.stat().st_mtime)
    except Exception:  # noqa: BLE001 - unreadable file: list it as one image, the reader reports the error
        return [rel]
    return [rel] if n <= 1 else [f"{rel}#p{i:03d}" for i in range(n)]


def group_of(relpath: str) -> str:
    """Group (condition) of a file: its top-level subfolder, or '' if directly in the root."""
    name, pos = split_position(relpath)
    parts = name.split("/")
    if len(parts) > 1:
        return parts[0]
    return name if pos is not None else ""  # positions of one file in the root: the file is the group


def group_counts(files: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for f in files:
        g = group_of(f)
        out[g] = out.get(g, 0) + 1
    return out


def guess_file_type(input_dir: str | Path, recursive: bool = True) -> Optional[str]:
    """File type with the most matching files under *input_dir*, or None if none match."""
    try:
        counts = {ft: len(list_files(input_dir, ft, recursive)) for ft in EXTENSIONS}
    except FileNotFoundError:
        return None
    best = max(counts, key=counts.get)
    return best if counts[best] else None


# ---------------------------------------------------------------------------
# Per-format probes.  Each returns a ProbeResult; unknown metadata stays None/[].
# ---------------------------------------------------------------------------

def _split_chw(shape, axes: str):
    """Return (n_channels, H, W) from a shape and an axes string like 'CYX'."""
    sizes = dict(zip(axes, shape))
    h, w = sizes.get("Y"), sizes.get("X")
    if h is None or w is None:  # axes unknown: assume trailing two dims are YX
        h, w = shape[-2], shape[-1]
    n_ch = sizes.get("C")
    if n_ch is None:
        others = [s for a, s in sizes.items() if a not in "YX" and s > 1]
        n_ch = others[0] if len(others) == 1 and len(shape) == 3 else 1
    return int(n_ch), int(h), int(w)


def _probe_czi(path: Path) -> ProbeResult:
    import czifile

    with czifile.CziFile(str(path)) as czi:
        shape = czi.shape
        axes = czi.axes
        xml_text = czi.metadata() if callable(getattr(czi, "metadata", None)) else ""
    # czifile axes include singleton dims (e.g. 'BCZYX0'); squeeze like the pipeline does
    keep = [(a, s) for a, s in zip(axes, shape) if s > 1 or a in "CYX"]
    n_ch, h, w = _split_chw([s for _, s in keep], "".join(a for a, _ in keep))

    names: List[str] = []
    px: Optional[float] = None
    try:
        root = ET.fromstring(xml_text)
        # only the channels under Dimensions (other sections repeat Channel elements)
        dim = root.find(".//Dimensions/Channels")
        if dim is not None:
            names = [c.get("Name") or "" for c in dim.findall("Channel")]
        for d in root.iter("Distance"):
            if d.get("Id") == "X":
                v = d.findtext("Value")
                if v:
                    px = float(v) * 1e6  # metres -> micrometres
                break
    except ET.ParseError:
        pass
    return ProbeResult(path.name, n_ch, h, w, names if len(names) == n_ch else [], px)


def read_nd2(path: str | Path, position: Optional[int] = None) -> np.ndarray:
    """Nikon ND2 -> array with axes squeezed (needs ``pip install nd2``).

    Files with several stage positions: ``position`` picks one (the first if None).  Z stacks are max-projected.
    """
    import nd2

    with nd2.ND2File(str(path)) as f:
        axes = "".join(f.sizes.keys())
        if "P" in axes:
            arr = np.asarray(f.asarray(position=int(position or 0)))
            axes = axes.replace("P", "")
        else:
            arr = np.asarray(f.asarray())
    if "Z" in axes and arr.ndim == len(axes):
        arr = arr.max(axis=axes.index("Z"))
    return arr


def _probe_nd2(path: Path) -> ProbeResult:
    import nd2

    with nd2.ND2File(str(path)) as f:
        sizes = dict(f.sizes)
        names = [getattr(getattr(c, "channel", None), "name", "") or "" for c in (f.metadata.channels or [])]
        vs = f.voxel_size()
    n_ch = int(sizes.get("C", 1))
    return ProbeResult(path.name, n_ch, int(sizes["Y"]), int(sizes["X"]),
                       names if len(names) == n_ch else [], float(vs.x) if vs and vs.x else None)


def _probe_tif(path: Path) -> ProbeResult:
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        series = tif.series[0]
        shape, axes = series.shape, series.axes
        n_ch, h, w = _split_chw(shape, axes)
        px = None
        page = tif.pages[0]
        # OME metadata first
        ome = getattr(tif, "ome_metadata", None)
        names: List[str] = []
        if ome:
            try:
                root = ET.fromstring(ome)
                ns = {"o": root.tag.split("}")[0].strip("{")}
                pix = root.find(".//o:Pixels", ns)
                if pix is not None and pix.get("PhysicalSizeX"):
                    unit = pix.get("PhysicalSizeXUnit", "µm")
                    scale = {"µm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}.get(unit, None)
                    if scale is not None:
                        px = float(pix.get("PhysicalSizeX")) * scale
                names = [c.get("Name") or "" for c in root.findall(".//o:Channel", ns)]
            except ET.ParseError:
                pass
        # fall back to TIFF resolution tags (pixels per unit)
        if px is None:
            xres = page.tags.get("XResolution")
            unit_tag = page.tags.get("ResolutionUnit")
            if xres is not None:
                num, den = xres.value
                unit = getattr(unit_tag.value, "name", "") if unit_tag is not None else ""
                if num and unit in ("INCH", "CENTIMETER"):
                    per_unit = num / den
                    um_per_unit = 25400.0 if unit == "INCH" else 1e4
                    px = um_per_unit / per_unit
                elif num and unit in ("NONE", ""):
                    # ImageJ stores the unit in the description
                    desc = page.tags.get("ImageDescription")
                    if desc is not None and ("unit=micron" in desc.value or "unit=um" in desc.value):
                        px = den / num
    return ProbeResult(path.name, n_ch, h, w, names if len(names) == n_ch else [], px)


def _probe_npy(path: Path) -> ProbeResult:
    arr = np.load(path, mmap_mode="r")
    shape = tuple(s for s in arr.shape if s > 1) or arr.shape
    if len(shape) == 2:
        return ProbeResult(path.name, 1, int(shape[0]), int(shape[1]))
    if len(shape) == 3:
        return ProbeResult(path.name, int(shape[0]), int(shape[1]), int(shape[2]))
    raise ValueError(f"Unsupported npy shape {arr.shape} in {path.name}")


_PROBES = {"czi": _probe_czi, "nd2": _probe_nd2, "tif": _probe_tif, "npy": _probe_npy}


def probe_file(input_dir: str | Path, filename: str, file_type: str) -> ProbeResult:
    return _PROBES[file_type](Path(input_dir) / split_position(filename)[0])


@dataclass
class ScanResult:
    files: List[str]
    first: Optional[ProbeResult]
    inconsistent: List[str]  # files whose channel count / size differ from the first
    probe_error: str = ""
    groups: Dict[str, int] = field(default_factory=dict)  # top-level subfolder -> n files


def scan_folder(input_dir: str | Path, file_type: str, check_all: bool = True,
                max_check: int = 200, recursive: bool = True) -> ScanResult:
    """List files and probe the first; optionally verify others match its shape.

    Raises FileNotFoundError if *input_dir* is missing.  A failed probe of the
    first file is reported in ``probe_error`` rather than raised so the UI can
    still show the file list and let the user enter channels by hand.
    """
    files = list_files(input_dir, file_type, recursive)
    groups = group_counts(files)
    if not files:
        return ScanResult([], None, [], groups=groups)
    try:
        first = probe_file(input_dir, files[0], file_type)
    except Exception as exc:  # noqa: BLE001 - surface any reader failure to the user
        return ScanResult(files, None, [], probe_error=f"{type(exc).__name__}: {exc}", groups=groups)
    bad: List[str] = []
    if check_all:
        seen = {split_position(files[0])[0]}
        for fn in files[1:max_check]:
            if split_position(fn)[0] in seen:  # another position of a file already checked
                continue
            seen.add(split_position(fn)[0])
            try:
                r = probe_file(input_dir, fn, file_type)
            except Exception:  # noqa: BLE001
                bad.append(fn)
                continue
            if (r.n_channels, r.height, r.width) != (first.n_channels, first.height, first.width):
                bad.append(fn)
    return ScanResult(files, first, bad, groups=groups)


def load_preview(input_dir: str | Path, filename: str, file_type: str,
                 max_side: int = 512) -> np.ndarray:
    """Load one image as a float (C, H, W) array, strided down so max side <= max_side.

    Used only for the channel-mapping preview, so it trades resolution for speed.
    """
    name, pos = split_position(filename)
    path = Path(input_dir) / name
    if file_type == "czi":
        import czifile
        arr = czifile.imread(str(path))
    elif file_type == "nd2":
        arr = read_nd2(path, pos)
    elif file_type == "tif":
        import tifffile
        arr = tifffile.imread(str(path))
    else:
        arr = np.load(path, mmap_mode="r")
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"Cannot preview array of shape {arr.shape} from {filename}")
    step = max(1, int(np.ceil(max(arr.shape[1:]) / max_side)))
    return arr[:, ::step, ::step].astype(float)
