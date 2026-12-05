#!/usr/bin/env python3
"""Turn Allen Cell FOV downloads into single-cell 2D multichannel images.

Input : output folder of download_allen_structures.py (needs selection.json,
        originals/ and cell_masks/ -- i.e. run WITHOUT --discard-originals).
Output: <out>/<structure>/FOV<id>_cell<idx>.ome.tif   (C, Y, X) float32
        channels: DNA, membrane, GFP, cell_mask (0/1)
        + .json sidecar per image, and <out>/manifest.csv.

Per cell: crop to the 3D-mask bounding box; take a slab of N planes chosen from
the cell's own Z extent (basal = lowest N planes of the mask, mid = centred);
keep only pixels inside THIS cell's label on each plane; project by the mean
over the planes where the pixel is inside the cell (so borders are not dimmed
by planes the cell does not occupy). cell_mask = pixel inside the cell in any
slab plane.

Before cropping, each channel of the FOV is clipped to its 1st-99th percentile
(computed over the whole 3D FOV) and rescaled to [0, 1] (--no-normalize to keep
raw values). Pixels outside the cell are filled with the per-channel median of
all FOV voxels that belong to no cell (--fill median, default; --fill zero for 0).

Python >=3.10, numpy, tifffile, imagecodecs.
"""
import argparse
import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

import numpy as np
import tifffile
from scipy import ndimage as ndi

DEFAULT_SLAB = {"paxillin": "basal-mean", "actin": "basal-mean",
                "mito": "mid", "er": "mid", "microtubule": "mid"}
CH_KEYS = [("DNA", "ChannelNumber405", "h3342"),
           ("membrane", "ChannelNumber638", "cmdr"),
           ("GFP", "ChannelNumberStruct", "egfp")]


def read_planes(series, axes, shape, c, zs):
    """Read selected Z planes of channel c -> (len(zs), Y, X)."""
    out = []
    for z in zs:
        index = tuple({"Z": z, "C": c, "T": 0}[a] for a in axes[:-2])
        out.append(series.pages[int(np.ravel_multi_index(index, shape[:-2]))].asarray())
    return np.stack(out)


SEARCH_PLANES = 10   # basal-* modes search this many planes above the mask's lowest plane
MIN_SCORE_AREA = 500  # px of the cell on a plane required to score it


def plane_scores(gfp, sel, kind):
    """Per-plane in-focus proxy inside the cell: 'contrast' (std of high-pass / mean) or 'mean'."""
    scores = []
    for img, m in zip(gfp, sel):
        if m.sum() < MIN_SCORE_AREA:
            scores.append(-np.inf)
        elif kind == "mean":
            scores.append(float(img[m].mean()))
        else:
            hp = img - ndi.gaussian_filter(img, 3)
            scores.append(float(hp[m].std() / max(img[m].mean(), 1.0)))
    return scores


def choose_slab(zmin, zmax, n, mode, peak=None):
    """Slab of n planes inside [zmin, zmax]. peak: absolute Z of the in-focus peak (basal-* modes)."""
    if zmax - zmin + 1 < n:
        return None
    if mode == "basal":
        z0 = zmin
    elif mode == "mid":
        z0 = (zmin + zmax) // 2 - n // 2
    elif mode.startswith("basal-"):
        z0 = min(max(peak - n // 2, zmin), zmax - n + 1)
    else:
        raise ValueError(mode)
    return list(range(z0, z0 + n))


def process_fov(field, root, out_root, n, slab_mode, manifest, normalize=True, fill="median"):
    row = field["metadata"]
    fid, structure = row["FOVId"], field["structure"]
    raw = root / structure / "originals" / PurePosixPath(row["SourceReadPath"]).name
    mask_path = root / structure / "cell_masks" / PurePosixPath(row["MembraneSegmentationReadPath"]).name
    if not raw.is_file() or not mask_path.is_file():
        raise FileNotFoundError(f"missing original or mask for FOV {fid}")
    mask = tifffile.imread(mask_path).squeeze()
    with tifffile.TiffFile(raw) as tf:
        s = tf.series[0]
        axes, shape = s.axes, s.shape
        if not axes.endswith("YX") or dims_bad(axes):
            raise ValueError(f"Unsupported axes {axes}")
        dims = dict(zip(axes, shape))
        if mask.shape != (dims["Z"], dims["Y"], dims["X"]):
            raise ValueError(f"Mask shape {mask.shape} != image {(dims['Z'], dims['Y'], dims['X'])}")
        root_xml = ET.fromstring(tf.ome_metadata)
        pixels = root_xml.find("{*}Image/{*}Pixels")
        names = [c.get("Name", "") + " " + c.get("Fluor", "") for c in pixels.findall("{*}Channel")]
        chans = {}
        for label, key, token in CH_KEYS:
            c = int(row[key])
            if token not in names[c].lower():
                raise ValueError(f"FOV {fid}: channel {c} for {label} is {names[c]!r}, expected '{token}'")
            chans[label] = c
        px = {a: float(pixels.get(f"PhysicalSize{a}", row[f"PixelScale{a}"])) for a in "XYZ"}
        vols, norm = {}, {}
        for label, _, _ in CH_KEYS:
            v = read_planes(s, axes, shape, chans[label], range(dims["Z"])).astype(np.float32)
            if normalize:
                lo, hi = (float(x) for x in np.percentile(v, [1, 99]))
                if hi <= lo:
                    raise ValueError(f"FOV {fid}: degenerate 1-99 percentile range for {label}")
                v = (np.clip(v, lo, hi) - lo) / (hi - lo)
                norm[label] = {"p1": lo, "p99": hi}
            vols[label] = v
        outside = mask == 0
        bg = {}
        for label, _, _ in CH_KEYS:
            bg[label] = float(np.median(vols[label][outside])) if fill == "median" and outside.any() else 0.0
            norm.setdefault(label, {})["background_fill"] = bg[label]
        catalog = {int(c["CellIndex"]) for c in field["cells"]}
        present = {int(i) for i in np.unique(mask) if i}
        if catalog - present:
            print(f"    note FOV {fid}: catalogued cells not in mask: {sorted(catalog - present)}", flush=True)
        Z, Y, X = mask.shape
        for cell in sorted(catalog & present):
            m3 = mask == cell
            lab, nlab = ndi.label(m3)  # keep only the largest connected component
            if nlab > 1:
                m3 = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
            zz, yy, xx = np.nonzero(m3)
            z0, z1, y0, y1, x0, x1 = zz.min(), zz.max(), yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
            rec = {"structure": structure, "FOVId": fid, "CellIndex": cell, "z_min": int(z0), "z_max": int(z1),
                   "bbox_y": f"{y0}:{y1}", "bbox_x": f"{x0}:{x1}", "slab_mode": slab_mode, "file": ""}
            edge = y0 == 0 or x0 == 0 or y1 == Y or x1 == X
            rec["touches_xy_edge"] = int(edge)
            rec["touches_z_edge"] = int(z0 == 0 or z1 == Z - 1)
            peak = None
            if slab_mode.startswith("basal-"):
                zs = list(range(int(z0), min(int(z1), int(z0) + SEARCH_PLANES - 1) + 1))
                g = vols["GFP"][zs]
                sc = plane_scores(g, [m3[z] for z in zs], slab_mode.split("-")[1])
                peak = zs[int(np.argmax(sc))] if np.isfinite(max(sc)) else int(z0)
                rec["focus_peak_z"] = peak
            slab = choose_slab(int(z0), int(z1), n, slab_mode, peak)
            if slab is None:
                rec["status"] = "skipped_short_z"
                manifest.append(rec)
                continue
            sub = m3[slab][:, y0:y1, x0:x1]  # (n, h, w)
            count = sub.sum(0)
            denom = np.maximum(count, 1).astype(np.float32)
            inside = count > 0
            planes = []
            for l, _, _ in CH_KEYS:
                proj = np.where(sub, vols[l][slab][:, y0:y1, x0:x1], 0).sum(0) / denom
                planes.append(np.where(inside, proj, bg[l]).astype(np.float32))
            image = np.stack(planes + [inside.astype(np.float32)])
            directory = out_root / structure
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"FOV{fid}_cell{cell}.ome.tif"
            md = {"axes": "CYX", "Channel": {"Name": ["DNA", "membrane", "GFP", "cell_mask"]},
                  "PhysicalSizeX": px["X"], "PhysicalSizeY": px["Y"],
                  "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"}
            tifffile.imwrite(target, image, ome=True, metadata=md, compression="deflate")
            side = dict(rec, status="ok", source=row["SourceReadPath"], gene=row["Gene"],
                        slab_planes=slab, projection="mean over in-cell planes",
                        source_channels=chans, voxel_size_um=px, shape_CYX=list(image.shape),
                        pixels_in_mask=int(inside.sum()), normalization=norm if normalize else None,
                        background_fill=fill)
            target.with_name(target.name + ".json").write_text(json.dumps(side, indent=2, default=int) + "\n")
            rec.update(status="ok", file=str(target.relative_to(out_root)))
            manifest.append(rec)


def dims_bad(axes):
    return any(a not in "TCZYX" for a in axes) or "Z" not in axes or "C" not in axes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="download_allen_structures.py output folder")
    p.add_argument("--out", type=Path, required=True, help="output folder (new)")
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--slab", nargs="*", default=[], metavar="STRUCTURE=basal|mid",
                   help="override per-structure slab rule (basal, mid, basal-contrast, basal-mean); defaults: " + ", ".join(f"{k}={v}" for k, v in DEFAULT_SLAB.items()))
    p.add_argument("--no-normalize", action="store_true", help="skip the per-FOV 1-99 percentile normalization")
    p.add_argument("--fill", choices=["median", "zero"], default="median", help="value outside the cell (default: per-channel median of non-cell voxels)")
    p.add_argument("--structures", nargs="+", choices=list(DEFAULT_SLAB), default=list(DEFAULT_SLAB))
    args = p.parse_args()
    slab_rule = dict(DEFAULT_SLAB)
    for item in args.slab:
        k, _, v = item.partition("=")
        if k not in slab_rule or v not in ("basal", "mid", "basal-contrast", "basal-mean"):
            p.error(f"bad --slab {item!r}")
        slab_rule[k] = v
    root, out = args.root.resolve(), args.out.resolve()
    plan = json.loads((root / "selection.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    manifest, failures = [], []
    fields = [f for f in plan["fields"] if f["structure"] in args.structures]
    for i, field in enumerate(fields, 1):
        print(f"[{i}/{len(fields)}] {field['structure']} FOV {field['metadata']['FOVId']} ({slab_rule[field['structure']]})", flush=True)
        try:
            process_fov(field, root, out, args.planes, slab_rule[field["structure"]], manifest,
                        not args.no_normalize, args.fill)
        except Exception as e:
            failures.append({"FOVId": field["metadata"]["FOVId"], "error": str(e)})
            print(f"    FAILED: {e}", file=sys.stderr, flush=True)
    keys = ["structure", "FOVId", "CellIndex", "status", "slab_mode", "z_min", "z_max", "bbox_y", "bbox_x",
            "focus_peak_z", "touches_xy_edge", "touches_z_edge", "file"]
    with (out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in keys} for r in manifest)
    ok = sum(r["status"] == "ok" for r in manifest)
    print(f"{ok} cell images written, {len(manifest) - ok} skipped, {len(failures)} FOV failures. {out / 'manifest.csv'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
