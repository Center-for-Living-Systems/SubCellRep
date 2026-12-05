#!/usr/bin/env python3
"""Export every channel of every image as an 8-bit PNG, with dataset-wise normalization.

For each GROUP (one acquisition with a fixed channel meaning) and each channel, pixels
are pooled from ALL images of the group on a regular grid (<= --max-px per image), the
--low/--high percentiles are taken once, and that single range maps to 0-255 for every
image of the group. Control and treated images of a group are therefore comparable.

Allen single cells: percentiles use in-cell pixels only (the median background fill would
otherwise skew them); the cell_mask channel is written as 0/255 without normalization.

Output: <out>/<group>/<relative path stem>_C<k>.png (k is 1-based), plus
<out>/normalization.csv (group, channel, low/high values, pixels sampled) and
<out>/manifest.csv. Run with the subcellae-cuda env python (needs czifile, tifffile, PIL).
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

import czifile
import numpy as np
import tifffile
from PIL import Image

FA = Path("/home/lding/lding/fa_data_analysis/fa_data/other_paxillin")
ER = Path("/home/lding/lding/data/Ernest")
AL = Path("/home/lding/lding/data")


def czi_files(d, pattern="**/*.czi"):
    return sorted(Path(d).glob(pattern))


def build_groups():
    g = {}
    g["DS1_vinc_20250311"] = ("czi", czi_files(next(FA.glob("20250311_*"))))
    g["DS2_pfak_20250720"] = ("czi", czi_files(next(FA.glob("20250720_*"))))
    g["DS3_ppax_20250721"] = ("czi", czi_files(next(FA.glob("20250721_*"))))
    g["DS4_nih3t3_20260227"] = ("czi", czi_files(next(FA.glob("20260227_*"))))
    for day in ("2026-06-15", "2026-06-17"):
        for sub in ("U2OS_pax_pFAK", "U2OS_pax_ppax118"):
            g[f"airyscan_{day}_{sub}"] = ("czi", czi_files(ER / "airyscan" / day / sub))
    a = ER / "airyscan" / "2026-06-25"
    g["airyscan_2026-06-25_glut"] = ("czi", [f for f in czi_files(a, "*.czi") if "_PFA_" not in f.name])
    g["airyscan_2026-06-25_PFA"] = ("czi", [f for f in czi_files(a, "*.czi") if "_PFA_" in f.name])
    mt = ER / "microtubule" / "mt_tiff"
    for fam in ("U2OS_DMSO_AcTub_bTub", "U2OS_DMSO_bTub_AcTub"):
        g[f"ernest_mt_{fam}"] = ("tif", sorted(p for p in mt.glob("*/*.tif") if p.parent.name.startswith(fam)))
    for s in ("mito", "er"):
        g[f"allen_{s}"] = ("allen", sorted((AL / "allen_mito_er_singlecell" / s).glob("*.ome.tif")))
    for s in ("actin", "microtubule", "paxillin"):
        g[f"allen_{s}"] = ("allen", sorted((AL / "allen_singlecell_current" / s).glob("*.ome.tif")))
    return g


def load(kind, path):
    """-> (C, Y, X) array and optional boolean in-cell mask (Allen only)."""
    if kind == "czi":
        a = czifile.imread(str(path)).squeeze()
    else:
        a = tifffile.imread(str(path)).squeeze()
    if a.ndim != 3:
        raise ValueError(f"unexpected shape {a.shape}")
    if kind == "allen":
        return a, a[3] > 0
    return a, None


def sample(a, inside, max_px):
    """Regular grid sample of channel a (Y, X), restricted to `inside` if given."""
    stride = max(1, int(np.ceil(np.sqrt(a.shape[0] * a.shape[1] / max_px))))
    s = a[::stride, ::stride]
    if inside is not None:
        s = s[inside[::stride, ::stride]]
    return s.ravel()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--low", type=float, default=1.0)
    p.add_argument("--high", type=float, default=99.0)
    p.add_argument("--max-px", type=int, default=200_000, help="max grid-sampled pixels per image and channel")
    p.add_argument("--limit", type=int, default=0, help="only the first N images per group (testing)")
    p.add_argument("--groups", nargs="*", help="subset of group names")
    args = p.parse_args()
    groups = build_groups()
    if args.groups:
        groups = {k: v for k, v in groups.items() if k in args.groups}
    args.out.mkdir(parents=True, exist_ok=True)
    norm_rows, manifest, failures = [], [], []
    for name, (kind, files) in groups.items():
        files = files[: args.limit] if args.limit else files
        print(f"== {name}: {len(files)} images", flush=True)
        samples, ok = {}, []
        for f in files:  # pass 1: pooled grid samples
            try:
                a, inside = load(kind, f)
                for c in range(a.shape[0] - (1 if kind == "allen" else 0)):
                    samples.setdefault(c, []).append(sample(a[c], inside, args.max_px).astype(np.float32))
                ok.append(f)
            except Exception as e:
                failures.append((name, str(f), str(e)))
                print(f"   FAILED {f.name}: {e}", file=sys.stderr, flush=True)
        rng = {}
        for c, parts in samples.items():
            pooled = np.concatenate(parts)
            lo, hi = (float(x) for x in np.percentile(pooled, [args.low, args.high]))
            if hi <= lo:
                hi = lo + 1.0
            rng[c] = (lo, hi)
            norm_rows.append({"group": name, "channel": f"C{c + 1}", "low": lo, "high": hi, "pixels_sampled": pooled.size,
                              "low_pct": args.low, "high_pct": args.high})
        for f in ok:  # pass 2: write PNGs
            a, _ = load(kind, f)
            rel = f.name[:-8] if kind == "allen" else f.stem
            sub = f.parent.name if kind in ("czi", "tif") else ""
            outdir = args.out / name / sub if sub else args.out / name
            outdir.mkdir(parents=True, exist_ok=True)
            for c in range(a.shape[0]):
                if kind == "allen" and c == 3:
                    img = ((a[c] > 0) * 255).astype(np.uint8)
                else:
                    lo, hi = rng[c]
                    img = np.rint(np.clip((a[c].astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
                target = outdir / f"{rel}_C{c + 1}.png"
                Image.fromarray(img).save(target)
                manifest.append({"group": name, "source": str(f), "channel": f"C{c + 1}", "png": str(target.relative_to(args.out))})
        print(f"   wrote {len(ok) * (a.shape[0] if ok else 0)} PNGs", flush=True)
    with (args.out / "normalization.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "channel", "low", "high", "pixels_sampled", "low_pct", "high_pct"])
        w.writeheader()
        w.writerows(norm_rows)
    with (args.out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "source", "channel", "png"])
        w.writeheader()
        w.writerows(manifest)
    print(f"{len(manifest)} PNGs, {len(failures)} failed images. Output: {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
