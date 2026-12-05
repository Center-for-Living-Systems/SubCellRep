#!/usr/bin/env python3
"""Download reproducible Allen Cell FOV samples and extract unscaled GFP Z stacks.

Python >=3.10. Preview uses only the standard library; downloading/extraction
requires numpy, tifffile and imagecodecs. See README.md for examples.
"""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE = "https://allencell.s3.amazonaws.com/aics/pipeline_integrated_cell/"
GENES = {"mito": "TOMM20", "er": "SEC61B", "actin": "ACTB",
         "microtubule": "TUBA1B", "paxillin": "PXN"}
VERSION = 1


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def url_for(relative):
    p = PurePosixPath(relative)
    if p.is_absolute() or ".." in p.parts or ":" in relative or not relative:
        raise ValueError(f"Unexpected dataset path: {relative!r}")
    return BASE + urllib.parse.quote(relative, safe="/")


def head(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=90) as r:
                return {"url": url, "bytes": int(r.headers["Content-Length"]),
                        "etag": r.headers.get("ETag", "")}
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def receipt_path(path):
    return path.with_name(path.name + ".receipt.json")


def valid_file(path, identity, verify=False):
    receipt = receipt_path(path)
    if not path.is_file() or not receipt.is_file():
        return False
    try:
        data = json.loads(receipt.read_text())
        return (data["identity"] == identity and data["bytes"] == path.stat().st_size
                and (not verify or data["sha256"] == sha256(path)))
    except (ValueError, KeyError, OSError):
        return False


def save_receipt(path, identity, extra=None):
    atomic_json(receipt_path(path), {"identity": identity, "bytes": path.stat().st_size,
                                    "sha256": sha256(path), "details": extra})


def download(remote, path, verify=False):
    """Resume .part files; condition requests on the selected S3 ETag."""
    identity = {"url": remote["url"], "etag": remote["etag"]}
    if valid_file(path, identity, verify):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"Unverified existing file: {path}. Move it aside before retrying.")
    part = path.with_name(path.name + ".part")
    tagfile = part.with_name(part.name + ".json")
    if part.exists():
        if not tagfile.exists() or json.loads(tagfile.read_text()) != remote:
            raise RuntimeError(f"Partial file has different source metadata: {part}")
    else:
        atomic_json(tagfile, remote)
    for attempt in range(5):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset > remote["bytes"]:
                raise RuntimeError(f"Oversized partial file: {part}")
            if offset < remote["bytes"]:
                headers = {"Accept-Encoding": "identity"}
                if remote["etag"]:
                    headers["If-Match"] = remote["etag"]
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                request = urllib.request.Request(remote["url"], headers=headers)
                with urllib.request.urlopen(request, timeout=120) as r:
                    if r.status == 206:
                        cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                        if not cr or int(cr[1]) != offset or int(cr[3]) != remote["bytes"]:
                            raise RuntimeError("Invalid HTTP Content-Range")
                    elif r.status == 200:
                        offset = 0  # Server ignored Range: restart instead of appending.
                    else:
                        raise RuntimeError(f"Unexpected HTTP status {r.status}")
                    last_report = time.monotonic()
                    with part.open("ab" if offset else "wb") as f:
                        for block in iter(lambda: r.read(4 * 1024**2), b""):
                            f.write(block)
                            offset += len(block)
                            if time.monotonic() - last_report > 10:
                                print(f"    {offset / remote['bytes']:.0%} ({offset / 1e6:.0f} MB)", flush=True)
                                last_report = time.monotonic()
            if part.stat().st_size != remote["bytes"]:
                raise OSError("Incomplete download; will resume")
            # For ordinary (non-multipart) S3 ETags, also verify the remote MD5.
            etag = remote["etag"].strip('"')
            if re.fullmatch(r"[a-fA-F0-9]{32}", etag):
                md5 = hashlib.md5()
                with part.open("rb") as f:
                    for block in iter(lambda: f.read(8 * 1024**2), b""):
                        md5.update(block)
                if md5.hexdigest().lower() != etag.lower():
                    part.unlink()
                    raise OSError("S3 MD5 mismatch; restarting")
            # Write receipt first: a crash before rename leaves a resumable .part.
            atomic_json(receipt_path(path), {"identity": identity, "bytes": part.stat().st_size,
                                            "sha256": sha256(part), "details": None})
            os.replace(part, path)
            tagfile.unlink(missing_ok=True)
            return
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 412):
                raise
            if attempt == 4:
                raise
            print(f"    Retry after HTTP {e.code}", flush=True)
            time.sleep(2 ** attempt)
        except OSError as e:
            if attempt == 4:
                raise
            print(f"    Retry: {e}", flush=True)
            time.sleep(2 ** attempt)


def select_fields(metadata, structures, n, seed):
    """Deduplicate per-cell CSV, then round-robin shuffled plates and wells."""
    fields = {g: {} for g in GENES.values()}
    with metadata.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gene = row["Gene"]
            if gene not in fields or float(row["Objective"]) != 100:
                continue
            fid = row["FOVId"]
            if fid not in fields[gene]:
                fields[gene][fid] = {"metadata": row, "cells": []}
            field = fields[gene][fid]
            for key in ("SourceReadPath", "ChannelNumberStruct", "PlateId", "WellId"):
                if field["metadata"][key] != row[key]:
                    raise ValueError(f"Inconsistent {key} in FOV {fid}")
            field["cells"].append({"CellId": row["CellId"], "CellIndex": row["CellIndex"]})
    selected = []
    for structure in structures:
        gene = GENES[structure]
        pool = list(fields[gene].values())
        if len(pool) < n:
            raise ValueError(f"Only {len(pool)} 100x FOVs for {gene}; requested {n}")
        rng = random.Random(f"{seed}:{gene}")
        plates = collections.defaultdict(lambda: collections.defaultdict(list))
        for field in sorted(pool, key=lambda v: v["metadata"]["FOVId"]):
            r = field["metadata"]
            plates[r["PlateId"]][r["WellId"]].append(field)
        queues = {}
        for plate in sorted(plates):
            wells = list(sorted(plates[plate]))
            rng.shuffle(wells)
            for well in wells:
                rng.shuffle(plates[plate][well])
            queue = []
            while any(plates[plate].values()):
                for well in wells:
                    if plates[plate][well]:
                        queue.append(plates[plate][well].pop())
            queues[plate] = collections.deque(queue)
        order = sorted(queues)
        rng.shuffle(order)
        chosen = []
        while len(chosen) < n:
            for plate in order:
                if queues[plate] and len(chosen) < n:
                    field = queues[plate].popleft()
                    field["structure"] = structure
                    chosen.append(field)
        selected.extend(chosen)
    return selected


def extract_gfp(raw, target, row, identity):
    import numpy as np
    import tifffile
    with tifffile.TiffFile(raw) as tf:
        s = tf.series[0]
        axes, shape = s.axes, s.shape
        if not axes.endswith("YX") or any(a not in "TCZYX" for a in axes):
            raise ValueError(f"Unsupported axes {axes}; no automatic axis guessing")
        dims = dict(zip(axes, shape))
        if dims.get("T", 1) != 1 or "Z" not in dims or "C" not in dims:
            raise ValueError(f"Expected one timepoint, C and Z axes; got {axes} {shape}")
        c = int(row["ChannelNumberStruct"])
        if not 0 <= c < dims["C"]:
            raise ValueError("Structure channel index out of range")
        if len(s.pages) != math.prod(shape[:-2]):
            raise ValueError("Unsupported TIFF page layout")
        if not tf.ome_metadata:
            raise ValueError("Missing OME metadata")
        root = ET.fromstring(tf.ome_metadata)
        pixels = root.find("{*}Image/{*}Pixels")
        channels = pixels.findall("{*}Channel")
        names = [ch.get("Name", "") for ch in channels]
        label = names[c] + " " + channels[c].get("Fluor", "")
        if "gfp" not in label.lower():
            raise ValueError(f"Metadata channel {c} is not explicitly GFP: {label!r}")
        planes = []
        for z in range(dims["Z"]):
            index = tuple({"Z": z, "C": c, "T": 0}[a] for a in axes[:-2])
            page = int(np.ravel_multi_index(index, shape[:-2]))
            planes.append(s.pages[page].asarray())
        stack = np.stack(planes)
        md = {"axes": "ZYX", "Channel": {"Name": [row["Gene"] + "-GFP"]},
              "Description": f"Unscaled structure channel {c} (zero based) from {identity['url']}. No projection, filtering or resampling."}
        for axis in "XYZ":
            value = float(pixels.get(f"PhysicalSize{axis}", row[f"PixelScale{axis}"]))
            unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
            md[f"PhysicalSize{axis}"] = value
            md[f"PhysicalSize{axis}Unit"] = unit
        original_xml = tf.ome_metadata
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".part")
    tifffile.imwrite(temp, stack, ome=True, metadata=md, compression="deflate")
    reread = tifffile.imread(temp)
    if reread.dtype != stack.dtype or not np.array_equal(reread, stack):
        raise RuntimeError("Extracted GFP failed pixel equality check")
    del reread
    os.replace(temp, target)
    target.with_name(target.name + ".source_OME.xml").write_text(original_xml, encoding="utf-8")
    details = {"source_axes": axes, "source_shape": list(shape), "shape_ZYX": list(stack.shape),
               "dtype": str(stack.dtype), "source_channel_names": names,
               "channel_zero_based": c,
               "voxel_size": {k: v for k, v in md.items() if k.startswith("PhysicalSize")}}
    save_receipt(target, identity, details)
    return details


def write_selection_csv(path, fields):
    keys = ["structure", "FOVId", "Gene", "CellLine", "PlateId", "WellId", "WellName",
            "ColonyPosition", "Workflow", "Objective", "ChannelNumberStruct",
            "PixelScaleX", "PixelScaleY", "PixelScaleZ", "SourceReadPath",
            "MembraneSegmentationReadPath", "NucleusSegmentationReadPath", "StructureSegmentationReadPath"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for field in fields:
            writer.writerow({k: field["structure"] if k == "structure" else field["metadata"].get(k, "") for k in keys})
    with path.with_name("selected_cells.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["structure", "FOVId", "CellId", "CellIndex"])
        writer.writeheader()
        for field in fields:
            for cell in field["cells"]:
                writer.writerow({"structure": field["structure"], "FOVId": field["metadata"]["FOVId"], **cell})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("allen_structures"))
    p.add_argument("--per-structure", type=int, default=20)
    p.add_argument("--structures", nargs="+", choices=GENES, default=list(GENES))
    p.add_argument("--seed", type=int, default=42)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Preview only (default); fetches metadata and checks file sizes")
    mode.add_argument("--download", action="store_true", help="Download and extract the saved selection")
    p.add_argument("--cell-masks", action="store_true", help="Also download whole-cell label images")
    p.add_argument("--discard-originals", action="store_true", help="Delete script-managed raw FOVs after verified GFP extraction")
    p.add_argument("--verify-checksums", action="store_true", help="Rehash completed files before skipping them")
    args = p.parse_args()
    if args.per_structure < 1 or len(set(args.structures)) != len(args.structures):
        p.error("Use a positive sample count and unique structure names")
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = {"version": VERSION, "dataset": BASE, "structures": args.structures,
              "per_structure": args.per_structure, "seed": args.seed}
    plan_path = out / "selection.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan["config"] != config:
            p.error("This output folder contains a different selection. Use a new --output folder (do not overwrite your plan).")
        print("Reusing saved selection.", flush=True)
    else:
        print("Fetching metadata (about 45 MB); selecting distinct 100x fields...", flush=True)
        metadata = out / "metadata.csv"
        download(head(BASE + "metadata.csv"), metadata, args.verify_checksums)
        fields = select_fields(metadata, args.structures, args.per_structure, args.seed)
        plan = {"config": config, "metadata_sha256": sha256(metadata), "fields": fields}
        atomic_json(plan_path, plan)
    fields = plan["fields"]
    write_selection_csv(out / "selected_fovs.csv", fields)
    jobs = [(field, "raw", url_for(field["metadata"]["SourceReadPath"])) for field in fields]
    if args.cell_masks:
        jobs += [(field, "cell_mask", url_for(field["metadata"]["MembraneSegmentationReadPath"])) for field in fields]
    print(f"Checking {len(jobs)} public file URLs...", flush=True)
    remotes = [None] * len(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        pending = {pool.submit(head, job[2]): i for i, job in enumerate(jobs)}
        for checked, future in enumerate(concurrent.futures.as_completed(pending), 1):
            remotes[pending[future]] = future.result()
            if checked % 20 == 0 or checked == len(jobs):
                print(f"    Checked {checked}/{len(jobs)} URLs", flush=True)
    for (field, kind, _), remote in zip(jobs, remotes):
        field[kind] = remote
    atomic_json(plan_path, plan)
    for structure in args.structures:
        group = [f for f in fields if f["structure"] == structure]
        gb = sum(f["raw"]["bytes"] for f in group) / 1e9
        plates = len({f["metadata"]["PlateId"] for f in group})
        print(f"  {structure:12s} {GENES[structure]:8s} {len(group):3d} FOVs, {plates:2d} plates, {gb:.2f} GB raw")
    total = sum(r["bytes"] for r in remotes)
    print(f"Selected remote data: {total / 1e9:.2f} GB (before skipping completed files).")
    print(f"Selection and source URLs: {out / 'selected_fovs.csv'}")
    if not args.download:
        print("Preview finished. Repeat with --download to fetch stacks; --cell-masks adds cell labels.")
        return 0
    try:
        import numpy  # noqa: F401
        import tifffile  # noqa: F401
        import imagecodecs  # noqa: F401
    except ImportError:
        p.error("Install dependencies: python -m pip install numpy tifffile imagecodecs")
    failures = []
    for i, field in enumerate(fields, 1):
        row = field["metadata"]
        fid = row["FOVId"]
        directory = out / field["structure"]
        raw = directory / "originals" / PurePosixPath(row["SourceReadPath"]).name
        gfp = directory / "gfp" / f"FOV{fid}_{row['Gene']}_GFP.ome.tif"
        identity = {"url": field["raw"]["url"], "etag": field["raw"]["etag"],
                    "channel": int(row["ChannelNumberStruct"]), "extractor_version": VERSION}
        print(f"[{i}/{len(fields)}] {field['structure']} FOV {fid}", flush=True)
        try:
            complete = valid_file(gfp, identity, args.verify_checksums)
            if not complete or not args.discard_originals:
                download(field["raw"], raw, args.verify_checksums)
            if not complete:
                details = extract_gfp(raw, gfp, row, identity)
                print(f"    GFP {details['shape_ZYX']} {details['dtype']}; pixels verified", flush=True)
            else:
                print("    Verified receipt; keeping completed GFP stack", flush=True)
            if args.cell_masks:
                mask = directory / "cell_masks" / PurePosixPath(row["MembraneSegmentationReadPath"]).name
                download(field["cell_mask"], mask, args.verify_checksums)
                # Do not resample labels or assume an undocumented alignment.
                with tifffile.TiffFile(mask) as tf:
                    mask_shape = tuple(s for s in tf.series[0].shape if s != 1)
                details = json.loads(receipt_path(gfp).read_text())["details"]
                if mask_shape != tuple(s for s in details["shape_ZYX"] if s != 1):
                    raise ValueError(f"Cell mask shape {mask_shape} differs from GFP {details['shape_ZYX']}; inspect alignment")
            if args.discard_originals and raw.exists():
                raw_identity = {"url": field["raw"]["url"], "etag": field["raw"]["etag"]}
                if valid_file(raw, raw_identity, args.verify_checksums):
                    raw.unlink()
                    receipt_path(raw).unlink(missing_ok=True)
        except Exception as e:
            failures.append({"structure": field["structure"], "FOVId": fid, "error": str(e)})
            print(f"    FAILED: {e}", file=sys.stderr, flush=True)
    atomic_json(out / "run_report.json", {"requested": len(fields), "completed": len(fields) - len(failures), "failures": failures})
    print(f"Completed {len(fields) - len(failures)}/{len(fields)} fields. Output: {out}")
    if failures:
        print("See run_report.json. Rerun the same command to resume; no replacement samples are silently selected.")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun the same command to resume.", file=sys.stderr)
        sys.exit(130)
