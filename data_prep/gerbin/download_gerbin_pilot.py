#!/usr/bin/env python3
"""Download a pilot of Gerbin 2D segmented FISH fields (images + cell masks).

Python >=3.11 (hashlib.file_digest), standard library only, public HTTPS, no
AWS credentials. Uses the pinned public Quilt package manifest, verifies
SHA-256 of every file, and skips files that are already complete.

Example:
    python download_gerbin_pilot.py --n-fov 5
"""
import argparse
import hashlib
import json
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

VERSION = "82a1b930d227daafb339e546d8aa578b07fe81fc38518d74a1d3827952091222"
BASE = "https://allencell.s3.amazonaws.com"
DEFAULT_ROOT = Path("/home/lding/lding/data/gerbin_pilot")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(url, target):
    part = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return part


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--subset", default="2d_segmented_fields_fish_1")
    ap.add_argument("--n-fov", type=int, default=5,
                    help="first N TIFFs in sorted manifest order (pilot only)")
    args = ap.parse_args()

    root, subset = args.root, args.subset
    root.mkdir(parents=True, exist_ok=True)

    manifest_path = root / f"package_{VERSION}.jsonl"
    if not manifest_path.exists():
        print("Downloading package manifest (~35 MB)")
        fetch(f"{BASE}/.quilt/packages/{VERSION}", manifest_path).replace(manifest_path)

    with manifest_path.open() as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    entries = [e for e in entries if "logical_key" in e]

    support_keys = {
        "README.md",
        f"{subset}/README.md",
        f"{subset}/metadata.csv",
        f"{subset}/supporting_files/channel_defs.json",
    }
    images = sorted(
        (e for e in entries
         if e["logical_key"].startswith(f"{subset}/2D_fov_tiff_path/")
         and e["logical_key"].lower().endswith((".tif", ".tiff"))),
        key=lambda e: e["logical_key"],
    )[:args.n_fov]
    selected = [e for e in entries if e["logical_key"] in support_keys] + images

    for entry in selected:
        key = entry["logical_key"]
        rel = Path(key)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unsafe package path: {key}")
        target = root / rel
        expected = entry["hash"]
        if expected["type"].upper() != "SHA256":
            raise ValueError("Unexpected checksum type")
        if (target.exists() and target.stat().st_size == entry["size"]
                and digest(target) == expected["value"]):
            print("Verified, skipping:", key)
            continue

        source = urllib.parse.urlsplit(entry["physical_keys"][0])
        if source.scheme != "s3" or source.netloc != "allencell":
            raise ValueError("Unexpected source location")
        url = BASE + urllib.parse.quote(source.path, safe="/%")
        if source.query:
            url += "?" + source.query
        target.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading:", key)
        part = fetch(url, target)
        if part.stat().st_size != entry["size"] or digest(part) != expected["value"]:
            raise ValueError(f"Download verification failed: {key}")
        part.replace(target)

    (root / "download_selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    print("Finished:", root.resolve())


if __name__ == "__main__":
    main()
