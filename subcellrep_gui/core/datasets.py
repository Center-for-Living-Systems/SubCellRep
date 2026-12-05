"""Registry of known datasets, so users can pick one instead of typing folder paths.

Two sources, merged (user entries win on a duplicate ``dataset_id``):

* the bundled list ``subcellrep_gui/data/datasets.csv`` (or the file named by the
  ``SUBCELLREP_DATASETS`` environment variable / ``--datasets``), edited by the maintainers;
* a per-user list ``~/.subcellrep/user_datasets.csv`` written by "Add to list" in the GUI.

Both use the same columns (see ``COLUMNS``); only ``dataset_id`` and ``raw_data_folder`` are required.
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import List, Optional

BUNDLED_CSV = Path(__file__).resolve().parent.parent / "data" / "datasets.csv"
USER_CSV = Path.home() / ".subcellrep" / "user_datasets.csv"

COLUMNS = ["dataset_id", "index", "raw_data_folder", "output_root_folder", "dataset_name", "description",
           "created", "organization", "group", "cell_line", "microscopy", "magnification", "pixel_size",
           "image_width_pixel", "image_width_um", "image_height_pixel", "image_height_um"] + \
          [f"channel_{i}" for i in range(1, 7)]


@dataclass
class Dataset:
    dataset_id: str
    raw_data_folder: str
    output_root_folder: str = ""
    dataset_name: str = ""
    description: str = ""
    group: str = ""
    cell_line: str = ""
    pixel_size_um: Optional[float] = None
    channels: List[str] = field(default_factory=list)
    user_added: bool = False
    extra: dict = field(default_factory=dict)  # remaining CSV columns, kept for round-tripping

    @property
    def label(self) -> str:
        return f"{self.dataset_id} ({self.group})" if self.group else self.dataset_id

    @property
    def available(self) -> bool:
        return Path(self.raw_data_folder).is_dir()


def clean_path(p: str) -> str:
    """Strip whitespace and the stray quotes the spreadsheet puts around path components."""
    return (p or "").strip().replace("'", "").replace('"', "")


def _pixel_size(row: dict) -> Optional[float]:
    """µm/px from the ``pixel_size`` text ('0.1315x0.1315x1 µm'), else width_um / width_px."""
    m = re.match(r"\s*([0-9]*\.?[0-9]+)", row.get("pixel_size") or "")
    if m and float(m.group(1)) > 0:
        return float(m.group(1))
    try:
        return float(row["image_width_um"]) / float(row["image_width_pixel"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _read(path: Path, user_added: bool) -> List[Dataset]:
    if not path.is_file():
        return []
    out = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            row = {k: (v or "").strip() for k, v in row.items() if k}
            if not row.get("dataset_id") or not row.get("raw_data_folder"):
                continue
            out.append(Dataset(
                dataset_id=row["dataset_id"],
                raw_data_folder=clean_path(row["raw_data_folder"]),
                output_root_folder=clean_path(row.get("output_root_folder", "")),
                dataset_name=row.get("dataset_name", ""),
                description=row.get("description", ""),
                group=row.get("group", ""),
                cell_line=row.get("cell_line", ""),
                pixel_size_um=_pixel_size(row),
                channels=[row[f"channel_{i}"] for i in range(1, 7) if row.get(f"channel_{i}")],
                user_added=user_added,
                extra={k: v for k, v in row.items() if k not in COLUMNS},
            ))
    return out


def load_datasets(csv_path: str | os.PathLike | None = None) -> List[Dataset]:
    """Bundled (or ``csv_path`` / $SUBCELLREP_DATASETS) list plus the user's list."""
    main = Path(csv_path or os.environ.get("SUBCELLREP_DATASETS") or BUNDLED_CSV)
    merged = {d.dataset_id: d for d in _read(main, False)}
    merged.update({d.dataset_id: d for d in _read(USER_CSV, True)})
    return list(merged.values())


def add_user_dataset(dataset_id: str, raw_data_folder: str, output_root_folder: str = "",
                     description: str = "", pixel_size_um: Optional[float] = None,
                     channels: Optional[List[str]] = None) -> Dataset:
    """Append (or replace, by id) an entry in the user's list and return it."""
    dataset_id = dataset_id.strip()
    if not dataset_id or not raw_data_folder.strip():
        raise ValueError("A dataset needs a name and an input folder.")
    existing = [d for d in _read(USER_CSV, True) if d.dataset_id != dataset_id]
    new = Dataset(dataset_id, clean_path(raw_data_folder), clean_path(output_root_folder),
                  dataset_id, description, pixel_size_um=pixel_size_um,
                  channels=list(channels or []), user_added=True)
    USER_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(USER_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for d in existing + [new]:
            row = {"dataset_id": d.dataset_id, "raw_data_folder": d.raw_data_folder,
                   "output_root_folder": d.output_root_folder, "dataset_name": d.dataset_name,
                   "description": d.description, "created": date.today().strftime("%m/%d/%Y"),
                   "group": d.group, "cell_line": d.cell_line,
                   "pixel_size": f"{d.pixel_size_um:g}" if d.pixel_size_um else ""}
            row.update({f"channel_{i}": c for i, c in enumerate(d.channels[:6], 1)})
            w.writerow(row)
    return new
