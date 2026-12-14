"""Project file: the single source of truth for one analysis project.

A project is a folder (the *output folder*) holding ``project.yaml`` plus all
artifacts later tabs produce.  Nothing here imports a UI toolkit, so the same
code backs the GUI, the CLI and SLURM jobs.
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import yaml

from .labels import LABEL_OPTIONS

SCHEMA_VERSION = 1
PROJECT_FILENAME = "project.yaml"

FILE_TYPES = ["czi", "nd2", "tif", "npy"]
CHANNEL_ROLES = ["marker", "cell mask", "other"]

# Patch sizes (px) the pipeline supports, and the neighbourhoods (µm) offered in the GUI.
PATCH_SIZES = [16, 24, 32, 48, 56, 64]
NEIGHBORHOODS_UM = [3.0, 4.0, 5.0, 6.0, 7.0]
DEFAULT_NEIGHBORHOOD_UM = 5.0


def patch_size_for(neighborhood_um: float, pixel_size_um: float) -> int:
    """Allowed patch size (px) closest to ``neighborhood_um / pixel_size_um``.

    Ties go to the smaller size.
    """
    target = neighborhood_um / pixel_size_um
    return min(PATCH_SIZES, key=lambda p: (abs(p - target), p))


def safe_set_name(name: str) -> str:
    """Folder-safe label set name ('' if nothing usable is left)."""
    return re.sub(r"[^\w\- ]", "", name or "").strip()


@dataclass
class Channel:
    index: int
    name: str = ""
    role: str = "other"


# Default colour of class slot 1..5 (the adhesion palette: blue, orange, green, red, purple)
DEFAULT_SLOT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


@dataclass
class LabelSet:
    """One labelling task: labels drawn while looking at ``channel`` as the main panel.

    Each set has its own label store (``labels/sets/<name>/labels.sqlite``); patches, pixel size and
    segmentation are shared by all sets of a project.
    """
    name: str
    channel: int
    classes: List[str] = field(default_factory=list)  # class names; index order = colour order
    mask_ratio: Optional[float] = None  # min. fraction of a patch on the cell; None = the project's PatchSettings value
    colors: List[str] = field(default_factory=list)  # colour of each class slot ('' / missing = default of that slot)

    def slot_colors(self, n: int = 5) -> List[str]:
        """Colour of each of the first ``n`` class slots: the user's choice, else the default of that slot."""
        return [(self.colors[i] if i < len(self.colors) and self.colors[i] else DEFAULT_SLOT_COLORS[i % len(DEFAULT_SLOT_COLORS)])
                for i in range(n)]

    def color_of(self, label: str, fallback: str = "#888") -> str:
        names = self.class_names()
        return self.slot_colors(len(names))[names.index(label)] if label in names else fallback

    def class_names(self) -> List[str]:
        return list(self.classes) or list(LABEL_OPTIONS)


def generic_classes(n: int = 5) -> List[str]:
    return [f"Class {i}" for i in range(1, n + 1)]


@dataclass
class TestSet:
    """A new dataset the trained models are applied to (same channels, pixel size and patch settings as the project).

    Its images are never labelled; features and predictions live under ``predictions/<label set>/test/<name>/``.
    """
    name: str
    input_dir: str
    file_type: str = "czi"
    recursive: bool = True
    n_files: int = 0
    dataset_id: str = ""  # entry of the datasets list it was picked from ('' = custom folder)


@dataclass
class PatchSettings:
    """How raw images are turned into labelable patches (mirrors the patchprep pipeline).

    Defaults follow the labelling configs (e.g. vinc_control_cio_rb_label.yaml).
    ``seg_channel=None`` means: the 'cell mask' channel if one is defined, else the marker.
    """
    patch_size: int = 32
    neighborhood_um: Optional[float] = DEFAULT_NEIGHBORHOOD_UM  # physical size the patch size was derived from
    mask_ratio: float = 0.1
    pad_size: int = 64
    seg_channel: Optional[int] = None
    seg_threshold: float = 0.08
    seg_close_size: int = 11
    seg_min_size_final: int = 30000
    random_pct: float = 1.0  # % of candidate patches per image flagged as 'please label these' (0 = off)
    random_seed: int = 0


@dataclass
class Project:
    name: str = ""
    input_dir: str = ""
    output_dir: str = ""
    file_type: str = "czi"
    recursive: bool = True  # include files in subfolders of input_dir
    channels: List[Channel] = field(default_factory=list)
    pixel_size_xy_um: Optional[float] = None
    pixel_size_source: str = ""  # "metadata" | "manual" | ""
    patch: PatchSettings = field(default_factory=PatchSettings)
    export_dir: str = ""  # where CSV exports are written ('' = the project folder)
    label_sets: List[LabelSet] = field(default_factory=list)
    active_label_set: str = ""
    test_sets: List[TestSet] = field(default_factory=list)  # new datasets to apply the models to (Predict tab)
    cache_subdir: str = ""  # runtime only (never saved): separate mask cache for a test-set view
    n_files: int = 0
    created: str = ""
    modified: str = ""
    schema_version: int = SCHEMA_VERSION

    # -- derived ----------------------------------------------------------
    @property
    def path(self) -> Path:
        return Path(self.output_dir) / PROJECT_FILENAME

    @property
    def export_path(self) -> Path:
        return Path(self.export_dir) if self.export_dir else Path(self.output_dir)

    def get_test_set(self, name: str) -> Optional[TestSet]:
        return next((t for t in self.test_sets if t.name == name), None)

    def test_view(self, test_set) -> "Project":
        """Copy of the project whose images are those of a test set (same channels / patch / segmentation settings).

        Models, features and the label store still resolve to this project's folder; only the image source
        changes, and cell masks are cached apart from the training images' (``cache/masks/<cache_subdir>``).
        """
        ts = test_set if isinstance(test_set, TestSet) else self.get_test_set(test_set)
        if ts is None:
            raise ValueError(f"No test dataset {test_set!r} in this project.")
        return replace(self, input_dir=ts.input_dir, file_type=ts.file_type, recursive=ts.recursive,
                       n_files=ts.n_files, cache_subdir=f"test_{safe_set_name(ts.name) or 'set'}")

    def marker_channel(self) -> Optional[int]:
        """Index of the first channel with role 'marker', else None."""
        for c in self.channels:
            if c.role == "marker":
                return c.index
        return None

    def ensure_label_sets(self) -> None:
        """Make sure at least one label set exists (on the marker channel) and one is active."""
        n = len(self.channels)
        self.label_sets = [ls for ls in self.label_sets if 0 <= ls.channel < n]
        if not self.label_sets and self.marker_channel() is not None:
            ch = self.channels[self.marker_channel()]
            self.label_sets.append(LabelSet(safe_set_name(ch.name) or f"ch{ch.index}", ch.index, generic_classes()))
        for ls in self.label_sets:
            ls.classes = ls.class_names()  # sets made before class names existed use the adhesion names
        if self.label_sets and self.active_label_set not in {ls.name for ls in self.label_sets}:
            self.active_label_set = self.label_sets[0].name

    def activate_marker_set(self) -> None:
        """Make the label set on the marker channel active, creating it if needed."""
        m = self.marker_channel()
        if m is None:
            return
        for ls in self.label_sets:
            if ls.channel == m:
                self.active_label_set = ls.name
                return
        base = safe_set_name(self.channels[m].name) or f"ch{m}"
        name, k = base, 2
        while self.get_label_set(name):
            name, k = f"{base}_{k}", k + 1
        self.label_sets.append(LabelSet(name, m, generic_classes()))
        self.active_label_set = name

    def get_label_set(self, name: str = "") -> Optional[LabelSet]:
        for ls in self.label_sets:
            if ls.name == (name or self.active_label_set):
                return ls
        return None

    def patch_for(self, label_set) -> PatchSettings:
        """Patch settings of a label set (a ``LabelSet`` or its name): the project's, with the set's own mask ratio."""
        ls = label_set if isinstance(label_set, LabelSet) else self.get_label_set(label_set or "")
        if ls is not None and ls.mask_ratio is not None:
            return replace(self.patch, mask_ratio=float(ls.mask_ratio))
        return self.patch

    def seg_channel_index(self) -> Optional[int]:
        """Channel used for cell segmentation: explicit setting, else cell-mask role, else marker."""
        if self.patch.seg_channel is not None:
            return self.patch.seg_channel
        for c in self.channels:
            if c.role == "cell mask":
                return c.index
        return self.marker_channel()

    def validate(self) -> List[str]:
        """Return a list of human-readable problems (empty if the project is usable)."""
        problems = []
        if not self.output_dir:
            problems.append("Output (project) folder is not set.")
        if not self.input_dir:
            problems.append("Input data folder is not set.")
        elif not Path(self.input_dir).is_dir():
            problems.append(f"Input folder does not exist: {self.input_dir}")
        if not self.channels:
            problems.append("No channels defined (scan the input folder first).")
        else:
            names = [c.name.strip() for c in self.channels]
            if any(not n for n in names):
                problems.append("Every channel needs a name.")
            elif len(set(names)) != len(names):
                problems.append("Channel names must be unique.")
            if sum(c.role == "marker" for c in self.channels) != 1:
                problems.append("Exactly one channel must have role 'marker'.")
            if sum(c.role == "cell mask" for c in self.channels) > 1:
                problems.append("At most one channel can have role 'cell mask'.")
        if not self.pixel_size_xy_um or self.pixel_size_xy_um <= 0:
            problems.append("Pixel size must be a positive number.")
        if self.patch.patch_size not in PATCH_SIZES:
            problems.append(f"Patch size must be one of {PATCH_SIZES}.")
        return problems

    # -- persistence ------------------------------------------------------
    def save(self) -> Path:
        if not self.output_dir:
            raise ValueError("output_dir is not set")
        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        now = datetime.now().isoformat(timespec="seconds")
        self.created = self.created or now
        self.modified = now
        data = asdict(self)
        data.pop("output_dir")  # the folder holding the file *is* the output dir
        data.pop("cache_subdir")
        # atomic write: temp file in same dir, then rename
        fd, tmp = tempfile.mkstemp(dir=out, prefix=".project_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                yaml.safe_dump(data, fh, sort_keys=False)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return self.path

    @classmethod
    def load(cls, output_dir: str | os.PathLike) -> "Project":
        path = Path(output_dir) / PROJECT_FILENAME
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        version = data.get("schema_version", 0)
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"{path} was written by a newer version (schema {version} > {SCHEMA_VERSION})."
            )
        data["channels"] = [Channel(**c) for c in data.get("channels", [])]
        patch = data.get("patch") or {}
        data["patch"] = PatchSettings(**{k: v for k, v in patch.items()
                                         if k in PatchSettings.__dataclass_fields__})
        data["label_sets"] = [LabelSet(**x) for x in data.get("label_sets") or []]
        data["test_sets"] = [TestSet(**{k: v for k, v in x.items() if k in TestSet.__dataclass_fields__})
                             for x in data.get("test_sets") or []]
        data["output_dir"] = str(Path(output_dir))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    @staticmethod
    def exists(output_dir: str | os.PathLike) -> bool:
        return (Path(output_dir) / PROJECT_FILENAME).is_file()
