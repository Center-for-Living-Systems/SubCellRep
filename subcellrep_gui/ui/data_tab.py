"""Tab 1: project folder, input data, channel mapping, pixel size."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import panel as pn
import param
from bokeh.models import ColumnDataSource, LinearColorMapper, Range1d
from bokeh.plotting import figure

from ..core.datasets import Dataset, add_user_dataset, load_datasets
from ..core.labels import any_labels
from ..core.project import (DEFAULT_NEIGHBORHOOD_UM, FILE_TYPES, NEIGHBORHOODS_UM, PATCH_SIZES, Channel, Project,
                            patch_size_for)
from ..core.patches import display_scale, load_image
from ..core.scan import ScanResult, guess_file_type, list_files, load_preview, scan_folder
from .channel_editor import ChannelEditor
from .folder_picker import FolderPicker

_NEW = "(new project)"
_CUSTOM = "(custom folder)"
PREVIEW_PX = 420   # grid preview figure size
CROP_PX = 420      # window (image pixels) shown in it

_PIXEL_NOTES = {
    "metadata": "Read from image metadata.",
    "manual": "Entered manually.",
    "": "Not set. Enter it, or scan a folder whose files carry metadata.",
}


class AppState(param.Parameterized):
    """Per-browser-session state shared by all tabs."""
    project = param.ClassSelector(class_=Project, default=None, allow_None=True)


class DataTab:
    def __init__(self, state: AppState, initial_output_dir: str = "",
                 default_input_dir: str = "", default_output_dir: str = ""):
        """``initial_output_dir`` is a project folder opened at startup; the ``default_*``
        folders only prefill the text boxes (and where Browse starts).  The output box is
        the *parent* of all projects: a project named N lives in ``<output>/N``."""
        self.state = state
        self._scan: ScanResult | None = None
        self._pixel_source = ""        # "metadata" | "manual" | ""
        self._setting_pixel = False    # True while code (not the user) edits the field

        start = Path(initial_output_dir) if initial_output_dir else None
        self.output = FolderPicker(
            "Projects folder (each project is a subfolder)", "/path/to/fa_projects",
            value=str(start.parent) if start else default_output_dir, allow_new=True,
            on_choose=lambda _: self._set_status(
                "Pick an existing project or type a new project name, then click Open / create.", "info"))
        self.existing = pn.widgets.Select(name="Existing projects", options=[_NEW], value=_NEW, width=220)
        self.name = pn.widgets.TextInput(name="Project name", value=start.name if start else "",
                                         placeholder="e.g. vinc_031125", width=220)
        self.project_path = pn.pane.Markdown("")
        self.open_btn = pn.widgets.Button(name="Open / create project", button_type="primary")
        self.export_dir = pn.widgets.TextInput(
            name="Export folder for CSV files (blank = the project folder)", value="",
            placeholder="e.g. /mnt/p/image_service/results/subcellrep_labelling/<project>")

        self._datasets: dict[str, Dataset] = {}
        self.dataset = pn.widgets.Select(name="Dataset", options=[_CUSTOM], value=_CUSTOM, width=420)
        self.dataset_info = pn.pane.Markdown("")
        self.add_ds_btn = pn.widgets.Button(name="Add current folder to list")

        self.input = FolderPicker(
            "Input data folder", "/path/to/raw/images", value=default_input_dir, file_pattern="*.czi",
            on_choose=lambda d: self._set_status(f"Input folder set to `{d}`. Click Scan folder.", "info"))
        self.file_type = pn.widgets.Select(name="File type", options=FILE_TYPES, value="czi", width=100)
        self.recursive = pn.widgets.Checkbox(name="Include subfolders", value=True)
        self.scan_btn = pn.widgets.Button(name="Scan folder")
        self.scan_info = pn.pane.Markdown("")

        self.channels = ChannelEditor()

        self.pixel_size = pn.widgets.FloatInput(
            name="Pixel size (µm / pixel)", value=None, step=0.001, start=0, width=200)
        self.pixel_info = pn.pane.Markdown(_PIXEL_NOTES[""])
        self.neighborhood = pn.widgets.Select(
            name="Neighborhood (µm)", options=NEIGHBORHOODS_UM, value=DEFAULT_NEIGHBORHOOD_UM, width=160)
        self.patch_info = pn.pane.Markdown("")
        self._patch_locked = False  # True once labels exist: patch size no longer follows the inputs
        self._patch_size = 32
        self._crop: np.ndarray | None = None  # (C, h, w) full-resolution window of the first image
        self._grid_src = ColumnDataSource(data=dict(xs=[], ys=[]))
        self._img_src = ColumnDataSource(data=dict(image=[np.zeros((2, 2))], x=[0], y=[0], dw=[1], dh=[1]))
        self._grid_fig = self._make_grid_fig()

        self.save_btn = pn.widgets.Button(name="Save project", button_type="success")
        self.status = pn.pane.Alert("No project open.", alert_type="light")

        self.open_btn.on_click(self._on_open)
        self.dataset.param.watch(self._on_pick_dataset, "value")
        self.add_ds_btn.on_click(self._on_add_dataset)
        self.scan_btn.on_click(self._on_scan)
        self.save_btn.on_click(self._on_save)
        self.pixel_size.param.watch(self._on_pixel_edit, "value")
        self.pixel_size.param.watch(lambda e: self._refresh_patch(), "value")
        self.neighborhood.param.watch(lambda e: self._refresh_patch(), "value")
        self.file_type.param.watch(self._on_type_change, "value")
        self.output.text.param.watch(lambda e: self._refresh_projects(), "value")
        self.existing.param.watch(self._on_pick_existing, "value")
        self.name.param.watch(lambda e: self._refresh_path_info(), "value")
        self._refresh_projects()
        self._refresh_datasets()

        if initial_output_dir:
            if start.name in self.existing.options:
                self.existing.value = start.name
            self._on_open(None)

    # -- project folder helpers ------------------------------------------
    def _project_dir(self) -> tuple[Path | None, str]:
        """(<projects folder>/<name>, error).  error is '' when the path is usable."""
        parent, name = self.output.value, self.name.value.strip()
        if not parent:
            return None, "Choose the projects folder first."
        if not name:
            return None, "Enter a project name."
        if "/" in name or "\\" in name or name.startswith("."):
            return None, "Project name cannot contain slashes or start with a dot."
        return Path(parent) / name, ""

    def _refresh_projects(self):
        """List subfolders of the projects folder that contain a project.yaml."""
        parent = Path(self.output.value) if self.output.value else None
        found = []
        if parent and parent.is_dir():
            found = sorted(d.name for d in parent.iterdir()
                           if d.is_dir() and Project.exists(d))
        keep = self.existing.value if self.existing.value in found else _NEW
        self.existing.options = [_NEW] + found
        self.existing.value = keep
        self._refresh_path_info()

    def _on_pick_existing(self, event):
        if event.new != _NEW:
            self.name.value = event.new

    def _refresh_path_info(self):
        path, err = self._project_dir()
        if err:
            self.project_path.object = f"*{err}*"
        elif Project.exists(path):
            self.project_path.object = f"Project folder: `{path}` (exists, will be opened)"
        else:
            self.project_path.object = f"Project folder: `{path}` (new)"

    # -- dataset list ------------------------------------------------------
    def _refresh_datasets(self, select: str = ""):
        self._datasets = {d.dataset_id: d for d in load_datasets()}
        opts = {_CUSTOM: _CUSTOM}
        for d in self._datasets.values():
            opts[("" if d.available else "✗ ") + d.label] = d.dataset_id
        self.dataset.options = opts
        self.dataset.value = select if select in self._datasets else _CUSTOM

    def _on_pick_dataset(self, event):
        d = self._datasets.get(event.new)
        if d is None:
            self.dataset_info.object = "Type or browse to any folder below."
            return
        self.input.value = d.raw_data_folder
        if d.output_root_folder:
            self.output.value = d.output_root_folder
        self.name.value = d.dataset_id
        self._ds_export = f"{d.output_root_folder}/{d.dataset_id}" if d.output_root_folder else ""
        self.export_dir.value = self._ds_export
        self.recursive.value = True
        if d.pixel_size_um:
            self._set_pixel(round(d.pixel_size_um, 6), "manual", "From the dataset list.")
        if d.channels:
            self.channels.set_channels([Channel(i, n, "marker" if i == 0 else "other")
                                        for i, n in enumerate(d.channels)])
            self.channels.clear_thumbnails()
        note = d.description or d.dataset_name
        if not d.available:
            note += f"\n\n⚠ Folder not found on this machine: `{d.raw_data_folder}`"
        self.dataset_info.object = note
        self._scan = None
        path, err = self._project_dir()
        if self.state.project is not None and (err or not Project.exists(path)):
            # the open project belongs to another dataset: close it so the other tabs and the patch-size lock follow this one
            self.state.project = None
            self._lock_patch(None)
        if not err and Project.exists(path):  # a project for this dataset already exists: continue it
            self._on_open(None)
            if self.state.project is not None and Path(self.state.project.output_dir).name == d.dataset_id:
                self._set_status(f"Opened the existing project **{d.dataset_id}**. Its export folder is "
                                 f"`{self.export_dir.value or '(project folder)'}`; click Save project to keep "
                                 "changes.", "info")
                return
        self._set_status(f"Dataset `{d.dataset_id}` selected. Click Scan folder"
                         + (", then Open / create project." if d.available else "."), "info")

    def _on_add_dataset(self, _):
        folder = self.input.value
        name = self.name.value.strip()
        if not folder or not name:
            self._set_status("Set an input folder and a project name first; the name becomes the dataset id.",
                             "warning")
            return
        try:
            add_user_dataset(
                name, folder, self.output.value, pixel_size_um=self.pixel_size.value or None,
                channels=[c.name for c in self.channels.get_channels()])
        except (OSError, ValueError) as exc:
            self._set_status(f"Could not add dataset: {exc}", "danger")
            return
        self._refresh_datasets(select=name)
        self._set_status(f"Added `{name}` to your dataset list (~/.subcellrep/user_datasets.csv).", "success")

    # -- helpers ---------------------------------------------------------
    def _set_status(self, msg: str, kind: str = "info"):
        self.status.object, self.status.alert_type = msg, kind

    def _set_pixel(self, value, source: str, note: str | None = None):
        self._setting_pixel = True
        try:
            self.pixel_size.value = value
        finally:
            self._setting_pixel = False
        self._pixel_source = source
        self.pixel_info.object = note or _PIXEL_NOTES[source]

    def _refresh_patch(self):
        """Patch size = neighbourhood / pixel size, rounded to the nearest allowed size."""
        if self._patch_locked:
            self._draw_grid()
            return
        px = self.pixel_size.value
        if not px or px <= 0:
            self.patch_info.object = "*Set the pixel size to get the patch size.*"
            return
        self._patch_size = patch_size_for(self.neighborhood.value, px)
        raw = self.neighborhood.value / px
        self.patch_info.object = (
            f"{self.neighborhood.value:g} µm ÷ {px:g} µm/px = {raw:.1f} px → "
            f"**patch size {self._patch_size} px** "
            f"({self._patch_size * px:.2f} µm). Allowed: {', '.join(map(str, PATCH_SIZES))}.")
        self._draw_grid()

    def _make_grid_fig(self):
        fig = figure(width=PREVIEW_PX, height=PREVIEW_PX, x_range=Range1d(0, 1), y_range=Range1d(1, 0),
                     toolbar_location=None, match_aspect=True, title="Patch grid on the marker channel")
        fig.axis.visible = False
        fig.grid.visible = False
        self._img_glyph = fig.image("image", source=self._img_src, x="x", y="y", dw="dw", dh="dh",
                                    color_mapper=LinearColorMapper(palette="Greys256", low=0, high=1))
        fig.multi_line("xs", "ys", source=self._grid_src, line_color="#ffd400", line_width=1, line_alpha=0.8)
        return fig

    def _load_crop(self, input_dir: str, relpath: str):
        """Full-resolution central window of one image, so the grid is drawn at true pixel scale."""
        try:
            img = load_image(input_dir, relpath, self.file_type.value)
        except Exception:  # noqa: BLE001 - the preview is optional
            self._crop = None
            return
        h, w = img.shape[1:]
        y0, x0 = max(0, (h - CROP_PX) // 2), max(0, (w - CROP_PX) // 2)
        self._crop = img[:, y0:y0 + CROP_PX, x0:x0 + CROP_PX].copy()
        self._draw_grid()

    def _marker_index(self) -> int:
        for c in self.channels.get_channels():
            if c.role == "marker":
                return c.index
        return 0

    def _draw_grid(self):
        if self._crop is None:
            return
        ch = min(self._marker_index(), self._crop.shape[0] - 1)
        im = self._crop[ch]
        h, w = im.shape
        hi = display_scale(im)
        self._img_src.data = dict(image=[np.clip(im / hi, 0, 1)], x=[0], y=[0], dw=[w], dh=[h])
        ps = self._patch_size
        xs = [[x, x] for x in range(0, w + 1, ps)] + [[0, w] for _ in range(0, h + 1, ps)]
        ys = [[0, h] for _ in range(0, w + 1, ps)] + [[y, y] for y in range(0, h + 1, ps)]
        self._grid_src.data = dict(xs=xs, ys=ys)
        self._grid_fig.x_range.start, self._grid_fig.x_range.end = 0, w
        self._grid_fig.y_range.start, self._grid_fig.y_range.end = h, 0
        self._grid_fig.title.text = (f"Patch grid on the marker channel: {ps} px = "
                                     f"{ps * (self.pixel_size.value or 0):.2f} µm")

    def _lock_patch(self, p: Project | None):
        """Freeze the patch size of a project once it has labels."""
        has_labels = bool(p and Project.exists(p.output_dir) and any_labels(p.output_dir, p.label_sets))
        self._patch_locked = has_labels
        self.neighborhood.disabled = has_labels
        if p:
            self._patch_size = p.patch.patch_size
            if p.patch.neighborhood_um in NEIGHBORHOODS_UM:
                self.neighborhood.value = p.patch.neighborhood_um
        if has_labels:
            self.patch_info.object = (f"**Patch size {self._patch_size} px** is fixed because this "
                                      "project already has labels (it defines the patch grid).")
        else:
            self._refresh_patch()

    def _on_pixel_edit(self, event):
        if not self._setting_pixel:  # the user typed it
            self._pixel_source = "manual"
            self.pixel_info.object = _PIXEL_NOTES["manual"]

    def _on_type_change(self, event):
        self.input.set_pattern("*.tif*" if event.new == "tif" else f"*.{event.new}")

    # -- callbacks -------------------------------------------------------
    def _on_open(self, _):
        out, err = self._project_dir()
        if err:
            self._set_status(err, "warning")
            return
        try:
            if not Project.exists(out):
                self.state.project = None
                self._lock_patch(None)
                self._set_status(
                    f"New project `{self.name.value.strip()}` (will be created in `{out}` on Save). "
                    "Fill in the input folder and channels, then Save.", "info")
                return
            p = Project.load(out)
        except Exception as exc:  # noqa: BLE001 - show any load failure in the UI
            self._set_status(f"Could not open project: {type(exc).__name__}: {exc}", "danger")
            return
        self.input.value = p.input_dir
        self.export_dir.value = p.export_dir or getattr(self, "_ds_export", "")
        self.file_type.value = p.file_type
        self.recursive.value = p.recursive
        self.channels.set_channels(p.channels)
        self.channels.clear_thumbnails()
        self._set_pixel(p.pixel_size_xy_um, p.pixel_size_source)
        self._patch_locked = False
        self._lock_patch(p)
        self._scan = None
        if Path(p.input_dir).is_dir():
            files = list_files(p.input_dir, p.file_type, p.recursive)
            if files:
                self._load_crop(p.input_dir, files[0])
        self.scan_info.object = f"{p.n_files} files recorded at last save."
        self.state.project = p
        msg = f"Opened project **{out.name}** (last saved {p.modified})."
        if p.input_dir and not Path(p.input_dir).is_dir():
            self._set_status(msg + f"\n\nInput folder not found on this machine: `{p.input_dir}`. "
                             "Point to its new location and rescan.", "warning")
        else:
            self._set_status(msg, "success")

    def _on_scan(self, _):
        d = self.input.value
        if not d:
            self._set_status("Enter an input data folder first.", "warning")
            return
        if not Path(d).is_dir():
            self._set_status(f"Input folder does not exist: `{d}`", "danger")
            return
        # if the chosen type matches nothing, switch to the dominant type in the folder
        rec = self.recursive.value
        guess = guess_file_type(d, rec)
        if guess and guess != self.file_type.value:
            if not scan_folder(d, self.file_type.value, check_all=False, recursive=rec).files:
                self.file_type.value = guess
        self.scan_btn.loading = True
        try:
            res = scan_folder(d, self.file_type.value, recursive=rec)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"Scan failed: {type(exc).__name__}: {exc}", "danger")
            return
        finally:
            self.scan_btn.loading = False
        self._scan = res
        self._apply_scan(res)

    def _apply_scan(self, res: ScanResult):
        if not res.files:
            self.scan_info.object = f"No `.{self.file_type.value}` files found."
            self._set_status("No matching files in the input folder.", "warning")
            return
        lines = [f"**{len(res.files)} files** (`{res.files[0]}` … `{res.files[-1]}`)"]
        if set(res.groups) != {""}:
            parts = [f"`{g or '(top level)'}`: {n}" for g, n in res.groups.items()]
            lines.append("Subfolders (groups): " + ", ".join(parts))
        if res.probe_error:
            lines.append(f"Could not read `{res.files[0]}`: {res.probe_error}. "
                         "Define channels by hand below.")
            self.scan_info.object = "\n\n".join(lines)
            self._set_status("Files found but the first one could not be read.", "warning")
            return
        f = res.first
        lines.append(f"First file: {f.n_channels} channel(s), {f.height}×{f.width} px.")
        if res.inconsistent:
            shown = ", ".join(f"`{x}`" for x in res.inconsistent[:5])
            more = f" (+{len(res.inconsistent) - 5} more)" if len(res.inconsistent) > 5 else ""
            lines.append(f"⚠ {len(res.inconsistent)} file(s) differ in channel count/size or "
                         f"could not be read: {shown}{more}")
        self.scan_info.object = "\n\n".join(lines)

        # channels: keep the user's edits when the count is unchanged, else rebuild
        if len(self.channels) != f.n_channels:
            names = f.channel_names or [f"ch{i}" for i in range(f.n_channels)]
            self.channels.set_channels([Channel(i, names[i], "marker" if i == 0 else "other")
                                        for i in range(f.n_channels)])

        # pixel size: metadata fills it unless the user already typed one
        if f.pixel_size_xy_um is not None:
            meta = round(f.pixel_size_xy_um, 6)
            if self._pixel_source != "manual" or not self.pixel_size.value:
                self._set_pixel(meta, "metadata")
            elif abs(self.pixel_size.value - meta) > 1e-6:
                self.pixel_info.object = f"Entered manually. Metadata says {meta:g} µm/px."
        self._render_preview(res)
        self._set_status("Scan complete. Check channel names/roles and pixel size, then Save.", "info")

    def _render_preview(self, res: ScanResult):
        try:
            arr = load_preview(self.input.value, res.files[0], self.file_type.value)
        except Exception as exc:  # noqa: BLE001
            self.channels.clear_thumbnails()
            self.scan_info.object += f"\n\nPreview unavailable: {exc}"
            return
        self.channels.set_thumbnails(arr)
        self._load_crop(self.input.value, res.files[0])

    def _on_save(self, _):
        out, err = self._project_dir()
        if err:
            self._set_status(f"Cannot save: {err}", "danger")
            return
        old = self.state.project
        if Project.exists(out) and not (old and Path(old.output_dir) == out):
            self._set_status(f"A project named `{out.name}` already exists in this folder. "
                             "Click Open / create project to load it, or choose another name.", "danger")
            return
        p = Project(
            name=out.name,
            input_dir=self.input.value,
            output_dir=str(out),
            export_dir=(self.export_dir.value_input or self.export_dir.value or "").strip(),
            file_type=self.file_type.value,
            recursive=self.recursive.value,
            channels=self.channels.get_channels(),
            pixel_size_xy_um=self.pixel_size.value,
            pixel_size_source=self._pixel_source or "manual",
            n_files=len(self._scan.files) if self._scan else (old.n_files if old else 0),
            created=old.created if old else "",
        )
        if old and Path(old.output_dir) == out:
            p.patch = old.patch  # keep mask/segmentation settings edited in the Label tab
            p.label_sets, p.active_label_set = old.label_sets, old.active_label_set
            p.test_sets = old.test_sets  # new datasets registered in the Predict tab
        p.patch.patch_size = self._patch_size
        p.patch.neighborhood_um = float(self.neighborhood.value)
        problems = p.validate()
        if not problems:
            p.ensure_label_sets()
            if old and old.marker_channel() != p.marker_channel():
                p.activate_marker_set()  # a new marker means: label that channel now
        if problems:
            self._set_status("Cannot save:\n\n" + "\n".join(f"- {x}" for x in problems), "danger")
            return
        try:
            path = p.save()
        except OSError as exc:
            self._set_status(f"Could not write project file: {exc}", "danger")
            return
        self.state.project = p
        self._lock_patch(p)
        self._refresh_projects()
        self.existing.value = out.name
        self._set_status(f"Saved `{path}`.", "success")

    # -- layout ----------------------------------------------------------
    def view(self):
        return pn.Column(
            pn.pane.Markdown("### 1. Input data\nPick a known dataset, or choose *(custom folder)* and enter a path."),
            pn.Row(self.dataset, pn.Column(pn.Spacer(height=18), self.add_ds_btn)),
            self.dataset_info,
            pn.Row(self.input.text, self.file_type, pn.Column(pn.Spacer(height=18), self.recursive),
                   pn.Column(pn.Spacer(height=18), self.scan_btn)),
            self.input.card,
            self.scan_info,
            pn.pane.Markdown("### 2. Project"),
            self.output.text,
            self.output.card,
            pn.Row(self.existing, self.name, pn.Column(pn.Spacer(height=18), self.open_btn)),
            self.project_path,
            self.export_dir,
            pn.pane.Markdown("### 3. Channels\nName each channel and mark exactly one as the "
                             "**marker** (the channel labelled first; more label sets on other channels can be added in "
                             "the Label tab). Changing the marker and saving switches the Label tab to that channel. "
                             "Optionally mark one **cell mask** channel."),
            self.channels.view,
            pn.pane.Markdown("### 4. Pixel size and patch size"),
            pn.Row(self.pixel_size, self.pixel_info),
            pn.pane.Markdown("The patch is the neighbourhood each classification looks at. Choose its "
                             "physical size; it is converted to pixels and rounded to the nearest allowed "
                             "patch size, then fixed for the project once labelling starts."),
            pn.Row(pn.Column(self.neighborhood, self.patch_info, width=380), self._grid_fig),
            pn.Spacer(height=10),
            self.save_btn,
            self.status,
            sizing_mode="stretch_width", max_width=1000,
        )
