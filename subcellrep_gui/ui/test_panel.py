"""Predict tab, section "New dataset (test)": apply the selected model to images it was not trained on.

    1. Dataset      pick a known dataset or a folder (like the Data tab); it is checked against the project's
                    channels / pixel size and saved in ``project.yaml`` (``test_sets``)
    2. Features     background job ``test_features`` (handcrafted features / SupCon latents / patch table)
    3. Predict      background job ``test_predict`` (extracts the features first if needed)
    4. Display      the same image browser as for the training dataset, driven by the saved predictions

The model, label set and their colours are the ones chosen at the top of the Predict tab.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
import panel as pn

from ..core.datasets import load_datasets
from ..core.jobs import log_tail, read_status, start_job
from ..core.project import TestSet, safe_set_name
from ..core.scan import guess_file_type, list_files
from ..core.testset import check_testset, features_current, features_path, test_predictions_path
from ..core.train import model_dir
from .features_tab import JobPanel
from .folder_picker import FolderPicker
from .predict_tab import _Canvas

_CUSTOM = "(custom folder)"
_NEW = "(new dataset)"
_FILE_TYPES = ["czi", "nd2", "tif", "npy"]


class _SavedPredictions:
    """Stands in for ``PredictTab`` in ``_Canvas``: probabilities come from the saved test-set CSV."""

    def __init__(self, panel: "TestPanel", project, csv: Path):
        self.p, self._panel = project, panel
        df = pd.read_csv(csv, low_memory=False)
        self.classes = [c[2:] for c in df.columns if c.startswith("p_")]
        self._pcols = [f"p_{c}" for c in self.classes]
        self._by_image = {k: g.set_index(["cx", "cy"])[self._pcols] for k, g in df.groupby("image")}
        self.model_select = panel.tab.model_select
        self.n_patches, self.counts = len(df), df["pred"].value_counts()

    def _ls(self):
        return self._panel.tab._ls()

    def predictor(self):
        return SimpleNamespace(classes=self.classes, warning="")

    def proba(self, relpath: str, img, patches: pd.DataFrame) -> np.ndarray:
        g = self._by_image.get(relpath)
        if g is None or patches.empty:
            return np.zeros((len(patches), len(self.classes)))
        idx = pd.MultiIndex.from_arrays([patches["cx"], patches["cy"]])
        return g.reindex(idx).fillna(0.0).to_numpy()


class TestPanel:
    def __init__(self, tab):
        self.tab = tab
        self._canvas_key = None
        self._last = {}
        self.sets = pn.widgets.Select(name="Test dataset", width=300)
        self.known = pn.widgets.Select(name="Pick from the dataset list", width=420)
        self.name = pn.widgets.TextInput(name="Name of this test dataset", placeholder="e.g. vinc_replicate2", width=300)
        self.folder = FolderPicker("Image folder of the new dataset", "/path/to/new/raw/images", file_pattern="*.czi")
        self.file_type = pn.widgets.Select(name="File type", options=_FILE_TYPES, value="czi", width=100)
        self.recursive = pn.widgets.Checkbox(name="Include subfolders", value=True)
        self.save_btn = pn.widgets.Button(name="Check & save dataset", button_type="primary", width=180)
        self.remove_btn = pn.widgets.Button(name="Remove from project", width=170)
        self.info = pn.pane.Markdown("")
        self.feat = JobPanel("test_features", "2. Extract features", epochs_in_log=False)
        self.pred = JobPanel("test_predict", "3. Predict (extracts features if needed)", epochs_in_log=False)
        self.note = pn.pane.Markdown("")
        self.results = pn.Column(sizing_mode="stretch_width")

        self.sets.param.watch(lambda e: self._on_pick_set(), "value")
        self.known.param.watch(lambda e: self._on_pick_known(), "value")
        self.file_type.param.watch(lambda e: self.folder.set_pattern("*.tif*" if e.new == "tif" else f"*.{e.new}"), "value")
        self.save_btn.on_click(self._on_save)
        self.remove_btn.on_click(self._on_remove)
        self.feat.button.on_click(lambda _: self._start("test_features"))
        self.pred.button.on_click(lambda _: self._start("test_predict"))

        self.card = pn.Card(
            self.known, pn.Row(self.name, self.file_type, pn.Column(pn.Spacer(height=18), self.recursive)),
            self.folder.text, self.folder.card, pn.Row(self.save_btn, self.remove_btn),
            title="Add / edit a test dataset", collapsed=True, sizing_mode="stretch_width")
        self.view = pn.Column(
            pn.pane.Markdown("### 1. New dataset\nImages the model was **not** trained on, with the same channel order, "
                             "pixel size and patch settings as this project. Choose one saved earlier, or add one."),
            self.sets, self.card,
            self.info,
            pn.pane.Markdown("### 2. Feature extraction\nHandcrafted features, or SupCon-AE latents from the selected "
                             "model's encoder (a direct CNN reads the patches itself)."),
            self.feat.view(),
            pn.pane.Markdown("### 3. Inference"), self.pred.view(),
            pn.pane.Markdown("### 4. Predictions"), self.note, self.results,
            sizing_mode="stretch_width", max_width=1250)
        self._cb = pn.state.add_periodic_callback(self._poll, period=2000)
        self._reload_sets()

    def close(self):
        try:
            self._cb.stop()
        except Exception:  # noqa: BLE001
            pass

    @property
    def p(self):
        return self.tab.p

    # -- dataset registration -------------------------------------------------------------------
    def _reload_sets(self, select: str = ""):
        p = self.p
        names = [t.name for t in p.test_sets]
        self.sets.options = names or [_NEW]
        self.sets.value = select if select in names else (names[0] if names else _NEW)
        self._datasets = {d.dataset_id: d for d in load_datasets()}
        opts = {_CUSTOM: _CUSTOM}
        for d in self._datasets.values():
            opts[("" if d.available else "✗ ") + d.label] = d.dataset_id
        self.known.options = opts
        self.known.value = _CUSTOM
        if not names:
            self.card.collapsed = False
        self._on_pick_set()

    def _current(self) -> Optional[TestSet]:
        return self.p.get_test_set(self.sets.value) if self.sets.value != _NEW else None

    def _on_pick_known(self):
        d = self._datasets.get(self.known.value)
        if d is None:
            return
        self.folder.value = d.raw_data_folder
        self.name.value = safe_set_name(d.dataset_id)
        ft = guess_file_type(d.raw_data_folder, True) if d.available else None
        if ft:
            self.file_type.value = ft
        if not d.available:
            self.info.object = f"⚠ Folder not found on this machine: `{d.raw_data_folder}`"

    def _on_save(self, _):
        p = self.p
        name = safe_set_name(self.name.value_input or self.name.value)
        folder = (self.folder.text.value_input or self.folder.value).strip()
        if not name or not folder:
            self.info.object = "⚠ Give the test dataset a name and an image folder."
            return
        ts = TestSet(name=name, input_dir=folder, file_type=self.file_type.value, recursive=self.recursive.value,
                     dataset_id=self.known.value if self.known.value != _CUSTOM else "")
        self.save_btn.loading = True
        try:
            errors, warnings = check_testset(p, ts)
            if not errors:
                ts.n_files = len(list_files(ts.input_dir, ts.file_type, ts.recursive))
        finally:
            self.save_btn.loading = False
        if errors:
            self.info.object = "**Not saved:**\n\n" + "\n".join(f"- {e}" for e in errors)
            return
        p.test_sets = [t for t in p.test_sets if t.name != name] + [ts]
        try:
            p.save()
        except OSError as exc:
            self.info.object = f"⚠ Could not write the project file: {exc}"
            return
        self._reload_sets(select=name)
        self.card.collapsed = True
        self.info.object = (f"Saved test dataset **{name}** ({ts.n_files} images) in the project."
                            + "".join(f"\n\n⚠ {w}" for w in warnings))

    def _on_remove(self, _):
        ts = self._current()
        if ts is None:
            return
        self.p.test_sets = [t for t in self.p.test_sets if t.name != ts.name]
        self.p.save()
        self._reload_sets()
        self.info.object = (f"Removed **{ts.name}** from the project (its features and predictions stay on disk under "
                            f"`predictions/*/test/{safe_set_name(ts.name)}`).")

    def _on_pick_set(self):
        ts = self._current()
        has = ts is not None
        for b in (self.feat.button, self.pred.button, self.remove_btn):
            b.disabled = not has
        if has:
            self.info.object = (f"`{ts.input_dir}` · {ts.n_files} .{ts.file_type} images"
                                + (" (incl. subfolders)" if ts.recursive else ""))
        self._last = {}
        self.refresh()

    # -- jobs -------------------------------------------------------------------------------
    def _params(self) -> dict:
        src, name = self.tab.model_select.value.split("/")
        return dict(testset=self.sets.value, source=src, model=name)

    def _start(self, kind: str):
        if self._current() is None or not self.tab.model_select.value:
            return
        panel = self.feat if kind == "test_features" else self.pred
        try:
            start_job(self.p.output_dir, self.tab._ls().name, kind, self._params())
        except RuntimeError as exc:
            panel.msg.object = f"⚠ {exc}"
            return
        self._poll()

    def _poll(self):
        ts = self._current()
        if ts is None or not self.tab.model_select.value:
            return
        p, ls = self.p, self.tab._ls()
        finished = False
        for kind, panel in (("test_features", self.feat), ("test_predict", self.pred)):
            st = read_status(p.output_dir, ls.name, kind, ts.name)
            panel.show(st, log_tail(p.output_dir, ls.name, kind, sub=ts.name) if st.get("state") in ("running", "failed") else "")
            now = st.get("state", "")
            finished |= now in ("done", "failed") and self._last.get(kind) == "running"
            self._last[kind] = now
        if finished:
            self.refresh()

    # -- display ----------------------------------------------------------------------------
    def refresh(self):
        ts = self._current()
        self._poll_safe()
        if ts is None or not self.tab.model_select.value:
            self.note.object = "*Add a test dataset above.*" if ts is None else ""
            self.results[:] = []
            return
        p, ls = self.p, self.tab._ls()
        src, name = self._params()["source"], self._params()["model"]
        csv = test_predictions_path(p.output_dir, ls.name, ts.name, src, name)
        meta = model_dir(p.output_dir, ls.name, src, name) / "model_meta.json"
        if not csv.is_file():
            self.note.object = (f"No predictions of this model on **{ts.name}** yet. Click **3. Predict**."
                                + ("" if features_current(p, ls, ts.name, src, name) else
                                   " (Features will be extracted first.)"))
            self.results[:] = []
            self._canvas_key = None
            return
        if meta.stat().st_mtime > csv.stat().st_mtime:
            self.note.object = "⚠ The model was retrained after these predictions were made: click **3. Predict** again."
            self.results[:] = []
            self._canvas_key = None
            return
        key = (ts.name, src, name, csv.stat().st_mtime)
        if key == self._canvas_key:
            return
        self._canvas_key = key
        saved = _SavedPredictions(self, p.test_view(ts), csv)
        total = " &nbsp; ".join(f"{c}: <b>{int(saved.counts.get(c, 0))}</b>" for c in saved.classes)
        self.note.object = (f"Saved predictions of **{ts.name}**: {saved.n_patches} patches. "
                            f"Whole dataset – {total}")
        canvas = _Canvas(saved, project=saved.p, allow_human=False)
        self.results[:] = [canvas.view]
        canvas.start()

    def _poll_safe(self):
        try:
            self._poll()
        except Exception:  # noqa: BLE001 - status files may be mid-write
            pass
