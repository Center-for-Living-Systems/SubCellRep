"""Tab 5: show a trained model's predictions on the images of the project, in the style of the Label tab.

Pick a model (the one with the best cross-validated balanced accuracy is listed first), then browse the images:
every candidate patch is a box coloured by its predicted class (same colours as the labels).  Boxes of patches
that a human labelled get an outline in the human label's colour, so disagreements stand out.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import panel as pn
from bokeh.events import Tap
from bokeh.models import ColumnDataSource, LinearColorMapper, Range1d
from bokeh.plotting import figure

from subcellae.utils.label_colors import classification_label_to_color as FA_COLOR_MAP

from ..core.labels import LABEL_OPTIONS, UNCERTAIN, LabelStore
from ..core.patches import candidate_patches, cell_mask, crop_patch, display_scale, load_image, to_uint8
from ..core.predict import Predictor, available_models
from ..core.project import LabelSet, Project
from ..core.scan import group_of, list_files
from .data_tab import AppState
from .label_tab import CANVAS_PX, GRAY256, SIDE_PX, THUMB_PX, UNLABELED_COLOR, _empty_rects, _img_data

NO_LABELS = "(don't show)"


class PredictTab:
    def __init__(self, state: AppState):
        self.state = state
        self.view = pn.Column(sizing_mode="stretch_width")
        self._predictors: Dict[str, Predictor] = {}
        self._proba: Dict[tuple, np.ndarray] = {}
        self.models: list = []
        state.param.watch(self._on_project, "project", onlychanged=False)
        self._on_project(None)

    @property
    def p(self) -> Optional[Project]:
        return self.state.project

    def _on_project(self, _):
        p = self.p
        if p is None or p.validate() or not p.label_sets:
            self.view[:] = [pn.pane.Alert("### Nothing to predict yet\n\nOpen a complete project in the **Data** tab "
                                          "and train a model in the **Train** tab first.", alert_type="warning")]
            return
        self.label_set = pn.widgets.Select(name="Label set", options=[ls.name for ls in p.label_sets],
                                           value=p.active_label_set, width=180)
        self.refresh = pn.widgets.Button(name="↻ Refresh models", width=140)
        self.model_select = pn.widgets.Select(name="Model", width=560)
        self.body = pn.Column(sizing_mode="stretch_width")
        self.label_set.param.watch(lambda e: self._on_set(), "value")
        self.refresh.on_click(lambda _: self._on_set())
        self.test_body = pn.Column(sizing_mode="stretch_width")
        self.sections = pn.Tabs(("Training dataset", self.body), ("New dataset (test)", self.test_body),
                                dynamic=True)
        self.view[:] = [pn.Row(self.label_set, self.model_select, pn.Column(pn.Spacer(height=18), self.refresh)),
                        self.sections]
        self._on_set()

    # -- label set / model ------------------------------------------------------------------
    def _ls(self) -> LabelSet:
        return self.p.get_label_set(self.label_set.value)

    def _on_set(self):
        p, ls = self.p, self._ls()
        self._predictors, self._proba = {}, {}
        self.models = available_models(p.output_dir, ls.name)
        if hasattr(self, "_model_watch"):
            self.model_select.param.unwatch(self._model_watch)
        if not self.models:
            self.model_select.options = []
            self.body[:] = [pn.pane.Alert(
                f"No trained model for label set `{ls.name}` yet. Run **Cross-validate & train final model** in the "
                "**Train** tab.", alert_type="warning")]
            self.test_body[:] = [pn.pane.Alert(
                f"No trained model for label set `{ls.name}` yet. Train one in the **Train** tab first.",
                alert_type="warning")]
            return
        self.model_select.options = {m["text"]: m["key"] for m in self.models}
        self.model_select.value = self.models[0]["key"]
        self._model_watch = self.model_select.param.watch(lambda e: self._on_model(), "value")
        self.ui = _Canvas(self)
        self.body[:] = [self.ui.view]
        self.ui.start()
        if hasattr(self, "test_panel"):
            self.test_panel.close()
        from .test_panel import TestPanel  # imported here: test_panel imports _Canvas from this module
        self.test_panel = TestPanel(self)
        self.test_body[:] = [self.test_panel.view]

    def _on_model(self):
        if hasattr(self, "ui"):
            self.ui.redraw()
        if hasattr(self, "test_panel"):
            self.test_panel.refresh()

    def predictor(self) -> Predictor:
        key = self.model_select.value
        if key not in self._predictors:
            src, name = key.split("/")
            self._predictors[key] = Predictor(self.p, self._ls(), src, name)
        return self._predictors[key]

    def proba(self, relpath: str, img: np.ndarray, patches: pd.DataFrame) -> np.ndarray:
        k = (self.model_select.value, relpath)
        if k not in self._proba:
            self._proba[k] = self.predictor().predict(relpath, img, patches)
            if len(self._proba) > 40:
                self._proba.pop(next(iter(self._proba)))
        return self._proba[k]


class _Canvas:
    """Image browser with the prediction overlay (one per label set)."""

    def __init__(self, tab, project: Optional[Project] = None, allow_human: bool = True):
        """``tab`` supplies ``predictor()`` / ``proba()`` / ``_ls()``; ``project`` overrides the image source (a test
        dataset view); ``allow_human`` False hides the human-label outline (a test dataset has no labels)."""
        self.tab, self.p, self.ls = tab, project or tab.p, tab._ls()
        self.store = LabelStore(self.p.output_dir, self.ls.name)
        self.files = list_files(self.p.input_dir, self.p.file_type, self.p.recursive)
        if project is None:  # training set: images flagged "don't use" have no predictions
            bad = self.store.excluded_images()
            self.files = [f for f in self.files if f not in bad]
        self.ch_names = [c.name or f"ch{c.index}" for c in self.p.channels]
        self.main_ch = self.ls.channel
        self.side_chs = [i for i in range(len(self.ch_names)) if i != self.main_ch]
        self.classes = self.ls.class_names()
        self.img: Optional[np.ndarray] = None
        self.patches = pd.DataFrame(columns=["cx", "cy", "x_c", "y_c", "ps"])
        self.proba = np.zeros((0, 1))
        self.hi: list = []
        self.relpath = ""
        self._sel: Optional[int] = None

        self.image_select = pn.widgets.Select(name="Image", width=470,
                                              options={f"{group_of(f) or '-'} | {Path(f).name}": f for f in self.files})
        self.prev_btn, self.next_btn = pn.widgets.Button(name="◀", width=45), pn.widgets.Button(name="▶", width=45)
        names = self.store.annotators() if allow_human else []
        self.human = pn.widgets.Select(name="Outline = human label of", options=[NO_LABELS] + names,
                                       value=names[0] if names else NO_LABELS, width=200)
        self.min_conf = pn.widgets.FloatSlider(name="Hide predictions below confidence", start=0, end=1, step=0.05,
                                               value=0, width=260)
        self.contrast = pn.widgets.Select(name="Thumbnail contrast", options=["image", "per patch"], value="image", width=150)
        self.summary = pn.pane.Markdown("")
        self.status = pn.pane.HTML("", sizing_mode="stretch_width")
        self.warn = pn.pane.Alert("", alert_type="warning", visible=False, width=740)
        self.detail = pn.pane.Markdown("*Click a patch to see its class probabilities.*")
        self._build_figures()
        self.image_select.param.watch(lambda e: self._load(e.new), "value")
        self.prev_btn.on_click(lambda _: self._step(-1))
        self.next_btn.on_click(lambda _: self._step(1))
        self.human.param.watch(lambda e: self.redraw(), "value")
        self.min_conf.param.watch(lambda e: self.redraw(), "value_throttled")
        self.contrast.param.watch(lambda e: self._show_patch(), "value")
        left = pn.Column(pn.Row(self.image_select, pn.Column(pn.Spacer(height=18), pn.Row(self.prev_btn, self.next_btn))),
                         pn.Row(self.human, self.min_conf), self.summary, self.status, self.warn, width=780)
        right = pn.Column(self.detail, pn.pane.HTML("<b>Other channels (linked view)</b>"),
                          pn.GridBox(*[pn.pane.Bokeh(f) for f in self.side_figs], ncols=2),
                          pn.pane.HTML("<b>Selected patch — all channels</b>"),
                          pn.GridBox(*[pn.pane.Bokeh(f) for f in self.thumb_figs], ncols=4), self.contrast)
        self.view = pn.Column(left, pn.Row(pn.pane.Bokeh(self.canvas), pn.Spacer(width=30), right),
                              sizing_mode="stretch_width")

    def start(self):
        if not self.files:
            self.status.object = "No images found in the project's input folder."
            return
        self.image_select.value = self.files[0]
        self._load(self.files[0])

    # -- figures -------------------------------------------------------------------------------
    def _build_figures(self):
        lin = lambda: LinearColorMapper(palette=GRAY256, low=0, high=255)  # noqa: E731
        self.img_src = ColumnDataSource(_img_data(np.zeros((8, 8), np.uint8)))
        self.rects_src = ColumnDataSource(_empty_rects())
        self.sel_src = ColumnDataSource(dict(x=[], y=[], width=[], height=[]))
        self.canvas = figure(width=CANVAS_PX, height=CANVAS_PX, x_range=Range1d(0, 8), y_range=Range1d(8, 0),
                             tools="pan,wheel_zoom,reset,tap", toolbar_location="above",
                             title=self.ch_names[self.main_ch], match_aspect=True)
        self.canvas.image("image", source=self.img_src, x="x", y="y", dw="dw", dh="dh", color_mapper=lin())
        self.canvas.rect("x", "y", "width", "height", source=self.rects_src, fill_color="fill_color",
                         fill_alpha="fill_alpha", line_color="line_color", line_width="line_width",
                         nonselection_fill_color="fill_color", nonselection_fill_alpha="fill_alpha",
                         nonselection_line_color="line_color", nonselection_line_alpha=1.0)
        self.canvas.rect("x", "y", "width", "height", source=self.sel_src, fill_alpha=0, line_color="white", line_width=2.8)
        self.canvas.on_event(Tap, self._on_tap)
        self.side_srcs, self.side_figs = [], []
        for ci in self.side_chs:
            src = ColumnDataSource(_img_data(np.zeros((8, 8), np.uint8)))
            fig = figure(width=SIDE_PX, height=SIDE_PX, x_range=self.canvas.x_range, y_range=self.canvas.y_range,
                         tools="", toolbar_location=None, title=self.ch_names[ci], match_aspect=True)
            fig.image("image", source=src, x="x", y="y", dw="dw", dh="dh", color_mapper=lin())
            fig.rect("x", "y", "width", "height", source=self.rects_src, fill_alpha=0, line_color="fill_color",
                     line_width=0.6, line_alpha=0.8, nonselection_fill_alpha=0,
                     nonselection_line_color="fill_color", nonselection_line_alpha=0.8)
            fig.rect("x", "y", "width", "height", source=self.sel_src, fill_alpha=0, line_color="white", line_width=1.5)
            self.side_srcs.append(src)
            self.side_figs.append(fig)
        ps = self.p.patch.patch_size
        self.thumb_srcs, self.thumb_figs = [], []
        for name in self.ch_names:
            src = ColumnDataSource(_img_data(np.zeros((ps, ps), np.uint8)))
            fig = figure(width=THUMB_PX, height=THUMB_PX + 25, x_range=Range1d(0, ps), y_range=Range1d(ps, 0),
                         title=name, tools="", toolbar_location=None)
            fig.image("image", source=src, x="x", y="y", dw="dw", dh="dh", color_mapper=lin())
            fig.axis.visible = False
            self.thumb_srcs.append(src)
            self.thumb_figs.append(fig)

    # -- colours -----------------------------------------------------------------------------------
    def _color(self, label: str) -> str:
        palette = [FA_COLOR_MAP[n] for n in LABEL_OPTIONS]
        if label == UNCERTAIN:
            return FA_COLOR_MAP[UNCERTAIN]
        i = self.classes.index(label) if label in self.classes else -1
        return palette[i % len(palette)] if i >= 0 else UNLABELED_COLOR

    # -- loading / drawing --------------------------------------------------------------------------
    def _step(self, d: int):
        i = self.files.index(self.image_select.value) + d
        if 0 <= i < len(self.files):
            self.image_select.value = self.files[i]

    def _load(self, relpath: str):
        try:
            img = load_image(self.p.input_dir, relpath, self.p.file_type)
            seg = cell_mask(self.p, relpath, img)
            patches = candidate_patches(seg, self.p.patch_for(self.ls))
        except Exception as exc:  # noqa: BLE001 - shown to the user
            traceback.print_exc()
            self.status.object = f'<span style="color:#d33;">Could not load <b>{relpath}</b>: {type(exc).__name__}: {exc}</span>'
            return
        self.relpath, self.img, self.patches = relpath, img, patches
        self.hi = [display_scale(img[c]) for c in range(img.shape[0])]
        H, W = img.shape[1:]
        self.img_src.data = _img_data(to_uint8(img[self.main_ch], self.hi[self.main_ch]))
        for src, ci in zip(self.side_srcs, self.side_chs):
            src.data = _img_data(to_uint8(img[ci], self.hi[ci]))
        self.canvas.x_range.start, self.canvas.x_range.end = 0, W
        self.canvas.y_range.start, self.canvas.y_range.end = H, 0
        self.canvas.height = int(CANVAS_PX * H / W)
        self.sel_src.data = dict(x=[], y=[], width=[], height=[])
        self._sel = None
        self.detail.object = "*Click a patch to see its class probabilities.*"
        self.redraw()

    def redraw(self):
        if self.img is None:
            return
        try:
            pr = self.tab.predictor()
            self.proba = self.tab.proba(self.relpath, self.img, self.patches)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.status.object = f'<span style="color:#d33;">Prediction failed: {type(exc).__name__}: {exc}</span>'
            return
        self.warn.object, self.warn.visible = pr.warning, bool(pr.warning)
        df, cls = self.patches, pr.classes
        pred = self.proba.argmax(1) if len(df) else np.array([], dtype=int)
        conf = self.proba.max(1) if len(df) else np.array([])
        sure = conf >= self.min_conf.value
        fill = [self._color(cls[k]) if s else UNLABELED_COLOR for k, s in zip(pred, sure)]
        human = self.store.for_image(self.relpath, self.human.value) if self.human.value != NO_LABELS else {}
        hl = [human.get((int(r.cx), int(r.cy), int(r.ps))) for r in df.itertuples()]
        self.rects_src.data = dict(
            x=df.cx.tolist(), y=df.cy.tolist(), width=df.ps.tolist(), height=df.ps.tolist(), fill_color=fill,
            fill_alpha=[0.7 if s else 0.1 for s in sure],
            line_color=[self._color(h) if h else f for h, f in zip(hl, fill)],
            line_width=[3.5 if h else 1.5 for h in hl])
        counts = pd.Series([cls[k] for k, s in zip(pred, sure) if s]).value_counts()
        legend = " &nbsp;".join(f'<span style="border-bottom:4px solid {self._color(c)};padding:0 2px;">{c}: <b>'
                                f'{int(counts.get(c, 0))}</b></span>' for c in cls)
        n_h = sum(h is not None for h in hl)
        agree = sum(h is not None and h == cls[k] for h, k in zip(hl, pred))
        extra = f" &nbsp;·&nbsp; human-labelled here: {n_h}, agreeing with the model: {agree}" if n_h else ""
        self.summary.object = legend
        self.status.object = (f'<span style="font-size:13px;">{Path(self.relpath).name}: {len(df)} candidate patches'
                              f'{extra}</span>')
        if self._sel is not None:
            self._show_patch()

    # -- interaction --------------------------------------------------------------------------------
    def _on_tap(self, ev: Tap):
        df = self.patches
        if df.empty or ev.x is None:
            return
        half = df.ps.to_numpy() / 2
        dx, dy = np.abs(df.cx.to_numpy() - ev.x), np.abs(df.cy.to_numpy() - ev.y)
        inside = (dx <= half) & (dy <= half)
        if not inside.any():
            return
        self._sel = int(np.argmin(np.where(inside, dx + dy, np.inf)))
        self._show_patch()

    def _show_patch(self):
        if self._sel is None or self.img is None or self._sel >= len(self.patches):
            return
        r = self.patches.iloc[self._sel]
        crop = crop_patch(self.img, int(r.cx), int(r.cy), int(r.ps))
        for ci, src in enumerate(self.thumb_srcs):
            hi = self.hi[ci] if self.contrast.value == "image" else display_scale(crop[ci])
            src.data = _img_data(to_uint8(crop[ci], hi))
        self.sel_src.data = dict(x=[r.cx], y=[r.cy], width=[r.ps], height=[r.ps])
        cls = self.tab.predictor().classes
        pr = self.proba[self._sel]
        order = np.argsort(-pr)
        who = self.human.value
        h = self.store.for_image(self.relpath, who).get((int(r.cx), int(r.cy), int(r.ps))) if who != NO_LABELS else None
        lines = "".join(f'<tr><td><span style="border-bottom:4px solid {self._color(cls[k])};">{cls[k]}</span></td>'
                        f'<td style="text-align:right;padding-left:12px;">{100 * pr[k]:.0f}%</td></tr>' for k in order)
        self.detail.object = (f"**Patch ({int(r.cx)}, {int(r.cy)})** – predicted "
                              f"**{cls[order[0]]}** ({100 * pr[order[0]]:.0f}%)"
                              + (f"; human label (**{who}**): **{h}**" if h else "")
                              + f"\n\n<table>{lines}</table>")
