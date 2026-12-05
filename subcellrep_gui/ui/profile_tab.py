"""Tab 6: describe every cell by the composition of its patches, compare groups.

Pick a model, predict all patches of the project (background job), then see
  1. the composition of each cell (stacked bars + table): fraction of its patches in each class,
  2. the composition of each group (mean ± SD over its cells, every cell as a dot),
  3. per-class histograms of the cell fractions, groups overlaid.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, FactorRange, HoverTool, Whisker
from bokeh.plotting import figure
from bokeh.transform import jitter

from subcellae.utils.label_colors import classification_label_to_color as FA_COLOR_MAP

from ..core.jobs import log_tail, read_status, start_job
from ..core.labels import LABEL_OPTIONS
from ..core.predict import available_models
from ..core.profile import composition, group_summary, predictions_path
from ..core.project import LabelSet, Project
from ..core.train import model_dir
from .data_tab import AppState
from .features_tab import JobPanel

GROUP_COLORS = ["#34495e", "#e67e22", "#16a085", "#c0392b", "#8e44ad", "#7f8c8d"]
HIST_PX = 300


class ProfileTab:
    def __init__(self, state: AppState):
        self.state = state
        self.view = pn.Column(sizing_mode="stretch_width", max_width=1250)
        self._last_state = ""
        self._busy = False  # True while widgets are being set programmatically (their watchers must not redraw)
        state.param.watch(self._on_project, "project", onlychanged=False)
        self._on_project(None)
        pn.state.add_periodic_callback(self._poll, period=2000)

    @property
    def p(self) -> Optional[Project]:
        return self.state.project

    def _ls(self) -> Optional[LabelSet]:
        return self.p.get_label_set(self.label_set.value) if self.p and self.label_set.value else None

    def _on_project(self, _):
        p = self.p
        if p is None or p.validate() or not p.label_sets:
            self.view[:] = [pn.pane.Alert("### Nothing to profile yet\n\nOpen a complete project in the **Data** tab "
                                          "and train a model in the **Train** tab first.", alert_type="warning")]
            return
        self.label_set = pn.widgets.Select(name="Label set", options=[ls.name for ls in p.label_sets],
                                           value=p.active_label_set, width=180)
        self.model_select = pn.widgets.Select(name="Model", width=560)
        self.refresh = pn.widgets.Button(name="↻ Refresh models", width=140)
        self.job = JobPanel("predict", "Re-predict all images", epochs_in_log=False)
        self.min_conf = pn.widgets.FloatSlider(name="Ignore predictions below confidence", start=0, end=0.95, step=0.05,
                                               value=0, width=280, visible=False)
        self.sort_by = pn.widgets.Select(name="Sort cells by", width=200, visible=False)
        self.note = pn.pane.Markdown("")
        self.results = pn.Column(sizing_mode="stretch_width")
        self.export_btn = pn.widgets.Button(name="Save tables as CSV", button_type="success", width=170, visible=False)
        self.export_msg = pn.pane.Markdown("")
        self.label_set.param.watch(lambda e: self._on_set(), "value")
        self.refresh.on_click(lambda _: self._on_set())
        self.model_select.param.watch(lambda e: self._on_model(), "value")
        self.job.button.on_click(lambda _: self._start())
        self.min_conf.param.watch(lambda e: self._redraw(), "value_throttled")
        self.sort_by.param.watch(lambda e: self._redraw(), "value")
        self.export_btn.on_click(self._on_export)
        self.view[:] = [pn.Row(self.label_set, self.model_select, pn.Column(pn.Spacer(height=18), self.refresh)),
                        self.note, self.job.view(), pn.Row(self.min_conf, self.sort_by), self.results,
                        pn.Row(self.export_btn), self.export_msg]
        self._on_set()

    # -- models ---------------------------------------------------------------------------
    def _on_set(self):
        p, ls = self.p, self._ls()
        self.models = available_models(p.output_dir, ls.name)
        self._busy = True
        try:
            self.model_select.options = {m["text"]: m["key"] for m in self.models}
            if self.models:
                self.model_select.value = self.models[0]["key"]
        finally:
            self._busy = False
        if not self.models:
            self.results[:] = [pn.pane.Alert(f"No trained model for label set `{ls.name}`: train one in the **Train** tab.",
                                             alert_type="warning")]
            self.job.button.disabled = True
            return
        self._on_model()

    def _key(self):
        return tuple(self.model_select.value.split("/")) if self.model_select.value else ("", "")

    def _on_model(self):
        if self._busy:
            return
        p, ls = self.p, self._ls()
        src, name = self._key()
        if not src:
            return
        f = predictions_path(p.output_dir, ls.name, src, name)
        meta = model_dir(p.output_dir, ls.name, src, name) / "model_meta.json"
        self.export_msg.object = ""
        stale = f.is_file() and meta.is_file() and meta.stat().st_mtime > f.stat().st_mtime
        if f.is_file() and not stale:
            self.note.object = "Using the saved predictions of this model."
            self._draw()
        else:  # predict automatically: nothing to do by hand
            self._clear()
            if read_status(p.output_dir, ls.name, "predict").get("state") == "running":
                self.note.object = "Another prediction is still running; this model follows when it is done."
            else:
                self.note.object = ("The model was retrained since its predictions were made: predicting again…"
                                    if stale else "No predictions for this model yet: predicting all images…")
                self._start()
        self._poll()

    def _start(self):
        p, ls = self.p, self._ls()
        src, name = self._key()
        try:
            start_job(p.output_dir, ls.name, "predict", dict(source=src, model=name))
        except RuntimeError as exc:
            self.job.msg.object = f"⚠ {exc}"
            return
        self._poll()

    def _poll(self):
        if self.p is None or not hasattr(self, "label_set"):
            return
        p, ls = self.p, self._ls()
        if not ls:
            return
        st = read_status(p.output_dir, ls.name, "predict")
        self.job.show(st, log_tail(p.output_dir, ls.name, "predict") if st.get("state") in ("running", "failed") else "")
        finished = st.get("state") in ("done", "failed") and self._last_state == "running"
        self._last_state = st.get("state", "")  # before _on_model, which polls again
        if finished:
            self._on_model()

    # -- results -----------------------------------------------------------------------------
    def _clear(self):
        self.results[:] = []
        for w in (self.min_conf, self.sort_by, self.export_btn):
            w.visible = False

    def _color(self, cls: str, classes: List[str]) -> str:
        palette = [FA_COLOR_MAP[n] for n in LABEL_OPTIONS]
        return palette[self._ls().class_names().index(cls) % len(palette)] if cls in self._ls().class_names() else "#888"

    def _redraw(self):
        if not self._busy:
            self._draw()

    def _draw(self):
        p, ls = self.p, self._ls()
        src, name = self._key()
        f = predictions_path(p.output_dir, ls.name, src, name)
        if not f.is_file():
            return
        pred = pd.read_csv(f, low_memory=False).fillna({"group": ""})
        classes = [c[2:] for c in pred.columns if c.startswith("p_")]
        comp = composition(pred, classes, self.min_conf.value)
        groups = sorted(comp["group"].unique())
        gcol = {g: GROUP_COLORS[i % len(GROUP_COLORS)] for i, g in enumerate(groups)}
        self.min_conf.visible = self.sort_by.visible = self.export_btn.visible = True
        opts = ["file order"] + classes
        if self.sort_by.options != opts:
            self._busy = True
            try:
                self.sort_by.options = opts
                self.sort_by.value = "file order"
            finally:
                self._busy = False
        self._comp, self._summary, self._classes = comp, group_summary(comp, classes), classes
        kept = int((pred["conf"] >= self.min_conf.value).sum())
        head = pn.pane.Markdown(
            f"**{len(comp)} cells** in {len(groups)} group(s) ({', '.join(f'{g or chr(45)}: {int((comp.group == g).sum())}' for g in groups)}); "
            f"{kept} of {len(pred)} patches used.")
        legend = pn.pane.HTML(" &nbsp; ".join(
            f'<span style="border-bottom:4px solid {self._color(c, classes)};padding:0 2px;">{c}</span>' for c in classes)
            + " &nbsp;|&nbsp; group: " + " &nbsp; ".join(
            f'<span style="background:{gcol[g]};color:white;padding:1px 8px;border-radius:3px;">{g or "-"}</span>' for g in groups))
        cell_tab = pn.widgets.Tabulator(
            comp.assign(image=comp["image"].map(lambda s: s.split("/")[-1])).round(3), show_index=False, disabled=True,
            pagination="local", page_size=12, width=1100)
        self.results[:] = [
            head, legend,
            pn.pane.Markdown("### 1. Composition of each cell\nFraction of the cell's patches in each class (one bar per cell)."),
            pn.pane.Bokeh(self._stacked(comp, classes, gcol)), cell_tab,
            pn.pane.Markdown("### 2. Composition of each group\nMean ± SD of the cell fractions; every dot is one cell."),
            pn.Row(pn.pane.Bokeh(self._group_bars(comp, classes, groups)),
                   pn.pane.DataFrame(self._summary_table(), width=420)),
            pn.pane.Markdown("### 3. Histograms of the cell fractions\nHow many cells have a given fraction of each class, "
                             "groups overlaid."),
            pn.GridBox(*[pn.pane.Bokeh(self._hist(comp, c, groups, gcol)) for c in classes], ncols=3)]

    def _summary_table(self) -> pd.DataFrame:
        t = self._summary.set_index("group").T.astype(object)
        for r in t.index:
            t.loc[r] = [f"{int(v)}" if r in ("cells", "patches") else f"{v:.3f}" for v in t.loc[r]]
        return t

    def _stacked(self, comp: pd.DataFrame, classes: List[str], gcol: Dict[str, str]):
        o = comp.copy()
        o["_grp"] = o["group"].map({g: i for i, g in enumerate(sorted(gcol))})
        sort = ["_grp"] + ([self.sort_by.value] if self.sort_by.value in classes else [])
        o = o.sort_values(sort, kind="stable").reset_index(drop=True)
        o["x"] = np.arange(len(o))
        o["name"] = o["image"].map(lambda s: s.split("/")[-1])
        o["gcolor"] = o["group"].map(gcol)
        src = ColumnDataSource(o)
        fig = figure(width=1100, height=330, tools="pan,wheel_zoom,box_zoom,reset,save", y_range=(0, 1.08),
                     x_range=(-0.7, len(o) - 0.3), toolbar_location="above")
        rs = fig.vbar_stack(classes, x="x", width=0.9, source=src, color=[self._color(c, classes) for c in classes])
        fig.rect("x", 1.04, 0.9, 0.05, source=src, fill_color="gcolor", line_color=None)
        for r, c in zip(rs, classes):
            fig.add_tools(HoverTool(renderers=[r], tooltips=[("cell", "@name"), ("group", "@group"),
                                                             (c, f"@{{{c}}}{{0.0%}}"), ("patches", "@n_patches")]))
        fig.xaxis.visible = False
        fig.yaxis.axis_label = "fraction of patches"
        fig.grid.visible = False
        return fig

    def _group_bars(self, comp: pd.DataFrame, classes: List[str], groups: List[str]):
        factors = [(g or "-", c) for g in groups for c in classes]
        mean = [comp.loc[comp.group == g, c].mean() for g, c in ((g, c) for g in groups for c in classes)]
        sd = [comp.loc[comp.group == g, c].std(ddof=1) if (comp.group == g).sum() > 1 else 0.0
              for g, c in ((g, c) for g in groups for c in classes)]
        bars = ColumnDataSource(dict(x=factors, mean=mean, lo=[max(m - s, 0) for m, s in zip(mean, sd)],
                                     hi=[m + s for m, s in zip(mean, sd)], color=[self._color(c, classes) for _, c in factors],
                                     cls=[c for _, c in factors]))
        dots = pd.concat([pd.DataFrame({"x": [(g or "-", c)] * int((comp.group == g).sum()),
                                        "frac": comp.loc[comp.group == g, c].to_numpy(), "cls": c,
                                        "name": comp.loc[comp.group == g, "image"].map(lambda s: s.split("/")[-1]).to_numpy()})
                          for g in groups for c in classes], ignore_index=True)
        fig = figure(width=720, height=380, x_range=FactorRange(*factors), tools="pan,wheel_zoom,reset,save",
                     toolbar_location="above", y_range=(0, max(0.05, float(dots["frac"].max()) * 1.08)))
        fig.vbar("x", top="mean", width=0.85, source=bars, fill_color="color", fill_alpha=0.75, line_color="#333")
        fig.add_layout(Whisker(source=bars, base="x", upper="hi", lower="lo", line_width=1.5))
        d = fig.scatter(jitter("x", 0.3, range=fig.x_range), "frac", source=ColumnDataSource(dots), size=4, color="#222", alpha=0.45)
        fig.add_tools(HoverTool(renderers=[d], tooltips=[("cell", "@name"), ("class", "@cls"), ("fraction", "@frac{0.0%}")]))
        fig.xaxis.major_label_orientation = 0.9
        fig.xaxis.group_label_orientation = 0
        fig.yaxis.axis_label = "fraction of patches"
        fig.grid.grid_line_alpha = 0.2
        return fig

    def _hist(self, comp: pd.DataFrame, cls: str, groups: List[str], gcol: Dict[str, str]):
        hi = max(0.05, float(comp[cls].max()) * 1.02)
        bins = np.linspace(0, hi, 16)
        fig = figure(width=HIST_PX + 60, height=HIST_PX, title=cls, tools="save", toolbar_location=None,
                     x_range=(0, hi))
        fig.title.text_color = self._color(cls, self._classes)
        for g in groups:
            h, e = np.histogram(comp.loc[comp.group == g, cls], bins=bins)
            fig.quad(top=h, bottom=0, left=e[:-1], right=e[1:], fill_color=gcol[g], fill_alpha=0.55, line_color="white",
                     legend_label=g or "-")
        fig.xaxis.axis_label = "fraction of the cell's patches"
        fig.yaxis.axis_label = "cells"
        fig.xaxis.formatter = __import__("bokeh.models", fromlist=["NumeralTickFormatter"]).NumeralTickFormatter(format="0%")
        fig.legend.label_text_font_size = "10px"
        fig.grid.grid_line_alpha = 0.2
        return fig

    def _on_export(self, _):
        p, ls = self.p, self._ls()
        src, name = self._key()
        base = p.export_path / f"profile_{ls.name}_{src}_{name}"
        try:
            base.parent.mkdir(parents=True, exist_ok=True)
            self._comp.to_csv(f"{base}_cells.csv", index=False)
            self._summary.to_csv(f"{base}_groups.csv", index=False)
        except OSError as exc:
            self.export_msg.object = f"**Could not write** `{base}…`: {exc}"
            return
        self.export_msg.object = f"Saved `{base}_cells.csv` and `{base}_groups.csv`."
