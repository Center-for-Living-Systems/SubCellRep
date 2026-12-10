"""Class finder for the Label tab: cluster the patches (HAC), look at the dendrogram and example patches of each
cluster, name the clusters and copy the names into the label set's class fields.

Needs the handcrafted features (they need no labels); the panel offers to compute them first.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
import panel as pn
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from ..core.features import feature_dir
from ..core.hac import cut_tree_view, load_hac, montage_png
from ..core.jobs import log_tail, read_status, start_job
from ..core.project import LabelSet, Project
from .features_tab import JobPanel

ROW_H = 100
CLUSTER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                  "#bcbd22", "#17becf"]
MAX_CLASSES = 5  # class slots of a label set


class HacPanel:
    def __init__(self, project: Project, label_set: LabelSet, apply_names: Callable[[List[str]], str]):
        """``apply_names(names)`` puts the names into the class fields and returns a message."""
        self.p, self.ls, self._apply = project, label_set, apply_names
        self._data = None
        self._seed = 0
        self._last = {"handcrafted": "", "hac": ""}
        self.feat = JobPanel("handcrafted", "1. Compute handcrafted features (all patches, ~1 min)", epochs_in_log=False)
        self.run = JobPanel("hac", "2. Cluster patches (HAC)", epochs_in_log=False)
        self.feat_info = pn.pane.Markdown("")
        self.k = pn.widgets.IntSlider(name="Number of clusters", start=2, end=10, value=5, width=260, visible=False)
        self.shuffle = pn.widgets.Button(name="Other random examples", width=170, visible=False)
        self.msg = pn.pane.Markdown("")
        self.apply_btn = pn.widgets.Button(name=f"Use these names as class names", button_type="primary", width=220,
                                           visible=False)
        self.body = pn.Column(sizing_mode="stretch_width")
        self.name_inputs: List[pn.widgets.TextInput] = []
        self.feat.button.width = self.run.button.width = 400
        self.feat.button.on_click(lambda _: self._start("handcrafted"))
        self.run.button.on_click(lambda _: self._start("hac"))
        self.k.param.watch(lambda e: self._draw(), "value_throttled")
        self.shuffle.on_click(self._on_shuffle)
        self.apply_btn.on_click(self._on_apply)
        self.view = pn.Column(
            pn.pane.Markdown(
                "**Find classes by clustering.** Patches are grouped by their handcrafted features with "
                "hierarchical clustering (Ward). Cut the tree into *k* clusters, look at the example patches "
                "(top row: most typical, bottom row: random members), merge or split by changing *k*, name the "
                f"clusters and copy the names into the class fields (first {MAX_CLASSES}). Nothing is labelled by this."),
            self.feat_info, self.feat.view(), self.run.view(),
            pn.Row(self.k, pn.Column(pn.Spacer(height=18), self.shuffle)), self.body,
            pn.Row(self.apply_btn), self.msg, visible=False, sizing_mode="stretch_width",
            styles={"border": "1px solid #ccd", "border-radius": "6px", "padding": "6px 12px"})
        self._cb = None

    # -- show / hide -------------------------------------------------------------------
    def set_visible(self, on: bool):
        self.view.visible = on
        if on:
            self._refresh()
            if self._cb is None:
                self._cb = pn.state.add_periodic_callback(self._poll, period=2000)
        elif self._cb is not None:
            self._cb.stop()
            self._cb = None

    def _refresh(self):
        have = (feature_dir(self.p.output_dir, self.ls.name) / "handcrafted.csv").is_file()
        self.feat_info.object = ("Handcrafted features found." if have else
                                 "⚠ No handcrafted features for this label set yet: compute them first (needs no labels).")
        self.feat.button.disabled = have or self.feat.button.disabled
        self.run.button.disabled = not have or self.run.button.disabled
        self._data = load_hac(self.p.output_dir, self.ls.name)
        self._poll()
        self._draw()

    def _start(self, kind: str):
        try:
            params = dict(channels=[self.ls.channel], scope="all") if kind == "handcrafted" else {}
            start_job(self.p.output_dir, self.ls.name, kind, params)
        except RuntimeError as exc:
            (self.feat if kind == "handcrafted" else self.run).msg.object = f"⚠ {exc}"
            return
        self._poll()

    def _poll(self):
        for kind, jp in (("handcrafted", self.feat), ("hac", self.run)):
            st = read_status(self.p.output_dir, self.ls.name, kind)
            jp.show(st, log_tail(self.p.output_dir, self.ls.name, kind) if st.get("state") in ("running", "failed") else "")
            finished = st.get("state") == "done" and self._last[kind] == "running"
            self._last[kind] = st.get("state", "")
            if finished:
                if kind == "handcrafted":
                    self._refresh()
                    self._start("hac")  # features were the only missing piece: go on to the clustering
                else:
                    self._data = load_hac(self.p.output_dir, self.ls.name)
                    self._draw()
        have = (feature_dir(self.p.output_dir, self.ls.name) / "handcrafted.csv").is_file()
        busy = any(read_status(self.p.output_dir, self.ls.name, k).get("state") == "running" for k in ("handcrafted", "hac"))
        self.feat.button.disabled = have or busy
        self.run.button.disabled = not have or busy
        self.run.button.name = "2. Cluster patches again (new random subset)" if self._data else "2. Cluster patches (HAC)"

    # -- drawing -----------------------------------------------------------------------
    def _on_shuffle(self, _):
        self._seed += 1
        self._draw()

    def _draw(self):
        if self._data is None:
            self.body[:] = []
            for w in (self.k, self.shuffle, self.apply_btn):
                w.visible = False
            return
        Z, emb, thumbs, keys, xy = self._data
        for w in (self.k, self.shuffle, self.apply_btn):
            w.visible = True
        k = int(self.k.value)
        old = [w.value_input or w.value for w in self.name_inputs]
        view = cut_tree_view(Z, emb, k, seed=self._seed)
        cl = view["clusters"]
        self.name_inputs = [pn.widgets.TextInput(value=(old[i] if i < len(old) and old[i] else f"Cluster {i + 1}"),
                                                 width=150, margin=(30, 5, 0, 5)) for i in range(len(cl))]
        rows = []
        for i, c in enumerate(cl):
            col = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
            chip = pn.pane.HTML(f'<div style="background:{col};color:white;border-radius:4px;padding:2px 6px;'
                                f'margin-top:30px;width:56px;text-align:center;">{i + 1}<br>n={len(c["members"])}</div>', width=70)
            png = pn.pane.PNG(montage_png(thumbs, [c["typical"], c["random"]]), height=ROW_H - 4, margin=0)
            rows.append(pn.Row(chip, self.name_inputs[i], png, height=ROW_H, margin=0))
        self.body[:] = [pn.Row(pn.pane.Bokeh(self._dendrogram(view, len(cl)), margin=0),
                               pn.Column(*rows, margin=0, styles={"gap": "0px"}),
                               self._umap(cl, xy, len(cl)))]

    def _dendrogram(self, view, n: int):
        dmax = max(max(d) for d in view["dcoord"]) if view["dcoord"] else 1.0
        fig = figure(width=260, height=n * ROW_H + 30, x_range=(dmax * 1.05, 0), y_range=(n * 10, 0), toolbar_location=None,
                     min_border_top=0, min_border_bottom=30, min_border_left=5, min_border_right=0, tools="")
        fig.multi_line(xs=view["dcoord"], ys=view["icoord"], line_color="#444", line_width=2)
        fig.scatter([0] * n, [5 + 10 * j for j in range(n)], size=14,
                    color=[CLUSTER_COLORS[j % len(CLUSTER_COLORS)] for j in range(n)])
        fig.yaxis.visible = False
        fig.xaxis.axis_label = "Ward distance"
        fig.grid.visible = False
        fig.outline_line_color = None
        return fig

    def _umap(self, clusters, xy, n: int):
        if xy is None:
            return pn.pane.Markdown("*UMAP missing for this run: press “Cluster patches again”.*", width=300)
        lab = np.zeros(len(xy), dtype=int)
        for i, c in enumerate(clusters):
            lab[c["members"]] = i
        side = max(n * ROW_H + 30, 300)
        fig = figure(width=side, height=side, toolbar_location=None, tools="", title="UMAP (colour = cluster)")
        fig.scatter(xy[:, 0], xy[:, 1], size=4, alpha=0.7, line_color=None,
                    color=[CLUSTER_COLORS[j % len(CLUSTER_COLORS)] for j in lab])
        fig.axis.visible = False
        fig.grid.visible = False
        return pn.pane.Bokeh(fig, margin=0)

    def _on_apply(self, _):
        names = [(w.value_input or w.value or "").strip() for w in self.name_inputs]
        if any(not n for n in names):
            self.msg.object = "Give every cluster a name."
            return
        if len(set(names)) != len(names):
            self.msg.object = "Cluster names must be unique."
            return
        self.msg.object = self._apply(names[:MAX_CLASSES]) + (
            f" Only the first {MAX_CLASSES} clusters fit the class fields; reduce *k* to {MAX_CLASSES} to use all."
            if len(names) > MAX_CLASSES else "")
