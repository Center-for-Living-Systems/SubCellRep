"""Tab 3: compute and save features (handcrafted, SupCon-AE), then look at their UMAP / PHATE maps.

The heavy work runs in a detached process (``core/jobs.py``); this tab starts it, polls its status file and
draws the embeddings when it finishes.  Jobs survive a page reload: reopening the tab shows their progress.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Optional

import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.plotting import figure

from subcellae.utils.label_colors import classification_label_to_color as FA_COLOR_MAP

from ..core.features import FILTER_TYPES, feature_dir
from ..core.jobs import log_tail, read_status, start_job
from ..core.labels import LABEL_OPTIONS, UNCERTAIN, UNUSED_CLASS, LabelStore
from ..core.project import LabelSet, Project
from .data_tab import AppState

PLOT_PX = 500
UNLABELLED_COLOR = "#9aa0a6"
KINDS = {"handcrafted": "Handcrafted features", "supcon": "SupCon-AE"}


def _parse_list(text: str, cast) -> List:
    vals = [cast(t) for t in re.split(r"[,\s;]+", text.strip()) if t]
    if not vals:
        raise ValueError("empty list")
    return vals


class JobPanel:
    """Start button + progress bar + message + log for one job kind."""

    def __init__(self, kind: str, button_name: str, epochs_in_log: bool = True):
        self.kind = kind
        self.epochs_in_log = epochs_in_log
        self.button = pn.widgets.Button(name=button_name, button_type="primary", width=260)
        self.bar = pn.indicators.Progress(value=0, max=100, width=420, active=False, bar_color="primary",
                                          visible=False)
        self.msg = pn.pane.Markdown("")
        self.log = pn.pane.Markdown("", visible=False, styles={"font-size": "11px", "color": "#555"})
        self.state = ""

    def view(self):
        return pn.Column(self.button, self.bar, self.msg, self.log)

    def show(self, st: dict, log: str):
        state = st.get("state", "")
        self.bar.visible = state in ("running", "done")
        self.bar.active = state == "running"
        frac = float(st.get("progress", 0.0))
        m = re.findall(r"epoch (\d+)/(\d+)", log) if self.epochs_in_log else []
        if state == "running" and m:  # SupCon: the training loop reports epochs only in the log
            frac = 0.1 + 0.8 * int(m[-1][0]) / int(m[-1][1])
        self.bar.value = int(100 * frac)
        icon = {"running": "⏳", "done": "✅", "failed": "❌"}.get(state, "")
        text = st.get("message", "")
        if state == "running" and m:
            text = f"training epoch {m[-1][0]}/{m[-1][1]}"
        self.msg.object = f"{icon} {text}" if state else ""
        self.log.visible = state in ("running", "failed")
        self.log.object = f"```\n{log}\n```" if self.log.visible else ""
        self.button.disabled = state == "running"


class FeaturesTab:
    def __init__(self, state: AppState):
        self.state = state
        self._last_states = {}
        self.view = pn.Column(sizing_mode="stretch_width", max_width=1100)

        self.label_set = pn.widgets.Select(name="Label set", width=200)
        self.annotator = pn.widgets.Select(name="Use labels from", width=200)

        # handcrafted
        self.channels = pn.widgets.CheckBoxGroup(name="Channels", options={}, inline=True)
        self.normalize = pn.widgets.Checkbox(name="Normalise each channel per image (99.9th percentile → 1)", value=True)
        self.f_int = pn.widgets.Checkbox(name="Intensity (11)", value=True)
        self.f_har = pn.widgets.Checkbox(name="Haralick / GLCM texture (13 per distance)", value=True)
        self.distances = pn.widgets.TextInput(name="GLCM distances (px)", value="1, 2, 4", width=160)
        self.levels = pn.widgets.IntInput(name="Grey levels", value=16, start=4, end=64, width=100)
        self.f_fil = pn.widgets.Checkbox(name="Filters (mean + std of each filtered patch)", value=True)
        self.filter_types = pn.widgets.CheckBoxGroup(name="Filter types", options=FILTER_TYPES, value=list(FILTER_TYPES),
                                                     inline=True)
        self.scales = pn.widgets.TextInput(name="Filter scales σ (px)", value="0.3, 0.7, 1.0, 1.6, 3.5", width=220)
        self.n_jobs = pn.widgets.IntInput(name="Parallel workers", value=min(8, os.cpu_count() or 1), start=1,
                                          end=64, width=140)
        self.hand = JobPanel("handcrafted", "Compute & save handcrafted features")
        self.count_info = pn.pane.Markdown("")

        # supcon
        self.sc_epochs = pn.widgets.IntInput(name="Epochs", value=100, start=1, width=100)
        self.sc_latent = pn.widgets.IntInput(name="Latent dim", value=12, start=2, width=100)
        self.sc_unl = pn.widgets.IntInput(name="N unlabelled patches", value=2000, start=0, width=160)
        self.sc_batch = pn.widgets.IntInput(name="Batch size", value=128, start=8, width=110)
        self.sup = JobPanel("supcon", "Train SupCon-AE & save latents")

        self.results = {k: pn.Column(sizing_mode="stretch_width") for k in KINDS}

        self.hand.button.on_click(lambda _: self._start("handcrafted"))
        self.sup.button.on_click(lambda _: self._start("supcon"))
        state.param.watch(self._on_project, "project", onlychanged=False)
        self.label_set.param.watch(lambda e: self._on_set(), "value")
        self.annotator.param.watch(lambda e: self._update_counts(), "value")
        self._on_project(None)
        pn.state.add_periodic_callback(self._poll, period=2000)

    # -- helpers -------------------------------------------------------------
    @property
    def p(self) -> Optional[Project]:
        return self.state.project

    def _ls(self) -> Optional[LabelSet]:
        return self.p.get_label_set(self.label_set.value) if self.p and self.label_set.value else None

    def _on_project(self, _):
        p = self.p
        if p is None or p.validate() or not p.label_sets:
            self.view[:] = [pn.pane.Alert(
                "### Nothing to compute yet\n\nOpen a complete project in the **Data** tab (and make at least "
                "one label set in the **Label** tab) first.", alert_type="warning")]
            return
        self.label_set.options = [ls.name for ls in p.label_sets]
        self.label_set.value = p.active_label_set
        self._build_view()
        self._on_set()

    def _on_set(self):
        ls, p = self._ls(), self.p
        if not ls or not p:
            return
        names = sorted({a for s in p.label_sets for a in LabelStore(p.output_dir, s.name).annotators()}
                       | set(LabelStore(p.output_dir, ls.name).annotators()))
        self.annotator.options = ["(everyone)"] + names
        self.annotator.value = "(everyone)"
        self.channels.options = {f"{c.index}: {c.name}": c.index for c in p.channels}
        self.channels.value = [ls.channel]
        self._update_counts()
        self._last_states = {}
        self._poll()
        for k in KINDS:
            self._load_results(k)

    def _update_counts(self):
        ls, p = self._ls(), self.p
        if not ls or not p:
            return
        who = "" if self.annotator.value in (None, "(everyone)") else self.annotator.value
        df = LabelStore(p.output_dir, ls.name).to_frame(who or None).drop_duplicates(["image", "cx", "cy", "ps"])
        n_cls = df["label"].value_counts().to_dict()
        self.count_info.object = (f"**{len(df)} labelled patches** in label set `{ls.name}` "
                                  f"(channel `{p.channels[ls.channel].name}`): "
                                  + ", ".join(f"{k}: {v}" for k, v in n_cls.items()))

    def _who(self) -> str:
        return "" if self.annotator.value in (None, "(everyone)") else self.annotator.value

    # -- starting jobs ----------------------------------------------------------
    def _start(self, kind: str):
        p, ls = self.p, self._ls()
        panel_ = self.hand if kind == "handcrafted" else self.sup
        if not p or not ls:
            return
        try:
            if kind == "handcrafted":
                if not self.channels.value:
                    raise ValueError("Select at least one channel.")
                if not (self.f_int.value or self.f_har.value or self.f_fil.value):
                    raise ValueError("Select at least one feature group.")
                params = dict(
                    channels=list(self.channels.value), normalize=self.normalize.value, intensity=self.f_int.value,
                    haralick=self.f_har.value, distances=_parse_list(self.distances.value, int),
                    levels=self.levels.value, filters=self.f_fil.value,
                    filter_types=list(self.filter_types.value) or list(FILTER_TYPES),
                    scales=_parse_list(self.scales.value, float),
                    scope="all", annotator=self._who(), n_jobs=self.n_jobs.value)
            else:
                params = dict(channel=ls.channel, n_unlabelled=self.sc_unl.value, epochs=self.sc_epochs.value,
                              latent_dim=self.sc_latent.value, batch_size=self.sc_batch.value,
                              annotator=self._who())
            start_job(p.output_dir, ls.name, kind, params)
        except (ValueError, RuntimeError) as exc:
            panel_.msg.object = f"⚠ {exc}"
            return
        self._poll()

    # -- polling / results ------------------------------------------------------------
    def _poll(self):
        p, ls = self.p, self._ls()
        if not p or not ls:
            return
        for kind, panel_ in (("handcrafted", self.hand), ("supcon", self.sup)):
            st = read_status(p.output_dir, ls.name, kind)
            panel_.show(st, log_tail(p.output_dir, ls.name, kind) if st.get("state") in ("running", "failed") else "")
            prev = self._last_states.get(kind)
            if st.get("state") == "done" and prev == "running":
                self._load_results(kind)
            self._last_states[kind] = st.get("state")

    def _load_results(self, kind: str):
        """Draw UMAP and PHATE of a finished job (nothing if its files are missing)."""
        p, ls = self.p, self._ls()
        col = self.results[kind]
        if not p or not ls:
            return
        fdir = feature_dir(p.output_dir, ls.name)
        figs = []
        for method in ("umap", "phate"):
            f = fdir / f"{kind}_{method}.csv"
            if f.is_file():
                figs.append(self._scatter(pd.read_csv(f).fillna({"label": ""}), method.upper(), ls))
        if not figs:
            col[:] = []
            return
        n = len(pd.read_csv(fdir / f"{kind}_umap.csv", usecols=["x"]))
        col[:] = [pn.pane.Markdown(f"#### {KINDS[kind]}: embeddings of {n} patches "
                                   f"(grey = unlabelled, coloured = labelled; click the legend to hide a class)"),
                  pn.Row(*[pn.pane.Bokeh(f) for f in figs])]

    def _color(self, label: str, ls: LabelSet) -> str:
        palette = [FA_COLOR_MAP[n] for n in LABEL_OPTIONS]
        if label == UNCERTAIN:
            return FA_COLOR_MAP[UNCERTAIN]
        classes = ls.class_names()
        return palette[classes.index(label) % len(palette)] if label in classes else UNLABELLED_COLOR

    def _scatter(self, df: pd.DataFrame, title: str, ls: LabelSet):
        fig = figure(width=PLOT_PX, height=PLOT_PX, title=title, tools="pan,wheel_zoom,box_zoom,reset,save",
                     match_aspect=True)
        fig.axis.visible = False
        fig.grid.visible = False
        df = df.assign(name=df["image"].map(lambda s: Path(s).name))
        unl = df[df["label"] == ""]
        r = fig.scatter("x", "y", source=ColumnDataSource(unl), size=4, color=UNLABELLED_COLOR, alpha=0.35,
                        legend_label="unlabelled")
        renderers = [r]
        for lab in [c for c in ls.class_names() if c != UNUSED_CLASS] + [UNCERTAIN]:
            sub = df[df["label"] == lab]
            if len(sub):
                renderers.append(fig.scatter("x", "y", source=ColumnDataSource(sub), size=8,
                                             color=self._color(lab, ls), line_color="#222", line_width=0.5,
                                             legend_label=f"{lab} ({len(sub)})"))
        fig.add_tools(HoverTool(renderers=renderers, tooltips=[("label", "@label"), ("image", "@name"),
                                                               ("patch", "(@cx, @cy)")]))
        fig.legend.click_policy = "hide"
        fig.legend.label_text_font_size = "10px"
        fig.legend.ncols = 2
        fig.add_layout(fig.legend[0], "below")
        return fig

    # -- layout --------------------------------------------------------------------------------
    def _build_view(self):
        hand = pn.Card(
            pn.pane.Markdown("Features are computed on the **channels** you tick, from the patches of this "
                             "project (same grid as the Label tab). Saved to "
                             "`<project>/features/<label set>/handcrafted.csv`."),
            self.channels, self.normalize,
            pn.Row(self.f_int),
            pn.Row(self.f_har, self.distances, self.levels),
            pn.Row(self.f_fil, self.scales),
            self.filter_types,
            pn.pane.Markdown("Features are computed for **all patches** (labelled and unlabelled)."),
            self.n_jobs,
            self.hand.view(), title="Handcrafted features (intensity, Haralick, filters)", collapsed=False,
            sizing_mode="stretch_width")
        sup = pn.Card(
            pn.pane.Markdown(
                "Trains a supervised-contrastive autoencoder on **all labelled patches plus N randomly chosen "
                "unlabelled ones** (to save time), on the label set's channel, then saves each patch's latent "
                "vector to `supcon.csv`. This takes much longer than the handcrafted features, so run it when "
                "you have labelled enough patches of at least two classes."),
            pn.Row(self.sc_epochs, self.sc_latent, self.sc_unl, self.sc_batch),
            self.sup.view(), title="SupCon-AE (slow)", collapsed=True, sizing_mode="stretch_width")
        self.view[:] = [
            pn.Row(self.label_set, self.annotator),
            self.count_info,
            hand, self.results["handcrafted"], sup, self.results["supcon"]]
