"""Tab 4: cross-validate classifiers on the labels, then train the final models used by the Predict step.

Three sources (handcrafted features, SupCon-AE latents, direct CNN) with their model choices.  Each "Run" button
starts a detached job (``core/jobs.py``) that does k-fold CV for every ticked model and then fits one final model
on all labels.  Results (table, confusion matrix, per-fold scores) are read from ``<project>/models/<label set>/``.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper
from bokeh.plotting import figure

from ..core.features import feature_dir
from ..core.jobs import log_tail, read_status, start_job
from ..core.labels import LabelStore
from ..core.project import LabelSet, Project
from ..core.train import CNN_MODELS, FEATURE_MODELS, SOURCES, list_summaries
from .data_tab import AppState
from .features_tab import JobPanel

CM_PX = 520


class TrainTab:
    def __init__(self, state: AppState):
        self.state = state
        self._last_states: Dict[str, str] = {}
        self.view = pn.Column(sizing_mode="stretch_width", max_width=1100)

        self.label_set = pn.widgets.Select(name="Label set", width=200)
        self.annotator = pn.widgets.Select(name="Use labels from", width=200)
        self.n_folds = pn.widgets.IntInput(name="CV folds", value=5, start=2, end=10, width=100)
        self.grouped = pn.widgets.Checkbox(name="Keep the patches of an image together in one fold", value=True)
        self.seed = pn.widgets.IntInput(name="Seed", value=0, start=0, width=90)
        self.count_info = pn.pane.Markdown("")

        self.models = {
            "handcrafted": pn.widgets.CheckBoxGroup(options={v: k for k, v in FEATURE_MODELS.items()},
                                                    value=list(FEATURE_MODELS), inline=True),
            "supcon": pn.widgets.CheckBoxGroup(options={v: k for k, v in FEATURE_MODELS.items()},
                                               value=list(FEATURE_MODELS), inline=True),
            "cnn": pn.widgets.CheckBoxGroup(options={v: k for k, v in CNN_MODELS.items()},
                                            value=list(CNN_MODELS), inline=True),
        }
        self.epochs = pn.widgets.IntInput(name="Epochs", value=40, start=1, width=90)
        self.img_size = pn.widgets.Select(name="Input size (px)", options=[32, 64, 96, 128], value=64, width=120)
        self.lr = pn.widgets.FloatInput(name="Learning rate", value=5e-4, step=1e-4, width=120)
        self.pretrained = pn.widgets.Checkbox(name="ImageNet-pretrained weights", value=True)
        self.n_jobs = pn.widgets.IntInput(name="Parallel workers", value=min(8, os.cpu_count() or 1), start=1,
                                          end=64, width=130)
        self.feat_info = {k: pn.pane.Markdown("") for k in ("handcrafted", "supcon")}
        self.panels = {k: JobPanel(f"train_{k}", "Cross-validate & train final model", epochs_in_log=False)
                       for k in SOURCES}

        self.results = pn.Column(sizing_mode="stretch_width")
        self.run_select = pn.widgets.Select(name="Show confusion matrix of", width=360)
        self.detail = pn.Column(sizing_mode="stretch_width")
        self._summaries: Dict[str, dict] = {}

        for k in SOURCES:
            self.panels[k].button.on_click(lambda _, k=k: self._start(k))
        state.param.watch(self._on_project, "project", onlychanged=False)
        self.label_set.param.watch(lambda e: self._on_set(), "value")
        self.annotator.param.watch(lambda e: self._update_counts(), "value")
        self.run_select.param.watch(lambda e: self._show_detail(), "value")
        self._on_project(None)
        pn.state.add_periodic_callback(self._poll, period=2000)

    # -- helpers --------------------------------------------------------------
    @property
    def p(self) -> Optional[Project]:
        return self.state.project

    def _ls(self) -> Optional[LabelSet]:
        return self.p.get_label_set(self.label_set.value) if self.p and self.label_set.value else None

    def _who(self) -> str:
        return "" if self.annotator.value in (None, "(everyone)") else self.annotator.value

    def _on_project(self, _):
        p = self.p
        if p is None or p.validate() or not p.label_sets:
            self.view[:] = [pn.pane.Alert(
                "### Nothing to train yet\n\nOpen a complete project in the **Data** tab, label some patches in "
                "the **Label** tab and compute features in the **Features** tab first.", alert_type="warning")]
            return
        self.label_set.options = [ls.name for ls in p.label_sets]
        self.label_set.value = p.active_label_set
        self._build_view()
        self._on_set()

    def _on_set(self):
        ls, p = self._ls(), self.p
        if not ls or not p:
            return
        names = sorted(LabelStore(p.output_dir, ls.name).annotators())
        self.annotator.options = ["(everyone)"] + names
        self.annotator.value = "(everyone)"
        self._update_counts()
        for k in self.feat_info:
            f = feature_dir(p.output_dir, ls.name) / f"{k}.csv"
            self.feat_info[k].object = (f"Features: `{f.name}` found." if f.is_file() else
                                        f"⚠ `{f.name}` not found: compute it in the **Features** tab first.")
        self._last_states = {}
        self._poll()
        self._load_results()

    def _update_counts(self):
        ls, p = self._ls(), self.p
        if not ls or not p:
            return
        df = LabelStore(p.output_dir, ls.name).to_frame(self._who() or None).drop_duplicates(["image", "cx", "cy", "ps"])
        used = set(ls.class_names()) - {"/"}
        n_cls = df[df["label"].isin(used)]["label"].value_counts()
        self.count_info.object = (f"**{int(n_cls.sum())} labelled patches** usable for training in `{ls.name}`: "
                                  + ", ".join(f"{k}: {v}" for k, v in n_cls.items())
                                  + f".  Classes with fewer than {self.n_folds.value} labels are left out of the CV.")

    # -- jobs ------------------------------------------------------------------------
    def _start(self, source: str):
        p, ls = self.p, self._ls()
        panel_ = self.panels[source]
        if not p or not ls:
            return
        try:
            models = list(self.models[source].value)
            if not models:
                raise ValueError("Tick at least one model.")
            params = dict(models=models, n_folds=self.n_folds.value, group_by_image=self.grouped.value,
                          annotator=self._who(), seed=self.seed.value, n_jobs=self.n_jobs.value)
            if source == "cnn":
                params.update(epochs=self.epochs.value, img_size=int(self.img_size.value), lr=self.lr.value,
                              pretrained=self.pretrained.value)
            start_job(p.output_dir, ls.name, f"train_{source}", params)
        except (ValueError, RuntimeError) as exc:
            panel_.msg.object = f"⚠ {exc}"
            return
        self._poll()

    def _poll(self):
        p, ls = self.p, self._ls()
        if not p or not ls:
            return
        for source, panel_ in self.panels.items():
            kind = f"train_{source}"
            st = read_status(p.output_dir, ls.name, kind)
            panel_.show(st, log_tail(p.output_dir, ls.name, kind) if st.get("state") in ("running", "failed") else "")
            prev = self._last_states.get(kind)
            if st.get("state") == "running" or (st.get("state") == "done" and prev == "running"):
                self._load_results()  # models finish one by one: show them as they appear
            self._last_states[kind] = st.get("state")

    # -- results ---------------------------------------------------------------------
    def _load_results(self):
        p, ls = self.p, self._ls()
        if not p or not ls:
            return
        sums = list_summaries(p.output_dir, ls.name)
        self._summaries = {f"{s['source']}/{s['model']}": s for s in sums}
        if not sums:
            self.results[:] = [pn.pane.Markdown("*No finished runs yet.*")]
            self.detail[:] = []
            return
        order = {k: i for i, k in enumerate(SOURCES)}
        sums.sort(key=lambda s: (order.get(s["source"], 9), s["model"]))
        df = pd.DataFrame([{
            "Source": SOURCES[s["source"]], "Model": s["label"], "Patches": s["n"], "Folds": s["n_folds"],
            "Balanced accuracy": f"{s['balanced_accuracy']:.3f} ± {s['fold_std']:.3f}",
            "Accuracy": f"{s['accuracy']:.3f}", "Macro F1": f"{s['macro_f1']:.3f}",
            "Final model": "✅ " + s["finished"].replace("T", " ") if s.get("final_model") else "—"} for s in sums])
        notes = ["Balanced accuracy = mean recall over classes (± standard deviation over the folds). "
                 "Final models were trained on all labels and are what the Predict step uses."]
        if any(s["source"] == "supcon" for s in sums):
            notes.append("⚠ SupCon-AE latents were learned **using the labels** of all labelled patches, including the "
                         "ones in each test fold, so the SupCon CV scores are optimistic. Handcrafted and CNN scores "
                         "do not have this problem.")
        self.results[:] = [pn.pane.Markdown("### Cross-validation results"), pn.pane.DataFrame(df, index=False, escape=False),
                           *[pn.pane.Markdown(f"*{n}*") for n in notes], self.run_select, self.detail]
        keys = [f"{s['source']}/{s['model']}" for s in sums]
        cur = self.run_select.value
        self.run_select.options = {f"{SOURCES[s['source']]} – {s['label']}": f"{s['source']}/{s['model']}" for s in sums}
        self.run_select.value = cur if cur in keys else keys[0]
        self._show_detail()

    def _show_detail(self):
        s = self._summaries.get(self.run_select.value)
        if not s:
            self.detail[:] = []
            return
        classes = s["classes"]
        cm = np.array(s["confusion"], dtype=float)
        rec = pd.DataFrame({"Class": classes, "Patches": s["per_class_n"],
                            "Recall": [f"{r:.2f}" for r in s["per_class_recall"]]})
        folds = pd.DataFrame({"Fold": [str(i + 1) for i in range(len(s["fold_balanced_accuracy"]))],
                              "Balanced accuracy": [f"{v:.3f}" for v in s["fold_balanced_accuracy"]]})
        info = (f"{s['n']} labelled patches, {s['n_folds']}-fold CV "
                f"({'grouped by image' if s['grouped_by_image'] else 'random'}), seed {s['seed']}."
                + (f" Left out (too few labels): {', '.join(s['dropped_classes'])}." if s["dropped_classes"] else "")
                + (f" {s['n_missing']} labelled patches had no features." if s.get("n_missing") else ""))
        self.detail[:] = [pn.pane.Markdown(f"#### {SOURCES[s['source']]} – {s['label']}\n{info}"),
                          pn.Row(pn.pane.Bokeh(self._confusion(cm, classes)),
                                 pn.Column(pn.pane.Markdown("**Per class**"), pn.pane.DataFrame(rec, index=False),
                                           pn.pane.Markdown("**Per fold**"), pn.pane.DataFrame(folds, index=False)))]

    def _confusion(self, cm: np.ndarray, classes):
        k = len(classes)
        rows = cm.sum(axis=1, keepdims=True)
        frac = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
        xs, ys = np.meshgrid(classes, classes)  # x = predicted, y = true
        src = ColumnDataSource(dict(pred=xs.ravel(), true=ys.ravel(), n=cm.ravel().astype(int), frac=frac.ravel(),
                                    text=[f"{int(n)}\n{100 * f:.0f}%" for n, f in zip(cm.ravel(), frac.ravel())],
                                    tcolor=["white" if f > 0.55 else "#222" for f in frac.ravel()]))
        fig = figure(width=CM_PX, height=CM_PX, x_range=list(classes), y_range=list(reversed(classes)),
                     title="Confusion matrix (rows: true class, % of the row)", tools="save", toolbar_location="above",
                     x_axis_location="above")
        fig.rect("pred", "true", 1, 1, source=src, line_color="white",
                 fill_color={"field": "frac", "transform": LinearColorMapper(palette=[
                     "#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"],
                     low=0, high=1)})
        fig.text("pred", "true", text="text", source=src, text_align="center", text_baseline="middle",
                 text_color="tcolor", text_font_size="12px")
        fig.xaxis.major_label_orientation = 0.6
        fig.xaxis.axis_label = "predicted"
        fig.yaxis.axis_label = "true"
        fig.grid.visible = False
        fig.add_tools(HoverTool(tooltips=[("true", "@true"), ("predicted", "@pred"), ("patches", "@n"),
                                          ("% of true class", "@frac{0%}")]))
        return fig

    # -- layout ---------------------------------------------------------------------------------
    def _build_view(self):
        common = pn.Row(self.n_folds, self.seed, pn.Column(pn.Spacer(height=22), self.grouped), self.n_jobs)
        hand = pn.Card(
            self.feat_info["handcrafted"], self.models["handcrafted"], self.panels["handcrafted"].view(),
            title="1. Handcrafted-feature classifiers", collapsed=False, sizing_mode="stretch_width")
        sup = pn.Card(
            self.feat_info["supcon"], self.models["supcon"], self.panels["supcon"].view(),
            title="2. SupCon-AE-feature classifiers", collapsed=False, sizing_mode="stretch_width")
        cnn = pn.Card(
            pn.pane.Markdown("Trains a CNN end to end on the label set's channel (single-channel patches, "
                             "augmented by flips and rotations). Needs a GPU for reasonable speed."),
            self.models["cnn"], pn.Row(self.epochs, self.img_size, self.lr, pn.Column(pn.Spacer(height=22), self.pretrained)),
            self.panels["cnn"].view(), title="3. Direct CNN", collapsed=False, sizing_mode="stretch_width")
        self.view[:] = [
            pn.Row(self.label_set, self.annotator), self.count_info,
            pn.pane.Markdown("Every run does **k-fold cross-validation** (confusion matrix from the out-of-fold "
                             "predictions) and then trains the **final model on all labels** for the Predict step."),
            common, hand, sup, cnn, self.results]
