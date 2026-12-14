"""Tab 2: patch labelling straight from the raw images of a project.

Same interaction as scripts/label_patches.py: pick an active label, click a patch box to
assign it, double-click to remove.  Differences: patches are generated on the fly from the
raw image (cell mask + grid, as in patchprep) and every click is saved to the project.
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import panel as pn
from bokeh.events import DoubleTap, Tap
from bokeh.models import ColumnDataSource, LinearColorMapper, Range1d
from bokeh.palettes import gray as _bk_gray
from bokeh.plotting import figure

from subcellae.utils.label_colors import classification_label_to_color as FA_COLOR_MAP

from ..core.labels import HAC_ANNOTATOR, LABEL_OPTIONS, UNCERTAIN, UNUSED_CLASS, LabelStore, migrate_legacy_labels
from ..core.patches import (random_patch_rows, candidate_patches, cell_mask, crop_patch, display_scale,
                            load_image, to_uint8)
from ..core.project import LabelSet, Project, generic_classes, safe_set_name
from ..core.scan import group_of, list_files
from .data_tab import AppState
from .hac_panel import HacPanel

GRAY256 = _bk_gray(256)
UNLABELED_COLOR = "#555555"
CANVAS_PX, SIDE_PX, THUMB_PX = 560, 260, 125
AUTO_SEG = "auto (cell mask, else marker)"


def _empty_rects() -> dict:
    return dict(x=[], y=[], width=[], height=[], fill_color=[], fill_alpha=[], line_color=[])


def _img_data(arr: np.ndarray) -> dict:
    h, w = arr.shape
    return dict(image=[arr], x=[0], y=[0], dw=[w], dh=[h])


class Labeller:
    """The labelling UI for one project (rebuilt when the project changes)."""

    def __init__(self, project: Project, label_set: LabelSet, start_image: Optional[str] = None,
                 head: Optional[list] = None, cards: Optional[list] = None):
        """``head`` goes above the controls (left), ``cards`` above the built-in cards (right column)."""
        self._head, self._cards = head or [], cards or []
        self.p = project
        self.label_set = label_set
        self.store = LabelStore(project.output_dir, label_set.name)
        self.classes = label_set.class_names()
        self.files = list_files(project.input_dir, project.file_type, project.recursive)
        self.ch_names = [c.name or f"ch{c.index}" for c in project.channels]
        self.main_ch = label_set.channel
        self.side_chs = [i for i in range(len(self.ch_names)) if i != self.main_ch]

        self.img: Optional[np.ndarray] = None       # (C, H, W) float32
        self.disp: list[np.ndarray] = []            # per-channel uint8 display images
        self.hi: list[float] = []                   # per-channel white point
        self.patches = pd.DataFrame(columns=["cx", "cy", "x_c", "y_c", "ps"])
        self.labels: dict = {}                      # (cx, cy, ps) -> label for current image/annotator
        self.relpath = ""
        self.required: np.ndarray = np.array([], dtype=int)  # rows of self.patches flagged for annotation
        self._remind_image = ""
        self._pending: dict = {}                    # image -> flagged patches still unlabelled when left

        self._build_widgets()
        self._build_figures()
        self._build_layout()
        if not self.files:
            self._set_status("No images found in the project's input folder.", "danger")
            return
        self.image_select.value = start_image if start_image in self.files else self.files[0]
        self._load(self.image_select.value)

    # -- widgets ---------------------------------------------------------
    def _build_widgets(self):
        s = self.p.patch
        self.annotator = pn.widgets.TextInput(name="Annotator", placeholder="your name", width=170)
        self.image_select = pn.widgets.Select(
            name="Image", width=470, options=self._image_options())
        self.prev_btn = pn.widgets.Button(name="◀", width=45)
        self.next_btn = pn.widgets.Button(name="▶", width=45)
        self.bad_btn = pn.widgets.Toggle(name="Don't use this image", button_type="danger", width=190)
        self.bad_btn.param.watch(self._on_bad_toggle, "value")
        self.label_group = pn.widgets.RadioButtonGroup(
            options=self._button_options(), value=self.classes[self._first_used()], button_type="default")
        self._style_buttons()
        self.class_inputs = [pn.widgets.TextInput(name=f"Class {i + 1}", value=n, width=150)
                             for i, n in enumerate(self.classes)]
        self.class_colors = [pn.widgets.ColorPicker(name="Colour", value=c, width=70)
                             for c in self.label_set.slot_colors(len(self.classes))]
        for i, cp in enumerate(self.class_colors):
            cp.param.watch(lambda e, i=i: self._on_color(i, e.new), "value")
        self.color_reset = pn.widgets.Button(name="Reset colours", width=110)
        self.color_reset.on_click(self._on_color_reset)
        self.class_apply = pn.widgets.Button(name="Apply class names", button_type="primary", width=160)
        self.imp_file = pn.widgets.Select(name="CSV in the project folder", options=self._import_files(), width=330)
        self.imp_btn = pn.widgets.Button(name="Import into this label set", button_type="primary", width=210)
        self.imp_refresh = pn.widgets.Button(name="↻", width=40)
        self.imp_msg = pn.pane.Markdown("")
        self.imp_map = pn.Column(visible=False)
        self.imp_go = pn.widgets.Button(name="Import with this mapping", button_type="success", width=210)
        self.imp_go.on_click(self._on_import_mapped)
        self.imp_btn.on_click(self._on_import)
        self.imp_refresh.on_click(lambda _: setattr(self.imp_file, "options", self._import_files()))
        self.unsure_btn = pn.widgets.Button(name="Uncertain…", button_type="warning", width=130, disabled=True)
        self.unsure_boxes = pn.widgets.CheckBoxGroup(name="Which classes are you unsure between?", options=[],
                                                      inline=False)
        self.unsure_submit = pn.widgets.Button(name="Submit", button_type="primary", width=90)
        self.unsure_cancel = pn.widgets.Button(name="Cancel", width=90)
        self.unsure_panel = pn.Column(
            pn.pane.HTML("<b>I am not sure.</b> Tick every class this patch could be:"), self.unsure_boxes,
            pn.Row(self.unsure_submit, self.unsure_cancel), visible=False,
            styles={"border": "1px solid #c80", "border-radius": "6px", "padding": "6px 10px"})
        self._tap_prev = None  # (key, label, unsure) of the selected patch before the last tap overwrote it
        self.unsure_btn.on_click(self._on_unsure_open)
        self.unsure_submit.on_click(self._on_unsure_submit)
        self.unsure_cancel.on_click(self._on_unsure_cancel)
        self.class_delete = pn.widgets.Checkbox(name="Allow deleting the saved labels of classes I switch off (/)")
        self.class_msg = pn.pane.Markdown("")
        self.hac = HacPanel(self.p, self.label_set, self._fill_class_names, self._save_hac_labels)
        self.hac_show = pn.widgets.Checkbox(name="Find classes by clustering (HAC)…", value=False)
        self.hac_show.param.watch(lambda e: self.hac.set_visible(e.new), "value")
        self.count_md = pn.pane.Markdown("")
        self.remind_msg = pn.pane.Alert("", alert_type="warning", visible=False, margin=(5, 10), width=740)
        self.remind_back = pn.widgets.Button(name="Go back to finish", button_type="warning", width=150, visible=False)
        self.remind_hide = pn.widgets.Button(name="Dismiss", width=90, visible=False)
        self.remind_back.on_click(self._on_remind_back)
        self.remind_hide.on_click(lambda _: self._set_reminder(None))
        self.export_btn = pn.widgets.Button(name="Export CSV", button_type="success", width=110)
        self.status = pn.pane.HTML(
            '<i style="color:#888;">Enter your name, select a label, then click a patch.</i>',
            sizing_mode="stretch_width")

        seg_opts = {AUTO_SEG: None, **{n: i for i, n in enumerate(self.ch_names)}}
        self.f_ps = pn.widgets.IntInput(name="Patch size (px, set in Data tab)", value=s.patch_size,
                                        disabled=True, width=200)
        self.f_ratio = pn.widgets.FloatInput(name="Mask ratio (this label set)", value=self.p.patch_for(self.label_set).mask_ratio, start=0, end=1, step=0.05, width=150)
        self.f_pad = pn.widgets.IntInput(name="Pad (px)", value=s.pad_size, start=0, width=100)
        self.f_seg = pn.widgets.Select(name="Segmentation channel", options=seg_opts, value=s.seg_channel, width=230)
        self.f_thr = pn.widgets.FloatInput(name="Seg threshold", value=s.seg_threshold, step=0.01, width=120)
        self.f_close = pn.widgets.IntInput(name="Closing radius", value=s.seg_close_size, start=0, width=110)
        self.f_min = pn.widgets.IntInput(name="Min cell area (px²)", value=s.seg_min_size_final, start=0, width=150)
        self.f_rand = pn.widgets.FloatInput(name="Random annotation (% of patches / image, 0 = off)",
                                            value=s.random_pct, start=0, end=100, step=0.5, width=250)
        self.f_apply = pn.widgets.Button(name="Apply & recompute", button_type="primary", width=160)
        self.show_mask = pn.widgets.Checkbox(name="Show cell mask", value=False)
        self.contrast = pn.widgets.Select(name="Thumbnail contrast", options=["image", "per patch"],
                                          value="image", width=150)

        self.image_select.param.watch(lambda e: self._load(e.new), "value")
        self.prev_btn.on_click(lambda _: self._step(-1))
        self.next_btn.on_click(lambda _: self._step(+1))
        # value_input updates on every keystroke; value only on Enter/blur
        self.annotator.param.watch(lambda *e: self._reload_labels(), ["value", "value_input"])
        self.export_btn.on_click(self._on_export)
        self.f_apply.on_click(self._on_apply)
        self.class_apply.on_click(self._on_rename_classes)
        self.show_mask.param.watch(self._on_show_mask, "value")
        self.contrast.param.watch(lambda e: self._show_patch(self._sel_row), "value")

    # -- figures ---------------------------------------------------------
    def _build_figures(self):
        def lin():
            return LinearColorMapper(palette=GRAY256, low=0, high=255)

        self.img_src = ColumnDataSource(_img_data(np.zeros((8, 8), np.uint8)))
        self.mask_src = ColumnDataSource(_img_data(np.zeros((8, 8), np.uint8)))
        self.rects_src = ColumnDataSource(_empty_rects())
        self.sel_src = ColumnDataSource(dict(x=[], y=[], width=[], height=[]))

        # y axis runs top-down so image rows need no flipping and rect coords = pixel coords
        self.canvas = figure(width=CANVAS_PX, height=CANVAS_PX, x_range=Range1d(0, 8), y_range=Range1d(8, 0),
                             tools="pan,wheel_zoom,reset,tap", toolbar_location="above",
                             title=self.ch_names[self.main_ch], match_aspect=True)
        self.canvas.image("image", source=self.img_src, x="x", y="y", dw="dw", dh="dh", color_mapper=lin())
        mask_cm = LinearColorMapper(palette=["#00000000", "#ffcc0050", "#ffcc0050"], low=0, high=2)
        self.mask_glyph = self.canvas.image("image", source=self.mask_src, x="x", y="y", dw="dw", dh="dh",
                                            color_mapper=mask_cm, visible=False)
        self.canvas.rect("x", "y", "width", "height", source=self.rects_src, fill_color="fill_color",
                         fill_alpha="fill_alpha", line_color="line_color", line_width=1.5,
                         nonselection_fill_color="fill_color", nonselection_fill_alpha="fill_alpha",
                         nonselection_line_color="line_color", nonselection_line_alpha=1.0)
        self.req_src = ColumnDataSource(dict(x=[], y=[], width=[], height=[], line_width=[]))
        self.canvas.rect("x", "y", "width", "height", source=self.req_src, fill_alpha=0, line_color="#ffd400",
                         line_width="line_width")
        self.canvas.rect("x", "y", "width", "height", source=self.sel_src, fill_alpha=0,
                         line_color="white", line_width=2.8)
        self.canvas.on_event(Tap, self._on_tap)
        self.canvas.on_event(DoubleTap, self._on_doubletap)

        self.side_srcs, self.side_figs = [], []
        for ci in self.side_chs:
            src = ColumnDataSource(_img_data(np.zeros((8, 8), np.uint8)))
            fig = figure(width=SIDE_PX, height=SIDE_PX, x_range=self.canvas.x_range, y_range=self.canvas.y_range,
                         tools="", toolbar_location=None, title=self.ch_names[ci], match_aspect=True)
            fig.image("image", source=src, x="x", y="y", dw="dw", dh="dh", color_mapper=lin())
            fig.rect("x", "y", "width", "height", source=self.rects_src, fill_alpha=0, line_color="line_color",
                     line_width=0.6, line_alpha=0.8, nonselection_fill_alpha=0,
                     nonselection_line_color="line_color", nonselection_line_alpha=0.8)
            fig.rect("x", "y", "width", "height", source=self.sel_src, fill_alpha=0, line_color="white", line_width=1.5)
            self.side_srcs.append(src)
            self.side_figs.append(fig)

        ps = self.p.patch.patch_size
        self.thumb_srcs, self.thumb_figs = [], []
        for ci, name in enumerate(self.ch_names):
            src = ColumnDataSource(_img_data(np.zeros((ps, ps), np.uint8)))
            fig = figure(width=THUMB_PX, height=THUMB_PX + 25, x_range=Range1d(0, ps), y_range=Range1d(ps, 0),
                         title=name, tools="", toolbar_location=None)
            fig.image("image", source=src, x="x", y="y", dw="dw", dh="dh", color_mapper=lin())
            fig.axis.visible = False
            self.thumb_srcs.append(src)
            self.thumb_figs.append(fig)
        self._sel_row: Optional[int] = None

    def _build_layout(self):
        settings = pn.Card(
            pn.FlexBox(self.f_ps, self.f_ratio, self.f_pad, self.f_seg, self.f_thr, self.f_close, self.f_min,
                       self.f_rand, self.f_apply),
            pn.pane.Markdown("Patches are generated on the fly: segment the cell, lay a stride-`patch size` grid, "
                             "keep patches passing the three nested mask-coverage tests (as in patchprep). "
                             "Labels are keyed by patch position, so changing only the segmentation settings "
                             "keeps existing labels. The **mask ratio** (minimum fraction of a patch that lies on the "
                             "cell, e.g. 0.8 for >= 80 %) belongs to this label set; recompute its features after "
                             "changing it."),
            title="Patch & segmentation settings", collapsed=True, width=560)
        importer = pn.Card(
            pn.Row(self.imp_file, pn.Column(pn.Spacer(height=18), self.imp_refresh)), self.imp_btn,
            pn.pane.Markdown("Reads a CSV with columns `image, cx, cy, ps, label` (and optionally `annotator`), "
                             "e.g. made by `scripts/convert_patch_labels_to_gui.py`. Labels must be class names "
                             "of this label set. A patch already labelled by the same annotator is overwritten."),
            self.imp_map, self.imp_msg, title="Import labels from a CSV", collapsed=True, width=560)
        classes = pn.Card(
            pn.FlexBox(*[pn.Row(w, c, margin=0) for w, c in zip(self.class_inputs, self.class_colors)]),
            pn.Row(self.class_apply, self.color_reset), self.class_delete,
            pn.pane.Markdown("Class names belong to this label set. Renaming also renames the labels already "
                             "saved (all annotators). The colour of each class is set by the colour box next to its name "
                             "(default: blue, orange, green, red, purple by position). Type `/` to switch a class off "
                             "(its button is hidden)."),
            self.hac_show, self.class_msg, title="Class names for this label set", collapsed=True, width=560)
        right = pn.Column(
            pn.Row(self.unsure_btn, pn.pane.HTML("<i style='color:#666;'>not sure about the selected patch?</i>")),
            self.unsure_panel,
            pn.pane.HTML("<b>Other channels (linked view)</b>"),
            pn.GridBox(*[pn.pane.Bokeh(f) for f in self.side_figs], ncols=2),
            pn.pane.HTML("<b>Selected patch — all channels</b>"),
            pn.GridBox(*[pn.pane.Bokeh(f) for f in self.thumb_figs], ncols=4),
            self.contrast)
        left = pn.Column(
            *self._head,
            pn.Row(self.annotator, self.image_select,
                   pn.Column(pn.Spacer(height=18), pn.Row(self.prev_btn, self.next_btn))),
            pn.Row(pn.pane.HTML('<b style="line-height:2.2;">Active label:</b>', width=100), self.label_group,
                   pn.Spacer(width=15), self.bad_btn),
            pn.Row(self.count_md, pn.Spacer(width=20), self.export_btn, pn.Spacer(width=10), self.show_mask),
            self.status, self.remind_msg, pn.Row(self.remind_back, self.remind_hide), width=780)
        cards = pn.Column(*self._cards, classes, importer, settings, width=580)
        self.view = pn.Column(
            pn.FlexBox(left, cards, flex_wrap="wrap", sizing_mode="stretch_width"),
            self.hac.view,
            pn.Row(pn.pane.Bokeh(self.canvas), pn.Spacer(width=30), right),
            sizing_mode="stretch_width")

    # -- "don't use this image" (bad quality) ------------------------------
    def _image_options(self) -> dict:
        bad = self.store.excluded_images()
        return {f"{'✗ ' if f in bad else ''}{group_of(f) or '-'} | {Path(f).name}": f for f in self.files}

    def _sync_bad_btn(self):
        bad = self.relpath in self.store.excluded_images()
        self._bad_syncing = True
        self.bad_btn.value = bad
        self.bad_btn.name = "Image excluded (click to use it again)" if bad else "Don't use this image"
        self._bad_syncing = False

    def _on_bad_toggle(self, event):
        if getattr(self, "_bad_syncing", False) or not self.relpath:
            return
        who = self._who()
        if event.new and not who:
            self._sync_bad_btn()
            self._set_status("Enter your name (Annotator) first.", "warn")
            return
        if event.new:
            self.store.exclude_image(self.relpath, who)
            self._set_status(f"<b>{Path(self.relpath).name}</b> will be left out of features, training, "
                             "prediction and profiles. Its existing labels are kept but ignored.", "warn")
        else:
            self.store.include_image(self.relpath)
            self._set_status(f"<b>{Path(self.relpath).name}</b> is used again.", "ok")
        self.bad_btn.name = "Image excluded (click to use it again)" if event.new else "Don't use this image"
        cur = self.image_select.value
        self.image_select.options = self._image_options()
        self.image_select.value = cur

    # -- state helpers ---------------------------------------------------
    def _set_status(self, html: str, kind: str = "info"):
        color = {"info": "#333", "ok": "#2a2", "warn": "#c80", "danger": "#d33"}[kind]
        self.status.object = f'<span style="font-size:13px;color:{color};">{html}</span>'

    def _who(self) -> str:
        return (self.annotator.value_input or self.annotator.value or "").strip()

    def _update_count(self):
        who = self._who()
        total = self.store.count(who) if who else 0
        done, n_req = self._required_progress()
        flagged = (f" &nbsp;·&nbsp; <span style='color:#b8960a;'>**yellow boxes:** {done} / {n_req} done</span>"
                   if n_req else "")
        self.count_md.object = (f"**Labeled (you):** {total} &nbsp;·&nbsp; **this image:** "
                                f"{len(self.labels)} / {len(self.patches)} patches{flagged}")

    # -- random annotation (flagged patches) ------------------------------
    def _required_keys(self) -> list:
        df = self.patches.iloc[self.required] if len(self.required) else self.patches.iloc[:0]
        return [(int(r.cx), int(r.cy), int(r.ps)) for r in df.itertuples()]

    def _required_progress(self) -> tuple[int, int]:
        keys = self._required_keys()
        return sum(k in self.labels for k in keys), len(keys)

    def _refresh_rects(self):
        """Redraw the label boxes and the yellow boxes of the flagged patches (thick while unlabelled)."""
        self.rects_src.data = self._rects()
        df = self.patches.iloc[self.required] if len(self.required) else self.patches.iloc[:0]
        lw = [1.5 if (int(r.cx), int(r.cy), int(r.ps)) in self.labels else 4 for r in df.itertuples()]
        self.req_src.data = dict(x=df.cx.tolist(), y=df.cy.tolist(), width=df.ps.tolist(),
                                 height=df.ps.tolist(), line_width=lw)

    def _set_reminder(self, text: Optional[str], image: str = ""):
        self._remind_image = image
        self.remind_msg.object = text or ""
        for w in (self.remind_msg, self.remind_back, self.remind_hide):
            w.visible = bool(text)
        self.remind_back.visible = bool(text and image)

    def _on_remind_back(self, _):
        if self._remind_image in self.files:
            self.image_select.value = self._remind_image

    def _note_leaving(self, new_relpath: str):
        """Called before another image is shown: remind about flagged patches left unlabelled here."""
        if not self.relpath or new_relpath == self.relpath or not self._who():
            return
        done, n_req = self._required_progress()
        if n_req - done > 0:
            self._pending[self.relpath] = n_req - done
            self._set_reminder(f"⚠ <b>{Path(self.relpath).name}</b>: {n_req - done} of {n_req} yellow-boxed patches "
                               "were not labelled. You can continue, but please come back to finish them.",
                               self.relpath)
        else:
            self._pending.pop(self.relpath, None)
            self._set_reminder(None)

    def _update_pending(self):
        """Keep the 'still to do' tally of the current image in step with new labels."""
        done, n_req = self._required_progress()
        if n_req - done > 0 and self.relpath in self._pending:
            self._pending[self.relpath] = n_req - done
        elif n_req == done:
            self._pending.pop(self.relpath, None)
            if getattr(self, "_remind_image", "") == self.relpath:
                self._set_reminder(None)

    def _step(self, d: int):
        i = self.files.index(self.image_select.value) + d
        if 0 <= i < len(self.files):
            self.image_select.value = self.files[i]

    def _sync_mask(self):
        """The cell mask is only sent to the browser while 'Show cell mask' is on (saves ~1 MB per image)."""
        if self.show_mask.value and getattr(self, "_seg", None) is not None:
            self.mask_src.data = _img_data(self._seg.astype(np.uint8))

    def _on_show_mask(self, event):
        self._sync_mask()
        self.mask_glyph.visible = event.new

    def _first_used(self) -> int:
        return next((i for i, c in enumerate(self.classes) if c != UNUSED_CLASS), 0)

    def _button_options(self) -> list:
        """Button labels; unused slots get unique placeholders (they are hidden by ``_style_buttons``)."""
        return [c if c != UNUSED_CLASS else UNUSED_CLASS * (i + 1) for i, c in enumerate(self.classes)]

    def _style_buttons(self):
        """Each class button gets its patch colour as an underline; the active one is bold and tinted;
        unused classes are hidden (by position, so the colours of the others do not shift)."""
        palette = self.label_set.slot_colors(len(self.classes))
        css = ".bk-btn-group .bk-btn { font-weight: 400; border-bottom: 5px solid transparent !important; }\n" + "\n".join(
            f".bk-btn-group .bk-btn:nth-child({i + 1}) {{ border-bottom-color: {c} !important; }}\n"
            f".bk-btn-group .bk-btn.bk-active:nth-child({i + 1}) {{ background-color: {c}40 !important; "
            f"color: #000 !important; font-weight: 800; box-shadow: inset 0 0 0 2px {c}; }}"
            for i, c in enumerate(palette))
        css += "".join(f"\n.bk-btn-group .bk-btn:nth-child({i + 1}) {{ display: none !important; }}"
                       for i, c in enumerate(self.classes) if c == UNUSED_CLASS)
        self.label_group.stylesheets = [css]

    def _color(self, label: str) -> str:
        """Colour of the class's slot (set in the Class names card; default blue, orange, green, red, purple)."""
        if label == UNCERTAIN:
            return FA_COLOR_MAP[UNCERTAIN]
        i = self.classes.index(label) if label in self.classes else -1
        return self.label_set.slot_colors(len(self.classes))[i] if i >= 0 else UNLABELED_COLOR

    def _on_color(self, i: int, value: str):
        cols = self.label_set.slot_colors(len(self.classes))
        cols[i] = value
        self.label_set.colors = cols
        try:
            self.p.save()
        except OSError as exc:
            self.class_msg.object = f"**Colour changed, but could not save the project file:** {exc}"
        self._style_buttons()
        self._refresh_rects()

    def _on_color_reset(self, _):
        self.label_set.colors = []
        for cp, c in zip(self.class_colors, self.label_set.slot_colors(len(self.classes))):
            cp.value = c  # each change saves and redraws
        self.label_set.colors = []
        try:
            self.p.save()
        except OSError:
            pass

    def _fill_class_names(self, names: list) -> str:
        """Put cluster names into the class fields and, if no labels would be renamed or lost, save them."""
        for i, w in enumerate(self.class_inputs):
            w.value = names[i] if i < len(names) else UNUSED_CLASS
        n_labels = sum(self.store.count_label(o) for o in self.classes if o != UNUSED_CLASS)
        if n_labels:
            return (f"Copied the names into the class fields, but **{n_labels} labels are already saved** and applying "
                    "would rename them: check the *Class names* card and click **Apply class names** there if you mean it.")
        self._on_rename_classes(None)
        return f"**Class names applied:** {self.class_msg.object}"

    def _save_hac_labels(self, names: list, df) -> str:
        """Set the class names to the (used) cluster names and store the clustered patches as the labels of the
        annotator ``HAC_ANNOTATOR`` (replacing its earlier labels)."""
        want = list(names) + [UNUSED_CLASS] * (len(self.classes) - len(names))
        if want != self.classes:
            others = [a for a in self.store.annotators() if a != HAC_ANNOTATOR]
            if others:
                return (f"**Not saved.** The class names would change, which renames the labels of "
                        f"{', '.join(others)} in this label set. Use a new label set for the clusters, or name the "
                        "clusters like the existing classes.")
            self._fill_class_names(names)
            self._on_rename_classes(None)
            if self.classes != want:
                return f"**Not saved.** Could not set the class names: {self.class_msg.object}"
        n = self.store.replace_annotator(HAC_ANNOTATOR, list(df[["image", "cx", "cy", "ps", "label"]].itertuples(index=False, name=None)))
        counts = ", ".join(f"{k}: {v}" for k, v in df["label"].value_counts().items())
        self._reload_labels()
        return (f"Saved **{n}** labels as annotator `{HAC_ANNOTATOR}` ({counts}). Patches in `{UNUSED_CLASS}` clusters and "
                f"patches outside the clustered subset stay unlabelled. Type `{HAC_ANNOTATOR}` in the Annotator box to see them; "
                "in the Train tab choose it under *Use labels from*.")

    def _on_rename_classes(self, _):
        new = [(w.value_input or w.value or "").strip() for w in self.class_inputs]
        used = [n for n in new if n != UNUSED_CLASS]
        if any(not n for n in new):
            self.class_msg.object = f"**Every class needs a name.** Use `{UNUSED_CLASS}` for a class you do not need."
            return
        if len(set(used)) != len(used):
            self.class_msg.object = "**Class names must be unique.**"
            return
        if UNCERTAIN in new:
            self.class_msg.object = f"**`{UNCERTAIN}` is reserved** for the I-am-not-sure button. Use another name."
            return
        if not used:
            self.class_msg.object = "**At least one class must be in use.**"
            return
        if new == self.classes:
            self.class_msg.object = "No changes."
            return
        dropped = {o: self.store.count_label(o) for o, n in zip(self.classes, new)
                   if n == UNUSED_CLASS and o != UNUSED_CLASS}
        dropped = {o: k for o, k in dropped.items() if k}
        if dropped and not self.class_delete.value:
            what = ", ".join(f"`{o}` ({k} labels)" for o, k in dropped.items())
            self.class_msg.object = (f"**Switching off {what} would delete saved labels.** Tick "
                                     "*Allow deleting the saved labels…* and apply again, or rename the class instead.")
            return
        for o in dropped:
            self.store.delete_label(o)
        n_rows = self.store.rename_labels({o: n for o, n in zip(self.classes, new) if o != UNUSED_CLASS})
        selected = self.label_group.value
        sel_i = self.classes.index(selected) if selected in self.classes else self._first_used()
        self.classes = new
        self.label_set.classes = list(new)
        try:
            self.p.save()
        except OSError as exc:
            self.class_msg.object = f"**Renamed, but could not save the project file:** {exc}"
            return
        if new[sel_i] == UNUSED_CLASS:
            sel_i = self._first_used()
        self.label_group.options = self._button_options()
        self.label_group.value = self._button_options()[sel_i]
        self._style_buttons()
        self._reload_labels()
        self.class_msg.object = f"Class names updated ({n_rows} saved labels renamed)."

    def _rects(self) -> dict:
        df = self.patches
        if df.empty:
            return _empty_rects()
        lbls = [self.labels.get((int(r.cx), int(r.cy), int(r.ps))) for r in df.itertuples()]
        colors = [self._color(l) if l else UNLABELED_COLOR for l in lbls]
        return dict(x=df.cx.tolist(), y=df.cy.tolist(), width=df.ps.tolist(), height=df.ps.tolist(),
                    fill_color=colors, fill_alpha=[0.7 if l else 0.1 for l in lbls], line_color=colors)

    def _reload_labels(self):
        who = self._who()
        self.labels = self.store.for_image(self.relpath, who) if who and self.relpath else {}
        self._refresh_rects()
        self._update_count()

    # -- image loading ---------------------------------------------------
    def _load(self, relpath: str):
        try:
            img = load_image(self.p.input_dir, relpath, self.p.file_type)
            if img.shape[0] != len(self.ch_names):
                raise ValueError(f"image has {img.shape[0]} channels but the project defines {len(self.ch_names)}")
            seg = cell_mask(self.p, relpath, img)
            patches = candidate_patches(seg, self.p.patch_for(self.label_set))
        except Exception as exc:  # noqa: BLE001 - show any failure to the user
            traceback.print_exc()
            self._set_status(f"Could not load <b>{relpath}</b>: {type(exc).__name__}: {exc}", "danger")
            return
        self._note_leaving(relpath)
        self.relpath, self.img, self.patches = relpath, img, patches
        self.required = random_patch_rows(relpath, len(patches), self.p.patch.random_pct, self.p.patch.random_seed)
        self.hi = [display_scale(img[c]) for c in range(img.shape[0])]
        self.disp = [to_uint8(img[c], self.hi[c]) for c in range(img.shape[0])]
        H, W = img.shape[1:]
        self.img_src.data = _img_data(self.disp[self.main_ch])
        self._seg = seg
        self._sync_mask()
        for src, ci in zip(self.side_srcs, self.side_chs):
            src.data = _img_data(self.disp[ci])
        self.canvas.x_range.start, self.canvas.x_range.end = 0, W
        self.canvas.y_range.start, self.canvas.y_range.end = H, 0
        self.canvas.height = int(CANVAS_PX * H / W)
        self.sel_src.data = dict(x=[], y=[], width=[], height=[])
        self._sel_row = None
        self.unsure_panel.visible = False
        self.unsure_btn.disabled = True
        ps = self.p.patch.patch_size
        for src in self.thumb_srcs:
            src.data = _img_data(np.zeros((ps, ps), np.uint8))
        self._reload_labels()
        self._sync_bad_btn()
        self._set_status(f"{Path(relpath).name}: {len(patches)} candidate patches "
                         f"(cell covers {100 * (seg > 0).mean():.0f}% of the image).")

    # -- interaction -----------------------------------------------------
    def _patch_at(self, x: float, y: float) -> Optional[int]:
        df = self.patches
        if df.empty or x is None or y is None:
            return None
        half = df.ps.to_numpy() / 2
        dx, dy = np.abs(df.cx.to_numpy() - x), np.abs(df.cy.to_numpy() - y)
        inside = (dx <= half) & (dy <= half)
        if not inside.any():
            return None
        return int(np.argmin(np.where(inside, dx + dy, np.inf)))

    def _show_patch(self, row: Optional[int]):
        if row is None or self.img is None:
            return
        r = self.patches.iloc[row]
        crop = crop_patch(self.img, int(r.cx), int(r.cy), int(r.ps))
        for ci, src in enumerate(self.thumb_srcs):
            hi = self.hi[ci] if self.contrast.value == "image" else display_scale(crop[ci])
            src.data = _img_data(to_uint8(crop[ci], hi))
        self.sel_src.data = dict(x=[r.cx], y=[r.cy], width=[r.ps], height=[r.ps])

    def _on_tap(self, ev: Tap):
        row = self._patch_at(ev.x, ev.y)
        if row is None:
            self._set_status("No candidate patch here (outside the cell mask). Click inside a grid box.", "warn")
            return
        self._sel_row = row
        who = self._who()
        if not who:
            self._show_patch(row)
            self._set_status("Enter your name (top left) before labelling.", "warn")
            return
        r = self.patches.iloc[row]
        key = (int(r.cx), int(r.cy), int(r.ps))
        label = self.classes[self._button_options().index(self.label_group.value)]
        self._close_unsure(restore=True)  # tapping elsewhere abandons an open 'uncertain' form
        prev, prev_unsure = self.store.get(self.relpath, *key, who)
        self._tap_prev = (key, prev, prev_unsure)
        self.unsure_btn.disabled = False
        self.store.set(self.relpath, *key, label, who)
        self.labels[key] = label
        self._refresh_rects()
        self._update_pending()
        self._show_patch(row)
        color = self._color(label)
        self._set_status(f'Labeled patch ({key[0]}, {key[1]}) → <b style="color:{color};">{label}</b>', "ok")
        self._update_count()

    # -- 'I am not sure' ---------------------------------------------------
    def _used_classes(self) -> list:
        return [c for c in self.classes if c != UNUSED_CLASS]

    def _on_unsure_open(self, _):
        if self._sel_row is None or not self._who():
            self._set_status("Select a patch (and enter your name) first.", "warn")
            return
        r = self.patches.iloc[self._sel_row]
        _, unsure = self.store.get(self.relpath, int(r.cx), int(r.cy), int(r.ps), self._who())
        self.unsure_boxes.options = self._used_classes()
        self.unsure_boxes.value = [c for c in unsure if c in self._used_classes()]
        self.unsure_panel.visible = True

    def _close_unsure(self, restore: bool):
        """Hide the form; with ``restore`` put back what the selected patch had before its last tap."""
        if self.unsure_panel.visible and restore and self._tap_prev:
            key, prev, prev_unsure = self._tap_prev
            who = self._who()
            if prev is None:
                self.store.delete(self.relpath, *key, who)
                self.labels.pop(key, None)
            else:
                self.store.set(self.relpath, *key, prev, who, prev_unsure)
                self.labels[key] = prev
            self._refresh_rects()
            self._update_pending()
            self._update_count()
        self.unsure_panel.visible = False

    def _on_unsure_cancel(self, _):
        self._close_unsure(restore=True)
        self._set_status("Cancelled: the patch keeps its earlier label.", "info")

    def _on_unsure_submit(self, _):
        chosen = list(self.unsure_boxes.value)
        if not chosen:
            self._set_status("Tick at least one class you are unsure about (or Cancel).", "warn")
            return
        r = self.patches.iloc[self._sel_row]
        key = (int(r.cx), int(r.cy), int(r.ps))
        self.store.set(self.relpath, *key, UNCERTAIN, self._who(), chosen)
        self.labels[key] = UNCERTAIN
        self._tap_prev = None
        self.unsure_panel.visible = False
        self._refresh_rects()
        self._update_pending()
        self._update_count()
        self._show_patch(self._sel_row)
        self._set_status(f'Patch ({key[0]}, {key[1]}) → <b style="color:{self._color(UNCERTAIN)};">{UNCERTAIN}</b> '
                         f'(unsure between: {", ".join(chosen)})', "ok")

    def _on_doubletap(self, ev: DoubleTap):
        row = self._patch_at(ev.x, ev.y)
        who = self._who()
        if row is None or not who:
            return
        r = self.patches.iloc[row]
        key = (int(r.cx), int(r.cy), int(r.ps))
        if self.store.delete(self.relpath, *key, who):
            self.labels.pop(key, None)
            self._refresh_rects()
            self._update_pending()
            self.sel_src.data = dict(x=[], y=[], width=[], height=[])
            self._set_status(f"Removed label from patch ({key[0]}, {key[1]})", "warn")
            self._update_count()

    # -- export & settings -----------------------------------------------
    def _import_files(self) -> list:
        return sorted({f.name for d in {Path(self.p.output_dir), self.p.export_path} for f in d.glob("labels_*.csv")})

    def _on_import(self, _):
        if not self.imp_file.value:
            self.imp_msg.object = "No `labels_*.csv` file in the project folder."
            return
        who_default = self._who()
        try:
            f = next(d / self.imp_file.value for d in (self.p.export_path, Path(self.p.output_dir))
                     if (d / self.imp_file.value).is_file())
            df = pd.read_csv(f)
            missing = {"image", "cx", "cy", "ps", "label"} - set(df.columns)
            if missing:
                raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.imp_msg.object = f"**Could not read the file:** {exc}"
            return
        if "annotator" not in df.columns:
            if not who_default:
                self.imp_msg.object = "The file has no `annotator` column: enter your name (top left) first."
                return
            df["annotator"] = who_default
        valid = set(self._used_classes()) | {UNCERTAIN}
        unknown = sorted(set(df["label"].astype(str)) - valid)
        if unknown:  # let the user map the file's labels onto this set's classes
            self._import_df = df
            skip = "(skip these patches)"
            self.imp_selects = {u: pn.widgets.Select(name=f"“{u}” →", options=[skip] + self._used_classes(),
                                                     value=skip, width=300) for u in unknown}
            adopt = pn.widgets.Button(name="Use the file's class names (keeps the usual colour order)",
                                      button_type="primary", width=380)
            adopt.on_click(self._on_adopt_names)
            self.imp_map.objects = [pn.pane.Markdown(
                f"**{len(unknown)} label name(s) in the file are not classes of label set `{self.label_set.name}`.** "
                "Either take over the file's class names (only if this set has no labels yet), or choose which class "
                "each one becomes (or skip them), or switch to the label set they belong to."),
                adopt, *self.imp_selects.values(), self.imp_go]
            self.imp_map.visible = True
            self.imp_msg.object = ""
            return
        self._do_import(df, {})

    def _on_adopt_names(self, _):
        """Set the class names to the file's, each at its usual slot (colour) when it is one of the adhesion names,
        the others in the free slots in order of frequency; then import."""
        names = list(self._import_df["label"].astype(str).value_counts().index)
        names = [n for n in names if n != UNCERTAIN]
        n_slots = len(self.classes)
        slots = [UNUSED_CLASS] * n_slots
        for n in names:
            if n in LABEL_OPTIONS and LABEL_OPTIONS.index(n) < n_slots:
                slots[LABEL_OPTIONS.index(n)] = n
        for n in names:
            if n not in slots:
                free = [i for i, c in enumerate(slots) if c == UNUSED_CLASS]
                if not free:
                    self.imp_msg.object = (f"**The file has {len(names)} class names but a label set has {n_slots} slots.** "
                                           "Use the mapping below instead.")
                    return
                slots[free[0]] = n
        for w, n in zip(self.class_inputs, slots):
            w.value = n
        n_labels = sum(self.store.count_label(o) for o in self.classes if o != UNUSED_CLASS)
        if n_labels:
            self.imp_msg.object = (f"**{n_labels} labels are already saved in this set**, so the names were only copied "
                                   "into the class fields. Check them, click **Apply class names**, then import again.")
            return
        self._on_rename_classes(None)
        self.imp_map.visible = False
        self._on_import(None)

    def _on_import_mapped(self, _):
        skip = "(skip these patches)"
        mapping = {u: w.value for u, w in self.imp_selects.items() if w.value != skip}
        self._do_import(self._import_df, mapping)
        self.imp_map.visible = False

    def _do_import(self, df: pd.DataFrame, mapping: dict):
        valid = set(self._used_classes()) | {UNCERTAIN}
        df = df.assign(label=df["label"].astype(str).map(lambda l: mapping.get(l, l)))
        ok = df["label"].isin(valid) & df["image"].isin(self.files)
        n_ok = 0
        for r in df[ok].itertuples():
            self.store.set(r.image, int(r.cx), int(r.cy), int(r.ps), r.label, str(r.annotator))
            n_ok += 1
        n_img = int((~df["image"].isin(self.files)).sum())
        n_lab = int((~df["label"].isin(valid)).sum())
        note = (f" Skipped {len(df) - n_ok} ({n_lab} with no class, {n_img} for images not in this project)."
                if n_ok < len(df) else "")
        self._reload_labels()
        names = ", ".join(sorted(df[ok]["annotator"].astype(str).unique())) or "-"
        self.imp_msg.object = (f"Imported **{n_ok}** labels from `{self.imp_file.value}` (annotators: {names}).{note} "
                               "Type that annotator's name in the Annotator box to see them.")

    def _on_export(self, _):
        who = self._who()
        df = self.store.to_frame(who or None)
        if df.empty:
            self._set_status("No labels to export.", "warn")
            return
        pad = self.p.patch.pad_size
        df.insert(1, "group", df["image"].map(group_of))
        df.insert(0, "label_set", self.label_set.name)
        df.insert(1, "channel", self.ch_names[self.label_set.channel])
        df["x_c"], df["y_c"] = df["cx"] + pad, df["cy"] + pad
        # uncertain rows: which classes the annotator was torn between (joined text + one 0/1 column per class)
        lists = df["unsure"].map(lambda t: json.loads(t) if t else [])
        df["unsure_between"] = lists.map("; ".join)
        for c in self._used_classes():
            df[f"unsure_{c}"] = [int(c in l) if lab == UNCERTAIN else "" for l, lab in zip(lists, df["label"])]
        df = df.drop(columns="unsure")
        out = self.p.export_path / f"labels_{self.label_set.name}_{who or 'all'}_{datetime.now():%Y%m%d_%H%M}.csv"
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
        except OSError as exc:
            self._set_status(f"Could not write <code>{out}</code>: {exc}. Check the export folder in the Data tab.",
                             "danger")
            return
        msg = f"Exported {len(df)} labels → <code>{out}</code>"
        done, n_req = self._required_progress()
        todo = dict(self._pending)
        if who and n_req - done > 0:
            todo[self.relpath] = n_req - done
        if todo and who:
            names = ", ".join(f"{Path(k).name} ({v})" for k, v in list(todo.items())[:5])
            msg += (f"<br><b style='color:#c80;'>Reminder:</b> yellow-boxed patches still unlabelled in "
                    f"{len(todo)} image(s): {names}{' …' if len(todo) > 5 else ''}.")
        self._set_status(msg, "warn" if todo and who else "ok")

    def _on_apply(self, _):
        s = self.p.patch
        old_geom = (s.patch_size, s.pad_size)
        self.label_set.mask_ratio = float(self.f_ratio.value)  # per label set; segmentation settings stay shared
        s.pad_size = self.f_pad.value
        s.seg_channel, s.seg_threshold = self.f_seg.value, self.f_thr.value
        s.seg_close_size, s.seg_min_size_final = self.f_close.value, self.f_min.value
        s.random_pct = self.f_rand.value or 0.0
        try:
            self.p.save()
        except OSError as exc:
            self._set_status(f"Could not save settings: {exc}", "danger")
            return
        self._load(self.relpath)
        if (s.patch_size, s.pad_size) != old_geom and self.store.annotators():
            self._set_status("Patch size / padding changed: the patch grid moved, so existing labels "
                             "may no longer line up with the new boxes.", "warn")


class LabelTab:
    """Holds the per-project Labeller and swaps it when the open project or label set changes."""

    def __init__(self, state: AppState):
        self.state = state
        self.body = pn.Column(sizing_mode="stretch_width")
        self.set_select = pn.widgets.Select(name="Label set", width=220)
        self.new_name = pn.widgets.TextInput(name="New label set name", placeholder="default: channel name", width=170)
        self.new_channel = pn.widgets.Select(name="Channel", width=170)
        self.add_btn = pn.widgets.Button(name="Add label set", width=120)
        self.set_msg = pn.pane.Markdown("")
        self.set_bar = pn.Card(
            pn.Row(self.new_name, self.new_channel, pn.Column(pn.Spacer(height=18), self.add_btn)),
            title="Add a label set (label another channel as the main panel)", collapsed=True,
            width=560)
        self.head = [pn.Row(self.set_select, pn.pane.Markdown(
            "Each label set labels one channel as the main panel and keeps its own labels. "
            "Patches and segmentation are shared.", margin=(20, 10, 0, 10), width=420)), self.set_msg]
        self.view = self.body
        self._last: dict = {}  # (project dir, label set) -> last viewed image
        self._labeller: Optional[Labeller] = None
        self._key = ("", "")
        self._loading = False
        state.param.watch(self._on_project, "project", onlychanged=False)  # rebuild on every save/open
        self.set_select.param.watch(self._on_pick_set, "value")
        self.add_btn.on_click(self._on_add_set)
        self._on_project(None)

    def _note(self, text: str):
        self.body[:] = [pn.pane.Alert(
            "### Nothing to label yet\n\n" + text + "\n\nGo to the **Data** tab, pick the project under "
            "*Existing projects* (or type its name), and click **Open / create project**. "
            "A new project must be **saved** first.", alert_type="warning")]

    def _remember(self):
        if self._labeller is not None:
            self._last[self._key] = self._labeller.relpath

    def _on_project(self, _):
        self._remember()
        p = self.state.project
        if p is None:
            self._labeller, self._key = None, ("", "")
            self._note("Open or save a project in the Data tab first.")
            return
        problems = [x for x in p.validate()]
        if problems:
            self._labeller, self._key = None, ("", "")
            self._note("The project is incomplete:\n\n" + "\n".join(f"- {x}" for x in problems))
            return
        had_sets = bool(p.label_sets)
        p.ensure_label_sets()
        migrated = migrate_legacy_labels(p.output_dir, p.active_label_set)
        if not had_sets or migrated:
            p.save()
        self._fill_selectors(p)
        self._build(p)

    def _fill_selectors(self, p: Project):
        self._loading = True
        try:
            self.set_select.options = [ls.name for ls in p.label_sets]
            self.set_select.value = p.active_label_set
            self.new_channel.options = {f"{c.index}: {c.name}": c.index for c in p.channels}
            used = {ls.channel for ls in p.label_sets}
            self.new_channel.value = next((c.index for c in p.channels if c.index not in used), p.channels[0].index)
        finally:
            self._loading = False

    def _build(self, p: Project):
        self._remember()
        ls = p.get_label_set()
        self._key = (p.output_dir, ls.name)
        self._labeller = Labeller(p, ls, start_image=self._last.get(self._key),
                                 head=self.head, cards=[self.set_bar])
        self.body[:] = [self._labeller.view]

    def _on_pick_set(self, event):
        p = self.state.project
        if self._loading or p is None or event.new == p.active_label_set:
            return
        p.active_label_set = event.new
        p.save()
        self._build(p)

    def _on_add_set(self, _):
        p = self.state.project
        if p is None:
            return
        ch = int(self.new_channel.value)
        typed = (self.new_name.value_input or self.new_name.value or "").strip()
        name = safe_set_name(typed) or safe_set_name(p.channels[ch].name) or f"ch{ch}"
        if p.get_label_set(name):
            self.set_msg.object = f"**A label set named `{name}` already exists.** Pick it in the Label set list, or use another name."
            return
        p.label_sets.append(LabelSet(name, ch, generic_classes()))
        p.active_label_set = name
        p.save()
        self.new_name.value = ""
        self.set_msg.object = f"Added label set `{name}` on channel `{p.channels[ch].name}`."
        self.set_bar.collapsed = True
        self._fill_selectors(p)
        self._build(p)
