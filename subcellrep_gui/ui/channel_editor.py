"""Per-channel cards: thumbnail, name box and role dropdown, so each name sits next to its image."""

from __future__ import annotations

import io
from typing import Dict, List

import numpy as np
import panel as pn

from ..core.project import CHANNEL_ROLES, Channel

THUMB_PX = 170
# roles that at most one channel may hold; choosing one clears it elsewhere
_EXCLUSIVE = ("marker", "cell mask")


def _png(img: np.ndarray, max_side: int = THUMB_PX) -> bytes:
    """Percentile-stretched grayscale PNG of a 2-D array."""
    from matplotlib.image import imsave
    step = max(1, int(np.ceil(max(img.shape) / max_side)))
    img = img[::step, ::step]
    lo, hi = np.percentile(img, [1, 99.5])
    buf = io.BytesIO()
    imsave(buf, img, cmap="gray", vmin=lo, vmax=max(hi, lo + 1e-9), format="png")
    return buf.getvalue()


class ChannelEditor:
    def __init__(self):
        self._cards: List[dict] = []
        self._thumbs: Dict[int, bytes] = {}
        self._updating = False
        self.box = pn.FlexBox(sizing_mode="stretch_width")
        self.empty_note = pn.pane.Markdown(
            "*No channels yet. Scan a folder, or add channels by hand.*")
        self.add_btn = pn.widgets.Button(name="Add channel", width=120)
        self.remove_btn = pn.widgets.Button(name="Remove last", width=120)
        self.add_btn.on_click(lambda _: self._add())
        self.remove_btn.on_click(lambda _: self._remove_last())
        self.view = pn.Column(self.empty_note, self.box,
                              pn.Row(self.add_btn, self.remove_btn))
        self._refresh()

    def __len__(self) -> int:
        return len(self._cards)

    # -- public ----------------------------------------------------------
    def set_channels(self, channels: List[Channel]):
        self._cards.clear()
        for c in channels:
            self._add(c.name, c.role)
        self._refresh()

    def get_channels(self) -> List[Channel]:
        return [Channel(i, c["name"].value.strip(), c["role"].value)
                for i, c in enumerate(self._cards)]

    def set_thumbnails(self, arr: np.ndarray):
        """arr: (C, H, W) preview array; fills the thumbnail of each existing card."""
        self._thumbs = {i: _png(arr[i]) for i in range(arr.shape[0])}
        for i, c in enumerate(self._cards):
            self._show_thumb(i, c)

    def clear_thumbnails(self):
        self._thumbs = {}
        for i, c in enumerate(self._cards):
            self._show_thumb(i, c)

    # -- internals -------------------------------------------------------
    def _show_thumb(self, i: int, card: dict):
        data = self._thumbs.get(i)
        card["img"].object = data
        card["img"].visible = data is not None

    def _add(self, name: str | None = None, role: str = "other"):
        i = len(self._cards)
        card = {
            "title": pn.pane.Markdown(f"**Channel {i}**", margin=(5, 10, 0, 10)),
            "img": pn.pane.PNG(None, width=THUMB_PX, visible=False),
            "name": pn.widgets.TextInput(name="Name", value=name if name is not None else f"ch{i}",
                                         width=THUMB_PX),
            "role": pn.widgets.Select(name="Role", options=CHANNEL_ROLES, value=role, width=THUMB_PX),
        }
        card["role"].param.watch(lambda e, me=card: self._on_role(me, e.new), "value")
        card["view"] = pn.Column(card["title"], card["img"], card["name"], card["role"],
                                 width=THUMB_PX + 20, styles={"border": "1px solid #ccc",
                                                              "border-radius": "6px"})
        self._cards.append(card)
        self._show_thumb(i, card)
        self._refresh()

    def _remove_last(self):
        if self._cards:
            self._cards.pop()
            self._refresh()

    def _on_role(self, changed: dict, new_role: str):
        if self._updating or new_role not in _EXCLUSIVE:
            return
        self._updating = True
        try:
            for c in self._cards:
                if c is not changed and c["role"].value == new_role:
                    c["role"].value = "other"
        finally:
            self._updating = False

    def _refresh(self):
        self.box[:] = [c["view"] for c in self._cards]
        self.empty_note.visible = not self._cards
        self.remove_btn.disabled = not self._cards
