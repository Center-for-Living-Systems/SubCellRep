"""Folder chooser: a text box plus a collapsible server-side file-system browser."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import panel as pn


class FolderPicker:
    """Text input + "Browse…" panel.  ``value`` is the chosen folder (text box content).

    Parameters
    ----------
    name, placeholder : text-box label / hint.
    file_pattern : glob for files shown while browsing (folders are always shown).
    allow_new : show a field to create a subfolder in the folder being browsed.
    on_choose : called with the folder path after "Use this folder".
    """

    def __init__(self, name: str, placeholder: str = "", value: str = "",
                 file_pattern: str = "*", allow_new: bool = False,
                 on_choose: Optional[Callable[[str], None]] = None):
        self._on_choose = on_choose
        self.text = pn.widgets.TextInput(name=name, value=value, placeholder=placeholder)
        self.browser = pn.widgets.FileSelector(
            directory=str(Path.home()), root_directory="/", file_pattern=file_pattern,
            only_files=False, show_hidden=False, size=8)
        self.path_label = pn.pane.Markdown("")
        self.message = pn.pane.Markdown("")
        self.use_btn = pn.widgets.Button(name="Use this folder", button_type="primary")
        parts = [self.path_label, self.browser]
        if allow_new:
            self.new_name = pn.widgets.TextInput(name="New subfolder", placeholder="name", width=200)
            self.new_btn = pn.widgets.Button(name="Create", width=80)
            self.new_btn.on_click(self._on_create)
            parts.append(pn.Row(self.new_name, pn.Column(pn.Spacer(height=18), self.new_btn)))
        parts += [self.use_btn, self.message]
        self.card = pn.Card(*parts, title="Browse…", collapsed=True, sizing_mode="stretch_width")

        self.use_btn.on_click(self._on_use)
        self.browser.param.watch(self._refresh_label, "directory")
        self.card.param.watch(self._on_toggle, "collapsed")

    @property
    def value(self) -> str:
        return self.text.value.strip()

    @value.setter
    def value(self, v: str):
        self.text.value = v

    def set_pattern(self, pattern: str):
        self.browser.file_pattern = pattern

    def _refresh_label(self, *_):
        self.path_label.object = f"`{self.browser.directory}`"

    def _on_toggle(self, event):
        if not event.new:  # opened: start from the typed folder when it exists
            if self.value and Path(self.value).is_dir():
                self.browser.directory = str(Path(self.value).resolve())
            self.message.object = ""
            self._refresh_label()

    def _on_use(self, _):
        self.text.value = str(self.browser.directory)
        self.card.collapsed = True
        if self._on_choose:
            self._on_choose(self.text.value)

    def _on_create(self, _):
        name = self.new_name.value.strip()
        if not name or "/" in name or name in (".", ".."):
            self.message.object = "Enter a plain folder name (no slashes)."
            return
        target = Path(self.browser.directory) / name
        try:
            target.mkdir(parents=False, exist_ok=True)
        except OSError as exc:
            self.message.object = f"Could not create `{target}`: {exc}"
            return
        self.new_name.value = ""
        self.browser.directory = str(target)  # step into it, ready for "Use this folder"
        self.message.object = f"Created `{target}`."
