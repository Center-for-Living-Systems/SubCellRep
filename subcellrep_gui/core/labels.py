"""Label store: one SQLite file per project, written on every click (autosave)."""

from __future__ import annotations

import functools
import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd

LABEL_OPTIONS = [
    "Nascent Adhesion",
    "focal complex",
    "focal adhesion",
    "fibrillar adhesion",
    "No adhesion",
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
    image     TEXT NOT NULL,
    cx        INTEGER NOT NULL,
    cy        INTEGER NOT NULL,
    ps        INTEGER NOT NULL,
    label     TEXT NOT NULL,
    annotator TEXT NOT NULL,
    ts        TEXT NOT NULL,
    PRIMARY KEY (image, cx, cy, ps, annotator)
)"""

_EXCL_SCHEMA = """
CREATE TABLE IF NOT EXISTS excluded_images (
    image     TEXT NOT NULL PRIMARY KEY,
    annotator TEXT NOT NULL,
    ts        TEXT NOT NULL
)"""

UNCERTAIN = "Uncertain"  # label stored for 'I am not sure'; the classes it is confused between go in ``unsure``
UNUSED_CLASS = "/"  # class name meaning "this class slot is not used" (hidden in the GUI, may repeat)

HAC_ANNOTATOR = "HAC_handcraft"  # annotator name under which clusters of the class finder are saved as labels


def _unsure_list(text: str) -> list:
    return json.loads(text) if text else []


Key = Tuple[int, int, int]  # (cx, cy, ps)


LOCAL_STORES = Path.home() / ".subcellrep" / "label_stores"


@functools.lru_cache(maxsize=64)
def _sqlite_works(folder: str) -> bool:
    """False where SQLite cannot take its file locks (typically a CIFS/SMB network mount: 'database is locked')."""
    probe = Path(folder) / ".sqlite_lock_test"
    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(probe, timeout=1)
        try:
            con.execute("CREATE TABLE IF NOT EXISTS t (a)")
            con.commit()
        finally:
            con.close()
        return True
    except (sqlite3.Error, OSError):
        return False
    finally:
        for f in Path(folder).glob(".sqlite_lock_test*"):
            try:
                f.unlink()
            except OSError:
                pass


def store_path(project_dir: str | Path, label_set: str = "") -> Path:
    """``labels/sets/<label_set>/labels.sqlite``; the pre-label-set location when no set is given.

    If the project folder is on a file system where SQLite cannot lock files, the store lives on this computer in
    ``~/.subcellrep/label_stores/<project folder name>_<hash of its path>/`` instead (export CSVs still go to the project).
    """
    base = Path(project_dir) / "labels"
    path = base / "sets" / label_set / "labels.sqlite" if label_set else base / "labels.sqlite"
    if (path.is_file() and path.stat().st_size > 0) or _sqlite_works(str(base)):
        return path
    key = hashlib.sha1(str(Path(project_dir).resolve()).encode()).hexdigest()[:8]
    local = LOCAL_STORES / f"{Path(project_dir).name}_{key}"
    return local / "sets" / label_set / "labels.sqlite" if label_set else local / "labels.sqlite"


def migrate_legacy_labels(project_dir: str | Path, label_set: str) -> bool:
    """Move a pre-label-set ``labels/labels.sqlite`` into ``label_set``'s store (no-op if it has none)."""
    old, new = store_path(project_dir), store_path(project_dir, label_set)
    if not old.is_file() or new.exists():
        return False
    new.parent.mkdir(parents=True, exist_ok=True)
    old.rename(new)
    return True


def any_labels(project_dir: str | Path, label_sets) -> bool:
    """True if any annotator has labelled anything in any of the project's label sets."""
    return any(store_path(project_dir, ls.name).is_file() and LabelStore(project_dir, ls.name).annotators()
               for ls in label_sets)


class LabelStore:
    """Labels keyed by (image, patch centre, patch size, annotator).

    A new connection is opened per call, so the store is safe to use from the
    server's worker threads.
    """

    def __init__(self, project_dir: str | Path, label_set: str = ""):
        self.path = store_path(project_dir, label_set)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(_SCHEMA)
            c.execute(_EXCL_SCHEMA)
            cols = [r[1] for r in c.execute("PRAGMA table_info(labels)")]
            if "unsure" not in cols:  # stores made before the 'Uncertain' option
                c.execute("ALTER TABLE labels ADD COLUMN unsure TEXT NOT NULL DEFAULT ''")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def set(self, image: str, cx: int, cy: int, ps: int, label: str, annotator: str,
            unsure: Sequence[str] = ()) -> None:
        """Store a label; for ``UNCERTAIN`` ``unsure`` lists the classes the annotator could not tell apart."""
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO labels (image, cx, cy, ps, label, annotator, ts, unsure) "
                      "VALUES (?,?,?,?,?,?,?,?)",
                      (image, int(cx), int(cy), int(ps), label, annotator,
                       datetime.now().isoformat(timespec="seconds"),
                       json.dumps(list(unsure)) if unsure else ""))

    def replace_annotator(self, annotator: str, rows: Sequence[Tuple[str, int, int, int, str]]) -> int:
        """Delete all labels of ``annotator`` and store ``rows`` = (image, cx, cy, ps, label) in one transaction."""
        ts = datetime.now().isoformat(timespec="seconds")
        with self._conn() as c:
            c.execute("DELETE FROM labels WHERE annotator=?", (annotator,))
            c.executemany("INSERT OR REPLACE INTO labels (image, cx, cy, ps, label, annotator, ts, unsure) "
                          "VALUES (?,?,?,?,?,?,?,'')",
                          [(im, int(cx), int(cy), int(ps), lb, annotator, ts) for im, cx, cy, ps, lb in rows])
        return len(rows)

    def get(self, image: str, cx: int, cy: int, ps: int, annotator: str) -> tuple[Optional[str], list]:
        """(label, unsure classes) of one patch, (None, []) if unlabelled."""
        with self._conn() as c:
            row = c.execute("SELECT label, unsure FROM labels WHERE image=? AND cx=? AND cy=? AND ps=? "
                            "AND annotator=?", (image, int(cx), int(cy), int(ps), annotator)).fetchone()
        return (row[0], _unsure_list(row[1])) if row else (None, [])

    def delete(self, image: str, cx: int, cy: int, ps: int, annotator: str) -> bool:
        with self._conn() as c:
            cur = c.execute("DELETE FROM labels WHERE image=? AND cx=? AND cy=? AND ps=? AND annotator=?",
                            (image, int(cx), int(cy), int(ps), annotator))
            return cur.rowcount > 0

    def for_image(self, image: str, annotator: str) -> Dict[Key, str]:
        with self._conn() as c:
            rows = c.execute("SELECT cx, cy, ps, label FROM labels WHERE image=? AND annotator=?",
                             (image, annotator)).fetchall()
        return {(cx, cy, ps): lbl for cx, cy, ps, lbl in rows}

    def count(self, annotator: str) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM labels WHERE annotator=?", (annotator,)).fetchone()[0]

    def annotators(self) -> list[str]:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT DISTINCT annotator FROM labels ORDER BY 1")]

    # -- images flagged "don't use this image" (bad quality) ------------------
    def exclude_image(self, image: str, annotator: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO excluded_images (image, annotator, ts) VALUES (?,?,?)",
                      (image, annotator, datetime.now().isoformat(timespec="seconds")))

    def include_image(self, image: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM excluded_images WHERE image=?", (image,))

    def excluded_images(self) -> set:
        with self._conn() as c:
            return {r[0] for r in c.execute("SELECT image FROM excluded_images")}

    def to_frame(self, annotator: Optional[str] = None, include_excluded: bool = False) -> pd.DataFrame:
        """All labels (of ``annotator`` if given); labels on images flagged as unusable are left out by default."""
        q, args = "SELECT image, cx, cy, ps, label, annotator, ts, unsure FROM labels", ()
        if annotator:
            q, args = q + " WHERE annotator=?", (annotator,)
        with self._conn() as c:
            df = pd.read_sql_query(q + " ORDER BY image, cy, cx", c, params=args)
        if not include_excluded and len(df):
            df = df[~df["image"].isin(self.excluded_images())].reset_index(drop=True)
        return df

    def count_label(self, label: str) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM labels WHERE label=?", (label,)).fetchone()[0]

    def delete_label(self, label: str) -> int:
        """Delete every stored label of one class (all annotators); returns rows removed."""
        with self._conn() as c:
            n = c.execute("DELETE FROM labels WHERE label=?", (label,)).rowcount
            self._remap_unsure(c, {label: None})
            return n

    def rename_labels(self, mapping: Dict[str, str]) -> int:
        """Rename classes in stored labels (all annotators); ``mapping`` is old name -> new name.

        Done through temporary names so swaps (a->b, b->a) are safe.  Returns rows changed.
        """
        mapping = {o: n for o, n in mapping.items() if o != n}
        n_rows = 0
        with self._conn() as c:
            for i, old in enumerate(mapping):
                n_rows += c.execute("UPDATE labels SET label=? WHERE label=?", (f"\x00{i}", old)).rowcount
            for i, new in enumerate(mapping.values()):
                c.execute("UPDATE labels SET label=? WHERE label=?", (new, f"\x00{i}"))
            self._remap_unsure(c, mapping)
        return n_rows

    @staticmethod
    def _remap_unsure(c: sqlite3.Connection, mapping: Dict[str, Optional[str]]) -> None:
        """Apply a class rename (or removal when the new name is None) inside the stored 'unsure' lists."""
        for rowid, text in c.execute("SELECT rowid, unsure FROM labels WHERE unsure != ''").fetchall():
            old = _unsure_list(text)
            new = [mapping.get(n, n) for n in old if mapping.get(n, n) is not None]
            if new != old:
                c.execute("UPDATE labels SET unsure=? WHERE rowid=?", (json.dumps(new) if new else "", rowid))


def usable_files(project_dir: str | Path, label_set: str, files: Sequence[str]) -> list:
    """``files`` without the images flagged "don't use this image" in this label set."""
    bad = LabelStore(project_dir, label_set).excluded_images()
    return [f for f in files if f not in bad]
