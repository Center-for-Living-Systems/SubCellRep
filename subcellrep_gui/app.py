"""Panel app: builds the tab set and serves it.

    python -m subcellrep_gui --project /path/to/project --port 5006

Binds to localhost by default; reach it from another machine with
``ssh -L 5006:localhost:5006 <host>``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import panel as pn

from .core.project import PROJECT_FILENAME
from .ui.data_tab import AppState, DataTab
from .ui.features_tab import FeaturesTab
from .ui.label_tab import LabelTab
from .ui.predict_tab import PredictTab
from .ui.profile_tab import ProfileTab
from .ui.train_tab import TrainTab

# Prefilled folders; override per site with --input-dir / --output-dir.
DEFAULT_INPUT_DIR = "/home/lding/lding/fa_data_analysis/fa_data/031125data"
DEFAULT_OUTPUT_DIR = "/home/lding/lding/fa_data_analysis/fa_projects"

# Top-level tabs: larger, tab-shaped, active one filled with the accent colour.
TABS_CSS = """
.bk-header { border-bottom: 3px solid #2a6f97 !important; }
.bk-header .bk-tab { font-size: 18px !important; font-weight: 600 !important; padding: 10px 28px !important;
  margin: 0 4px 0 0 !important; color: #4a5a66 !important; background: #e8eef2 !important;
  border: 1px solid #c5d3dc !important; border-bottom: none !important; border-radius: 10px 10px 0 0 !important; }
.bk-header .bk-tab:hover { background: #d5e3ec !important; }
.bk-header .bk-tab.bk-active { color: #fff !important; background: #2a6f97 !important; border-color: #2a6f97 !important; }
"""

PLANNED_TABS = []


def latest_project(projects_dir: str) -> str:
    """Most recently saved project under ``projects_dir`` ('' if none), so a reload resumes work."""
    best, best_t = "", -1.0
    root = Path(projects_dir)
    if root.is_dir():
        for d in root.iterdir():
            f = d / PROJECT_FILENAME
            if f.is_file() and f.stat().st_mtime > best_t:
                best, best_t = str(d), f.stat().st_mtime
    return best


def make_app(project_dir: str = "", input_dir: str = DEFAULT_INPUT_DIR,
             output_dir: str = DEFAULT_OUTPUT_DIR):
    """Build one session's UI (called once per browser session)."""
    state = AppState()
    project_dir = project_dir or latest_project(output_dir)
    data = DataTab(state, initial_output_dir=project_dir,
                   default_input_dir=input_dir, default_output_dir=output_dir)
    label = LabelTab(state)
    features = FeaturesTab(state)
    train = TrainTab(state)
    predict = PredictTab(state)
    profile = ProfileTab(state)
    tabs = pn.Tabs(("Data", data.view()), ("Label", label.view), ("Features", features.view), ("Train", train.view), ("Predict", predict.view), ("Profile", profile.view), dynamic=True, stylesheets=[TABS_CSS])
    for name in PLANNED_TABS:
        tabs.append((name, pn.pane.Markdown(f"*{name} tab: not built yet.*")))
    return pn.template.FastListTemplate(
        title="SubCellRep", main=[tabs], accent="#2a6f97")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="", help="project folder to open at startup")
    ap.add_argument("--input-dir", default=DEFAULT_INPUT_DIR,
                    help="prefilled input data folder (default: %(default)s)")
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                    help="prefilled project folder (default: %(default)s)")
    ap.add_argument("--port", type=int, default=5006)
    ap.add_argument("--address", default="localhost",
                    help="bind address (default localhost; use SSH port forwarding)")
    args = ap.parse_args(argv)
    pn.extension("tabulator")
    pn.serve(lambda: make_app(args.project, args.input_dir, args.output_dir), port=args.port, address=args.address,
             show=False, title="SubCellRep")


if __name__ == "__main__":
    main()
