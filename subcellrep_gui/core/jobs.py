"""Run feature jobs as detached processes so the web server stays responsive and a job outlives a page reload.

    python -m subcellrep_gui.core.jobs <project dir> <label set> <handcrafted|supcon|train_handcrafted|train_supcon|train_cnn|predict|hac|test_features|test_predict> '<params json>'

Progress is written to ``features/<label set>/status_<kind>.json`` (``models/<label set>/`` for train jobs, ``predictions/<label set>/`` for predict) and the log to ``<kind>.log``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from .features import (HandcraftedParams, SupConParams, feature_dir, run_handcrafted, run_supcon, write_status)
from .project import Project
from .hac import HacParams, run_hac
from .profile import PredictParams, predictions_dir, run_predict
from .testset import TestParams, run_test_features, run_test_predict, test_dir
from .train import TrainParams, models_dir, run_train

KINDS = {"handcrafted": (HandcraftedParams, run_handcrafted), "supcon": (SupConParams, run_supcon),
         "train_handcrafted": (TrainParams, run_train), "train_supcon": (TrainParams, run_train),
         "train_cnn": (TrainParams, run_train), "predict": (PredictParams, run_predict), "hac": (HacParams, run_hac),
         "test_features": (TestParams, run_test_features), "test_predict": (TestParams, run_test_predict)}
REPO = Path(__file__).resolve().parents[2]


def job_dir(project_dir: str, label_set: str, kind: str, sub: str = "") -> Path:
    """Folder of a job's status / log: ``features/<set>`` (feature jobs), ``models/<set>`` (train jobs) or, for the
    test-dataset jobs, ``predictions/<set>/test/<sub>`` (``sub`` = test dataset name)."""
    if kind.startswith("test_"):
        return test_dir(project_dir, label_set, sub)
    if kind == "predict":
        return predictions_dir(project_dir, label_set)
    return models_dir(project_dir, label_set) if kind.startswith("train_") else feature_dir(project_dir, label_set)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_status(project_dir: str, label_set: str, kind: str, sub: str = "") -> dict:
    """Status dict ({} if the job never ran); a job whose process died is reported as failed."""
    path = job_dir(project_dir, label_set, kind, sub) / f"status_{kind}.json"
    if not path.is_file():
        return {}
    st = json.loads(path.read_text())
    if st.get("state") == "running" and not _alive(int(st.get("pid", 0))):
        st.update(state="failed", message="The job process ended unexpectedly (see the log).")
    return st


def log_tail(project_dir: str, label_set: str, kind: str, n: int = 12, sub: str = "") -> str:
    path = job_dir(project_dir, label_set, kind, sub) / f"{kind}.log"
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(errors="replace").replace("\r", "\n").splitlines()[-n:])


def start_job(project_dir: str, label_set: str, kind: str, params: dict) -> None:
    fdir = job_dir(project_dir, label_set, kind, params.get("testset", ""))
    if read_status(project_dir, label_set, kind, params.get("testset", "")).get("state") == "running":
        raise RuntimeError(f"A {kind} job is already running for this label set.")
    write_status(fdir, kind, state="running", progress=0.0, message="starting…", error="", pid=0,
                 started=datetime.now().isoformat(timespec="seconds"), finished="")
    log = open(fdir / f"{kind}.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "subcellrep_gui.core.jobs", project_dir, label_set, kind,
                             json.dumps(params)], stdout=log, stderr=subprocess.STDOUT, cwd=REPO,
                            start_new_session=True)
    write_status(fdir, kind, pid=proc.pid)


def main(argv=None) -> int:
    project_dir, label_set, kind, params_json = (argv or sys.argv[1:])[:4]
    fdir = job_dir(project_dir, label_set, kind, json.loads(params_json).get("testset", ""))
    write_status(fdir, kind, state="running", pid=os.getpid())
    params_cls, runner = KINDS[kind]
    last = [0.0]

    def progress(frac: float, msg: str) -> None:
        print(f"[{frac:5.1%}] {msg}", flush=True)
        if time.time() - last[0] > 0.5:
            write_status(fdir, kind, progress=round(float(frac), 4), message=msg)
            last[0] = time.time()

    try:
        project = Project.load(project_dir)
        ls = project.get_label_set(label_set)
        if ls is None:
            raise ValueError(f"No label set {label_set!r} in this project.")
        known = params_cls.__dataclass_fields__
        params = params_cls(**{k: v for k, v in json.loads(params_json).items() if k in known})
        if kind.startswith("train_"):
            params.source = kind[len("train_"):]
        out = runner(project, ls, params, progress)
        write_status(fdir, kind, state="done", progress=1.0, message=f"done: {Path(out).name}", output=str(out),
                     finished=datetime.now().isoformat(timespec="seconds"))
        return 0
    except Exception as exc:  # noqa: BLE001 - reported through the status file
        traceback.print_exc()
        write_status(fdir, kind, state="failed", message=f"{type(exc).__name__}: {exc}", error=str(exc),
                     finished=datetime.now().isoformat(timespec="seconds"))
        return 1


if __name__ == "__main__":
    sys.exit(main())
