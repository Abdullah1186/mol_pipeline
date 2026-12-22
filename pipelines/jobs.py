"""Background jobs run in child processes, outside Streamlit.

Why a process, not a thread: the SMILES pass is CPU-bound Python
(build_molecule's RWMol loop, the encoder comprehension). In a thread it
shares the GIL with the Streamlit server and with every dashboard rerun,
and several such threads also fight each other. Measured on 3 QM9 uploads
(20k molecules each, ~4 s of work apiece standalone): 20 s with no
interaction, 30 s with a click every 3 s, 44 s under constant clicking.

Why `python -m pipelines.jobs`, not multiprocessing: Streamlit installs the
app script as sys.modules["__main__"], and multiprocessing's spawn start
method re-imports __main__ in every child, so each worker re-ran all of
app.py (outside a Streamlit runtime) before doing any work. A plain
subprocess of this module never imports app.py.

Protocol: the parent starts

    python -m pipelines.jobs smiles <db> <dataset> <name> <target> <state>
    python -m pipelines.jobs run <params.yaml> <state>

and polls <state>, a small JSON file rewritten atomically with
{stage, done, total[, finished, error]}. <target> is written atomically
too, so the dashboard never sees a partial file.

Running the pipeline here rather than inline in app.py is also what makes
a multiprocessing.Pool usable inside a Step: under spawn each pool worker
re-imports __main__, which is this module when the job runs here, and was
the whole dashboard script when it ran inline.

This module must not import Streamlit.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

from .config import Input


class StateFile(dict):
    """A dict that mirrors itself to a JSON file on every update.

    Writes go to a temp file and are renamed into place, so a reader sees
    either the old state or the new one. Progress ticks are rate-limited
    (RunContext.tick already throttles to every 50 rows; this caps it in
    wall time too); `finished`/`error` always write immediately.
    """

    MIN_INTERVAL = 0.2  # seconds between progress writes

    def __init__(self, path: Path, **initial):
        super().__init__(**initial)
        self.path = Path(path)
        self._last = 0.0
        self._flush()

    def _flush(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(dict(self)))
        tmp.replace(self.path)
        self._last = time.monotonic()

    def update(self, *args, **kwargs) -> None:  # type: ignore[override]
        super().update(*args, **kwargs)
        if time.monotonic() - self._last >= self.MIN_INTERVAL:
            self._flush()

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        self._flush()


def read_state(path: str | Path) -> dict:
    """Parent-side read of a StateFile; {} if not written yet."""
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def smiles_job(job, inp: Input, target_str: str) -> None:
    """Write <target_str> (a <name>_raw.smiles.json) for `inp`.

    job: a dict-like (StateFile in production). Progress goes in as
    stage/done/total; on exit `finished` is set, and `error` too if
    anything went wrong. Never raises.
    """
    # One torch thread per worker: several workers each spawning a thread
    # per core would oversubscribe the CPU.
    import torch
    torch.set_num_threads(1)

    from .quick import generate_raw_jsons

    target = Path(target_str)
    # Work in a scratch dir: generate_raw_jsons also rewrites the ecomp.json,
    # and the dashboard may be reading the real one at the same time.
    work = target.parent / f"_smiles_tmp_{target.stem}"
    try:
        def _progress(stage, done, total):
            job.update(stage=stage, done=done, total=total)

        smi, _ = generate_raw_jsons(inp, work, include_smiles=True,
                                    on_progress=_progress)
        smi.replace(target)  # atomic: the dashboard never sees a partial file
    except Exception as e:  # surfaced in the UI
        traceback.print_exc()  # full detail lands in the job's log file
        job["error"] = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
        job["finished"] = True


def run_job(job, params_path: str) -> None:
    """Run the whole pipeline over `params_path`, reporting progress.

    Adds `file_idx`, `n_files` and `name` to the state alongside the
    stage/done/total the smiles job reports, so the dashboard can show
    which input is being worked on. Never raises.
    """
    import torch
    torch.set_num_threads(1)

    # Says what this box lets us have before any pool is built, so a
    # slow or serial run on a deployed instance is explained by the log
    # rather than guessed at from a traceback.
    from .workers import log_once
    log_once("pipeline job")

    from .config import load_params
    from .runner import run as run_pipeline

    try:
        params = load_params(params_path)

        def _progress(i, n_files, name, stage, done, total):
            job.update(file_idx=i, n_files=n_files, name=name,
                       stage=stage, done=done, total=total)

        manifest = run_pipeline(params, on_progress=_progress)
        job["manifest_path"] = str(manifest.path)
        job["metrics_csv"] = params.metrics_csv
    except Exception as e:
        traceback.print_exc()  # full detail lands in the job's log file
        job["error"] = f"{type(e).__name__}: {e}"
    finally:
        job["finished"] = True


def _exit_when_orphaned(parent_pid: int) -> None:
    """Stand-in for multiprocessing's daemon=True: if the app process goes
    away (we get re-parented), stop instead of running on unseen."""
    def watch():
        while True:
            if os.getppid() != parent_pid:
                os._exit(1)
            time.sleep(1.0)
    threading.Thread(target=watch, daemon=True).start()


USAGE = """usage:
  python -m pipelines.jobs smiles <db> <dataset> <name> <target> <state>
  python -m pipelines.jobs run <params.yaml> <state>"""


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "smiles" and len(argv) == 6:
        _, db, dataset, name, target, state_path = argv
        work = lambda state: smiles_job(  # noqa: E731
            state, Input(path=db, dataset=dataset, name=name), target)
    elif cmd == "run" and len(argv) == 3:
        _, params_path, state_path = argv
        work = lambda state: run_job(state, params_path)  # noqa: E731
    else:
        print(USAGE, file=sys.stderr)
        return 2

    _exit_when_orphaned(os.getppid())
    state = StateFile(Path(state_path), stage="load_db", done=0, total=0)
    work(state)
    return 1 if state.get("error") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
