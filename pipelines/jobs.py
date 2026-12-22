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

and polls <state>, a small JSON file rewritten atomically with
{stage, done, total[, finished, error]}. <target> is written atomically
too, so the dashboard never sees a partial file.

This module must not import Streamlit.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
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
        job["error"] = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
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


def main(argv: list[str]) -> int:
    if len(argv) != 6 or argv[0] != "smiles":
        print("usage: python -m pipelines.jobs smiles <db> <dataset> <name> "
              "<target> <state>", file=sys.stderr)
        return 2
    _, db, dataset, name, target, state_path = argv
    _exit_when_orphaned(os.getppid())
    state = StateFile(Path(state_path), stage="load_db", done=0, total=0)
    smiles_job(state, Input(path=db, dataset=dataset, name=name), target)
    return 1 if state.get("error") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
