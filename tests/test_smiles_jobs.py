"""Tests for the background SMILES worker (pipelines/jobs.py + app.py).

Run from the repo root:  python -m unittest tests.test_smiles_jobs -v
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

from ase.build import molecule
from ase.db import connect

from pipelines.config import Input
from pipelines.jobs import read_state, smiles_job
from pipelines.quick import generate_raw_jsons

REPO = Path(__file__).resolve().parent.parent


def worker_pids() -> set[int]:
    """PIDs of `python -m pipelines.jobs` children of this process."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,command="],
                         capture_output=True, text=True).stdout
    me = os.getpid()
    pids = set()
    for line in out.splitlines():
        pid, ppid, cmd = line.strip().split(None, 2)
        if int(ppid) == me and "pipelines.jobs" in cmd:
            pids.add(int(pid))
    return pids


def make_qm9_db(path: Path, repeat: int = 1) -> Path:
    """A small QM9-style DB (H/C/N/O/F only): normal molecules, a
    two-fragment one and a single atom with no bonds, `repeat` times over."""
    with connect(path) as db:
      for _ in range(repeat):
        for name in ("CH4", "H2O", "NH3", "C6H6", "CH3CH2OH", "HCOOH", "CH3CN", "C2H6"):
            db.write(molecule(name))
        pair = molecule("H2O")
        other = molecule("NH3")
        other.translate([6.0, 0, 0])  # far apart: two fragments
        db.write(pair + other)
        db.write(molecule("CH4")[:1])  # a lone C atom: no bonds
    return path


class SmilesWorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="smiles_test_"))
        self.db = make_qm9_db(self.tmp / "toy.db")
        self.inp = Input(path=str(self.db), dataset="qm9", name="toy")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_process_output_byte_identical_to_in_process(self):
        """The spawned worker must write exactly what generate_raw_jsons
        writes in-process, byte for byte (order included)."""
        direct, _ = generate_raw_jsons(self.inp, self.tmp / "direct", include_smiles=True)

        target = self.tmp / "via_proc" / "toy_raw.smiles.json"
        target.parent.mkdir()
        state = self.tmp / "state.json"
        r = subprocess.run(
            [sys.executable, "-m", "pipelines.jobs", "smiles", self.inp.path,
             self.inp.dataset, self.inp.name, str(target), str(state)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        final = read_state(state)

        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertTrue(final.get("finished"))
        self.assertIsNone(final.get("error"))
        self.assertEqual(final["stage"], "smiles")
        self.assertEqual(final["done"], final["total"])
        self.assertEqual(target.read_bytes(), direct.read_bytes())
        # Scratch dir cleaned up, nothing else left behind.
        self.assertEqual(sorted(f.name for f in target.parent.iterdir()), [target.name])

    def test_error_is_reported_not_raised(self):
        # (A missing path is no good here: ase.db.connect creates an empty DB.)
        bad = Input(path=str(self.db), dataset="no_such_dataset", name="bad")
        target = self.tmp / "bad_raw.smiles.json"
        state: dict = {}
        smiles_job(state, bad, str(target))  # in-process is fine for this
        self.assertTrue(state["finished"])
        self.assertIn("error", state)
        self.assertFalse(target.exists())


class OneJobPerFileTest(unittest.TestCase):
    """Regression test for the restart loop: however often the dashboard
    polls, each upload gets exactly one worker."""

    def test_repeated_polls_start_one_worker_per_file(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=300)
        uploads = REPO / ".uploads"
        dirs_before = set(uploads.iterdir()) if uploads.exists() else set()
        at.run()
        sd = Path(at.session_state["session_dir"]).resolve()
        try:
            rows = {}
            for name in ("toyA", "toyB"):
                # ~4k molecules: long enough that the polls overlap the job.
                make_qm9_db(sd / f"{name}.db", repeat=400)
                rows[f"{name}.db"] = {"dataset": "qm9", "name": name, "path": sd / f"{name}.db"}
            at.session_state["rows"] = rows
            at.run()
            at.run()  # second run: raw ecomp JSONs exist, controls enabled
            at.checkbox(key="dash_show_fg").check()
            at.checkbox(key="dash_show_misc").check()

            # Count every worker launch, however short-lived.
            starts: list = []
            real_popen = subprocess.Popen

            def counting_popen(args, *a, **k):
                if "pipelines.jobs" in args:
                    starts.append(args)
                return real_popen(args, *a, **k)

            with mock.patch("subprocess.Popen", counting_popen):
                seen = set()
                for _ in range(5):  # five back-to-back reruns = five polls
                    at.run()
                    self.assertFalse(at.exception, [e.value for e in at.exception])
                    seen |= worker_pids()
                self.assertTrue(seen, "no worker was running during the polls")
                # Let them finish; then poll more: nothing may restart.
                for _ in range(240):
                    if all((sd / "raw" / f"{n}_raw.smiles.json").exists()
                           for n in ("toyA", "toyB")):
                        break
                    time.sleep(0.5)
                for _ in range(3):
                    at.run()
            targets = sorted(Path(a[-2]).name for a in starts)
            self.assertEqual(targets, ["toyA_raw.smiles.json", "toyB_raw.smiles.json"],
                             "expected exactly one start per file")

            titles = [m.value for m in at.markdown]
            self.assertIn("**Ring types per molecule**", titles)
            # Workers must not re-run app.py (it would make its own session dir).
            self.assertEqual(set(uploads.iterdir()) - dirs_before, {sd})
            # Finished jobs leave only the smiles/ecomp JSONs behind.
            leftovers = [f.name for f in (sd / "raw").iterdir()
                         if f.name.startswith(("_job_", "_smiles_tmp_"))]
            self.assertEqual(leftovers, [])
        finally:
            shutil.rmtree(sd, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
