"""Step 0: the pipeline runs in a subprocess, not inline in app.py.

Covers the `python -m pipelines.jobs run` entry point, the params
round-trip it depends on, and the dashboard calling it instead of
running the pipeline in the Streamlit script.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from pipelines.config import (FilterFlags, Input, Params, dump_params,
                              load_params)
from pipelines.jobs import read_state
from pipelines.runner import run as run_pipeline
from tests.test_smiles_jobs import make_qm9_db

REPO = Path(__file__).resolve().parent.parent


def toy_params(tmp: Path, out: Path, n: int = 2) -> Params:
    inputs = []
    for i in range(n):
        db = tmp / f"toy{i}.db"
        make_qm9_db(db, repeat=20)
        inputs.append(Input(path=str(db), dataset="qm9", name=f"toy{i}"))
    out.mkdir(parents=True, exist_ok=True)
    return Params(
        filters=FilterFlags(valid=True, unique=True, even_electrons=False),
        inputs=tuple(inputs),
        output_dir=str(out),
        metrics_csv=str(out / "molecular_metrics.csv"),
        artifacts_dir=str(out / "artifacts"),
    )


class ParamsRoundTripTest(unittest.TestCase):
    def test_dump_then_load_is_identical(self):
        tmp = Path(tempfile.mkdtemp(prefix="params_"))
        try:
            params = toy_params(tmp, tmp / "out")
            path = dump_params(params, tmp / "params.yaml")
            self.assertEqual(load_params(path), params)
            # The hash is what the manifest records; it must survive too.
            self.assertEqual(load_params(path).hash(), params.hash())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class RunJobTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="runjob_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_subprocess_run_matches_inline_run(self):
        """The CSV the worker writes is byte-identical to the one an
        in-process run writes from the same params."""
        inline_out = self.tmp / "inline"
        params = toy_params(self.tmp, inline_out)
        run_pipeline(params)
        want = Path(params.metrics_csv).read_bytes()

        sub_out = self.tmp / "sub"
        sub_out.mkdir()
        sub_params = Params(
            filters=params.filters, inputs=params.inputs,
            output_dir=str(sub_out),
            metrics_csv=str(sub_out / "molecular_metrics.csv"),
            artifacts_dir=str(sub_out / "artifacts"),
        )
        path = dump_params(sub_params, self.tmp / "params.yaml")
        state = self.tmp / "run.state.json"
        r = subprocess.run(
            [sys.executable, "-m", "pipelines.jobs", "run", str(path), str(state)],
            cwd=REPO, capture_output=True, text=True, timeout=600)

        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertEqual(Path(sub_params.metrics_csv).read_bytes(), want)

        final = read_state(state)
        self.assertTrue(final.get("finished"))
        self.assertIsNone(final.get("error"))
        self.assertEqual(final["n_files"], len(params.inputs))
        self.assertEqual(final["file_idx"], len(params.inputs) - 1)
        self.assertTrue(Path(final["manifest_path"]).exists())

    def test_bad_params_reported_not_raised(self):
        state = self.tmp / "bad.state.json"
        r = subprocess.run(
            [sys.executable, "-m", "pipelines.jobs", "run",
             str(self.tmp / "nope.yaml"), str(state)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 1)
        snap = read_state(state)
        self.assertTrue(snap["finished"])
        self.assertIn("error", snap)

    def test_usage_on_bad_arguments(self):
        r = subprocess.run([sys.executable, "-m", "pipelines.jobs", "run"],
                           cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage", r.stderr.lower())


class DashboardUsesSubprocessTest(unittest.TestCase):
    """The dashboard must hand the run to the worker, not do it inline."""

    def test_filter_button_starts_job_and_completes(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=600)
        at.run()
        sd = Path(at.session_state["session_dir"]).resolve()
        try:
            make_qm9_db(sd / "toyA.db", repeat=50)
            at.session_state["rows"] = {"toyA.db": {
                "dataset": "qm9", "name": "toyA", "path": sd / "toyA.db"}}
            at.run()
            at.run()

            starts: list = []
            real_popen = subprocess.Popen

            def counting_popen(args, *a, **k):
                if "pipelines.jobs" in args and "run" in args:
                    starts.append(args)
                return real_popen(args, *a, **k)

            with mock.patch("subprocess.Popen", counting_popen):
                [b for b in at.button if b.key == "filter_section_run"][0].click()
                at.run()
                self.assertEqual(len(starts), 1, "expected one worker launch")
                self.assertIsNotNone(at.session_state["filter_job"])

                for _ in range(600):
                    at.run()
                    self.assertFalse(at.exception, [e.value for e in at.exception])
                    if at.session_state["filter_job"] is None:
                        break
                    time.sleep(0.5)

            self.assertIsNone(at.session_state["filter_job"], "run never finished")
            self.assertIsNone(at.session_state["last_filter_error"])
            lr = at.session_state["last_filter_run"]
            self.assertTrue(Path(lr["csv_path"]).exists())
            self.assertTrue(Path(lr["manifest_path"]).exists())
            # Exactly one launch for the whole run: polling must not relaunch.
            self.assertEqual(len(starts), 1)
        finally:
            shutil.rmtree(sd, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
