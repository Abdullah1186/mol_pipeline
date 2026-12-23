"""WriteGeometry's artifacts, the plots that read them, and the
dashboard showing those plots after a run.

The parity gate lives here too: the whole point of writing geometry to
its own files is that metrics.csv does not change.
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import matplotlib
from rdkit import RDLogger

matplotlib.use("Agg")

from pipelines import catalog                                    # noqa: E402
from pipelines.config import FilterFlags, Input, Params          # noqa: E402
from pipelines.runner import run as run_pipeline                 # noqa: E402
from plots import geometry as G                                  # noqa: E402
from plots.registry import ARTIFACT_PLOTS                        # noqa: E402
from tests.test_smiles_jobs import make_qm9_db                   # noqa: E402

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parent.parent


def run_toy(tmp: Path, names=("ModelA", "ModelB"), repeat: int = 12,
            geometry: bool = True) -> Params:
    inputs = []
    for n in names:
        make_qm9_db(tmp / f"{n}.db", repeat=repeat)
        inputs.append(Input(path=str(tmp / f"{n}.db"), dataset="qm9", name=n))
    out = tmp / "out"
    out.mkdir(exist_ok=True)
    params = Params(filters=FilterFlags(), inputs=tuple(inputs),
                    output_dir=str(out), metrics_csv=str(out / "m.csv"),
                    artifacts_dir=str(out / "art"), geometry=geometry)
    run_pipeline(params)
    return params


class ArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="geomart_"))
        cls.params = run_toy(cls.tmp)
        cls.out = Path(cls.params.output_dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_files_use_the_catalog_names(self):
        for name in ("ModelA", "ModelB"):
            self.assertTrue((self.out / catalog.geometry_json_name(name)).exists())
            self.assertTrue((self.out / catalog.bonds_csv_name(name)).exists())

    def test_geometry_json_shape(self):
        g = json.loads((self.out / "ModelA_geometry.json").read_text())
        self.assertEqual(g["source"], "ModelA")
        self.assertEqual(g["dataset"], "qm9")
        per = g["per_molecule"]
        n = g["summary"]["n_molecules"]
        for key in ("posebusters", "planarity_angstrom",
                    "strain_energy_kcal_per_mol"):
            self.assertEqual(len(per[key]), n, key)
        for block in ("planarity_angstrom", "strain_energy_kcal_per_mol",
                      "bond_deviation_pm"):
            self.assertIn("p95", g["summary"][block])

    def test_bonds_csv_columns_and_rows(self):
        with open(self.out / "ModelA_bonds.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), list(
            __import__("pipelines.steps.write_geometry", fromlist=["x"]).BOND_COLUMNS))
        self.assertTrue(rows)
        n = json.loads((self.out / "ModelA_geometry.json").read_text())["summary"]["n_molecules"]
        self.assertLess(max(int(r["mol_index"]) for r in rows), n)
        self.assertEqual(rows[0]["z_score"], "")   # reserved, not yet filled

    def test_metrics_csv_has_no_geometry_columns(self):
        header = Path(self.params.metrics_csv).read_text().splitlines()[0]
        from pipelines.steps.write_metrics import COLUMNS
        self.assertEqual(header.split(","), COLUMNS)

    def test_geometry_false_writes_nothing(self):
        tmp = Path(tempfile.mkdtemp(prefix="nogeom_"))
        try:
            params = run_toy(tmp, names=("Solo",), geometry=False)
            out = Path(params.output_dir)
            self.assertFalse((out / "Solo_geometry.json").exists())
            self.assertFalse((out / "Solo_bonds.csv").exists())
            self.assertTrue(Path(params.metrics_csv).exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class PlotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="geomplot_"))
        params = run_toy(cls.tmp)
        out = Path(params.output_dir)
        cls.g = [(n, str(out / f"{n}_geometry.json")) for n in ("ModelA", "ModelB")]
        cls.b = [(n, str(out / f"{n}_bonds.csv")) for n in ("ModelA", "ModelB")]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_plot_returns_a_figure(self):
        keys = G.available_bond_keys(self.b)
        self.assertTrue(keys)
        for fig in (G.posebusters_pass_rates(self.g),
                    G.planarity_distribution(self.g),
                    G.strain_energy_distribution(self.g),
                    G.bond_deviation_distribution(self.b, keys[0])):
            self.assertTrue(fig.axes)

    def test_plots_survive_empty_input(self):
        """An empty selection must give a figure with a message, not an
        exception that takes the dashboard down."""
        for fig in (G.posebusters_pass_rates([]),
                    G.planarity_distribution([]),
                    G.strain_energy_distribution([]),
                    G.bond_deviation_distribution([], "C-C 1")):
            self.assertTrue(fig.axes)

    def test_unknown_bond_key_is_handled(self):
        self.assertTrue(G.bond_deviation_distribution(self.b, "Xx-Yy 9").axes)

    def test_colours_are_assigned_in_fixed_order(self):
        """Colour follows the dataset's slot, so dropping one series must
        not repaint the others."""
        self.assertEqual(G.colour(0), G.PALETTE[0])
        self.assertEqual(G.colour(1), G.PALETTE[1])
        self.assertNotEqual(G.colour(0), G.colour(1))
        # Past the palette, fold into grey rather than inventing a hue.
        self.assertEqual(G.colour(len(G.PALETTE)), "#9c9c9c")

    def test_registry_entries_point_at_real_callables(self):
        self.assertEqual(len(ARTIFACT_PLOTS), 7)
        for name, spec in ARTIFACT_PLOTS.items():
            self.assertTrue(callable(spec["render"]), name)
            self.assertIn(spec["artifact"],
                          ("geometry_json", "bonds_csv", "novelty_json"), name)
        self.assertEqual(ARTIFACT_PLOTS["Bond length deviation"]["options"],
                         ("bond_key",))

    def test_available_bond_keys_is_commonest_first(self):
        keys = G.available_bond_keys(self.b)
        counts = []
        for k in keys:
            total = sum(len(G.load_bond_deviations(p).get(k, [])) for _, p in self.b)
            counts.append(total)
        self.assertEqual(counts, sorted(counts, reverse=True))


class DashboardGeometryTest(unittest.TestCase):
    """A filter run must NOT measure geometry, and the plots still work.

    The dashboard passes `geometry=False` for every filter run: geometry
    filters nothing (step 3e, raw molecules, no downstream reader) and
    was 83% of a run's time. Ticking the plot box is what measures it,
    in a background job.

    What this covers that the no-filter test does not: that a filter run
    having happened does not change any of it -- the run leaves no
    geometry artifacts behind, and the job still starts afterwards.
    """

    def test_a_filter_run_does_not_measure_geometry(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=900)
        at.run()
        sd = Path(at.session_state["session_dir"]).resolve()
        try:
            make_qm9_db(sd / "toyA.db", repeat=12)
            at.session_state["rows"] = {"toyA.db": {
                "dataset": "qm9", "name": "toyA", "path": sd / "toyA.db"}}
            at.run()
            at.run()
            [b for b in at.button if b.key == "filter_section_run"][0].click()
            at.run()
            for _ in range(900):
                at.run()
                self.assertFalse(at.exception, [e.value for e in at.exception])
                if at.session_state["filter_job"] is None:
                    break
                time.sleep(0.5)
            self.assertIsNone(at.session_state["last_filter_error"])

            at.run()
            # The run itself wrote no geometry: that is the point.
            run_dirs = [d for d in sd.glob("filter_*") if d.is_dir()]
            self.assertTrue(run_dirs, "no filter run directory")
            for d in run_dirs:
                self.assertEqual(list(d.glob("*_geometry.json")), [],
                                 "the filter run measured geometry")
                self.assertEqual(list(d.glob("*_bonds.csv")), [])

            box = [c for c in at.checkbox if c.key == "dash_show_geom"][0]
            self.assertFalse(box.disabled)
            box.check()
            at.run()

            # Ticking it starts the background job, which is now the only
            # path to these artifacts.
            for _ in range(900):
                at.run()
                self.assertFalse(at.exception, [e.value for e in at.exception])
                if (sd / "geometry" / "toyA_raw_geometry.json").exists():
                    break
                time.sleep(0.5)
            self.assertTrue((sd / "geometry" / "toyA_raw_geometry.json").exists())
            at.run()

            titles = [m.value for m in at.markdown]
            for expected in ("**PoseBusters pass rates**", "**Ring planarity**",
                             "**Strain energy**"):
                self.assertIn(expected, titles)
            self.assertTrue(any(t.startswith("**Bond length deviation")
                                for t in titles), titles)
        finally:
            shutil.rmtree(sd, ignore_errors=True)


class GeometryJobTest(unittest.TestCase):
    """`python -m pipelines.jobs geometry` — the on-demand path.

    Geometry runs at step 3e on the RAW molecule set, before
    apply_filters, so requiring a filter run to see it was incidental.
    These cover the decoupled path.
    """

    def test_job_writes_the_same_artifacts_as_a_full_run(self):
        import subprocess
        import sys

        tmp = Path(tempfile.mkdtemp(prefix="geomjob_"))
        try:
            db = make_qm9_db(tmp / "Solo.db", repeat=10)
            out = tmp / "out"
            state = tmp / "state.json"
            proc = subprocess.run(
                [sys.executable, "-m", "pipelines.jobs", "geometry",
                 str(db), "qm9", "Solo", str(out), str(state), "false"],
                cwd=REPO, capture_output=True, timeout=1800)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode()[-2000:])

            self.assertTrue((out / "Solo_geometry.json").exists())
            self.assertTrue((out / "Solo_bonds.csv").exists())

            snap = json.loads(state.read_text())
            self.assertTrue(snap["finished"])
            self.assertIsNone(snap.get("error"))

            # Same shape the pipeline's WriteGeometry produces.
            g = json.loads((out / "Solo_geometry.json").read_text())
            self.assertEqual(g["source"], "Solo")
            self.assertIn("p95", g["summary"]["strain_energy_kcal_per_mol"])

        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_job_numbers_match_the_pipeline(self):
        """The job must not be a second, drifting implementation."""
        import subprocess
        import sys

        tmp = Path(tempfile.mkdtemp(prefix="geomsame_"))
        try:
            params = run_toy(tmp, names=("Same",), repeat=10)
            from_pipeline = json.loads(
                (Path(params.output_dir) / "Same_geometry.json").read_text())

            out = tmp / "jobout"
            subprocess.run(
                [sys.executable, "-m", "pipelines.jobs", "geometry",
                 str(tmp / "Same.db"), "qm9", "Same", str(out),
                 str(tmp / "s.json"), "false"],
                cwd=REPO, check=True, capture_output=True, timeout=1800)
            from_job = json.loads((out / "Same_geometry.json").read_text())

            self.assertEqual(from_job["summary"], from_pipeline["summary"])
            self.assertEqual(from_job["per_molecule"],
                             from_pipeline["per_molecule"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_bad_arity_is_rejected(self):
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-m", "pipelines.jobs", "geometry", "only-one"],
            cwd=REPO, capture_output=True, timeout=300)
        self.assertEqual(proc.returncode, 2)
        self.assertIn(b"usage", proc.stderr.lower())


class DashboardGeometryWithoutFilterTest(unittest.TestCase):
    """Ticking the geometry box alone must produce the plots."""

    def test_tick_box_no_filter_run(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=900)
        at.run()
        sd = Path(at.session_state["session_dir"]).resolve()
        try:
            make_qm9_db(sd / "Solo.db", repeat=12)
            at.session_state["rows"] = {"Solo.db": {
                "dataset": "qm9", "name": "Solo", "path": sd / "Solo.db"}}
            at.run()
            at.run()

            box = [c for c in at.checkbox if c.key == "dash_show_geom"][0]
            self.assertFalse(box.disabled,
                             "geometry must be tickable without a filter run")
            box.check()
            at.run()

            for _ in range(900):
                at.run()
                self.assertFalse(at.exception, [e.value for e in at.exception])
                if any(m.value.startswith("**PoseBusters")
                       for m in at.markdown):
                    break
                time.sleep(0.4)

            self.assertIsNone(at.session_state["last_filter_run"],
                              "no filter run should have happened")
            titles = [m.value for m in at.markdown]
            for expected in ("**PoseBusters pass rates**", "**Ring planarity**",
                             "**Strain energy**"):
                self.assertIn(expected, titles)
            # Labelled like every other plot's series: "<name>_raw".
            self.assertTrue((sd / "geometry" / "Solo_raw_geometry.json").exists())
        finally:
            shutil.rmtree(sd, ignore_errors=True)


class DashboardFilteredGeometryTest(unittest.TestCase):
    """A filtered set is just another series in the compare multiselect.

    No join against the raw measurement and no persisted kept-mask: the
    filtered .db the run wrote is an ASE .db like any other, so the same
    background job measures it on the same terms.
    """

    def test_filtered_db_is_measured_as_its_own_series(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=900)
        at.run()
        sd = Path(at.session_state["session_dir"]).resolve()
        try:
            make_qm9_db(sd / "toyA.db", repeat=12)
            at.session_state["rows"] = {"toyA.db": {
                "dataset": "qm9", "name": "toyA", "path": sd / "toyA.db"}}
            at.run()
            at.run()
            [b for b in at.button if b.key == "filter_section_run"][0].click()
            at.run()
            for _ in range(900):
                at.run()
                self.assertFalse(at.exception, [e.value for e in at.exception])
                if at.session_state["filter_job"] is None:
                    break
                time.sleep(0.5)
            self.assertIsNone(at.session_state["last_filter_error"])
            at.run()

            # Both the raw upload and the filtered output are selectable.
            picked = at.multiselect(key="dash_datasets").value
            self.assertIn("toyA_raw", picked)
            filtered = [p_ for p_ in picked if "_filtered_" in p_]
            self.assertTrue(filtered, f"no filtered dataset offered: {picked}")

            [c for c in at.checkbox if c.key == "dash_show_geom"][0].check()
            at.run()

            want = [sd / "geometry" / f"{lab}_geometry.json"
                    for lab in ["toyA_raw"] + filtered]
            for _ in range(900):
                at.run()
                self.assertFalse(at.exception, [e.value for e in at.exception])
                if all(w.exists() for w in want):
                    break
                time.sleep(0.5)
            for w in want:
                self.assertTrue(w.exists(), f"never measured: {w.name}")

            # ...and both show up as series the plots can compare.
            at.run()
            runs = at.multiselect(key="dash_geom_runs").value
            self.assertIn("toyA_raw", runs)
            for lab in filtered:
                self.assertIn(lab, runs)
            self.assertIn("**PoseBusters pass rates**",
                          [m.value for m in at.markdown])
        finally:
            shutil.rmtree(sd, ignore_errors=True)


class ParityGateTest(unittest.TestCase):
    """metrics.csv must still match baselines/ with no reference set.

    Skipped when the source DBs in params.yaml are not on this machine.
    """

    def test_cli_run_matches_baseline(self):
        from pipelines.config import load_params

        params = load_params(REPO / "pipelines" / "params.yaml")
        missing = [i.path for i in params.inputs if not Path(i.path).exists()]
        if missing:
            self.skipTest(f"source DBs not present: {missing[0]} ...")
        self.assertIsNone(params.reference, "parity gate needs reference=None")

        tmp = Path(tempfile.mkdtemp(prefix="parity_"))
        try:
            # geometry=False: it does not touch the CSV and costs minutes.
            quick = Params(filters=params.filters, inputs=params.inputs,
                           output_dir=str(tmp), metrics_csv=str(tmp / "m.csv"),
                           artifacts_dir=str(tmp / "art"), geometry=False)
            run_pipeline(quick)
            got = Path(quick.metrics_csv).read_text()
            want = (REPO / "baselines" / "molecular_metrics.baseline_off.csv").read_text()
            self.assertEqual(got, want)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
