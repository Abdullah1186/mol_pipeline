"""WriteNovelty's artifact, the plots that read it, and the novel filter.

The parity gate matters twice here. Writing the Tanimoto numbers to
their own file is what keeps metrics.csv unchanged; but enabling a
reference DOES legitimately change the CSV's Novel/Novelty columns, so
both halves are asserted separately.
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import matplotlib
from rdkit import RDLogger

matplotlib.use("Agg")

from pipelines import catalog                                    # noqa: E402
from pipelines import reference as ref_mod                       # noqa: E402
from pipelines.config import (FilterFlags, Input, Params,        # noqa: E402
                              Reference)
from pipelines.runner import run as run_pipeline                 # noqa: E402
from plots import novelty as N                                   # noqa: E402
from tests.test_novelty import smiles_of                          # noqa: E402
from tests.test_smiles_jobs import make_qm9_db                   # noqa: E402

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parent.parent

# The molecules make_qm9_db writes, which is the same list every time --
# so a reference built by running the pipeline over a second toy DB is
# identical to the generated set, and measures novelty 0 / similarity 1.0
# everywhere. References here are therefore written directly, as a chosen
# subset, so the fixtures have real partial overlap to measure.
TOY_MOLECULES = ("CH4", "H2O", "NH3", "C6H6", "CH3CH2OH", "HCOOH",
                 "CH3CN", "C2H6")


def write_reference(path: Path, names, **kw) -> Reference:
    """A *.smiles.json reference holding exactly `names`."""
    path.write_text(json.dumps(smiles_of(list(names))))
    kw.setdefault("max_molecules", None)
    return Reference(path=str(path), dataset="qm9", tanimoto_threshold=0.9, **kw)


def csv_rows(path: Path) -> list[dict]:
    """metrics.csv as dicts. Not str.split(','): Filters_applied is a
    quoted field that contains commas, so splitting misaligns every
    column after it."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_toy(tmp: Path, names=("ModelA", "ModelB"), repeat: int = 12,
            reference: Reference | None = None,
            filters: FilterFlags | None = None) -> Params:
    """A toy pipeline run. Geometry off: it is 84% of the runtime and
    nothing here reads it."""
    inputs = []
    for n in names:
        make_qm9_db(tmp / f"{n}.db", repeat=repeat)
        inputs.append(Input(path=str(tmp / f"{n}.db"), dataset="qm9", name=n))
    out = tmp / ("out_" + (names[0] if names else "x"))
    out.mkdir(parents=True, exist_ok=True)
    params = Params(filters=filters or FilterFlags(), inputs=tuple(inputs),
                    output_dir=str(out), metrics_csv=str(out / "m.csv"),
                    artifacts_dir=str(out / "art"), geometry=False,
                    reference=reference)
    run_pipeline(params)
    return params


def make_reference(tmp: Path, path: Path) -> Reference:
    """A reference overlapping the generated set in part, not in whole.

    Three of the eight distinct toy molecules, so novelty, near-duplicate
    and coverage fractions are all strictly between 0 and 1 -- the only
    fixture shape in which a threshold change can be seen to move
    anything.
    """
    return write_reference(path, TOY_MOLECULES[:3])


# ---------------------------------------------------------------------------
# The artifact
# ---------------------------------------------------------------------------
class ArtifactWithReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="novart_"))
        ref_mod.clear_cache()
        cls.ref = make_reference(cls.tmp, cls.tmp / "ref.smiles.json")
        cls.params = run_toy(cls.tmp, reference=cls.ref)
        cls.out = Path(cls.params.output_dir)
        cls.doc = json.loads((cls.out / "ModelA_novelty.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        ref_mod.clear_cache()

    def test_file_uses_the_catalog_name(self):
        for name in ("ModelA", "ModelB"):
            self.assertTrue((self.out / catalog.novelty_json_name(name)).exists())

    def test_both_directions_are_present_and_sized_differently(self):
        fid = self.doc["fidelity"]["max_ref_tanimoto"]
        cov = self.doc["coverage"]["max_gen_tanimoto"]
        self.assertTrue(fid)
        self.assertTrue(cov)
        # Fidelity is per generated molecule, coverage per reference one.
        self.assertEqual(len(cov), self.doc["summary"]["reference"]["n_used"])

    def test_summary_records_all_four_mandatory_reference_fields(self):
        ref = self.doc["summary"]["reference"]
        for key in ("n_total", "n_used", "subsampled", "seed"):
            self.assertIn(key, ref, f"{key} is mandatory: the fractions "
                                    f"are uninterpretable without it")
        self.assertIsNotNone(self.doc["summary"]["tanimoto_threshold"])

    def test_percentile_blocks_follow_the_geometry_convention(self):
        for block in ("fidelity_percentiles", "coverage_percentiles"):
            b = self.doc["summary"][block]
            self.assertEqual(sorted(b), sorted(
                ["n", "mean", "p5", "p25", "p50", "p75", "p95"]))
            self.assertGreater(b["n"], 0)

    def test_fractions_agree_with_the_stored_vectors(self):
        s = self.doc["summary"]
        thr = s["tanimoto_threshold"]
        cov = self.doc["coverage"]["max_gen_tanimoto"]
        self.assertEqual(s["coverage_count"], sum(1 for v in cov if v >= thr))
        self.assertAlmostEqual(s["coverage_fraction"],
                               s["coverage_count"] / len(cov))
        fid = [v for v in self.doc["fidelity"]["max_ref_tanimoto"]
               if v is not None]
        self.assertEqual(s["near_dup_count"], sum(1 for v in fid if v >= thr))

    def test_reference_changes_the_csv_novelty_columns(self):
        """The one CSV change a reference is allowed to make -- and the
        reason params.yaml keeps its reference block commented out."""
        row = csv_rows(self.out / "m.csv")[0]
        self.assertGreater(float(row["Novelty"]), 0.0)
        self.assertGreater(int(row["Novel"]), 0)
        # ...and it is still a fraction of the unique count.
        self.assertLessEqual(float(row["Novelty"]), 1.0)


# ---------------------------------------------------------------------------
# Without a reference
# ---------------------------------------------------------------------------
class ArtifactWithoutReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="novnone_"))
        ref_mod.clear_cache()
        cls.params = run_toy(cls.tmp, names=("NoRef",))
        cls.out = Path(cls.params.output_dir)
        cls.doc = json.loads((cls.out / "NoRef_novelty.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        ref_mod.clear_cache()

    def test_file_is_still_written_and_well_formed(self):
        self.assertEqual(self.doc["source"], "NoRef")
        self.assertIsNone(self.doc["summary"]["reference"])
        self.assertIsNone(self.doc["summary"]["tanimoto_threshold"])
        self.assertEqual(self.doc["coverage"]["max_gen_tanimoto"], [])

    def test_percentile_blocks_are_null_not_missing(self):
        for block in ("fidelity_percentiles", "coverage_percentiles"):
            b = self.doc["summary"][block]
            self.assertEqual(b["n"], 0)
            self.assertIsNone(b["mean"])
            self.assertIsNone(b["p50"])

    def test_csv_novelty_columns_stay_zero(self):
        row = csv_rows(self.out / "m.csv")[0]
        self.assertEqual(row["Novel"], "0")
        self.assertEqual(row["Novelty"], "0.0")

    def test_plots_say_so_rather_than_drawing_nothing(self):
        """An empty figure with no explanation is the worst outcome: the
        user cannot tell "no reference" from "no near-duplicates"."""
        series = [("NoRef", str(self.out / "NoRef_novelty.json"))]
        for fig in (N.paired_distributions(series),
                    N.fidelity_coverage(series),
                    N.threshold_sweep(series)):
            texts = [t.get_text() for ax in fig.axes for t in ax.texts]
            self.assertTrue(any("No reference set" in t for t in texts),
                            f"figure did not explain itself: {texts}")


# ---------------------------------------------------------------------------
# The novel filter flag
# ---------------------------------------------------------------------------
class NovelFilterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="novfilt_"))
        ref_mod.clear_cache()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        ref_mod.clear_cache()

    def test_label_and_filename_gain_the_letter(self):
        flags = FilterFlags(valid=True, unique=True, novel=True)
        self.assertEqual(flags.applied_label(), "valid,unique,novel")
        self.assertEqual(catalog.filtered_db_name("X", filters=flags),
                         "X_filtered_VUN.db")

    def test_keeps_exactly_the_novel_molecules(self):
        """A true self-reference: nothing is novel, so novel=True keeps
        nothing.

        The reference is the run's own raw SMILES rather than
        `write_reference(TOY_MOLECULES)`, because the toy DB also yields
        a lone carbon atom whose SMILES is in neither that list nor the
        G2 molecule set -- it would be measured novel, and the test would
        be asserting 1 instead of 0 for a reason unrelated to the filter.
        """
        ref_path = self.tmp / "self_ref.smiles.json"
        p0 = run_toy(self.tmp, names=("Self",), repeat=6)
        shutil.copy(Path(p0.output_dir) / "Self_raw.smiles.json", ref_path)
        ref = Reference(path=str(ref_path), dataset="qm9", max_molecules=None)

        params = run_toy(
            self.tmp, names=("Self2",), repeat=6, reference=ref,
            filters=FilterFlags(valid=True, unique=True, novel=True))
        out = Path(params.output_dir)
        doc = json.loads((out / "Self2_novelty.json").read_text())
        self.assertEqual(doc["summary"]["novel_count"], 0)

        row = csv_rows(out / "m.csv")[0]
        self.assertEqual(row["Novel"], "0")
        # novel=True ANDed with an all-False mask keeps nothing.
        self.assertEqual(row["Final_after_odd_e_filter"], "0")
        self.assertEqual(row["Filters_applied"], "valid,unique,novel")
        # The N suffix reaches the filenames. No .db among them: WriteDB
        # returns early and writes no file when nothing is kept, which is
        # pre-existing behaviour and not specific to this filter.
        self.assertTrue((out / "Self2_filtered_VUN.smiles.json").exists())
        self.assertEqual(list(out.glob("*.db")), [])

    def test_partial_reference_keeps_exactly_the_novel_ones(self):
        """The contract: kept == Novel, whatever the overlap is."""
        ref = write_reference(self.tmp / "part_ref.smiles.json",
                              TOY_MOLECULES[:3])
        params = run_toy(
            self.tmp, names=("Gen",), repeat=6, reference=ref,
            filters=FilterFlags(valid=True, unique=True, novel=True))
        out = Path(params.output_dir)
        row = csv_rows(out / "m.csv")[0]
        self.assertEqual(row["Final_after_odd_e_filter"], row["Novel"])
        # Strictly between the two degenerate cases, or this proves little.
        self.assertGreater(int(row["Novel"]), 0)
        self.assertLess(int(row["Novel"]), int(row["Unique"]))
        # Non-empty here, so the suffixed DB really is written.
        self.assertTrue((out / "Gen_filtered_VUN.db").exists())


# ---------------------------------------------------------------------------
# The plots
# ---------------------------------------------------------------------------
class PlotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="novplot_"))
        ref_mod.clear_cache()
        cls.ref = make_reference(cls.tmp, cls.tmp / "ref.smiles.json")
        cls.params = run_toy(cls.tmp, reference=cls.ref)
        out = Path(cls.params.output_dir)
        cls.series = [(n, str(out / f"{n}_novelty.json"))
                      for n in ("ModelA", "ModelB")]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        ref_mod.clear_cache()

    def test_each_plot_renders(self):
        self.assertTrue(N.paired_distributions(self.series).axes)
        self.assertTrue(N.fidelity_coverage(self.series, 0.9).axes)
        self.assertTrue(N.threshold_sweep(self.series, "fidelity").axes)
        self.assertTrue(N.threshold_sweep(self.series, "coverage").axes)

    def test_empty_series_is_handled(self):
        for fig in (N.paired_distributions([]), N.fidelity_coverage([]),
                    N.threshold_sweep([])):
            self.assertTrue(fig.axes)

    def test_paired_panel_per_model(self):
        fig = N.paired_distributions(self.series)
        self.assertEqual(len(fig.axes), len(self.series))

    def test_nones_are_dropped_not_treated_as_zero(self):
        """None marks a molecule outside the measured population, not a
        similarity of 0 -- binning it as 0 would invent a spike."""
        doc = N.load_novelty(self.series[0][1])
        raw = doc["fidelity"]["max_ref_tanimoto"]
        self.assertIn(None, raw, "fixture should contain unmeasured molecules")
        self.assertEqual(len(N._fidelity(doc)),
                         sum(1 for v in raw if v is not None))

    def test_sweep_is_monotone_decreasing(self):
        """Fraction at or above a rising threshold cannot increase."""
        doc = N.load_novelty(self.series[0][1])
        arr = N._fidelity(doc)
        fracs = [float((arr >= t).mean()) for t in N.SWEEP]
        for a, b in zip(fracs, fracs[1:]):
            self.assertLessEqual(b, a + 1e-12)

    def test_threshold_option_moves_the_scatter(self):
        """The whole point of storing the vectors: re-cut without re-running.

        The thresholds are derived from the fixture's own similarities
        rather than hardcoded. This distribution is bimodal -- exact
        matches at 1.0, everything else far below -- so two arbitrary
        values like 0.5 and 1.0 can easily fall in the same gap and
        produce identical points while the option works perfectly.
        """
        def point(thr):
            fig = N.fidelity_coverage(self.series, thr)
            return fig.axes[0].collections[0].get_offsets()[0].tolist()

        arr = N._fidelity(N.load_novelty(self.series[0][1]))
        self.assertGreater(arr.size, 0)
        below_all = float(arr.min()) - 1e-6   # every molecule matches
        above_low = float(arr.max())          # only the exact matches do
        self.assertLess(below_all, above_low, "fixture has one value only")

        loose, strict = point(below_all), point(above_low)
        self.assertNotEqual(loose, strict)
        # A higher bar can only match fewer, on both axes.
        self.assertGreaterEqual(loose[0], strict[0])
        self.assertGreaterEqual(loose[1], strict[1])
        self.assertEqual(loose[1], 100.0)  # below every value: all match


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# The dashboard
# ---------------------------------------------------------------------------
class DashboardNoveltyTest(unittest.TestCase):
    """The panels are hand-wired in app.py, not read from ARTIFACT_PLOTS.

    Registering a plot is therefore not enough to make it appear, which
    is exactly the gap this covers: a filter run with a reference set
    must produce the three tiles, and the `novel` filter checkbox must
    be enabled only once a reference path is given.
    """

    def _app(self):
        from streamlit.testing.v1 import AppTest
        return AppTest.from_file(str(REPO / "app.py"), default_timeout=900)

    def test_novel_checkbox_is_disabled_until_a_reference_is_set(self):
        at = self._app()
        at.run()
        sd = Path(at.session_state["session_dir"]).resolve()
        try:
            box = [c for c in at.checkbox if c.label == "Novelty"][0]
            self.assertTrue(box.disabled,
                            "ticking it with no reference would delete "
                            "every molecule")
        finally:
            shutil.rmtree(sd, ignore_errors=True)

    def test_tiles_appear_after_a_run_with_a_reference(self):
        import time

        at = self._app()
        at.run()
        sd = Path(at.session_state["session_dir"]).resolve()
        try:
            make_qm9_db(sd / "toyA.db", repeat=12)
            ref_path = sd / "ref.smiles.json"
            write_reference(ref_path, TOY_MOLECULES[:3])

            at.session_state["rows"] = {"toyA.db": {
                "dataset": "qm9", "name": "toyA", "path": sd / "toyA.db"}}
            at.run()
            # No geometry toggle to turn off: the dashboard never measures
            # geometry during a filter run.
            #
            # The reference is an upload, and AppTest cannot drive a
            # file_uploader -- which is exactly why the saved path lives
            # in session state rather than being read off the widget.
            at.session_state["reference_file"] = str(ref_path)
            at.run()

            # With a path set, the novel filter unlocks.
            self.assertFalse(
                [c for c in at.checkbox if c.label == "Novelty"][0].disabled)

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
            box = [c for c in at.checkbox if c.key == "dash_show_nov"][0]
            self.assertFalse(box.disabled, "the run produced no novelty JSON")
            box.check()
            at.run()

            titles = [m.value for m in at.markdown]
            for expected in ("**Fidelity vs coverage**",
                             "**Fidelity & coverage distributions**"):
                self.assertIn(expected, titles)
            self.assertTrue(any(t.startswith("**Threshold sweep")
                                for t in titles), titles)
        finally:
            shutil.rmtree(sd, ignore_errors=True)
